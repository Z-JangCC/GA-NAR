"""Recompute V29 test metrics and replay all frozen V28/V23 checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_v29_end_to_end_holdout.json"
    labels_summary_path = root / "rebuttal_runs/LRKZ_V29_REAL_SOLVER_HOLDOUT/summary.json"
    eval_root = root / "rebuttal_runs/LRKZ_V29_END_TO_END_EVAL"
    evaluation_path = eval_root / "summary.json"
    config, labels_summary, evaluated = (json.loads(path.read_text()) for path in
                                         (config_path, labels_summary_path, evaluation_path))
    if (labels_summary["status"] != "LRKZ_V29_NEW_REAL_SOLVER_HOLDOUT_GENERATED_UNEVALUATED" or
            evaluated["status"] != "LRKZ_V29_FROZEN_PHYSICS_MODELS_NEW_HOLDOUT_EVALUATED" or
            labels_summary["source_hashes"]["config"] != sha(config_path) or
            evaluated["source_hashes"]["holdout_summary"] != sha(labels_summary_path) or
            labels_summary["model_evaluation_started"] or
            evaluated["holdout_used_for_selection"] or
            evaluated["causal_attribution_claim_allowed"] or
            labels_summary["appendix_j_certified"]):
        raise ValueError("V29 holdout or frozen-model provenance differs")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for system, activations in config["systems"].items():
        label_path = root / "rebuttal_runs/LRKZ_V29_REAL_SOLVER_HOLDOUT" / system / "labels.npz"
        source = next(item for item in labels_summary["systems"] if item["system"] == system)
        if source["labels_sha256"] != sha(label_path) or any(
                item["count"] for item in source["prior_input_overlap"].values()):
            raise ValueError("V29 physical labels changed or overlap prior inputs")
        with np.load(label_path, allow_pickle=False) as labels:
            q, z = labels["q"], labels["z"]
            label_residuals = labels["physical_residuals"]
        physical = make_system(system)
        direct_label_residuals = np.asarray([
            np.linalg.norm(physical.residual(state, parameter)) /
            math.sqrt(physical.state_dimension)
            for state, parameter in zip(z, q)])
        if not np.allclose(label_residuals, direct_label_residuals, atol=1e-10, rtol=0):
            raise ValueError("V29 physical solution labels fail direct replay")
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        target_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
        with np.load(dataset_path, allow_pickle=False) as dataset:
            q_mean, q_scale, z_mean, z_scale = (dataset[key] for key in
                                                ("q_mean", "q_scale", "z_mean", "z_scale"))
        with np.load(target_path, allow_pickle=False) as targets:
            projector = targets["projectors"][0]
        x = ((q[:32] - q_mean) / q_scale).astype(np.float32)
        y = ((z - z_mean) / z_scale).astype(np.float32)
        for activation in activations:
            for seed in (0, 1, 2):
                saved = next(row for row in evaluated["rows"] if
                             (row["system"], row["activation"], row["seed"]) ==
                             (system, activation, seed))
                group = {}
                for variant, relative in (
                    ("v28", Path(config["candidate_source"]) / system / activation / str(seed)),
                    ("v23", Path(config["comparison_source"]) / system / activation / "physics_true" / str(seed))):
                    checkpoint_path = root / relative / "checkpoint.pt"
                    vector_path = (eval_root / system / activation / str(seed) /
                                   ("expanded_v28_predictions.npz" if variant == "v28"
                                    else "original_v23_predictions.npz"))
                    if (saved[f"{variant}_checkpoint_sha256"] != sha(checkpoint_path) or
                            saved[f"{variant}_vectors_sha256"] != sha(vector_path) or
                            saved["labels_sha256"] != sha(label_path)):
                        raise ValueError("V29 checkpoint or prediction vector source changed")
                    with np.load(vector_path, allow_pickle=False) as vectors:
                        prediction, state, residual = (vectors[key] for key in
                                                       ("prediction_std", "physical_prediction", "physical_residuals"))
                    mse = float(np.mean((prediction - y) ** 2))
                    physical_state = prediction * z_scale + z_mean
                    direct_residuals = np.asarray([
                        np.linalg.norm(physical.residual(value, parameter)) /
                        math.sqrt(physical.state_dimension)
                        for value, parameter in zip(physical_state, q)])
                    if (not np.allclose(state, physical_state, atol=1e-10, rtol=0) or
                            not np.allclose(residual, direct_residuals, atol=1e-10, rtol=0) or
                            abs(mse - saved[f"{variant}_mse"]) > 1e-10 or
                            abs(float(residual.mean()) - saved[f"{variant}_residual"]) > 1e-10):
                        raise ValueError("V29 saved MSE or physical residual differs")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(x.shape[1], y.shape[1], projector,
                                              activation, adapter_scale=.01)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    with torch.no_grad():
                        replay = model(torch.from_numpy(x).double()).numpy()
                    if not np.allclose(replay, prediction[:32], atol=1e-10, rtol=0):
                        raise ValueError("V29 frozen checkpoint prediction replay differs")
                    group[variant] = (mse, float(direct_residuals.mean()))
                rows.append({"system": system, "activation": activation,
                             "seed": seed,
                             "v28_minus_v23_mse": group["v28"][0] - group["v23"][0],
                             "v28_minus_v23_residual": group["v28"][1] - group["v23"][1]})
    if len(rows) != 12:
        raise ValueError("V29 independent verifier did not cover all model pairs")
    for row in rows:
        saved = next(item for item in evaluated["rows"] if
                     (item["system"], item["activation"], item["seed"]) ==
                     (row["system"], row["activation"], row["seed"]))
        if (abs(row["v28_minus_v23_mse"] - saved["v28_minus_v23_mse"]) > 1e-10 or
                abs(row["v28_minus_v23_residual"] - saved["v28_minus_v23_residual"]) > 1e-10):
            raise ValueError("V29 paired effect differs from saved vectors")
    return {"status": "PASS_LRKZ_V29_NEW_HOLDOUT_PAIRED_PHYSICS_PILOT",
            "pairs": len(rows), "settings": 4,
            "v28_mse_seed_wins": sum(row["v28_minus_v23_mse"] < 0 for row in rows),
            "v28_residual_seed_wins": sum(row["v28_minus_v23_residual"] < 0 for row in rows),
            "v28_mse_mean_cell_wins": sum(sum(row["v28_minus_v23_mse"] for row in rows if
                                                (row["system"], row["activation"]) == cell) < 0
                                         for cell in {(r["system"], r["activation"]) for r in rows}),
            "v28_residual_mean_cell_wins": sum(sum(row["v28_minus_v23_residual"] for row in rows if
                                                     (row["system"], row["activation"]) == cell) < 0
                                              for cell in {(r["system"], r["activation"]) for r in rows}),
            "holdout_used_for_selection": False,
            "causal_attribution_claim_allowed": False,
            "appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path),
                              "labels_summary": sha(labels_summary_path),
                              "evaluation_summary": sha(evaluation_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "pairs", "settings", "v28_mse_seed_wins",
                       "v28_residual_seed_wins", "v28_mse_mean_cell_wins",
                       "v28_residual_mean_cell_wins")}, indent=2))


if __name__ == "__main__":
    main()

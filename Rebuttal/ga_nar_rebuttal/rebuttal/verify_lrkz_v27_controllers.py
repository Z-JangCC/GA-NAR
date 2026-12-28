"""Verify new V27 physical targets and six frozen controller comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.train_lrkz_v26_controller_pilot import heads


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hellinger(pred: np.ndarray, target: np.ndarray) -> float:
    return float(.5 * np.mean(np.sum((np.sqrt(pred) - np.sqrt(target)) ** 2, axis=1)))


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_v27_external_descriptor_confirmation.json"
    target_summary_path = root / "rebuttal_runs/LRKZ_V27_EXTERNAL_GEOMETRY_TARGETS/summary.json"
    evaluation_summary_path = root / "rebuttal_runs/LRKZ_V27_CONTROLLER_EVAL/summary.json"
    config, generated, evaluated = (json.loads(path.read_text()) for path in
                                    (config_path, target_summary_path, evaluation_summary_path))
    if (generated["status"] != "LRKZ_V27_NEW_EXTERNAL_GEOMETRY_TARGETS_GENERATED_UNEVALUATED" or
            evaluated["status"] != "LRKZ_V27_FROZEN_CONTROLLERS_EXTERNAL_TARGETS_EVALUATED" or
            generated["config_sha256"] != sha(config_path) or
            evaluated["source_hashes"]["target_summary"] != sha(target_summary_path) or
            generated["model_evaluation_started"] or evaluated["external_targets_used_for_selection"] or
            generated["appendix_j_certified"] or evaluated["appendix_j_certified"]):
        raise ValueError("V27 external confirmation provenance failed")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    checked_spots = 0
    checked_models = 0
    for system in config["systems"]:
        target_path = root / "rebuttal_runs/LRKZ_V27_EXTERNAL_GEOMETRY_TARGETS" / system / "targets.npz"
        source = next(row for row in generated["systems"] if row["system"] == system)
        if source["new_target_sha256"] != sha(target_path) or any(
                entry["count"] for entry in source["prior_overlap"].values()):
            raise ValueError("V27 target hash or input overlap changed")
        with np.load(target_path, allow_pickle=False) as target:
            q, z, scores = target["q"], target["z"], target["scores"]
            rho, pi, projector = target["rho"], target["pi"], target["projector"]
            normalizer = float(target["rho_normalizer"])
        total = scores.sum(axis=1)
        rank = int(round(np.trace(projector)))
        if (not np.allclose(rho, total / (total + normalizer), atol=1e-12) or
                not np.allclose(pi[:, 0], scores[:, :rank].sum(axis=1) / total, atol=1e-12) or
                not np.allclose(pi.sum(axis=1), 1, atol=1e-12)):
            raise ValueError("V27 exact-trace target arithmetic changed")
        eigenvalues, eigenvectors = np.linalg.eigh(projector)
        basis = np.concatenate((eigenvectors[:, eigenvalues > .5].T,
                                eigenvectors[:, eigenvalues <= .5].T))
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        with np.load(dataset_path, allow_pickle=False) as dataset:
            q_mean, q_scale, z_scale = dataset["q_mean"], dataset["q_scale"], dataset["z_scale"]
            output_dim = dataset["z"].shape[1]
        if source["source_dataset_sha256"] != sha(dataset_path):
            raise ValueError("V27 original standardization source changed")
        physical = make_system(system)
        probes = math.sqrt(q.shape[1]) * np.eye(q.shape[1])
        for index in (0, len(q) - 1):
            for direction in (0, rank, q.shape[1] - 1):
                values, valid = estimate_standardized_response_scores(
                    physical, z[index], q[index], q_scale, z_scale,
                    basis[direction], config["scale"], probes)
                if not valid or abs(float(np.mean(values)) - scores[index, direction]) > 1e-10:
                    raise ValueError("V27 direct physical response differs")
                checked_spots += 1
        x = ((q - q_mean) / q_scale).astype(np.float32)
        for row in (item for item in evaluated["rows"] if item["system"] == system):
            folder = root / "rebuttal_runs/LRKZ_V27_CONTROLLER_EVAL" / system / str(row["seed"])
            vector_path = folder / "head_predictions.npz"
            if (row["prediction_vectors_sha256"] != sha(vector_path) or
                    row["targets_sha256"] != sha(target_path)):
                raise ValueError("V27 head prediction vector changed")
            with np.load(vector_path, allow_pickle=False) as vectors:
                predictions = {key: vectors[key] for key in vectors.files}
            for label, checkpoint_key, model_path in (
                    ("expanded", "expanded_checkpoint_sha256",
                     root / "rebuttal_runs/LRKZ_V26_CONTROLLER_PILOT" / system / str(row["seed"]) / "checkpoint.pt"),
                    ("prior_v23", "prior_v23_checkpoint_sha256",
                     root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23" / system / "relu" / "physics_true" / str(row["seed"]) / "checkpoint.pt")):
                if row[checkpoint_key] != sha(model_path):
                    raise ValueError("V27 frozen checkpoint hash changed")
                payload = torch.load(model_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(q.shape[1], output_dim, projector, "relu", adapter_scale=.01)
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    predicted_rho, predicted_pi = heads(model, torch.from_numpy(x).double())
                predicted_rho, predicted_pi = predicted_rho.numpy(), predicted_pi.numpy()
                if (not np.allclose(predicted_rho, predictions[f"rho_{label}"], atol=1e-12, rtol=0) or
                        not np.allclose(predicted_pi, predictions[f"pi_{label}"], atol=1e-12, rtol=0) or
                        abs(float(np.mean((predicted_rho - rho) ** 2)) - row[f"rho_mse_{label}"]) > 1e-12 or
                        abs(hellinger(predicted_pi, pi) - row[f"pi_hellinger_{label}"]) > 1e-12):
                    raise ValueError("V27 frozen controller replay differs")
            checked_models += 1
    if checked_spots != 12 or checked_models != 6:
        raise ValueError("V27 audit coverage incomplete")
    return {"status": "PASS_LRKZ_V27_NEW_EXTERNAL_CONTROLLER_CONFIRMATION",
            "systems": 2, "physical_spot_checks": checked_spots,
            "paired_model_replays": checked_models,
            "by_system": evaluated["by_system"],
            "external_targets_used_for_selection": False,
            "appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path),
                              "target_summary": sha(target_summary_path),
                              "evaluation_summary": sha(evaluation_summary_path),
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
                      ("status", "systems", "physical_spot_checks", "paired_model_replays")}, indent=2))


if __name__ == "__main__":
    main()

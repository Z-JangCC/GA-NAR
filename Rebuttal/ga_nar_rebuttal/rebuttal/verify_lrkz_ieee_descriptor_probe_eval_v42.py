"""Replay all V42 frozen controller outputs on disjoint geometry targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, BUDGET


VARIANTS = ["physics_true", "projector_random", "random_quantile_matched"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return math.sqrt(float(np.mean((prediction - target) ** 2)))


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_descriptor_probe_v42.json"
    probe_path = root / "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_PROBE_V42/targets.npz"
    probe_verification_path = root / "audits/lrkz_ieee_descriptor_probe_v42_verification.json"
    eval_root = root / "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_PROBE_EVAL_V42"
    eval_summary_path = eval_root / "summary.json"
    config, probe_verified, evaluated = (json.loads(path.read_text()) for path in
        (config_path, probe_verification_path, eval_summary_path))
    if (probe_verified["status"] != "PASS_LRKZ_V42_DISJOINT_TRAIN_GEOMETRY_PROBE" or
            probe_verified["source_hashes"]["targets"] != sha(probe_path) or
            evaluated["status"] != "LRKZ_V42_FROZEN_CONTROLLER_DISJOINT_GEOMETRY_TARGETS_EVALUATED" or
            evaluated["models"] != 54 or evaluated["centers"] != 256 or
            evaluated["variants"] != VARIANTS or
            evaluated["source_hashes"]["config"] != sha(config_path) or
            evaluated["source_hashes"]["probe_verification"] != sha(probe_verification_path) or
            not evaluated["supervised_train_inputs_but_geometry_targets_disjoint"] or
            evaluated["probe_targets_used_for_training_or_selection"]):
        raise ValueError("V42 target or controller evaluation source invalid")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, output_dim = data["q_mean"], data["q_scale"], data["z"].shape[1]
    with np.load(probe_path, allow_pickle=False) as probe:
        centers, indices = probe["centers"], probe["center_indices"]
        physical_target, random_target, quantile_target = (probe[key] for key in
            ("pi_physical", "pi_random", "pi_quantile"))
        projectors = probe["projectors"]
    source_path = root / config["source_targets"]
    quantile_path = root / config["source_quantile_targets"]
    with np.load(source_path, allow_pickle=False) as source:
        train_physical, train_random = source["pi"][0], source["pi"][1:]
    with np.load(quantile_path, allow_pickle=False) as source:
        train_quantile = source["pi_matched"]
    x = torch.from_numpy(((centers - q_mean) / q_scale).astype(np.float32)).double()
    reference_root = root / config["source_physical_random_models"]
    quantile_root = root / config["source_quantile_random_models"]
    records = {(row["activation"], row["variant"], row["seed"]): row
               for row in evaluated["rows"]}
    if len(records) != 54:
        raise ValueError("V42 duplicate model rows")
    torch.set_num_threads(4)
    checked = {}
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in (0, 1, 2):
                key = (activation, variant, seed)
                row = records[key]
                if variant == "physics_true":
                    target, train_target, projector = physical_target, train_physical, projectors[0]
                    checkpoint_path = reference_root / activation / variant / str(seed) / "checkpoint.pt"
                elif variant == "projector_random":
                    target, train_target, projector = random_target[seed], train_random[seed], projectors[seed + 1]
                    checkpoint_path = reference_root / activation / variant / str(seed) / "checkpoint.pt"
                else:
                    target, train_target, projector = quantile_target[seed], train_quantile[seed], projectors[seed + 1]
                    checkpoint_path = quantile_root / activation / str(seed) / "checkpoint.pt"
                vectors_path = eval_root / activation / variant / str(seed) / "pi_predictions.npz"
                if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                        row["vectors_sha256"] != sha(vectors_path) or
                        row["probe_targets_sha256"] != sha(probe_path)):
                    raise ValueError(f"V42 controller or target vectors changed: {key}")
                with np.load(vectors_path, allow_pickle=False) as vectors:
                    saved_indices, pred, saved_target, constant = (vectors[name] for name in
                        ("center_indices", "pi_prediction", "pi_target", "pi_constant"))
                expected_constant = np.broadcast_to(train_target.mean(axis=0), target.shape)
                if (not np.array_equal(saved_indices, indices) or
                        not np.allclose(saved_target, target, rtol=0, atol=1e-12) or
                        not np.allclose(constant, expected_constant, rtol=0, atol=1e-12)):
                    raise ValueError(f"V42 target or train-mean constant differs: {key}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim, projector, activation,
                                          adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    _, aux = model(x, return_aux=True)
                replay = aux["pi"].numpy()
                error, baseline = rmse(pred, target), rmse(constant, target)
                if (not np.allclose(replay, pred, rtol=0, atol=1e-10) or
                        abs(error - row["pi_rmse"]) > 1e-10 or
                        abs(baseline - row["constant_pi_rmse"]) > 1e-10 or
                        abs(error / baseline - row["pi_rmse_over_constant"]) > 1e-10):
                    raise ValueError(f"V42 frozen controller replay differs: {key}")
                checked[key] = error / baseline
    comparisons = {}
    for variant in VARIANTS[1:]:
        part = [row for row in evaluated["paired"] if row["comparator"] == variant]
        if len(part) != 18:
            raise ValueError("V42 paired target-fit coverage incomplete")
        for row in part:
            expected = (checked[(row["activation"], variant, row["seed"])] -
                        checked[(row["activation"], "physics_true", row["seed"])])
            if abs(expected - row["control_minus_physical_fit_ratio"]) > 1e-10:
                raise ValueError("V42 paired target-fit effect differs")
        comparisons[variant] = {"physical_fit_seed_wins": sum(
            row["control_minus_physical_fit_ratio"] > 0 for row in part),
            "seed_pairs": 18}
    return {"status": "PASS_LRKZ_V42_54_DISJOINT_GEOMETRY_CONTROLLER_REPLAY",
            "models": len(checked), "centers": 256,
            "comparisons": comparisons,
            "supervised_train_inputs_but_geometry_targets_disjoint": True,
            "test_or_validation_inputs_used": False,
            "probe_targets_used_for_training_or_selection": False,
            "original_appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "probe_verification": sha(probe_verification_path),
                              "evaluation_summary": sha(eval_summary_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()

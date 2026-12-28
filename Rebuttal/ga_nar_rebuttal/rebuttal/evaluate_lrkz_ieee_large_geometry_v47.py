"""Compare frozen 1024/3072/11264-center IEEE controllers on V47 targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.train_lrkz_ieee_expanded_controller_v43 import mapped_pi
from rebuttal.train_lrkz_v26_controller_pilot import heads


VARIANTS = ("physics_true", "projector_random", "random_quantile_matched")
COHORTS = ("original_1024", "expanded_3072_pi_only", "large_11264_pi_only")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return math.sqrt(float(np.mean((prediction - target) ** 2)))


def evaluate(root: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V47 controller evaluation exists: {output}")
    target_path = root / "rebuttal_runs/LRKZ_IEEE_LARGE_GEOMETRY_CONFIRMATION_V47/targets.npz"
    target_verification_path = root / "audits/lrkz_ieee_large_geometry_confirmation_v47_verification.json"
    verified = json.loads(target_verification_path.read_text())
    if (verified["status"] != "PASS_LRKZ_V47_EXTERNAL_GEOMETRY_TARGETS" or
            verified["source_hashes"]["targets"] != sha(target_path)):
        raise ValueError("V47 external targets not verified")
    v34_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"
    v40_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/targets.npz"
    v43_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_EXPANSION_V43/targets.npz"
    v46_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_BUDGET_V46/targets.npz"
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    with np.load(target_path, allow_pickle=False) as target_bank:
        centers, ids, rho_target = (target_bank[key] for key in
                                    ("centers", "center_indices", "rho"))
        physical_target, random_target, quantile_target = (
            target_bank["pi_physical"], target_bank["pi_random"],
            target_bank["pi_quantile"])
        projectors = target_bank["projectors"]
    with np.load(v34_path, allow_pickle=False) as v34:
        old_pi = v34["pi"]
    with np.load(v40_path, allow_pickle=False) as v40:
        old_matched = v40["pi_matched"]
    with np.load(v43_path, allow_pickle=False) as v43:
        mid_pi = v43["pi"]
    with np.load(v46_path, allow_pickle=False) as v46:
        new_pi = v46["pi"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
        output_dim = data["z"].shape[1]
    if not np.array_equal(centers, q[ids]):
        raise ValueError("V47 center arrays changed")
    x = torch.from_numpy(((centers - q_mean) / q_scale).astype(np.float32)).double()
    model_roots = {
        "original_1024": (root / "rebuttal_runs/LRKZ_IEEE_MODULATION_TRAIN_V36",
                          root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TRAIN_V40"),
        "expanded_3072_pi_only": (root / "rebuttal_runs/LRKZ_IEEE_PI_ONLY_CONTROLLER_V44", None),
        "large_11264_pi_only": (root / "rebuttal_runs/LRKZ_IEEE_LARGE_PI_CONTROLLER_V46", None),
    }
    expected_status = {
        "expanded_3072_pi_only": "LRKZ_V44_PI_ONLY_GEOMETRY_VALIDATION_CONTROLLER",
        "large_11264_pi_only": "LRKZ_V46_LARGE_PI_CONTROLLER_GEOMETRY_VALIDATION_ONLY",
    }
    output.mkdir(parents=True)
    torch.set_num_threads(4)
    rows = []
    for cohort in COHORTS:
        for variant in VARIANTS:
            for seed in (0, 1, 2):
                index = 0 if variant == "physics_true" else seed + 1
                if variant == "physics_true":
                    target, old_train = physical_target, old_pi[0]
                    mid_train, new_train = mid_pi[0, :2048], new_pi[0, :8192]
                elif variant == "projector_random":
                    target, old_train = random_target[seed], old_pi[index]
                    mid_train, new_train = mid_pi[index, :2048], new_pi[index, :8192]
                else:
                    target, old_train = quantile_target[seed], old_matched[seed]
                    mid_train = mapped_pi(mid_pi[index, :2048], old_pi[index], old_pi[0])
                    new_train = mapped_pi(new_pi[index, :8192], old_pi[index], old_pi[0])
                train_target = (
                    old_train if cohort == "original_1024" else
                    np.r_[old_train, mid_train] if cohort == "expanded_3072_pi_only" else
                    np.r_[old_train, mid_train, new_train])
                constant = np.broadcast_to(train_target.mean(axis=0), target.shape)
                primary_root, quantile_root = model_roots[cohort]
                if cohort == "original_1024":
                    folder = (quantile_root / "relu" / str(seed)
                              if variant == "random_quantile_matched" else
                              primary_root / "relu" / variant / str(seed))
                    status = ("LRKZ_V40_RANDOM_QUANTILE_MATCHED_ACTIVE_VALIDATION_ONLY"
                              if variant == "random_quantile_matched" else
                              "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY")
                else:
                    folder = primary_root / variant / str(seed)
                    status = expected_status[cohort]
                checkpoint_path, metric_path = folder / "checkpoint.pt", folder / "metrics.json"
                metric = json.loads(metric_path.read_text())
                if (metric["status"] != status or
                        metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric.get("external_confirmation_used", False) or
                        metric.get("supervised_validation_or_test_used_for_selection",
                                   metric.get("test_used_for_training_or_selection",
                                              metric.get("test_used_for_selection_or_training", True)))):
                    raise ValueError(f"V47 frozen controller changed: {folder}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim, projectors[index],
                                          "relu", adapter_scale=.1)
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    rho_pred, pi_pred = heads(model, x)
                rho_hat, pi_hat = rho_pred.numpy(), pi_pred.numpy()
                error, baseline = rmse(pi_hat, target), rmse(constant, target)
                if not np.isfinite(pi_hat).all() or baseline <= 0:
                    raise ValueError("V47 controller prediction nonfinite or baseline zero")
                out_folder = output / cohort / variant / str(seed)
                out_folder.mkdir(parents=True)
                vectors_path = out_folder / "descriptor_predictions.npz"
                np.savez_compressed(vectors_path, center_indices=ids,
                                    pi_prediction=pi_hat, pi_target=target,
                                    pi_constant=constant, rho_prediction=rho_hat,
                                    rho_target=rho_target)
                rows.append({
                    "cohort": cohort, "variant": variant, "seed": seed,
                    "pi_rmse": error, "pi_constant_rmse": baseline,
                    "pi_rmse_over_constant": error / baseline,
                    "predicted_pi_dominant_sd": float(pi_hat[:, 0].std(ddof=1)),
                    "target_pi_dominant_sd": float(target[:, 0].std(ddof=1)),
                    "checkpoint_sha256": sha(checkpoint_path),
                    "training_metrics_sha256": sha(metric_path),
                    "geometry_targets_sha256": sha(target_path),
                    "vectors_sha256": sha(vectors_path),
                })
                print(f"V47 {cohort}/{variant}/{seed} complete", flush=True)
    if len(rows) != 27:
        raise ValueError("V47 controller matrix incomplete")
    by_cohort = {
        cohort: {
            variant: {
                "models": 3,
                "pi_rmse_over_constant_mean": statistics.mean(
                    row["pi_rmse_over_constant"] for row in rows
                    if row["cohort"] == cohort and row["variant"] == variant),
            } for variant in VARIANTS
        } for cohort in COHORTS
    }
    report = {
        "status": "LRKZ_V47_FROZEN_CONTROLLER_EXTERNAL_GEOMETRY_EVALUATED",
        "models": len(rows), "centers": len(ids),
        "cohorts": COHORTS, "variants": VARIANTS,
        "rows": rows, "by_cohort": by_cohort,
        "geometry_targets_used_for_training_or_selection": False,
        "supervised_validation_or_test_inputs_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(root / "configs/lrkz_ieee_large_geometry_confirmation_v47.json"),
            "geometry_targets": sha(target_path),
            "geometry_verification": sha(target_verification_path),
            "v34_targets": sha(v34_path), "v40_targets": sha(v40_path),
            "v43_targets": sha(v43_path), "v46_targets": sha(v46_path),
            "dataset": sha(dataset_path), "evaluation_code": sha(Path(__file__)),
        },
        "claim_boundary": "Frozen-controller pi target recovery on new train-split geometry center IDs. Not a supervised test-input, independent end-to-end predictor result, or submitted Appendix J certificate.",
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.root.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "by_cohort": report["by_cohort"]}, indent=2))


if __name__ == "__main__":
    main()

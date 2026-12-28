"""Replay old and expanded frozen IEEE pi heads on new V45 geometry targets."""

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
from rebuttal.train_lrkz_v26_controller_pilot import heads


VARIANTS = ("physics_true", "projector_random", "random_quantile_matched")
COHORTS = ("original_1024", "expanded_balanced", "expanded_pi_only")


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
        raise FileExistsError(f"V45 controller evaluation exists: {output}")
    target_path = root / "rebuttal_runs/LRKZ_IEEE_EXTERNAL_GEOMETRY_V45/targets.npz"
    verification_path = root / "audits/lrkz_ieee_external_geometry_v45_verification.json"
    verification = json.loads(verification_path.read_text())
    if (verification["status"] != "PASS_LRKZ_V45_FRESH_TRAIN_SPLIT_GEOMETRY_TARGETS" or
            verification["source_hashes"]["targets"] != sha(target_path)):
        raise ValueError("V45 physical target bank not independently verified")
    source_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"
    quantile_source_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/targets.npz"
    expanded_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_EXPANSION_V43/targets.npz"
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    with np.load(target_path, allow_pickle=False) as bank:
        centers, indices = bank["centers"], bank["center_indices"]
        rho_target, physical_target = bank["rho"], bank["pi_physical"]
        random_target, quantile_target = bank["pi_random"], bank["pi_quantile"]
        projectors = bank["projectors"]
    with np.load(source_path, allow_pickle=False) as source:
        old_pi, old_rho = source["pi"], source["rho"]
    with np.load(quantile_source_path, allow_pickle=False) as quantile:
        old_matched = quantile["pi_matched"]
    with np.load(expanded_path, allow_pickle=False) as expanded:
        new_pi, new_rho = expanded["pi"], expanded["rho"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, output_dim = data["q_mean"], data["q_scale"], data["z"].shape[1]
        if not np.array_equal(centers, data["q"][indices]):
            raise ValueError("V45 center IDs changed")
    x = torch.from_numpy(((centers - q_mean) / q_scale).astype(np.float32)).double()
    models = {
        "original_1024": {
            "physical_random": root / "rebuttal_runs/LRKZ_IEEE_MODULATION_TRAIN_V36",
            "quantile": root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TRAIN_V40",
            "source_status": {
                "physics_true": "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY",
                "projector_random": "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY",
                "random_quantile_matched": "LRKZ_V40_RANDOM_QUANTILE_MATCHED_ACTIVE_VALIDATION_ONLY",
            },
        },
        "expanded_balanced": {
            "all": root / "rebuttal_runs/LRKZ_IEEE_EXPANDED_CONTROLLER_V43",
            "status": "LRKZ_V43_CONTROLLER_GEOMETRY_VALIDATION_ONLY",
        },
        "expanded_pi_only": {
            "all": root / "rebuttal_runs/LRKZ_IEEE_PI_ONLY_CONTROLLER_V44",
            "status": "LRKZ_V44_PI_ONLY_GEOMETRY_VALIDATION_CONTROLLER",
        },
    }
    torch.set_num_threads(4)
    rows = []
    output.mkdir(parents=True)
    for cohort in COHORTS:
        for variant in VARIANTS:
            for seed in (0, 1, 2):
                index = 0 if variant == "physics_true" else seed + 1
                if variant == "physics_true":
                    target = physical_target
                    old_train = old_pi[0]
                    new_train = new_pi[0, :2048]
                elif variant == "projector_random":
                    target = random_target[seed]
                    old_train = old_pi[index]
                    new_train = new_pi[index, :2048]
                else:
                    target = quantile_target[seed]
                    old_train = old_matched[seed]
                    from rebuttal.train_lrkz_ieee_expanded_controller_v43 import mapped_pi
                    new_train = mapped_pi(new_pi[index, :2048], old_pi[index], old_pi[0])
                train_values = (old_train if cohort == "original_1024" else
                                np.r_[old_train, new_train])
                constant = np.broadcast_to(train_values.mean(axis=0), target.shape)
                if cohort == "original_1024":
                    folder = (models[cohort]["quantile"] / "relu" / str(seed)
                              if variant == "random_quantile_matched" else
                              models[cohort]["physical_random"] / "relu" / variant / str(seed))
                    expected_status = models[cohort]["source_status"][variant]
                else:
                    folder = models[cohort]["all"] / variant / str(seed)
                    expected_status = models[cohort]["status"]
                checkpoint_path = folder / "checkpoint.pt"
                metric_path = folder / "metrics.json"
                metric = json.loads(metric_path.read_text())
                if (metric["status"] != expected_status or
                        metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric.get("supervised_validation_or_test_used_for_selection",
                                   metric.get("test_used_for_training_or_selection",
                                              metric.get("test_used_for_selection_or_training", True)))):
                    raise ValueError(f"V45 frozen controller invalid: {folder}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim, projectors[index],
                                          "relu", adapter_scale=.1)
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    rho_pred, pi_pred = heads(model, x)
                rho_hat, pi_hat = rho_pred.numpy(), pi_pred.numpy()
                baseline = rmse(constant, target)
                error = rmse(pi_hat, target)
                if not np.isfinite(pi_hat).all() or baseline <= 0:
                    raise ValueError("V45 controller output nonfinite or constant undefined")
                folder_out = output / cohort / variant / str(seed)
                folder_out.mkdir(parents=True)
                vectors_path = folder_out / "descriptor_predictions.npz"
                np.savez_compressed(vectors_path, center_indices=indices,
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
                print(f"V45 {cohort}/{variant}/{seed} complete", flush=True)
    if len(rows) != 27:
        raise ValueError("V45 frozen controller coverage incomplete")
    by_cohort = {}
    for cohort in COHORTS:
        by_cohort[cohort] = {}
        for variant in VARIANTS:
            part = [row for row in rows if row["cohort"] == cohort and row["variant"] == variant]
            by_cohort[cohort][variant] = {
                "models": len(part),
                "pi_rmse_over_constant_mean": statistics.mean(
                    row["pi_rmse_over_constant"] for row in part),
            }
    report = {
        "status": "LRKZ_V45_FROZEN_IEEE_CONTROLLER_EXTERNAL_GEOMETRY_EVALUATED",
        "models": len(rows), "centers": len(indices), "cohorts": COHORTS,
        "variants": VARIANTS, "rows": rows, "by_cohort": by_cohort,
        "supervised_train_inputs_but_geometry_targets_disjoint": True,
        "geometry_targets_used_for_training_or_selection": False,
        "supervised_validation_or_test_inputs_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "geometry_targets": sha(target_path), "geometry_verification": sha(verification_path),
            "source_targets": sha(source_path), "quantile_targets": sha(quantile_source_path),
            "expanded_targets": sha(expanded_path), "dataset": sha(dataset_path),
            "evaluation_code": sha(Path(__file__)),
        },
        "claim_boundary": "Frozen controller target recovery on new geometry-center IDs within supervised train inputs. Not a disjoint supervised test-input or end-to-end predictor result.",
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

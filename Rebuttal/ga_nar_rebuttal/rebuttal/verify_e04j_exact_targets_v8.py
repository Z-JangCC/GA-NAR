"""Verify revised exact-trace rho/pi train targets and one new physical response."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_exact_trace_v7 import orthogonal_frame
from rebuttal.build_e04j_exact_targets_v8 import sha


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/e04j_exact_targets_v8.json"
    config = json.loads(config_path.read_text())
    folder = root / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8"
    summary_path = folder / "summary.json"
    response_path = folder / "response_bank.npz"
    target_path = folder / "geometry_targets.npz"
    summary = json.loads(summary_path.read_text())
    source_path = root / config["source_bank"]
    pilot_path = root / config["pilot_bank"]
    dataset_path = root / config["dataset"]
    if (summary["status"] != "E04J_IEEE_V8_EXACT_TRACE_TRAIN_TARGETS_EXPLORATORY" or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["source_bank"] != sha(source_path) or
            summary["source_hashes"]["pilot_bank"] != sha(pilot_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path) or
            summary["source_hashes"]["response_bank"] != sha(response_path) or
            summary["source_hashes"]["geometry_targets"] != sha(target_path) or
            summary["source_hashes"]["code"] != sha(root / "rebuttal/build_e04j_exact_targets_v8.py") or
            summary["test_data_used"] or summary["paper_faithful_targets_certified"] or
            summary["full_appendix_j_certified"] or summary["centers"] != 1024 or
            summary["rank"] != 5):
        raise ValueError("V8 exact-trace target bank is incomplete or stale")
    with np.load(response_path, allow_pickle=False) as bank:
        indices, centers = bank["center_indices"], bank["centers"]
        scores = bank["directional_frobenius_scores"]
        basis_r, basis_c, projector = (bank[key] for key in
                                       ("basis_dominant", "basis_complement", "projector"))
    with np.load(target_path, allow_pickle=False) as targets:
        target_indices, target_centers = targets["center_indices"], targets["centers"]
        rho, pi = targets["rho"], targets["pi"]
        normalizer = float(targets["rho_normalizer"])
        if not np.array_equal(projector, targets["projector"]):
            raise ValueError("V8 target projector differs from response bank")
    with np.load(source_path, allow_pickle=False) as source:
        states = source["states"]
        if (not np.array_equal(indices, source["center_indices"]) or
                not np.array_equal(centers, source["centers"])):
            raise ValueError("V8 train centers differ from independent rank bank")
    with np.load(pilot_path, allow_pickle=False) as pilot:
        if not np.array_equal(scores[:32], pilot["directional_frobenius_scores"][:, 0]):
            raise ValueError("V8 reused physical scores differ from V7")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if (not np.isin(indices, dataset["train"]).all() or
                np.intersect1d(indices, dataset["val"]).size or
                np.intersect1d(indices, dataset["test"]).size or
                not np.array_equal(centers, dataset["q"][indices])):
            raise ValueError("V8 exact-trace targets are not train-only")
    if (not np.array_equal(indices, target_indices) or
            not np.array_equal(centers, target_centers) or
            scores.shape != (1024, 99) or rho.shape != (1024,) or
            pi.shape != (1024, 2) or not np.isfinite(scores).all() or
            not np.isfinite(rho).all() or not np.isfinite(pi).all() or
            not np.allclose(pi.sum(axis=1), 1, rtol=0, atol=1e-12) or
            not np.allclose(basis_r @ basis_r.T, projector, rtol=0, atol=1e-10) or
            not np.allclose(basis_c @ basis_c.T, np.eye(99) - projector,
                            rtol=0, atol=1e-10)):
        raise ValueError("V8 target arrays are invalid")
    tau_r, tau_c = scores[:, :5].sum(axis=1), scores[:, 5:].sum(axis=1)
    tau = tau_r + tau_c
    expected_rho = tau / (tau + tau.mean())
    expected_pi = np.stack((tau_r / tau, tau_c / tau), axis=1)
    if (not np.allclose(rho, expected_rho, rtol=0, atol=1e-12) or
            not np.allclose(pi, expected_pi, rtol=0, atol=1e-12) or
            not np.isclose(normalizer, tau.mean(), rtol=0, atol=1e-12)):
        raise ValueError("V8 rho/pi arithmetic differs from exact physical responses")
    rotations_r = scientific_rng("dominant_subspace_latent", config["dominant_rotation_namespace"]).normal(
        size=(1024, 2, 5, 5))
    direction = orthogonal_frame(basis_r, rotations_r[32, 0])[0]
    with threadpool_limits(limits=1):
        physical, okay = response_scores_v2(
            make_system("ieee118_acpf"), states[32], centers[32], q_scale,
            z_scale, retained, direction, .02, np.sqrt(99) * np.eye(99))
    error = float(abs(np.mean(physical) - scores[32, 0])) if okay else float("inf")
    if error > 1e-10:
        raise ValueError("V8 new-center physical response spot check failed")
    report = {"status": "PASS_E04J_IEEE_V8_EXACT_TRACE_TRAIN_TARGETS_NOT_CERTIFIED",
              "centers": 1024, "rank": 5,
              "rho_sample_sd": float(np.std(rho, ddof=1)),
              "pi_dominant_sample_sd": float(np.std(pi[:, 0], ddof=1)),
              "pi_dominant_min": float(pi[:, 0].min()),
              "pi_dominant_max": float(pi[:, 0].max()),
              "new_center_physical_spot_abs_error": error,
              "train_only": True, "test_data_used": False,
              "paper_faithful_targets_certified": False,
              "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "summary": sha(summary_path),
                                "response_bank": sha(response_path),
                                "geometry_targets": sha(target_path),
                                "code": sha(Path(__file__))},
              "scope": "All 1024 target rows are bound to train IDs, exact-response arithmetic and a new physical spot. These revised estimator targets are usable only for explicitly exploratory supervision, not submitted paper-faithful GA-NAR."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"],
                      "rho_sample_sd": report["rho_sample_sd"],
                      "pi_dominant_sample_sd": report["pi_dominant_sample_sd"]}, indent=2))


if __name__ == "__main__":
    main()

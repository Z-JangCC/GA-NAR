"""Verify V6 allocation directions and quantify signal versus A/B noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_allocation_direction_v6 import sha


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/e04j_allocation_direction_v6.json"
    config = json.loads(config_path.read_text())
    folder = root / "rebuttal_runs/E04J_IEEE_ALLOCATION_DIRECTION_V6"
    summary_path, bank_path = folder / "summary.json", folder / "response_bank.npz"
    summary = json.loads(summary_path.read_text())
    v5_path = root / config["source_bank"]
    v5_verification = root / config["source_verification"]
    v4_path = root / config["projector_bank"]
    dataset_path = root / config["dataset"]
    if (summary["status"] != "E04J_IEEE_V6_ALLOCATION_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED" or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["v5_verification"] != sha(v5_verification) or
            summary["source_hashes"]["v5_response_bank"] != sha(v5_path) or
            summary["source_hashes"]["projector_bank"] != sha(v4_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path) or
            summary["source_hashes"]["response_bank"] != sha(bank_path) or
            summary["source_hashes"]["code"] != sha(root / "rebuttal/run_e04j_allocation_direction_v6.py") or
            summary["test_data_used"] or summary["full_appendix_j_certified"] or
            summary["direction_budgets"] != [8, 16, 32, 64]):
        raise ValueError("V6 allocation direction pilot is incomplete or stale")
    with np.load(bank_path, allow_pickle=False) as bank:
        raw, indices, centers, hutch = (bank[key] for key in
                                        ("raw_allocation", "center_indices", "centers", "hutchinson"))
        latent_r, latent_c, projector = (bank[key] for key in
                                          ("dominant_latent", "complement_latent", "projector"))
        rank = int(bank["rank"])
    with np.load(v5_path, allow_pickle=False) as source:
        if (not np.array_equal(indices, source["center_indices"]) or
                not np.array_equal(centers, source["centers"]) or
                not np.array_equal(hutch, source["hutchinson"]) or
                not np.array_equal(raw[:, :4], source["raw_allocation"][1, :, :4]) or
                not np.array_equal(raw[:, 32:36], source["raw_allocation"][1, :, 4:]) or
                not np.array_equal(latent_r[:, :4], source["dominant_latent"]) or
                not np.array_equal(latent_c[:, :4], source["complement_latent"])):
            raise ValueError("V6 8-direction prefix differs from V5")
    with np.load(v4_path, allow_pickle=False) as source:
        states = source["states"][:256]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if (not np.isin(indices, dataset["train"]).all() or
                np.intersect1d(indices, dataset["val"]).size or
                np.intersect1d(indices, dataset["test"]).size):
            raise ValueError("V6 allocation centers are not train-only")
    expected_r = scientific_rng("dominant_subspace_latent", config["dominant_latent_namespace"]).normal(
        size=(256, 28, 99))
    expected_c = scientific_rng("complement_latent", config["complement_latent_namespace"]).normal(
        size=(256, 28, 99))
    if (raw.shape != (256, 64, 64) or not np.isfinite(raw).all() or
            rank != 5 or summary["rank"] != rank or
            not np.array_equal(latent_r[:, 4:], expected_r) or
            not np.array_equal(latent_c[:, 4:], expected_c)):
        raise ValueError("V6 allocation response shape, rank or latent seed changed")
    direction = latent_r[0, 4] @ projector.T
    direction /= np.linalg.norm(direction)
    with threadpool_limits(limits=1):
        physical, ok = response_scores_v2(
            make_system("ieee118_acpf"), states[0], centers[0], q_scale,
            z_scale, retained, direction, 0.02, hutch[0])
    physical_error = float(np.max(np.abs(physical - raw[0, 4]))) if ok else float("inf")
    if physical_error > 1e-10:
        raise ValueError("V6 new allocation direction fails physical spot check")
    rows = []
    for count, saved in zip((8, 16, 32, 64), summary["rows"]):
        half = count // 4
        r_a = rank * raw[:, :half, :32].mean(axis=(1, 2))
        c_a = (99 - rank) * raw[:, 32:32 + half, :32].mean(axis=(1, 2))
        r_b = rank * raw[:, half:2 * half, 32:].mean(axis=(1, 2))
        c_b = (99 - rank) * raw[:, 32 + half:32 + 2 * half, 32:].mean(axis=(1, 2))
        first = np.stack((r_a, c_a), axis=1)
        second = np.stack((r_b, c_b), axis=1)
        first /= first.sum(axis=1, keepdims=True)
        second /= second.sum(axis=1, keepdims=True)
        q_alloc = float(np.sqrt(first * second).sum(axis=1).mean())
        disagreement = float(np.mean((first[:, 0] - second[:, 0]) ** 2))
        between = float(np.var((first[:, 0] + second[:, 0]) / 2))
        raw_signal = between - disagreement / 2
        s_pi = float(np.sqrt(max(raw_signal, 0) /
                             (disagreement / 2 + 100 * np.finfo(float).eps)))
        if (count != saved["allocation_directions_per_center"] or
                not np.isclose(q_alloc, saved["Q_alloc"], rtol=0, atol=1e-10) or
                not np.isclose(s_pi, saved["S_pi"], rtol=0, atol=1e-10)):
            raise ValueError("V6 allocation signal does not match saved responses")
        rows.append({"allocation_directions_per_center": count,
                     "Q_alloc": q_alloc, "S_pi": s_pi,
                     "between_center_variance": between,
                     "half_probe_disagreement": disagreement,
                     "unclipped_signal_variance": raw_signal,
                     "Q_alloc_pass": q_alloc >= .90,
                     "S_pi_pass": s_pi >= 2})
    report = {"status": "PASS_E04J_IEEE_V6_ALLOCATION_DIRECTION_DIAGNOSTIC_NOT_GATE",
              "centers": 256, "rank": rank,
              "direction_budgets": [8, 16, 32, 64],
              "physical_spot_max_abs_error": physical_error,
              "rows": rows, "test_data_used": False,
              "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "summary": sha(summary_path),
                                "response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "Independent prefix, source, split, physical response and signal-variance checks for nested 8/16/32/64 allocation directions. Unclipped negative signal variance is retained; no gate threshold is changed."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()

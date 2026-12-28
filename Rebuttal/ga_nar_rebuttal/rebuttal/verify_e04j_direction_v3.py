"""Verify the extended IEEE direction bank without promoting its gate result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import diagnostics, signal_ratio
from rebuttal.run_e04j_direction_budget_v3 import sha


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/e04j_direction_budget_pilot_v3.json"
    config = json.loads(config_path.read_text())
    folder = root / "rebuttal_runs/E04J_IEEE_DIRECTION_BUDGET_PILOT_V3"
    summary_path, bank_path = folder / "summary.json", folder / "response_bank.npz"
    summary = json.loads(summary_path.read_text())
    prefix_path = root / config["source_bank"]
    state_path = root / config["state_bank"]
    dataset_path = root / config["dataset"]
    if (summary["status"] != "E04J_IEEE_1024_CENTER_256_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED" or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["source_bank"] != sha(prefix_path) or
            summary["source_hashes"]["state_bank"] != sha(state_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path) or
            summary["source_hashes"]["response_bank"] != sha(bank_path) or
            summary["source_hashes"]["code"] != sha(root / "rebuttal/run_e04j_direction_budget_v3.py") or
            summary["test_data_used"] or summary["full_appendix_j_certified"] or
            summary["direction_budgets"] != [64, 128, 192, 256]):
        raise ValueError("V3 direction response bank is not hash-bound")
    with np.load(bank_path, allow_pickle=False) as bank:
        indices, centers, directions, raw, valid = (bank[key] for key in
                                                   ("center_indices", "centers", "directions",
                                                    "raw_scores", "valid"))
        scores = bank["scores"]
    with np.load(prefix_path, allow_pickle=False) as prefix:
        if (not np.array_equal(indices, prefix["center_indices"]) or
                not np.array_equal(centers, prefix["centers"]) or
                not np.array_equal(directions[:, :64], prefix["directions"]) or
                not np.array_equal(raw[:, :64], prefix["raw_scores"])):
            raise ValueError("V3 direction prefix differs from the verified V2 bank")
    with np.load(state_path, allow_pickle=False) as states:
        physical_states, hutch = states["states"], states["hutchinson"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        train, val, test = (dataset[key].astype(int) for key in ("train", "val", "test"))
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if (not np.isin(indices, train).all() or
                np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
                not np.array_equal(centers, dataset["q"][indices])):
            raise ValueError("V3 direction centers are not train-only")
    rng = scientific_rng("sphere_direction", config["direction_namespace"])
    extension = rng.normal(size=(1024, 192, 99))
    extension /= np.linalg.norm(extension, axis=-1, keepdims=True)
    if (directions.shape != (1024, 256, 99) or raw.shape != (1024, 256, 8) or
            valid.shape != (1024, 256) or not valid.all() or
            not np.isfinite(raw).all() or not np.array_equal(directions[:, 64:], extension) or
            not np.allclose(scores, raw.mean(axis=-1), rtol=0, atol=1e-12)):
        raise ValueError("V3 direction responses have wrong shape, seed or coverage")
    with threadpool_limits(limits=1):
        physical, ok = response_scores_v2(
            make_system("ieee118_acpf"), physical_states[0], centers[0],
            q_scale, z_scale, retained, directions[0, 64], 0.02, hutch[0])
    spot_error = float(np.max(np.abs(physical - raw[0, 64]))) if ok else float("inf")
    if spot_error > 1e-10:
        raise ValueError("V3 added-direction physical spot check failed")
    recomputed = diagnostics(scores, directions, valid, [64, 128, 192, 256])
    rows = []
    for old, row in zip(recomputed, summary["rows"]):
        count = old["directions_per_center"]
        selected = raw[:, :count]
        first = 99 * selected[:, :, :4].mean(axis=(1, 2))
        second = 99 * selected[:, :, 4:].mean(axis=(1, 2))
        normalizer = float(np.mean(np.r_[first, second]))
        rho_a, rho_b = first / (first + normalizer), second / (second + normalizer)
        signal = signal_ratio(rho_a, rho_b)
        if (count != row["directions_per_center"] or old["rank"] != row["rank"] or
                not np.isclose(old["E_proj"], row["E_proj"], rtol=0, atol=1e-10) or
                not np.isclose(old["Q_sub"], row["Q_sub"], rtol=0, atol=1e-10) or
                not np.isclose(signal, row["S_rho_independent_hutch"], rtol=0, atol=1e-10) or
                row["E_proj_pass"] != (row["E_proj"] <= 0.25) or
                row["Q_sub_pass"] != (row["Q_sub"] >= 0.90)):
            raise ValueError("V3 direction gate diagnostics differ from saved responses")
        rows.append({"directions_per_center": count, "rank": row["rank"],
                     "E_proj": row["E_proj"], "Q_sub": row["Q_sub"],
                     "S_rho_independent_hutch": signal,
                     "E_proj_pass": row["E_proj_pass"],
                     "Q_sub_pass": row["Q_sub_pass"]})
    report = {"status": "PASS_E04J_IEEE_V3_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED",
              "center_count": 1024, "direction_budgets": [64, 128, 192, 256],
              "train_only": True, "test_data_used": False,
              "physical_spot_max_abs_error": spot_error,
              "rows": rows, "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "summary": sha(summary_path),
                                "response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "Hash, prefix, random-seed, split, full metric and one new physical response check. No allocation S_pi, full Appendix J gate or paper-faithful model claim is inferred."}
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
                      "physical_spot_max_abs_error": report["physical_spot_max_abs_error"],
                      "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()

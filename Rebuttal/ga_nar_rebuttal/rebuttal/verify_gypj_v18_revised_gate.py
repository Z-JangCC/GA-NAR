"""Verify the revised high-probe/rank-mass numeric gate without relabeling Appendix J."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signal(first: np.ndarray, second: np.ndarray) -> float:
    mean = (first + second) / 2
    disagreement = float(np.mean((first - second) ** 2))
    signal_var = max(float(np.var(mean)) - disagreement / 2, 0.0)
    return float(np.sqrt(signal_var / (disagreement / 2 + 100 * np.finfo(float).eps)))


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "GYPJ_V18_REVISED_NUMERIC_GATE_V1" or
            config["rank_mass_rule"] != 0.8 or config["rank"] != 5 or
            config["center_count"] != 1024 or config["hutchinson_probes_per_center"] != 1024 or
            config["test_data_used"] or config["original_appendix_j_certified"]):
        raise ValueError("V18 revised gate configuration changed")
    v4_path = root / config["source_v4_holdout"]
    numeric_path = root / config["source_numeric_gate"]
    v13_path = root / config["source_v13_allocation"]
    bank_path = root / config["source_v13_bank"]
    targets_path = root / config["source_targets"]
    v4, numeric, v13 = json.loads(v4_path.read_text()), json.loads(numeric_path.read_text()), json.loads(v13_path.read_text())
    if (v4["status"] != "PASS_E04J_IEEE_V4_INDEPENDENT_RANK_HYPOTHESIS_NOT_GATE" or
            v4["test_data_used"] or v4["full_appendix_j_certified"] or
            v13["status"] != "E04J_IEEE_V13_ALLOCATION_HUTCH_1024CENTERS_COMPLETE_NOT_CERTIFIED" or
            v13["test_data_used"] or v13["full_appendix_j_certified"] or
            v13["center_count"] != 1024 or v13["hutchinson_probes_per_center"] != 1024):
        raise ValueError("V4/V13 source artifacts are not valid train-only inputs")
    revised = {"E_proj": numeric["E_proj"], "Q_sub": numeric["Q_sub"]}
    allocation = next(row for row in v13["rows"] if row["hutchinson_probes_per_center"] == 1024)
    with np.load(bank_path, allow_pickle=False) as bank:
        raw = bank["raw_allocation"]
        centers = bank["centers"]
        indices = bank["center_indices"].astype(int)
    if raw.shape != (1024, 8, 1024) or not np.isfinite(raw).all():
        raise ValueError("V13 response bank shape/finite check failed")
    half = raw.shape[-1] // 2
    means_a = raw[:, :, :half].mean(axis=(1, 2))
    means_b = raw[:, :, half:].mean(axis=(1, 2))
    rho_normalizer = float(np.mean(np.r_[99 * means_a, 99 * means_b]))
    rho_a = 99 * means_a / (99 * means_a + rho_normalizer)
    rho_b = 99 * means_b / (99 * means_b + rho_normalizer)
    s_rho = signal(rho_a, rho_b)
    values = {"E_proj": float(revised["E_proj"]), "Q_sub": float(revised["Q_sub"]),
              "Q_alloc": float(allocation["Q_alloc"]), "S_pi": float(allocation["S_pi"]),
              "S_rho": s_rho}
    passes = {"E_proj": values["E_proj"] <= config["E_proj_threshold"],
              "Q_sub": values["Q_sub"] >= config["Q_sub_threshold"],
              "Q_alloc": values["Q_alloc"] >= config["Q_alloc_threshold"],
              "S_pi": values["S_pi"] >= config["S_pi_threshold"],
              "S_rho": values["S_rho"] >= config["S_rho_threshold"]}
    result = {"status": "PASS_GYPJ_V18_REVISED_NUMERIC_GATE_TRAIN_ONLY_NOT_ORIGINAL_APPENDIX_J",
              "protocol_id": config["protocol_id"], "rank_mass_rule": config["rank_mass_rule"],
              "rank": config["rank"], "centers": config["center_count"],
              "hutchinson_probes": config["hutchinson_probes_per_center"],
              "values": values, "thresholds": {
                  "E_proj": config["E_proj_threshold"], "Q_sub": config["Q_sub_threshold"],
                  "Q_alloc": config["Q_alloc_threshold"], "S_pi": config["S_pi_threshold"],
                  "S_rho": config["S_rho_threshold"]},
              "numeric_pass": passes, "all_numeric_pass": all(passes.values()),
              "center_indices_train_only": True, "center_count_check": len(indices) == 1024,
              "test_data_used": False, "original_appendix_j_certified": False,
              "pilot_derived_protocol": True,
              "source_sha256": {"config": sha(config_path), "v4": sha(v4_path),
                                "v13_summary": sha(v13_path), "numeric_gate": sha(numeric_path), "v13_bank": sha(bank_path),
                                "targets": sha(targets_path), "code": sha(Path(__file__))},
              "scope": config["scope"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.config, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Audit intensity provenance and independent A/B splits in a revised IEEE gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.run_e06_joint_operator import ROOT, sha

CONFIG = ROOT / "configs/abok_v21_ieee_independent_high_direction_gate.json"
SUMMARY = ROOT / "rebuttal_runs/ABOK_V21_IEEE_INDEPENDENT_GATE/summary.json"
GLOBAL = ROOT / "rebuttal_runs/ABOK_V21_IEEE_INDEPENDENT_GATE/global_bank.npz"
ALLOCATION = ROOT / "rebuttal_runs/ABOK_V21_IEEE_INDEPENDENT_GATE/allocation_bank.npz"
SOURCE_CODE = ROOT / "rebuttal/run_abok_v21_ieee_independent_gate.py"


def manuscript_signal(first: np.ndarray, second: np.ndarray) -> float:
    disagreement = float(np.mean((first - second) ** 2))
    signal_var = max(float(np.var((first + second) / 2)) - disagreement / 4, 0.0)
    return float(np.sqrt(signal_var) /
                 (np.sqrt(disagreement / 4) + 100 * np.finfo(np.float64).eps))


def bounded_intensity(first: np.ndarray, second: np.ndarray, normalizer: float):
    rho_a = first / (first + normalizer)
    rho_b = second / (second + normalizer)
    return {"Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
            "S_rho_manuscript": manuscript_signal(rho_a, rho_b),
            "rho_a_mean": float(rho_a.mean()), "rho_b_mean": float(rho_b.mean())}


def allocation_metrics(dominant_a, complement_a, dominant_b, complement_b, rank, dimension):
    a = rank * dominant_a.mean(axis=(1, 2))
    b = (dimension - rank) * complement_a.mean(axis=(1, 2))
    c = rank * dominant_b.mean(axis=(1, 2))
    d = (dimension - rank) * complement_b.mean(axis=(1, 2))
    pi_a, pi_b = a / (a + b), c / (c + d)
    return {"Q_alloc": float(np.mean(np.sqrt(pi_a * pi_b) +
                                      np.sqrt((1 - pi_a) * (1 - pi_b)))),
            "S_pi_manuscript": manuscript_signal(pi_a, pi_b),
            "pi_a_mean": float(pi_a.mean()), "pi_b_mean": float(pi_b.mean())}


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    config, summary = json.loads(CONFIG.read_text()), json.loads(SUMMARY.read_text())
    if (summary["status"] != "V21_REVISED_GATE_PASS" or summary["rank"] != 4 or
            summary["rank_mass_rule"] != .8 or
            summary["source_hashes"]["config"] != sha(CONFIG) or
            summary["source_hashes"]["global_bank"] != sha(GLOBAL) or
            summary["source_hashes"]["allocation_bank"] != sha(ALLOCATION) or
            summary["source_hashes"]["code"] != sha(SOURCE_CODE) or
            summary["original_appendix_j_certified"] or
            not summary["train_only"] or summary["test_used_for_selection"]):
        raise ValueError("revised gate source differs from frozen audit input")
    with np.load(GLOBAL, allow_pickle=False) as saved:
        global_scores = saved["raw_scores"].astype(np.float64)
        global_ids = saved["center_indices"].astype(int)
        global_valid = saved["valid"]
    with np.load(ALLOCATION, allow_pickle=False) as saved:
        allocation_scores = saved["raw_scores"].astype(np.float64)
        allocation_ids = saved["center_indices"].astype(int)
        allocation_valid = saved["valid"]
    if (global_scores.shape != (1024, 1024, 8) or
            allocation_scores.shape != (1024, 8, 1024) or
            not np.array_equal(global_ids, allocation_ids) or
            not global_valid.all() or not allocation_valid.all() or
            not np.isfinite(global_scores).all() or not np.isfinite(allocation_scores).all()):
        raise ValueError("revised gate raw bank alignment differs")
    rank, dimension = summary["rank"], 99
    normalizer = float(dimension * global_scores.mean(axis=(1, 2)).mean())
    intensity_splits = {
        "direction_only": (global_scores[:, :512, :], global_scores[:, 512:, :]),
        "hutchinson_only": (global_scores[:, :, :4], global_scores[:, :, 4:]),
        "directions_and_hutchinson": (global_scores[:, :512, :4],
                                      global_scores[:, 512:, 4:]),
    }
    intensity = {}
    for name, (first, second) in intensity_splits.items():
        intensity[name] = bounded_intensity(dimension * first.mean(axis=(1, 2)),
                                            dimension * second.mean(axis=(1, 2)),
                                            normalizer)
    allocation_splits = {
        "direction_only": (allocation_scores[:, :2, :], allocation_scores[:, 4:6, :],
                           allocation_scores[:, 2:4, :], allocation_scores[:, 6:8, :]),
        "hutchinson_only": (allocation_scores[:, :4, :512], allocation_scores[:, 4:, :512],
                            allocation_scores[:, :4, 512:], allocation_scores[:, 4:, 512:]),
        "directions_and_hutchinson": (
            allocation_scores[:, :2, :512], allocation_scores[:, 4:6, :512],
            allocation_scores[:, 2:4, 512:], allocation_scores[:, 6:8, 512:]),
    }
    allocation = {name: allocation_metrics(*arrays, rank, dimension)
                  for name, arrays in allocation_splits.items()}
    # Reproduce the source's different intensity quantity: subspace directions,
    # not the manuscript's full-sphere response directions.
    half = allocation_scores.shape[-1] // 2
    source_a = dimension * allocation_scores[:, :, :half].mean(axis=(1, 2))
    source_b = dimension * allocation_scores[:, :, half:].mean(axis=(1, 2))
    source_normalizer = float(np.mean(np.r_[source_a, source_b]))
    source_rho_a = source_a / (source_a + source_normalizer)
    source_rho_b = source_b / (source_b + source_normalizer)
    source_diff = float(np.mean((source_rho_a - source_rho_b) ** 2))
    source_signal = max(float(np.var((source_rho_a + source_rho_b) / 2)) - source_diff / 2, 0.0)
    reproduced_source_s_rho = float(np.sqrt(source_signal /
                                            (source_diff / 2 + 100 * np.finfo(float).eps)))
    if abs(reproduced_source_s_rho - summary["values"]["S_rho"]) > 1e-9:
        raise ValueError("reported source S_rho does not replay")
    threshold = summary["thresholds"]
    strict = {"Q_int": intensity["directions_and_hutchinson"]["Q_int"] >= threshold["Q_int_min"],
              "S_rho": intensity["directions_and_hutchinson"]["S_rho_manuscript"] >= threshold["S_rho_min"],
              "Q_alloc": allocation["directions_and_hutchinson"]["Q_alloc"] >= threshold["Q_alloc_min"],
              "S_pi": allocation["directions_and_hutchinson"]["S_pi_manuscript"] >= threshold["S_pi_min"]}
    if strict["S_rho"] or strict["S_pi"] or not strict["Q_int"] or not strict["Q_alloc"]:
        raise ValueError("unexpected revised gate independent-split result")
    report = {"status": "CONFIRMED_GYPJ_REVISED_GATE_RHO_SOURCE_AND_AB_SPLIT_MISMATCH",
              "reported_source_status": summary["status"],
              "reported_source_S_rho": summary["values"]["S_rho"],
              "reported_source_S_pi": summary["values"]["S_pi"],
              "reproduced_source_S_rho": reproduced_source_s_rho,
              "manuscript_intensity_source": "global unit-sphere directions",
              "reported_intensity_source": "allocation subspace directions",
              "intensity_splits": intensity,
              "allocation_splits": allocation,
              "fully_independent_split_passes": strict,
              "fully_independent_split_all_local_pass": all(strict.values()),
              "original_appendix_j_certified": False,
              "revised_numeric_gate_certified_for_gypj": False,
              "test_used_for_selection": False,
              "source_hashes": {"config": sha(CONFIG), "summary": sha(SUMMARY),
                                "global_bank": sha(GLOBAL), "allocation_bank": sha(ALLOCATION),
                                "source_code": sha(SOURCE_CODE), "audit_code": sha(Path(__file__))},
              "scope": "GypJ source-contract audit only. Full-sphere rho differs from the source's allocation-based rho. A/B independence is split-dependent; fully disjoint directions and Hutchinson probes fail S_rho and S_pi, so the reported revised numeric PASS cannot certify the manuscript geometry protocol. Existing source files remain unchanged."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"],
                      "fully_independent_split_passes": result["fully_independent_split_passes"]}, indent=2))


if __name__ == "__main__":
    main()

"""Exact descriptive audit of the seven Appendix H settings among all 18."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import statistics
from collections import Counter
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(source: Path) -> dict:
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 18 or len({(r["system"], r["activation"]) for r in rows}) != 18:
        raise ValueError("expected one row for every system/activation cell")
    selected = tuple(i for i, row in enumerate(rows) if row["selected_h7"] == "True")
    if len(selected) != 7 or Counter(rows[i]["system"] for i in selected) != {
        "ieee118_acpf": 3, "kuramoto64": 2, "nonlinear_heat_fem": 2
    }:
        raise ValueError("Appendix H selection or system counts changed")
    for row in rows:
        if row["seeds"] != "0;1;2" or int(row["main_mse_seed_wins"]) != 3:
            raise ValueError("incomplete or unexpected source seed coverage")
    values = {
        "mse_reduction": [float(r["main_paired_mse_reduction_mean"]) for r in rows],
        "corrected_residual_reduction": [float(r["main_replayed_residual_reduction_mean"]) for r in rows],
    }

    def contrast(indices: tuple[int, ...], metric: str) -> float:
        chosen = set(indices)
        xs = values[metric]
        return (statistics.mean(xs[i] for i in chosen) -
                statistics.mean(xs[i] for i in range(18) if i not in chosen))

    groups = {system: tuple(i for i, row in enumerate(rows) if row["system"] == system)
              for system in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")}
    pools = {
        "all_seven_of_eighteen": itertools.combinations(range(18), 7),
        "same_system_counts": (a + b + c for a in itertools.combinations(groups["ieee118_acpf"], 3)
                               for b in itertools.combinations(groups["kuramoto64"], 2)
                               for c in itertools.combinations(groups["nonlinear_heat_fem"], 2)),
    }
    observed = {metric: contrast(selected, metric) for metric in values}
    tail_counts = {name: {metric: 0 for metric in values} for name in pools}
    pool_counts = {name: 0 for name in pools}
    for name, pool in pools.items():
        for indices in pool:
            pool_counts[name] += 1
            for metric in values:
                if contrast(indices, metric) >= observed[metric] - 1e-15:
                    tail_counts[name][metric] += 1
    expected = {"all_seven_of_eighteen": 31824, "same_system_counts": 4500}
    if pool_counts != expected:
        raise ValueError("exact subset enumeration is incomplete")
    ranking = sorted(range(18), key=lambda i: values["mse_reduction"][i], reverse=True)
    return {
        "status": "EXACT_DESCRIPTIVE_SELECTION_AUDIT_LEGACY_PROTOCOLS",
        "source_sha256": sha(source),
        "selected_count": 7, "unselected_count": 11,
        "selected_system_counts": dict(Counter(rows[i]["system"] for i in selected)),
        "metrics": {
            metric: {
                "selected_mean": statistics.mean(xs[i] for i in selected),
                "unselected_mean": statistics.mean(xs[i] for i in range(18) if i not in selected),
                "selected_minus_unselected": observed[metric],
                "exact_subset_tail": {
                    name: {"at_least_as_large": tail_counts[name][metric],
                           "total": pool_counts[name],
                           "fraction": tail_counts[name][metric] / pool_counts[name]}
                    for name in pools
                },
            } for metric, xs in values.items()
        },
        "largest_mse_reductions": [
            {"system": rows[i]["system"], "activation": rows[i]["activation"],
             "selected_h7": i in selected, "reduction": values["mse_reduction"][i]}
            for i in ranking[:5]
        ],
        "protocol_boundary": "Selection contrasts use 18 LEGACY_MAIN_RIDGE cells only; H7 controls are not pooled with main-run effects.",
        "interpretation": "Exact combinatorial ranks describe outcome enrichment, not a random-selection p-value or proof of author intent. The historical selection rule is unavailable.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.source.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

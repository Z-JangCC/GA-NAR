"""E07 descriptive robustness audit from replayed per-seed records only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def sample_sd(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-replay", type=Path, required=True)
    parser.add_argument("--h7-seed", type=Path, required=True)
    parser.add_argument("--h7-improvements", type=Path, required=True)
    parser.add_argument("--coverage", type=Path, required=True)
    parser.add_argument("--strata", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main_rows = read_csv(args.main_replay)
    h7_rows = read_csv(args.h7_seed)
    h7_improvements = read_csv(args.h7_improvements)
    coverage = json.loads(args.coverage.read_text())
    strata = json.loads(args.strata.read_text())
    grouped = defaultdict(dict)
    for row in main_rows:
        if row["system"] not in SYSTEMS or row["activation"] not in ACTIVATIONS:
            continue
        grouped[(row["system"], row["activation"], int(row["seed"]))][row["variant"]] = row
    cell_rows = []
    for system in SYSTEMS:
        for activation in ACTIVATIONS:
            seeds = []
            for seed in range(3):
                pair = grouped[(system, activation, seed)]
                if set(pair) != {"legacy_baseline", "legacy_ganar"}:
                    raise ValueError(f"missing replay pair: {system}/{activation}/{seed}")
                base, ganar = pair["legacy_baseline"], pair["legacy_ganar"]
                base_mse, ganar_mse = float(base["replayed_mse_std"]), float(ganar["replayed_mse_std"])
                base_res, ganar_res = float(base["replayed_residual_norm_mean"]), float(ganar["replayed_residual_norm_mean"])
                seeds.append({"seed": seed, "baseline_mse": base_mse, "ganar_mse": ganar_mse,
                              "paired_abs_delta": ganar_mse - base_mse,
                              "paired_pct_delta": (base_mse - ganar_mse) / base_mse,
                              "baseline_residual": base_res, "ganar_residual": ganar_res,
                              "paired_residual_pct_delta": (base_res - ganar_res) / base_res})
            cell_rows.append({"system": system, "activation": activation, "n_seeds": 3,
                              "baseline_mse_mean": statistics.mean(x["baseline_mse"] for x in seeds),
                              "baseline_mse_sample_sd": sample_sd([x["baseline_mse"] for x in seeds]),
                              "ganar_mse_mean": statistics.mean(x["ganar_mse"] for x in seeds),
                              "ganar_mse_sample_sd": sample_sd([x["ganar_mse"] for x in seeds]),
                              "paired_abs_delta_mean": statistics.mean(x["paired_abs_delta"] for x in seeds),
                              "paired_abs_delta_sample_sd": sample_sd([x["paired_abs_delta"] for x in seeds]),
                              "paired_pct_delta_mean": statistics.mean(x["paired_pct_delta"] for x in seeds),
                              "paired_pct_delta_median": statistics.median(x["paired_pct_delta"] for x in seeds),
                              "mse_seed_win_count": sum(x["paired_pct_delta"] > 0 for x in seeds),
                              "baseline_residual_mean": statistics.mean(x["baseline_residual"] for x in seeds),
                              "ganar_residual_mean": statistics.mean(x["ganar_residual"] for x in seeds),
                              "paired_residual_pct_delta_mean": statistics.mean(x["paired_residual_pct_delta"] for x in seeds),
                              "paired_residual_pct_delta_median": statistics.median(x["paired_residual_pct_delta"] for x in seeds),
                              "residual_seed_win_count": sum(x["paired_residual_pct_delta"] > 0 for x in seeds),
                              "seed_rows": seeds,
                              "evidence": "REPLAYED_MAIN_TABLE_PER_SEED"})
    cross_activation = {}
    for system in SYSTEMS:
        rows = [row for row in cell_rows if row["system"] == system]
        cross_activation[system] = {
            "activation_cells": len(rows),
            "mse_pct_reduction_mean_across_activations": statistics.mean(row["paired_pct_delta_mean"] for row in rows),
            "mse_pct_reduction_median_across_activations": statistics.median(row["paired_pct_delta_median"] for row in rows),
            "mse_activation_cells_all_three_seed_wins": sum(row["mse_seed_win_count"] == 3 for row in rows),
            "residual_pct_reduction_mean_across_activations": statistics.mean(row["paired_residual_pct_delta_mean"] for row in rows),
            "residual_pct_reduction_median_across_activations": statistics.median(row["paired_residual_pct_delta_median"] for row in rows),
            "residual_activation_cells_all_three_seed_wins": sum(row["residual_seed_win_count"] == 3 for row in rows),
            "residual_activation_cells_with_any_worsening_seed": sum(row["residual_seed_win_count"] < 3 for row in rows),
        }
    h7_selected = coverage["h7_selected"]
    h7_unselected = coverage["h7_unselected"]
    h7_boundary = {
        "selected_settings": h7_selected,
        "unselected_settings": h7_unselected,
        "interpretation": "Descriptive coverage only; selected seven settings are not statistically equivalent to the unselected eleven.",
        "h7_seed_source_sha256": sha(args.h7_seed),
        "h7_improvement_source_sha256": sha(args.h7_improvements),
    }
    summary = {
        "status": "E07_RECOMPUTED_DESCRIPTIVE_ROBUSTNESS",
        "main_cells": len(cell_rows), "main_seed_pairs": len(cell_rows) * 3,
        "systems": SYSTEMS, "activations": ACTIVATIONS,
        "cross_activation": cross_activation,
        "heat_softplus_note": {
            "prediction_and_residual_are_reported_per_cell": True,
            "no_most_language_substitution": True,
            "heat_softplus_cells": [row for row in cell_rows if row["activation"] == "softplus"],
        },
        "h7_coverage": h7_boundary,
        "response_strata": strata,
        "threshold_policy": "Existing strata thresholds are train-q-only; input norm is a regime proxy, not a certified response-curvature label.",
        "statistical_policy": "Paired descriptive 3-seed differences with sample SD; no p-value or significance claim.",
        "source_hashes": {"main_replay": sha(args.main_replay), "h7_seed": sha(args.h7_seed),
                          "h7_improvements": sha(args.h7_improvements), "coverage": sha(args.coverage),
                          "strata": sha(args.strata), "code": sha(Path(__file__))},
        "claim_boundary": "Legacy replay and H7 coverage only; no new paper-faithful G1/G2 or geometry-causal claim.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_name(args.out.stem + "_cell_rows.csv").open("w", newline="") as stream:
        flat = [{key: value for key, value in row.items() if key != "seed_rows"} for row in cell_rows]
        writer = csv.DictWriter(stream, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "main_cells": len(cell_rows),
                      "main_seed_pairs": len(cell_rows) * 3,
                      "systems": cross_activation}, indent=2))


if __name__ == "__main__":
    main()

"""Collect verified MSE and physical-residual summaries in one versioned table."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


SOURCES = {
    "E03": "audits/e03_mse_residual_verification.json",
    "E04_R": "audits/e04r_exploratory_verification.json",
    "E05_OLD": "audits/e05_equal_budget_training_verification.json",
    "E05_IEEE_V2": "audits/e05_ieee_cost_v2_training.json",
    "E06": "audits/e06_mse_residual_verification.json",
    "E06_FNO": "audits/e06_fno_exploratory_verification.json",
    "E06_MATCHED": "audits/e06_matched_controls_verification.json",
    "E07": "audits/e07_robustness.json",
}
FIELDS = ("experiment", "cohort", "system", "activation", "variant", "bank_seed",
          "seed_count", "mse_mean", "mse_sample_sd", "residual_mean",
          "residual_sample_sd", "evidence_class", "source_path", "source_sha256")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(root: Path, output: Path, manifest_path: Path) -> dict:
    root, output, manifest_path = root.resolve(), output.resolve(), manifest_path.resolve()
    source = {key: json.loads((root / relative).read_text()) for key, relative in SOURCES.items()}
    source_sha = {key: sha(root / relative) for key, relative in SOURCES.items()}
    rows = []

    def add(key: str, *, experiment: str, cohort: str, system: str,
            activation: str, variant: str, n: int, mse: float, mse_sd: float,
            residual: float, residual_sd: float, evidence: str,
            bank_seed: int | None = None) -> None:
        if (n < 2 or not all(math.isfinite(float(value)) and float(value) >= 0
                             for value in (mse, mse_sd, residual, residual_sd))):
            raise ValueError(f"dual-metric summary is incomplete: {experiment}/{system}/{variant}")
        rows.append({"experiment": experiment, "cohort": cohort, "system": system,
                     "activation": activation, "variant": variant,
                     "bank_seed": "" if bank_seed is None else bank_seed,
                     "seed_count": n, "mse_mean": mse, "mse_sample_sd": mse_sd,
                     "residual_mean": residual, "residual_sample_sd": residual_sd,
                     "evidence_class": evidence, "source_path": SOURCES[key],
                     "source_sha256": source_sha[key]})

    for item in source["E03"]["summaries"]:
        add("E03", experiment="E03", cohort=item["cohort"], system=item["system"],
            activation="softplus" if item["system"] == "nonlinear_heat_fem" else "relu",
            variant=item["variant"], n=item["seed_count"],
            mse=item["mse_mean"], mse_sd=item["mse_sample_sd"],
            residual=item["residual_mean"], residual_sd=item["residual_sample_sd"],
            evidence="EXPLORATORY_GATE_FAILED")
    for item in source["E04_R"]["by_bank"]:
        add("E04_R", experiment="E04_R", cohort="independent_center_bank",
            system=item["system"],
            activation="softplus" if item["system"] == "nonlinear_heat_fem" else "relu",
            variant="candidate_model", bank_seed=item["bank_seed"],
            n=item["train_seed_count"], mse=item["mse_mean"],
            mse_sd=item["mse_sample_sd"],
            residual=item["prediction_residual_mean"],
            residual_sd=item["prediction_residual_sample_sd"],
            evidence="EXPLORATORY_RANK_UNSTABLE")
    for item in source["E05_OLD"]["summary_rows"]:
        add("E05_OLD", experiment="E05", cohort="old_cost_mismatch",
            system=item["system"],
            activation="softplus" if item["system"] == "nonlinear_heat_fem" else "relu",
            variant=item["variant"], n=3, mse=item["mse_mean"],
            mse_sd=item["mse_sample_sd"], residual=item["residual_mean"],
            residual_sd=item["residual_sample_sd"],
            evidence="EXPLORATORY_BUDGET_MISMATCH")
    for cohort, item in source["E05_IEEE_V2"]["by_cohort"].items():
        members = [row for row in source["E05_IEEE_V2"]["rows"] if row["cohort"] == cohort]
        add("E05_IEEE_V2", experiment="E05", cohort="ieee_prospective_wall_cost",
            system="ieee118_acpf", activation="relu", variant=cohort,
            n=len(members), mse=item["mse_mean"], mse_sd=item["mse_sample_sd"],
            residual=item["residual_mean"],
            residual_sd=statistics.stdev(row["physical_residual_mean"] for row in members),
            evidence="EXPLORATORY_NEAR_WALL_COST_SOLVER_CALLS_UNMATCHED")
    for item in source["E06"]["summaries"]:
        add("E06", experiment="E06", cohort=item["cohort"], system=item["system"],
            activation=item["activation"], variant=item["method"],
            n=item["seed_count"], mse=item["mse_mean"], mse_sd=item["mse_sample_sd"],
            residual=item["residual_mean"], residual_sd=item["residual_sample_sd"],
            evidence=("INVALID_MISSING_WARM_START" if item["cohort"] == "first_matrix_missing_warm"
                      else "EXPLORATORY_H7_PAIRED_WARM_UNMATCHED_CAPACITY"))
    for item in source["E06_MATCHED"]["summaries"]:
        add("E06_MATCHED", experiment="E06", cohort="h7_capacity_matched_controls",
            system=item["system"], activation=item["activation"],
            variant=item["method"], n=item["seed_count"],
            mse=item["mse_mean"], mse_sd=item["mse_sample_sd"],
            residual=item["residual_mean"], residual_sd=item["residual_sample_sd"],
            evidence="EXPLORATORY_H7_CAPACITY_MATCHED_LEGACY_PATH")
    fno = source["E06_FNO"]
    add("E06_FNO", experiment="E06", cohort="heat_fno_separate_protocol",
        system="nonlinear_heat_fem", activation="not_applicable", variant="fno",
        n=fno["jobs"], mse=fno["mse_mean"], mse_sd=fno["mse_sample_sd"],
        residual=fno["residual_mean"], residual_sd=fno["residual_sample_sd"],
        evidence="EXPLORATORY_HEAT_ONLY_INPUT_AND_CAPACITY_UNMATCHED")
    if not any(item["system"] == "nonlinear_heat_fem" for item in
               source["E07"]["heat_softplus_note"]["heat_softplus_cells"]):
        raise ValueError("E07 Heat Softplus cell is missing")
    # Read all 18 structured E07 cells and recompute residual SD from their
    # per-seed checkpoint replay rows.
    e07_cells = root / "audits/e07_robustness_cell_rows.csv"
    with e07_cells.open(newline="") as stream:
        flat_cells = list(csv.DictReader(stream))
    if len(flat_cells) != 18:
        raise ValueError("E07 cell table is incomplete")
    for item in flat_cells:
        for variant, prefix in (("legacy_baseline", "baseline"),
                                ("legacy_ganar", "ganar")):
            # The E07 JSON contains the seed vectors only for Heat/Softplus;
            # use the per-seed replay source for a genuine residual sample SD.
            replay_path = root / "rebuttal_runs/E01/replayed_main_table.csv"
            with replay_path.open(newline="") as stream:
                replay_rows = [row for row in csv.DictReader(stream)
                               if row["system"] == item["system"] and
                               row["activation"] == item["activation"] and
                               row["variant"] == variant]
            if len(replay_rows) != 3:
                raise ValueError(f"E07 residual seed rows are incomplete: {item['system']}/{item['activation']}")
            residual_sd = statistics.stdev(float(row["replayed_residual_norm_mean"])
                                            for row in replay_rows)
            add("E07", experiment="E07", cohort="legacy_main_replay",
                system=item["system"], activation=item["activation"],
                variant=variant, n=3,
                mse=float(item[f"{prefix}_mse_mean"]),
                mse_sd=float(item[f"{prefix}_mse_sample_sd"]),
                residual=float(item[f"{prefix}_residual_mean"]),
                residual_sd=residual_sd,
                evidence="LEGACY_REPLAY_NOT_LAYERWISE")
    if len(rows) != 97:
        raise ValueError(f"expected 97 dual-metric rows, found {len(rows)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "DUAL_METRIC_RESULT_TABLE_97_ROWS_DESCRIPTIVE",
              "rows": len(rows),
              "systems": ["ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"],
              "metric_pair": ["standardized_test_mse", "mean_physical_residual_norm"],
              "csv_path": str(output), "csv_sha256": sha(output),
              "source_sha256": source_sha,
              "e07_cell_csv_sha256": sha(e07_cells),
              "e07_seed_replay_csv_sha256": sha(root / "rebuttal_runs/E01/replayed_main_table.csv"),
              "code_sha256": sha(Path(__file__)),
              "paper_faithful_result": False,
              "scope": "Every included experimental row reports MSE and physical residual together. Invalid warm-start, failed gate, budget mismatch, and legacy replay cohorts remain explicitly separated."}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root, args.out, args.manifest)
    print(json.dumps({"status": report["status"], "rows": report["rows"],
                      "csv_sha256": report["csv_sha256"]}, indent=2))


if __name__ == "__main__":
    main()

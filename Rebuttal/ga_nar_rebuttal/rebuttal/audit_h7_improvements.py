"""Check submitted Appendix H paired improvements against seed-level results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import statistics
import subprocess
from pathlib import Path


SETTINGS = (("ieee118_acpf", "relu"), ("ieee118_acpf", "gelu"),
            ("ieee118_acpf", "swiglu"), ("kuramoto64", "relu"),
            ("kuramoto64", "gelu"), ("nonlinear_heat_fem", "relu"),
            ("nonlinear_heat_fem", "softplus"))
METHODS = ("Capacity Control", "Generic Geometry Control", "Full GA-NAR")
PERCENT = re.compile(r"([0-9]+\.[0-9]+)±([0-9]+\.[0-9]+)%")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submitted-pdf", type=Path, required=True)
    parser.add_argument("--per-seed", type=Path, required=True)
    parser.add_argument("--paired-seed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    values = read_csv(args.per_seed)
    paired = read_csv(args.paired_seed)
    by_value = {(r["system"], r["activation"], r["method"], int(r["seed"])): r
                for r in values}
    by_paired = {(r["system"], r["activation"], r["method"], int(r["seed"])): r
                 for r in paired}
    if len(by_value) != 84 or len(by_paired) != 63:
        raise ValueError("H7 per-seed or paired-improvement matrix incomplete")
    pdf_text = subprocess.check_output(
        ("pdftotext", "-layout", str(args.submitted_pdf), "-"), text=True)
    rows = []
    for table, metric, recorded in (("Table 9", "mse_std", "paired_mse_improvement"),
                                    ("Table 10", "residual_norm_mean", "paired_physics_improvement")):
        next_table = "Table 10:" if table == "Table 9" else "Table 11:"
        section = pdf_text.split(f"{table}:", 1)[1].split(next_table, 1)[0]
        printed = [PERCENT.findall(line) for line in section.splitlines()]
        printed = [cells for cells in printed if len(cells) == 3]
        if len(printed) != 7:
            raise ValueError(f"expected seven printed improvement rows in {table}")
        for (system, activation), cells in zip(SETTINGS, printed):
            for method, displayed in zip(METHODS, cells):
                improvements = []
                for seed in (0, 1, 2):
                    baseline = float(by_value[(system, activation, "Original Baseline", seed)][metric])
                    measured = float(by_value[(system, activation, method, seed)][metric])
                    improvement = (baseline - measured) / baseline
                    archived = float(by_paired[(system, activation, method, seed)][recorded])
                    if abs(improvement - archived) > 1e-12:
                        raise ValueError(f"paired CSV differs from source rows: {table} {system} {activation} {method} {seed}")
                    improvements.append(100 * improvement)
                mean = statistics.mean(improvements)
                sample_sd = statistics.stdev(improvements)
                pdf_mean, pdf_sd = map(float, displayed)
                mean_tolerance = 0.5 * 10 ** -len(displayed[0].split(".")[1])
                sd_tolerance = 0.5 * 10 ** -len(displayed[1].split(".")[1])
                rows.append({"pdf_table": table, "system": system, "activation": activation,
                             "method": method, "pdf_mean_percent": displayed[0],
                             "pdf_sample_sd_percent": displayed[1],
                             "recomputed_mean_percent": mean,
                             "recomputed_sample_sd_percent": sample_sd,
                             "mean_rounding_match": abs(mean - pdf_mean) <= mean_tolerance + 1e-9,
                             "sd_rounding_match": abs(sample_sd - pdf_sd) <= sd_tolerance + 1e-9,
                             "per_seed_sha256": sha(args.per_seed),
                             "paired_seed_sha256": sha(args.paired_seed),
                             "submitted_pdf_sha256": sha(args.submitted_pdf)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    mismatches = [row for row in rows if not row["mean_rounding_match"] or
                  not row["sd_rounding_match"]]
    print(f"checked {len(rows)} Appendix H paired-improvement cells; "
          f"{len(mismatches)} display mismatches")
    for row in mismatches:
        print(row["pdf_table"], row["system"], row["activation"], row["method"],
              row["pdf_mean_percent"], row["pdf_sample_sd_percent"],
              row["recomputed_mean_percent"], row["recomputed_sample_sd_percent"])


if __name__ == "__main__":
    main()

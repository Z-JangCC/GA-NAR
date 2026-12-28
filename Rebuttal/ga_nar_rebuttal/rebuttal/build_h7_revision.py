"""Versioned Appendix H SD correction from the frozen submitted table source."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path


MEMBERS = {
    "Table 9": "GA-NAR_ICLR2027_final_submission_appendix_tables_refined/tables/controlled_ablation_mse.tex",
    "Table 10": "GA-NAR_ICLR2027_final_submission_appendix_tables_refined/tables/controlled_ablation_residual.tex",
}
SETTINGS = (("ieee118_acpf", "relu"), ("ieee118_acpf", "gelu"),
            ("ieee118_acpf", "swiglu"), ("kuramoto64", "relu"),
            ("kuramoto64", "gelu"), ("nonlinear_heat_fem", "relu"),
            ("nonlinear_heat_fem", "softplus"))
METHODS = ("Original Baseline", "Capacity Control", "Generic Geometry Control", "Full GA-NAR")
SCALES = {"Table 9": {"ieee118_acpf": 1e-6, "kuramoto64": 1e-3,
                       "nonlinear_heat_fem": 1e-6},
          "Table 10": {"ieee118_acpf": 1e-3, "kuramoto64": 1e-3,
                        "nonlinear_heat_fem": 1e-5}}
CELL = re.compile(r"\$([0-9]+\.[0-9]+)\\!\\pm\\!([0-9]+\.[0-9]+)\$")
PERCENT = re.compile(r"\$([0-9]+\.[0-9]+)\\!\\pm\\!([0-9]+\.[0-9]+)\\%\$")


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
    parser.add_argument("--submitted-zip", type=Path, required=True)
    parser.add_argument("--pdf-check", type=Path, required=True)
    parser.add_argument("--recomputed", type=Path, required=True)
    parser.add_argument("--improvement-check", type=Path, required=True)
    parser.add_argument("--replay-verification", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive_path = args.submitted_zip.resolve()
    pdf_path = args.pdf_check.resolve()
    source_path = args.recomputed.resolve()
    out = args.out.resolve()
    verification = json.loads(args.replay_verification.read_text())
    if verification["status"] != "PASS" or verification["runs"] != 84:
        raise ValueError("H7 checkpoint/vector replay has not passed")
    pdf = {(r["pdf_table"], r["system"], r["activation"], r["method"]): r
           for r in read_csv(pdf_path) if r["pdf_table"] in MEMBERS}
    values = {(r["pdf_table"], r["system"], r["activation"], r["method"]): r
              for r in read_csv(source_path) if r["pdf_table"] in MEMBERS}
    improvement_path = args.improvement_check.resolve()
    improvements = {(r["pdf_table"], r["system"], r["activation"], r["method"]): r
                    for r in read_csv(improvement_path) if r["pdf_table"] in MEMBERS}
    if len(pdf) != 56 or len(values) != 56 or len(improvements) != 42:
        raise ValueError("Table 9/10 7 x 4 cell matrix incomplete")
    out.mkdir(parents=True, exist_ok=True)
    corrections = []
    improvement_corrections = []
    with zipfile.ZipFile(archive_path) as archive:
        for table, member in MEMBERS.items():
            source = archive.read(member).decode()
            lines = source.splitlines(keepends=True)
            row_number = 0
            improvement_row_number = 0
            for index, line in enumerate(lines):
                matches = list(CELL.finditer(line))
                if len(matches) != 4:
                    percent_matches = list(PERCENT.finditer(line))
                    if len(percent_matches) != 3:
                        continue
                    if improvement_row_number >= len(SETTINGS):
                        raise ValueError(f"too many improvement rows in submitted {table}")
                    system, activation = SETTINGS[improvement_row_number]
                    replacements = []
                    for method, match in zip(METHODS[1:], percent_matches):
                        key = (table, system, activation, method)
                        checked = improvements[key]
                        if (match.group(1) != checked["pdf_mean_percent"] or
                                match.group(2) != checked["pdf_sample_sd_percent"]):
                            raise ValueError(f"submitted improvement TeX/PDF mismatch: {key}")
                        for field, group, target in (("mean", 1, "recomputed_mean_percent"),
                                                     ("sd", 2, "recomputed_sample_sd_percent")):
                            if checked[f"{field}_rounding_match"] == "False":
                                original = match.group(group)
                                digits = len(original.split(".")[1])
                                corrected = f"{float(checked[target]):.{digits}f}"
                                replacements.append((match.start(group), match.end(group), corrected))
                                improvement_corrections.append({
                                    "table": table, "system": system, "activation": activation,
                                    "method": method, "field": field,
                                    "submitted_percent": original, "corrected_percent": corrected,
                                    "recomputed_unrounded_percent": checked[target],
                                    "improvement_check_sha256": sha(improvement_path),
                                    "h7_replay_verification_sha256": sha(args.replay_verification),
                                })
                    for start, end, replacement in reversed(replacements):
                        line = line[:start] + replacement + line[end:]
                    lines[index] = line
                    improvement_row_number += 1
                    continue
                if row_number >= len(SETTINGS):
                    raise ValueError(f"too many rows in submitted {table}")
                system, activation = SETTINGS[row_number]
                if activation.lower() not in line.lower():
                    raise ValueError(f"submitted {table} row order changed at {row_number}")
                replacements = []
                for method, match in zip(METHODS, matches):
                    key = (table, system, activation, method)
                    shown = pdf[key]
                    if match.group(1) != shown["pdf_mean"] or match.group(2) != shown["pdf_sample_sd"]:
                        raise ValueError(f"submitted TeX/PDF mismatch: {key}")
                    if shown["mean_rounding_match"] != "True":
                        raise ValueError(f"reported mean differs from source: {key}")
                    if shown["sd_rounding_match"] == "False":
                        sd = float(values[key]["sample_sd"]) / SCALES[table][system]
                        digits = len(match.group(2).split(".")[1])
                        corrected_sd = f"{sd:.{digits}f}"
                        replacements.append((match.start(2), match.end(2), corrected_sd))
                        corrections.append({"table": table, "system": system,
                                            "activation": activation, "method": method,
                                            "submitted_sd": match.group(2),
                                            "corrected_sd": corrected_sd,
                                            "recomputed_sd_unscaled": values[key]["sample_sd"],
                                            "scale": SCALES[table][system],
                                            "submitted_zip_sha256": sha(archive_path),
                                            "pdf_check_sha256": sha(pdf_path),
                                            "recomputed_table_sha256": sha(source_path),
                                            "h7_replay_verification_sha256": sha(args.replay_verification)})
                for start, end, replacement in reversed(replacements):
                    line = line[:start] + replacement + line[end:]
                lines[index] = line
                row_number += 1
            if row_number != 7 or improvement_row_number != 7:
                raise ValueError(f"expected seven value and improvement rows in {table}, "
                                 f"found {row_number}/{improvement_row_number}")
            revised = "".join(lines)
            revised = revised.replace("Full GA-NAR", "Legacy adapter")
            revised = revised.replace(
                "Four-way controlled attribution:",
                "Versioned seven-setting legacy anchor-residual correction:", 1,
            )
            revised = revised.replace(
                "The Original Baseline is shown once and vertically spans the value/improvement pair.",
                "The Original Baseline is shown once and vertically spans the value/improvement pair. "
                "The archived adapter uses the output-level anchor-only path; this table does not "
                "verify layer-wise preactivation modulation.", 1,
            )
            label = "mse" if table == "Table 9" else "residual"
            revised = revised.replace(f"\\label{{tab:controlled-ablation-{label}}}",
                                      f"\\label{{tab:rebuttal-controlled-ablation-{label}}}")
            (out / f"{table.lower().replace(' ', '_')}_replayed_correction.tex").write_text(revised)
    if len(corrections) != 8:
        raise ValueError(f"expected eight SD corrections, found {len(corrections)}")
    if len(improvement_corrections) != 6:
        raise ValueError(f"expected six paired-improvement corrections, found {len(improvement_corrections)}")
    with (out / "h7_sd_change_log.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(corrections[0]))
        writer.writeheader(); writer.writerows(corrections)
    with (out / "h7_improvement_change_log.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(improvement_corrections[0]))
        writer.writeheader(); writer.writerows(improvement_corrections)
    print(json.dumps({"validated_pdf_cells": len(pdf), "corrected_sd_cells": len(corrections),
                      "validated_improvement_cells": len(improvements),
                      "corrected_improvement_cells": len(improvement_corrections),
                      "output": str(out)}, indent=2))


if __name__ == "__main__":
    main()

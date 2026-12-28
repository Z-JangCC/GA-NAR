"""Build a versioned Table 3 correction from the submitted source and replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import zipfile
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")
SYSTEM_LABEL = {"ieee118_acpf": "IEEE-118 AC power flow",
                "kuramoto64": "Kuramoto-64", "nonlinear_heat_fem": "Nonlinear heat FEM"}
MEMBER = "GA-NAR_ICLR2027_final_submission_appendix_tables_refined/tables/main_results_table.tex"
VALUE = re.compile(r"\$([0-9]+\.[0-9]+)\\!\\pm\\!([0-9]+\.[0-9]+)\$")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submitted-zip", type=Path, required=True)
    parser.add_argument("--pdf-check", type=Path, required=True)
    parser.add_argument("--replayed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archive_path = args.submitted_zip.resolve()
    pdf_check_path = args.pdf_check.resolve()
    replay_path = args.replayed.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        source = archive.read(MEMBER).decode()
    pdf = {(r["system"], r["activation"], r["method"], r["metric"]): r
           for r in read_csv(pdf_check_path) if r["pdf_table"] == "Table 3"}
    replay = {(r["system"], r["activation"]): r for r in read_csv(replay_path)}
    if len(pdf) != 72 or len(replay) != 18:
        raise ValueError("submitted Table 3 or checkpoint replay is incomplete")
    lines = source.splitlines(keepends=True)
    changes = []
    row_number = 0
    for index, line in enumerate(lines):
        matches = list(VALUE.finditer(line))
        if len(matches) != 4:
            continue
        system = SYSTEMS[row_number // 6]
        activation = ACTIVATIONS[row_number % 6]
        if activation.lower() not in line.lower():
            raise ValueError(f"submitted table row order changed at row {row_number}")
        for cell, (method, metric) in zip(matches, (
            ("Original Baseline", "mse_std"), ("GA-NAR", "mse_std"),
            ("Original Baseline", "residual_norm_mean"),
            ("GA-NAR", "residual_norm_mean"),
        )):
            displayed = pdf[(system, activation, method, metric)]
            if cell.group(1) != displayed["pdf_mean"] or cell.group(2) != displayed["pdf_sample_sd"]:
                raise ValueError(f"submitted TeX differs from PDF: {system} {activation} {method} {metric}")
        record = replay[(system, activation)]
        if record["seeds"] != "0;1;2" or record["evidence"] != "REPLAYED_FROM_SAVED_PREDICTION_AND_RESIDUAL_VECTORS":
            raise ValueError(f"replay evidence incomplete: {system} {activation}")
        corrected_mean = float(record["replayed_ganar_residual_mean"]) * 1e3
        corrected_sd = float(record["replayed_ganar_residual_sample_sd"]) * 1e3
        corrected = f"${corrected_mean:.4f}\\!\\pm\\!{corrected_sd:.4f}$"
        old = matches[-1]
        lines[index] = line[:old.start()] + corrected + line[old.end():]
        changes.append({"system": system, "system_label": SYSTEM_LABEL[system],
                        "activation": activation, "submitted_residual_x1e3": old.group(0),
                        "corrected_residual_x1e3": corrected,
                        "submitted_mean_unscaled": record["historical_ganar_residual_mean"],
                        "corrected_mean_unscaled": record["replayed_ganar_residual_mean"],
                        "corrected_sample_sd_unscaled": record["replayed_ganar_residual_sample_sd"],
                        "residual_trend_reversed": record["residual_trend_reversed"],
                        "paired_residual_win_count": record["paired_residual_win_count"],
                        "submitted_pdf_page": 9,
                        "submitted_zip_sha256": digest(archive_path),
                        "pdf_check_sha256": digest(pdf_check_path),
                        "replay_summary_sha256": digest(replay_path)})
        row_number += 1
    if row_number != 18:
        raise ValueError(f"expected 18 submitted table rows, found {row_number}")
    revised = "".join(lines)
    revised = revised.replace(
        "Paired end-to-end results (mean $\\pm$ SD over three seeds). MSE reduction is relative to the activation-matched baseline; all 18 reductions are positive. Lower is better for MSE and residual.",
        "Versioned checkpoint-replay correction of submitted Table 3 (mean $\\pm$ sample SD over seeds 0, 1, 2). MSE columns retain the submitted values; residual is the mean per-sample equation-residual norm divided by the square root of output dimension. The adapter is the archived anchor-residual implementation, not a verified layer-wise GANR path.",
    )
    revised = revised.replace("\\label{tab:main_results}", "\\label{tab:rebuttal_replayed_main_results}")
    revised = revised.replace("GA-NAR MSE", "Legacy adapter MSE")
    revised = revised.replace("GA-NAR residual", "Legacy adapter residual")
    table_path = out / "table3_replayed_correction.tex"
    table_path.write_text(revised)
    write_csv(out / "table3_residual_change_log.csv", changes)
    print(f"validated 72 submitted cells; wrote 18 corrected residual cells to {table_path}")


if __name__ == "__main__":
    main()

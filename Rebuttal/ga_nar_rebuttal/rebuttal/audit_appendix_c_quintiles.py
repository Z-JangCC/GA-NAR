"""Bind frozen Appendix C curves to original quintile rows and checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import zipfile

import fitz
import numpy as np


SYSTEMS = ("controlled", "duffing", "ieee118", "allen_cahn", "shallow_water")
MODELS = ("silu", "swiglu", "ganr", "fourier")
SEEDS = (11, 29, 47)
QUINTILES = ("Q1", "Q2", "Q3", "Q4", "Q5")
FROZEN_MEMBER = "ga_nrl_appendix_c_project_restructured/figures/response_quintiles_verified.pdf"
SUBMITTED_MEMBER = "GA-NAR_ICLR2027_final_submission_appendix_tables_refined/figures/response_quintiles_verified.pdf"
CURVE_COLORS = {"silu": (0.149, 0.471, 0.710),
                "swiglu": (0.882, 0.486, 0.020),
                "ganr": (0.165, 0.616, 0.333),
                "fourier": (0.502, 0.392, 0.635)}
NUMERIC_FIELDS = ("count", "kappa_mean", "kappa_median", "mae", "nmae",
                  "nrmse", "rmse")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def extract_pdf_curves(pdf_bytes: bytes) -> dict[tuple[str, str, str], float]:
    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
        if len(document) != 1:
            raise ValueError("frozen response-quintile asset is not one page")
        page = document[0]
        drawings = page.get_drawings()
        spans = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    label = span["text"].strip()
                    bounds = span["bbox"]
                    spans.append((label, (bounds[0] + bounds[2]) / 2,
                                  (bounds[1] + bounds[3]) / 2))
        panels = sorted({(round(item["rect"].x0, 3), round(item["rect"].x1, 3))
                         for item in drawings if item["color"] is not None and
                         abs(item["color"][0] - 0.6901) < 0.01 and
                         abs(item["rect"].y0 - item["rect"].y1) < 0.02 and
                         item["rect"].x1 - item["rect"].x0 > 50})
        if len(panels) != len(SYSTEMS):
            raise ValueError("frozen PDF does not contain five calibrated panels")
        curves = {}
        for panel_index, (left, right) in enumerate(panels):
            tick_pairs = []
            for item in drawings:
                bounds, color = item["rect"], item["color"]
                if (color is None or abs(color[0] - 0.6901) >= 0.01 or
                        abs(bounds.x0 - left) >= 0.2 or bounds.x1 - bounds.x0 <= 50 or
                        abs(bounds.y0 - bounds.y1) >= 0.02):
                    continue
                match = [(bounds.y0, float(label)) for label, x, y in spans
                         if re.fullmatch(r"0\.\d+", label) and
                         left - 25 < x < left and abs(y - bounds.y0) < 1.4]
                if len(match) == 1:
                    tick_pairs.append(match[0])
            if len(tick_pairs) < 3:
                raise ValueError(f"too few numeric axis ticks: {SYSTEMS[panel_index]}")
            slope, intercept = np.polyfit([pair[0] for pair in tick_pairs],
                                          [pair[1] for pair in tick_pairs], 1)
            q_labels = sorted((x, label) for label, x, _ in spans
                              if label in QUINTILES and left < x < right)
            if [label for _, label in q_labels] != list(QUINTILES):
                raise ValueError("PDF quintile positions are not Q1-Q5")
            for item in drawings:
                pieces = item["items"]
                if (len(pieces) != 4 or any(piece[0] != "l" for piece in pieces) or
                        item["color"] is None or not left < item["rect"].x0 < right):
                    continue
                color = np.asarray(item["color"])
                model = min(MODELS, key=lambda name: np.linalg.norm(
                    color - np.asarray(CURVE_COLORS[name])))
                if np.linalg.norm(color - np.asarray(CURVE_COLORS[model])) > 0.012:
                    continue
                points = [pieces[0][1]] + [piece[2] for piece in pieces]
                if any(abs(point.x - expected_x) > 0.2 for point, (expected_x, _)
                       in zip(points, q_labels)):
                    raise ValueError(f"PDF {model} path does not align to Q1-Q5")
                for index, point in enumerate(points):
                    key = (SYSTEMS[panel_index], model, QUINTILES[index])
                    if key in curves:
                        raise ValueError(f"duplicate PDF curve point: {key}")
                    curves[key] = float(slope * point.y + intercept)
        if len(curves) != len(SYSTEMS) * len(MODELS) * len(QUINTILES):
            raise ValueError(f"expected 100 vector curve points, found {len(curves)}")
        return curves


def audit(source_root: Path, frozen_zip: Path, submitted_zip: Path,
          lineage_csv: Path, frozen_copy: Path, output: Path) -> dict:
    source_root, frozen_zip, submitted_zip = (source_root.resolve(), frozen_zip.resolve(),
                                               submitted_zip.resolve())
    lineage_csv, frozen_copy, output = (lineage_csv.resolve(), frozen_copy.resolve(),
                                        output.resolve())
    source_csv = source_root / "results/full/quintiles.csv"
    if sha(source_csv) != sha(frozen_copy):
        raise ValueError("GANAR frozen quintile CSV differs from nonlinear original")
    with zipfile.ZipFile(frozen_zip) as archive:
        pdf_bytes = archive.read(FROZEN_MEMBER)
    with zipfile.ZipFile(submitted_zip) as archive:
        submitted_bytes = archive.read(SUBMITTED_MEMBER)
    if submitted_bytes != pdf_bytes:
        raise ValueError("submitted response-quintile asset differs from frozen Appendix C")
    plotted = extract_pdf_curves(pdf_bytes)
    source = [row for row in csv_rows(source_csv)
              if row["family"] == "all_physics_factorial" and row["variant"] == "physics" and
              row["system"] in SYSTEMS and row["model"] in MODELS and
              int(row["seed"]) in SEEDS and row["quintile"] in QUINTILES]
    keys = {(row["system"], row["model"], int(row["seed"]), row["quintile"])
            for row in source}
    if len(source) != 300 or len(keys) != 300:
        raise ValueError("frozen plotted physics/quintile matrix is incomplete")
    by_job = {}
    for row in source:
        by_job.setdefault(row["job_id"], []).append(row)
    if len(by_job) != 60 or any(len(rows) != 5 for rows in by_job.values()):
        raise ValueError("expected 60 original jobs with five quintiles each")
    lineage = {row["job_id"]: row for row in csv_rows(lineage_csv)
               if row["family"] == "all_physics_factorial" and row["condition"] == "physics"}
    if not set(by_job).issubset(lineage):
        raise ValueError("plotted job IDs are missing from Table 2 checkpoint lineage")
    jobs = []
    for job_id, rows in sorted(by_job.items()):
        job_path = source_root / "results/full/jobs" / (job_id + ".json")
        record = json.loads(job_path.read_text())
        archived_rows = {row["quintile"]: row for row in record["quintiles"]}
        run = record["run"]
        line = lineage[job_id]
        if (len(archived_rows) != 5 or run["job_id"] != job_id or
                any(str(run[field]) != rows[0][field] for field in
                    ("family", "system", "model", "variant", "seed")) or
                line["job_sha256"] != sha(job_path) or
                line["checkpoint_sha256"] != sha(Path(line["checkpoint_path"]))):
            raise ValueError(f"quintile job/checkpoint binding failed: {job_id}")
        for row in rows:
            archived = archived_rows[row["quintile"]]
            if any(not np.isclose(float(row[field]), float(archived[field]),
                                  rtol=1e-12, atol=1e-14)
                   for field in NUMERIC_FIELDS):
                raise ValueError(f"quintile CSV differs from job JSON: {job_id}")
        jobs.append({"job_id": job_id, "system": rows[0]["system"],
                     "model": rows[0]["model"], "seed": int(rows[0]["seed"]),
                     "job_sha256": sha(job_path),
                     "checkpoint_sha256": line["checkpoint_sha256"],
                     "quintile_rows_verified": 5})
    points = []
    for system in SYSTEMS:
        for model in MODELS:
            for quintile in QUINTILES:
                group = [row for row in source if row["system"] == system and
                         row["model"] == model and row["quintile"] == quintile]
                if sorted(int(row["seed"]) for row in group) != list(SEEDS):
                    raise ValueError("plotted curve lacks all three seeds")
                mean = float(np.mean([float(row["nrmse"]) for row in group]))
                pdf_value = plotted[(system, model, quintile)]
                points.append({"system": system, "model": model, "quintile": quintile,
                               "source_mean_nrmse": mean,
                               "pdf_vector_estimate_nrmse": pdf_value,
                               "abs_difference": abs(pdf_value - mean),
                               "seeds": "11;29;47",
                               "job_ids": ";".join(sorted(row["job_id"] for row in group))})
    maximum = max(point["abs_difference"] for point in points)
    if maximum > 1e-7:
        raise ValueError(f"frozen PDF curves differ from original quintile means: {maximum}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(points[0]))
        writer.writeheader()
        writer.writerows(points)
    report = {"status": "PASS_100_FROZEN_PDF_POINTS_MATCH_300_ORIGINAL_QUINTILE_ROWS",
              "systems": len(SYSTEMS), "models": len(MODELS),
              "seeds": list(SEEDS), "quintiles": list(QUINTILES),
              "source_rows": len(source), "source_jobs": len(jobs),
              "pdf_curve_points": len(points),
              "max_pdf_vs_csv_mean_abs_difference": maximum,
              "source_quintiles_sha256": sha(source_csv),
              "ganar_frozen_copy_sha256": sha(frozen_copy),
              "table2_lineage_sha256": sha(lineage_csv),
              "frozen_appendix_zip_sha256": sha(frozen_zip),
              "submitted_zip_sha256": sha(submitted_zip),
              "frozen_pdf_member_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
              "pdf_points_csv_sha256": sha(output.with_suffix(".csv")),
              "job_bindings": jobs,
              "protocol": "HISTORICAL_ALL_PHYSICS_FACTORIAL_PHYSICS_ONLY",
              "final_nrgd_target_equivalence": False,
              "independent_per_sample_curvature_recomputed": False,
              "scope": "Frozen vector PDF path coordinates match three-seed means from 60 original job JSONs and 300 quintile CSV rows. Per-sample curvature proxy and physics solutions were not independently recomputed."}
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--frozen-zip", type=Path, required=True)
    parser.add_argument("--submitted-zip", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--frozen-copy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.source_root, args.frozen_zip, args.submitted_zip,
                   args.lineage, args.frozen_copy, args.out)
    print(json.dumps({key: report[key] for key in (
        "status", "source_rows", "source_jobs", "pdf_curve_points",
        "max_pdf_vs_csv_mean_abs_difference",
        "independent_per_sample_curvature_recomputed")}, indent=2))


if __name__ == "__main__":
    main()

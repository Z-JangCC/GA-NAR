"""Independently recompute Table 2 NRMSE from saved replay predictions."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from rebuttal.replay_table2 import array_sha, sha


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--pdf-check", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.replay.resolve()
    rows = read_csv(root / "replayed_table2.csv")
    if len(rows) != 210 or len({row["job_id"] for row in rows}) != 210:
        raise ValueError("Table 2 replay must contain 210 distinct jobs")
    targets = {}
    groups = defaultdict(list)
    max_score_error = 0.0
    max_point_error = 0.0
    for row in rows:
        path = root / row["system"] / row["model"] / row["condition"] / row["seed"]
        vectors_path = path / "predictions_test.npz"
        artifact = json.loads((path / "artifact_manifest.json").read_text())
        if sha(vectors_path) != artifact["vectors_sha256"]:
            raise ValueError(f"vector file changed: {vectors_path}")
        if sha(Path(row["source_checkpoint"])) != row["source_checkpoint_sha256"]:
            raise ValueError(f"checkpoint changed: {row['source_checkpoint']}")
        if sha(Path(row["source_data"])) != row["source_data_sha256"]:
            raise ValueError(f"dataset changed: {row['source_data']}")
        if sha(Path(row["source_diagnostic"])) != row["source_diagnostic_sha256"]:
            raise ValueError(f"archived point diagnostic changed: {row['source_diagnostic']}")
        if row["source_data"] not in targets:
            with np.load(row["source_data"], allow_pickle=False) as data:
                targets[row["source_data"]] = data["y_test"]
        truth = targets[row["source_data"]]
        checkpoint = torch.load(row["source_checkpoint"], map_location="cpu", weights_only=False)
        scale = np.asarray(checkpoint["target_standardizer"]["scale"], dtype=np.float64)
        with np.load(vectors_path, allow_pickle=False) as vectors:
            prediction = vectors["prediction"]
            point_saved = vectors["pointwise_nrmse"]
        if array_sha(prediction) != row["prediction_sha256"] or \
           array_sha(point_saved) != row["pointwise_sha256"]:
            raise ValueError(f"vector content hash changed: {vectors_path}")
        normalized = (np.asarray(prediction, dtype=np.float64) -
                      np.asarray(truth, dtype=np.float64)) / scale
        point = np.sqrt(np.mean(np.square(normalized), axis=1))
        score = float(np.sqrt(np.mean(np.square(normalized))))
        score_error = abs(score - float(row["replayed_nrmse"]))
        point_error = float(np.max(np.abs(point - point_saved)))
        max_score_error = max(max_score_error, score_error)
        max_point_error = max(max_point_error, point_error)
        groups[(row["model"], row["condition"], row["system"])].append(score)
    expected = {(row["model"], row["condition"], row["system"]): row
                for row in read_csv(args.pdf_check)}
    if len(groups) != 70 or set(groups) != set(expected):
        raise ValueError("Table 2 replay groups do not match the submitted matrix")
    cell_rows = []
    for key, values in sorted(groups.items()):
        if len(values) != 3:
            raise ValueError(f"missing Table 2 seed: {key}")
        mean = statistics.mean(values)
        sd = statistics.stdev(values)
        paper = expected[key]
        paper_mean = float(paper["pdf_mean_x1e3"])
        paper_sd = float(paper["pdf_sd_x1e3"])
        mean_match = abs(mean * 1e3 - paper_mean) <= 0.005 + 1e-9
        sd_match = abs(sd * 1e3 - paper_sd) <= 0.005 + 1e-9
        cell_rows.append({"model": key[0], "condition": key[1], "system": key[2],
                          "replayed_mean": mean, "replayed_sample_sd": sd,
                          "submitted_mean_x1e3": paper_mean,
                          "submitted_sample_sd_x1e3": paper_sd,
                          "mean_display_match": mean_match, "sd_display_match": sd_match})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cell_rows[0]))
        writer.writeheader(); writer.writerows(cell_rows)
    report = {"status": "PASS" if max_score_error <= 1e-10 and
              max_point_error <= 1e-6 and
              all(row["mean_display_match"] and row["sd_display_match"] for row in cell_rows)
              else "FAIL",
              "replayed_checkpoints": len(rows), "pdf_cells": len(cell_rows),
              "max_nrmse_abs_error_from_vectors": max_score_error,
              "max_pointwise_abs_error_from_vectors": max_point_error,
              "pdf_cells_matching_display": sum(row["mean_display_match"] and row["sd_display_match"]
                                                for row in cell_rows),
              "replay_protocol": "CUDA float32 matmul_precision=high",
              "original_source": "representation"}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

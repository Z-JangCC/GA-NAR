"""Validation-select archived-moment rank before reading Kuramoto test metrics."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.run_abok_q3_kuramoto_symmetric_calibration import sha


def run(root: Path, workspace: Path, output: Path, report_path: Path) -> dict:
    root, workspace, output, report_path = (p.resolve() for p in
                                             (root, workspace, output, report_path))
    torch.set_num_threads(1)
    config_path = root / "configs/abok_q3_kuramoto_rank_sensitivity_v1.json"
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_KURAMOTO_RANK_SENSITIVITY_V1" or
            config["candidate_ranks"] != [3, 8, 16] or
            config["train_seeds"] != [0, 1, 2] or
            config["test_used_for_selection"] or
            config["eligible_for_original_q3_table"]):
        raise ValueError("Rank sensitivity lock differs")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    geometry_root = root / "rebuttal_runs/ABOK_Q3_KURAMOTO_RANK_SENSITIVITY_V1/geometry"
    source_root = root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/kuramoto64/legacy_n"
    rank_root = root / "rebuttal_runs/ABOK_Q3_KURAMOTO_RANK_SENSITIVITY_V1"
    source_q3 = json.loads((root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json").read_text())
    labels = {row["seed"]: row for row in source_q3["records"]
              if row["system"] == "kuramoto64"}
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    system = make_system("kuramoto64")
    models = {}
    validation = []

    def evaluate(model: LayerwiseGANAR, split: str) -> tuple[float, float]:
        ids = raw[split].astype(int)
        x = ((raw["q"][ids] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
        y = ((raw["z"][ids] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
        with torch.no_grad():
            prediction = np.concatenate([
                model(torch.as_tensor(x[start:start + 256], dtype=torch.float64)).numpy()
                for start in range(0, len(x), 256)])
        mse = float(np.mean((prediction - y) ** 2))
        physical = prediction * raw["z_scale"] + raw["z_mean"]
        residual = statistics.mean(float(np.linalg.norm(
            system.residual(state, q)) / math.sqrt(system.state_dimension))
            for state, q in zip(physical, raw["q"][ids]))
        return mse, residual

    for rank in config["candidate_ranks"]:
        rank_geometry = geometry_path if rank == 3 else geometry_root / f"rank{rank}.json"
        projector = np.asarray(json.loads(rank_geometry.read_text())["projector"])
        for seed in config["train_seeds"]:
            folder = (source_root / str(seed) if rank == 3 else
                      rank_root / f"rank{rank}/kuramoto64/legacy_n/{seed}")
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            expected_protocol = (config["source_q3_protocol"] if rank == 3 else
                                 f"{config['protocol_id']}_RANK{rank}")
            if (metrics["protocol"] != expected_protocol or
                    metrics["seed"] != seed or metrics["variant"] != "legacy_n" or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["geometry_sha256"] != sha(rank_geometry) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"Rank source differs: {rank}/{seed}")
            model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                   gamma_init=-8.0, anchor_features=False)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            models[rank, seed] = (model, metrics, sha(checkpoint))
            val_mse, val_residual = evaluate(model, "val")
            validation.append({"rank": rank, "seed": seed,
                               "validation_mse": val_mse,
                               "validation_residual": val_residual})

    # Rank selection is completed before evaluating or reading any test score.
    val_by_rank = {rank: statistics.mean(row["validation_residual"]
                   for row in validation if row["rank"] == rank)
                   for rank in config["candidate_ranks"]}
    chosen_rank = min(config["candidate_ranks"], key=lambda rank: (val_by_rank[rank], rank))
    rows = []
    for rank in config["candidate_ranks"]:
        for seed in config["train_seeds"]:
            model, metrics, checkpoint_hash = models[rank, seed]
            mse, residual = evaluate(model, "test")
            if (not math.isclose(mse, metrics["standardized_test_mse"],
                                 rel_tol=1e-8, abs_tol=1e-10) or
                    not math.isclose(residual, metrics["physical_residual_mean"],
                                     rel_tol=1e-8, abs_tol=1e-10)):
                raise ValueError(f"Rank test replay differs: {rank}/{seed}")
            label = labels[seed]
            rows.append({"rank": rank, "seed": seed,
                         "validation_residual": next(row["validation_residual"]
                             for row in validation if row["rank"] == rank and
                             row["seed"] == seed),
                         "geometry_test_mse": mse,
                         "geometry_test_residual": residual,
                         "labels_test_mse": label["mse"],
                         "labels_test_residual": label["residual"],
                         "paired_mse_gain_pct": 100 * (1 - mse / label["mse"]),
                         "paired_residual_gain_pct": 100 * (
                             1 - residual / label["residual"]),
                         "checkpoint_sha256": checkpoint_hash})
    by_rank = []
    for rank in config["candidate_ranks"]:
        current = [row for row in rows if row["rank"] == rank]
        gains = [row["paired_residual_gain_pct"] for row in current]
        by_rank.append({"rank": rank,
                        "selected_by_validation": rank == chosen_rank,
                        "validation_residual_mean": val_by_rank[rank],
                        "geometry_test_residual_mean": statistics.mean(
                            row["geometry_test_residual"] for row in current),
                        "paired_residual_gain_pct_mean": statistics.mean(gains),
                        "paired_residual_gain_pct_sample_sd": statistics.stdev(gains),
                        "residual_seed_wins": sum(value > 0 for value in gains)})
    result = {"status": "PASS_KURAMOTO_RANK_THREE_CANDIDATES_NINE_STRICT_REPLAYS",
              "protocol_id": config["protocol_id"],
              "selected_rank": chosen_rank,
              "rank_selection_source": "original validation split only",
              "rows": rows, "by_rank": by_rank,
              "test_used_for_selection": False,
              "eligible_for_original_q3_table": False,
              "source_sha256": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "original_geometry": sha(geometry_path),
                                "code": sha(Path(__file__))}}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join([
        "# ABok Q3 Kuramoto: archived-moment projector rank", "",
        "The original 512-center moment is eigendecomposed once; ranks 3, 8 and 16",
        "use the same physical calls and the same three supervised splits.",
        "Each checkpoint is selected by original validation MSE. Across ranks,",
        "the lowest mean validation residual selects one rank before the test",
        "evaluation. All candidate test results are reported below.", "",
        "| Rank | Mean validation residual | Mean G test residual | Paired G residual gain % ± SD | Seed wins | Selected |",
        "|---:|---:|---:|---:|---:|---|",
        *["| " + " | ".join((str(row["rank"]),
            f"{row['validation_residual_mean']:.6g}",
            f"{row['geometry_test_residual_mean']:.6g}",
            f"{row['paired_residual_gain_pct_mean']:.2f}"
            f"±{row['paired_residual_gain_pct_sample_sd']:.2f}",
            str(row["residual_seed_wins"]),
            "yes" if row["selected_by_validation"] else "no")) + " |"
          for row in by_rank], "",
        "This is a rank sensitivity of the legacy correction, not the historical",
        "Q3 row. Its rank is selected from validation, and all nonselected",
        "candidate outcomes remain visible in the audit.", ""]))
    result["source_sha256"]["report"] = sha(report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "workspace", "out", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.out, args.report)
    print(json.dumps({"status": result["status"],
                      "selected_rank": result["selected_rank"],
                      "by_rank": result["by_rank"]}, indent=2))


if __name__ == "__main__":
    main()

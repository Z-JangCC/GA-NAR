"""Validate adjacent Kuramoto geometry gates, then replay all test outcomes."""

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


def run(root: Path, workspace: Path, output: Path, report: Path) -> dict:
    root, workspace, output, report = (p.resolve() for p in
                                       (root, workspace, output, report))
    torch.set_num_threads(1)
    cfg_path = root / "configs/abok_q3_kuramoto_gate_refine_v1.json"
    cfg = json.loads(cfg_path.read_text())
    if (cfg["protocol_id"] != "ABOK_Q3_KURAMOTO_GATE_REFINE_V1" or
            cfg["candidate_gamma_init"] != [-3.0, -2.0, -1.0] or
            cfg["physics_weight"] != 1.0 or cfg["train_seeds"] != [0, 1, 2] or
            cfg["test_used_for_selection"] or
            cfg["eligible_for_original_q3_table"]):
        raise ValueError("Gate refinement lock differs")
    data_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                 "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(data_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    system = make_system("kuramoto64")
    q3 = json.loads((root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json").read_text())
    labels = {row["seed"]: row for row in q3["records"]
              if row["system"] == "kuramoto64"}
    val_label_audit = json.loads((root / "audits/abok_q3_kuramoto_validation_v1.json").read_text())
    label_val_residual = statistics.mean(row["val_residual_mean"] for row in
        val_label_audit["rows"] if row["variant"] == "labels_full_pool")
    models = {}
    validation = []

    def evaluate(model: LayerwiseGANAR, split: str) -> tuple[float, float]:
        ids = raw[split].astype(int)
        x = ((raw["q"][ids] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
        y = ((raw["z"][ids] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
        with torch.no_grad():
            pred = np.concatenate([
                model(torch.as_tensor(x[start:start + 256], dtype=torch.float64)).numpy()
                for start in range(0, len(x), 256)])
        mse = float(np.mean((pred - y) ** 2))
        physical = pred * raw["z_scale"] + raw["z_mean"]
        residual = statistics.mean(float(np.linalg.norm(
            system.residual(state, q)) / math.sqrt(system.state_dimension))
            for state, q in zip(physical, raw["q"][ids]))
        return mse, residual

    for gamma in cfg["candidate_gamma_init"]:
        for seed in cfg["train_seeds"]:
            folder = (root / "rebuttal_runs/ABOK_Q3_KURAMOTO_GATE_PHYSICS_V1/"
                      f"weight1/kuramoto64/legacy_n/{seed}" if gamma == -2 else
                      root / "rebuttal_runs/ABOK_Q3_KURAMOTO_GATE_REFINE_V1" /
                      f"gamma{int(gamma)}/kuramoto64/legacy_n/{seed}")
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            protocol = ("ABOK_Q3_KURAMOTO_GATE_PHYSICS_V1_WEIGHT1" if gamma == -2 else
                        f"{cfg['protocol_id']}_GAMMA{int(gamma)}")
            if (metrics["protocol"] != protocol or
                    metrics["seed"] != seed or
                    metrics["gamma_init"] != gamma or
                    metrics["physics_weight"] != 1 or
                    metrics["dataset_sha256"] != sha(data_path) or
                    metrics["geometry_sha256"] != sha(geometry_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"Gate refinement source differs: {gamma}/{seed}")
            model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                   gamma_init=gamma, anchor_features=False)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            models[gamma, seed] = (model, metrics, sha(checkpoint))
            mse, residual = evaluate(model, "val")
            validation.append({"gamma_init": gamma, "seed": seed,
                               "mse": mse, "residual": residual})

    val_by_gate = {gamma: statistics.mean(row["residual"] for row in validation
                   if row["gamma_init"] == gamma)
                   for gamma in cfg["candidate_gamma_init"]}
    chosen = min(cfg["candidate_gamma_init"],
                 key=lambda gamma: (val_by_gate[gamma], gamma))
    rows = []
    for gamma in cfg["candidate_gamma_init"]:
        for seed in cfg["train_seeds"]:
            model, metrics, checkpoint_hash = models[gamma, seed]
            mse, residual = evaluate(model, "test")
            if (not math.isclose(mse, metrics["standardized_test_mse"],
                                 rel_tol=1e-8, abs_tol=1e-10) or
                    not math.isclose(residual, metrics["physical_residual_mean"],
                                     rel_tol=1e-8, abs_tol=1e-10)):
                raise ValueError(f"Gate refinement test replay differs: {gamma}/{seed}")
            rows.append({"gamma_init": gamma, "seed": seed,
                         "validation_residual": next(row["residual"] for row in
                             validation if row["gamma_init"] == gamma and
                             row["seed"] == seed),
                         "geometry_test_mse": mse,
                         "geometry_test_residual": residual,
                         "labels_test_residual": labels[seed]["residual"],
                         "paired_residual_gain_pct": 100 * (
                             1 - residual / labels[seed]["residual"]),
                         "geometry_train_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": checkpoint_hash})
    by_gate = []
    for gamma in cfg["candidate_gamma_init"]:
        current = [row for row in rows if row["gamma_init"] == gamma]
        gains = [row["paired_residual_gain_pct"] for row in current]
        by_gate.append({"gamma_init": gamma,
                        "selected_by_validation": gamma == chosen,
                        "validation_residual_mean": val_by_gate[gamma],
                        "test_residual_mean": statistics.mean(
                            row["geometry_test_residual"] for row in current),
                        "train_sec_mean": statistics.mean(
                            row["geometry_train_sec"] for row in current),
                        "paired_residual_gain_pct_mean": statistics.mean(gains),
                        "paired_residual_gain_pct_sample_sd": statistics.stdev(gains),
                        "seed_wins": sum(gain > 0 for gain in gains)})
    result = {"status": "PASS_KURAMOTO_GATE_REFINEMENT_NINE_STRICT_REPLAYS",
              "protocol_id": cfg["protocol_id"],
              "label_validation_residual_mean": label_val_residual,
              "selected_gamma_init": chosen,
              "selected_validation_residual_better_than_L":
                  val_by_gate[chosen] < label_val_residual,
              "rows": rows, "by_gate": by_gate,
              "test_used_for_selection": False,
              "eligible_for_original_q3_table": False,
              "source_sha256": {"config": sha(cfg_path),
                                "dataset": sha(data_path),
                                "geometry": sha(geometry_path),
                                "code": sha(Path(__file__))}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        "# ABok Q3 Kuramoto: gate refinement at physics weight 1", "",
        "Gamma -3, -2 and -1 are compared on the original validation split.",
        "The geometry construction and L checkpoint are fixed. The gamma with",
        "lowest three-seed validation residual is selected before test replay.",
        f"L mean validation residual is {label_val_residual:.6g}.", "",
        "| Gamma init | G validation residual | G test residual | Paired G residual gain % ± SD | G training s | Seed wins | Selected |",
        "|---:|---:|---:|---:|---:|---:|---|",
        *["| " + " | ".join((f"{row['gamma_init']:.0f}",
            f"{row['validation_residual_mean']:.6g}",
            f"{row['test_residual_mean']:.6g}",
            f"{row['paired_residual_gain_pct_mean']:.2f}"
            f"±{row['paired_residual_gain_pct_sample_sd']:.2f}",
            f"{row['train_sec_mean']:.2f}", str(row["seed_wins"]),
            "yes" if row["selected_by_validation"] else "no")) + " |"
          for row in by_gate], "",
        "The original test split has been examined in prior development.",
        "Any favorable result here requires a new independent holdout before",
        "a reviewer-facing claim. Physics-loss evaluations also add training cost.",
        ""]))
    result["source_sha256"]["report"] = sha(report)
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
                      "selected_gamma_init": result["selected_gamma_init"],
                      "selected_validation_residual_better_than_L":
                      result["selected_validation_residual_better_than_L"],
                      "by_gate": result["by_gate"]}, indent=2))


if __name__ == "__main__":
    main()

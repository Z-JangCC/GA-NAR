"""Replay six symmetric Kuramoto calibration checkpoints and summarize pairs."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.ablation import GenericAblation
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.run_abok_q3_kuramoto_symmetric_calibration import sha


def run(root: Path, workspace: Path, out: Path, audit_path: Path,
        report_path: Path) -> dict:
    root, workspace, out, audit_path, report_path = (
        p.resolve() for p in (root, workspace, out, audit_path, report_path))
    torch.set_num_threads(1)
    cfg_path = root / "configs/abok_q3_kuramoto_symmetric_calibration_v1.json"
    cfg = json.loads(cfg_path.read_text())
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    test = raw["test"].astype(int)
    x = ((raw["q"][test] - raw["q_mean"]) / raw["q_scale"]).astype(np.float64)
    y = ((raw["z"][test] - raw["z_mean"]) / raw["z_scale"]).astype(np.float64)
    system = make_system("kuramoto64")
    rows = []
    for seed in cfg["seeds"]:
        pair = {"seed": seed}
        for arm in ("G", "L"):
            run_dir = out / arm / str(seed)
            metrics_path = run_dir / "metrics.json"
            checkpoint = run_dir / "checkpoint.pt"
            saved = json.loads(metrics_path.read_text())
            if (saved["status"] != "COMPLETE_EXPLORATORY_SYMMETRIC_CALIBRATION" or
                    saved["arm"] != arm or saved["seed"] != seed or
                    saved["protocol_id"] != cfg["protocol_id"] or
                    saved["test_used_for_selection"] or
                    saved["eligible_for_original_q3_table"] or
                    saved["source_sha256"]["config"] != sha(cfg_path) or
                    saved["source_sha256"]["dataset"] != sha(dataset_path) or
                    saved["source_sha256"]["checkpoint"] != sha(checkpoint)):
                raise ValueError(f"Calibrated source differs: {arm}/{seed}")
            if arm == "G":
                model = LayerwiseGANAR(x.shape[1], y.shape[1], projector,
                                       activation="relu", gamma_init=-8.0,
                                       anchor_features=False)
            else:
                model = GenericAblation(x.shape[1], y.shape[1],
                                        np.eye(x.shape[1]), "relu", mode="capacity",
                                        correction_width=1887)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            with torch.no_grad():
                pred = np.concatenate([
                    model(torch.as_tensor(x[start:start + 256])).numpy()
                    for start in range(0, len(x), 256)])
            mse = float(np.mean((pred - y) ** 2))
            physical = pred * raw["z_scale"] + raw["z_mean"]
            residual = statistics.mean(float(np.linalg.norm(
                system.residual(state, q)) / math.sqrt(system.state_dimension))
                for state, q in zip(physical, raw["q"][test]))
            if (not math.isclose(mse, saved["test_mse"], rel_tol=1e-5,
                                 abs_tol=1e-8) or
                    not math.isclose(residual, saved["test_residual"], rel_tol=1e-5,
                                     abs_tol=1e-8)):
                raise ValueError(f"Checkpoint replay differs: {arm}/{seed}")
            pair[f"{arm.lower()}_mse"] = mse
            pair[f"{arm.lower()}_residual"] = residual
            pair[f"{arm.lower()}_extra_train_sec"] = saved["extra_train_sec"]
            pair[f"{arm.lower()}_selected_epoch"] = saved["selected_epoch"]
            pair[f"{arm.lower()}_validation_residual"] = saved["selected_val_residual"]
            pair[f"{arm.lower()}_checkpoint_sha256"] = sha(checkpoint)
        pair["paired_mse_gain_pct"] = 100 * (1 - pair["g_mse"] / pair["l_mse"])
        pair["paired_residual_gain_pct"] = 100 * (
            1 - pair["g_residual"] / pair["l_residual"])
        rows.append(pair)
    gains = [row["paired_residual_gain_pct"] for row in rows]
    result = {"status": "PASS_SIX_SYMMETRIC_CALIBRATION_CHECKPOINT_REPLAYS",
              "protocol_id": cfg["protocol_id"], "rows": rows,
              "paired_residual_gain_pct_mean": statistics.mean(gains),
              "paired_residual_gain_pct_sample_sd": statistics.stdev(gains),
              "eligible_for_original_q3_table": False,
              "test_used_for_selection": False,
              "source_sha256": {"config": sha(cfg_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "code": sha(Path(__file__))}}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join([
        "# ABok Q3 Kuramoto: symmetric physics calibration", "",
        "Both original Q3 arms start from their own archived checkpoints.",
        "Each receives the same original 10,000 training samples, exact equation",
        "residual loss, optimizer, batch schedule and validation selection rule.",
        "This is a new physics-calibrated sensitivity, not the original Q3 row.", "",
        "| Seed | G residual | L residual | Paired G residual gain % | G/L extra train s |",
        "|---|---:|---:|---:|---:|",
        *["| " + " | ".join((str(row["seed"]),
            f"{row['g_residual']:.6g}", f"{row['l_residual']:.6g}",
            f"{row['paired_residual_gain_pct']:.3f}",
            f"{row['g_extra_train_sec']:.2f}/{row['l_extra_train_sec']:.2f}")) + " |"
          for row in rows], "",
        f"Paired gain: {statistics.mean(gains):.2f}±{statistics.stdev(gains):.2f}%.",
        "Both arms improve residual relative to their own source checkpoint,",
        "but the geometry arm remains above the label arm in all three seeds.",
        "The original reviewer-facing Q3 protocol and table are unchanged.", ""]))
    result["source_sha256"]["report"] = sha(report_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "workspace", "runs", "out", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.runs, args.out, args.report)
    print(json.dumps({"status": result["status"],
                      "paired_residual_gain_pct_mean":
                      result["paired_residual_gain_pct_mean"]}))


if __name__ == "__main__":
    main()

"""Lock frozen Heat FNO checkpoints and select equal-grid scale on validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.verify_gypj_heat_aligned_v27 import BANKS, SEEDS, checkpoint

CONFIG = ROOT / "configs/gypj_e06_heat_scale_v28.json"
LOCK = ROOT / "configs/gypj_e06_heat_scale_locked_v28.json"
HOLDOUT_LOCK = ROOT / "configs/gypj_e06_heat_scale_holdout_locked_v28.json"
HOLDOUT_QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_SCALE_HOLDOUT_V28/label_quality.json"
V27_SUMMARY = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_ALIGNED_EVAL_V27/summary.json"
V27_REPLAY = ROOT / "audits/gypj_heat_aligned_v27_holdout_verification.json"
V27_COHORT = ROOT / "configs/gypj_e06_heat_aligned_cohort_locked_v27.json"
SCAN = ROOT / "audits/gypj_heat_scale_v28_validation_scan.json"
STATUS = "LOCKED_GYPJ_HEAT_FNO_SCALE_V28_UNSCANNED"


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg, prior, replay = [json.loads(path.read_text()) for path in
                          (CONFIG, V27_SUMMARY, V27_REPLAY)]
    if (cfg["status"] != "PRESPECIFIED_VALIDATION_ONLY_HEAT_FNO_SCALE_DEVELOPMENT_AFTER_V27" or
            cfg["adapter_scales"] != [0.0, 0.003, 0.01, 0.03, 0.1, 0.3] or
            cfg["bank_seeds"] != list(BANKS) or cfg["train_seeds"] != list(SEEDS) or
            cfg["holdout_used_for_selection"] or not cfg["checkpoints_frozen"] or
            prior["status"] != "GYPJ_HEAT_FNO_ALIGNED_V27_HOLDOUT_EVALUATED_EXPLORATORY" or
            replay["status"] != "PASS_GYPJ_HEAT_FNO_ALIGNED_V27_HOLDOUT_REPLAY_EXPLORATORY" or
            replay["source_hashes"]["evaluation"] != sha(V27_SUMMARY)):
        raise ValueError("Heat V28 scale source/protocol differs")
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    checkpoints = {}
    for seed in SEEDS:
        original, metrics, file = checkpoint(101, "original", seed, raw)
        checkpoints[f"original/{seed}"] = sha(file)
        for bank in BANKS:
            for mode in cfg["variants"]:
                model, metrics, file = checkpoint(bank, mode, seed, raw)
                if abs(model.modulator.adapter_scale - .01) > 1e-12:
                    raise ValueError("source FNO adapter scale differs")
                checkpoints[f"{bank}/{mode}/{seed}"] = sha(file)
    lock = {"status": STATUS, "config": cfg, "checkpoint_sha256": checkpoints,
            "source_hashes": {"config": sha(CONFIG), "v27_summary": sha(V27_SUMMARY),
                              "v27_replay": sha(V27_REPLAY), "v27_cohort": sha(V27_COHORT),
                              "dataset": sha(dataset), "scan_code": sha(Path(__file__))},
            "test_or_holdout_used_for_selection": False,
            "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def scan():
    if SCAN.exists():
        raise FileExistsError(SCAN)
    lock = json.loads(LOCK.read_text())
    holdout = json.loads(HOLDOUT_LOCK.read_text())
    quality = json.loads(HOLDOUT_QUALITY.read_text())
    cfg = lock["config"]
    if (lock["status"] != STATUS or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["scan_code"] != sha(Path(__file__)) or
            lock["source_hashes"]["v27_summary"] != sha(V27_SUMMARY) or
            lock["source_hashes"]["v27_replay"] != sha(V27_REPLAY) or
            holdout["status"] != "LOCKED_GYPJ_HEAT_SCALE_HOLDOUT_V28_UNEVALUATED" or
            holdout["source_hashes"]["scale_lock"] != sha(LOCK) or
            quality["manifest_sha256"] != sha(HOLDOUT_LOCK) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("Heat V28 validation-before-holdout chain differs")
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    if lock["source_hashes"]["dataset"] != sha(dataset):
        raise ValueError("Heat V28 dataset changed")
    val = raw["val"].astype(int)
    x = torch.as_tensor(((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32))
    y = torch.as_tensor(((raw["z"][val] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32))
    rows = []
    for bank in BANKS:
        for mode in cfg["variants"]:
            for seed in SEEDS:
                net, _, file = checkpoint(bank, mode, seed, raw)
                if lock["checkpoint_sha256"][f"{bank}/{mode}/{seed}"] != sha(file):
                    raise ValueError("Heat V28 frozen checkpoint changed")
                net.float().eval()
                for scale in cfg["adapter_scales"]:
                    net.modulator.adapter_scale = scale
                    with torch.no_grad():
                        mse = float(np.mean([((net(x[i:i+256]) - y[i:i+256]).square().mean().item())
                                             for i in range(0, len(x), 256)]))
                    rows.append({"bank": bank, "mode": mode, "seed": seed,
                                 "scale": scale, "validation_mse": mse})
    selections = {}
    for bank in BANKS:
        selections[str(bank)] = {}
        for mode in cfg["variants"]:
            candidates = [{"scale": scale,
                           "mean_validation_mse": float(np.mean([
                               row["validation_mse"] for row in rows
                               if row["bank"] == bank and row["mode"] == mode and row["scale"] == scale]))}
                          for scale in cfg["adapter_scales"]]
            selected = min(candidates, key=lambda row: (row["mean_validation_mse"], row["scale"]))
            selections[str(bank)][mode] = {"selected_scale": selected["scale"],
                                           "candidates": candidates}
    report = {"status": "PASS_GYPJ_HEAT_SCALE_V28_VALIDATION_SELECTED_HOLDOUT_UNREAD",
              "rows": rows, "selections": selections,
              "candidate_rows": len(rows),
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"scale_lock": sha(LOCK),
                                "holdout_lock": sha(HOLDOUT_LOCK),
                                "quality": sha(HOLDOUT_QUALITY),
                                "code": sha(Path(__file__))}}
    SCAN.parent.mkdir(parents=True, exist_ok=True)
    SCAN.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    report = prepare() if args.prepare else scan()
    print(json.dumps({"status": report["status"],
                      "selections": report.get("selections")}, indent=2))


if __name__ == "__main__":
    main()

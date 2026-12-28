"""Audit bounded-pi learning, uniform-target behavior, and V50 failure."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal import run_gypj_kuramoto_bounded_pi_v51 as experiment

REPLAY = ROOT / "audits/gypj_kuramoto_bounded_pi_v51_replay.json"
V50 = ROOT / "configs/gypj_kuramoto_calibrated_pi_locked_v50.json"


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    replay = json.loads(REPLAY.read_text())
    lock = json.loads(experiment.LOCK.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (replay["status"] != "PASS_GYPJ_KURAMOTO_RANK1_V51_INDEPENDENT_REPLAY" or
            replay["physical_win_counts"]["physical_projector_uniform_pi"]["mse"] != 0 or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["wrapper"] != sha(ROOT / "rebuttal/operator_backbone_ganar_bounded_pi.py")):
        raise ValueError("V51 bounded-pi result differs")
    torch.set_num_threads(8)
    rows = []
    for mode in experiment.VARIANTS:
        for seed in (0, 1, 2):
            net, metrics, checkpoint = experiment.checkpoint(mode, seed, raw)
            ids, centers, rho, target_pi, _ = experiment.variant_arrays(mode, seed)
            xc = torch.as_tensor(((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float64))
            with torch.no_grad():
                _, aux = net(xc, return_aux=True)
                prediction = aux["pi"][:, 0].cpu().numpy()
                gain = (1 + .75 * net.modulator.pi_gain_raw.tanh()).cpu().numpy()
                bias = (.5 * net.modulator.pi_bias_raw.tanh()).cpu().numpy()
            rows.append({"mode": mode, "seed": seed,
                         "best_epoch": metrics["best_epoch"],
                         "target_pi_mean": float(target_pi[:, 0].mean()),
                         "target_pi_sd": float(target_pi[:, 0].std(ddof=1)),
                         "predicted_pi_mean": float(prediction.mean()),
                         "predicted_pi_sd": float(prediction.std(ddof=1)),
                         "mapped_gain_by_layer": gain.tolist(),
                         "mapped_bias_by_layer": bias.tolist(),
                         "checkpoint_sha256": sha(checkpoint)})
    uniform = [row for row in rows if row["mode"] == "physical_projector_uniform_pi"]
    if (not all(row["target_pi_sd"] == 0 for row in uniform) or
            not all(row["predicted_pi_sd"] > 0 for row in uniform)):
        raise ValueError("uniform-target arm behavior differs")
    v50_metrics = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_CALIBRATED_PI_V50/physical/1/metrics.json"
    v50_checkpoint = v50_metrics.with_name("checkpoint.pt")
    if v50_metrics.exists() or v50_checkpoint.exists():
        raise ValueError("V50 failed physical seed 1 unexpectedly has a completed artifact")
    result = {"status": "PASS_GYPJ_KURAMOTO_V51_BOUNDED_MAP_NEGATIVE_AND_V50_FAILURE_AUDIT",
              "rows": rows,
              "v50_unbounded_physical_seed1_training_completed": False,
              "v50_failure_reason": "Nonfinite loss during unbounded mapping training; no final checkpoint or holdout outcome",
              "v51_physical_mse_wins_vs_uniform_target": 0,
              "v51_physical_mean_mse_minus_uniform_target":
                  replay["means"]["physical"]["mse"] -
                  replay["means"]["physical_projector_uniform_pi"]["mse"],
              "uniform_target_not_fixed_inference_pi": True,
              "source_hashes": {"v50_lock": sha(V50), "v51_lock": sha(experiment.LOCK),
                                "v51_replay": sha(REPLAY), "dataset": sha(dataset),
                                "auditor": sha(Path(__file__))},
              "test_or_holdout_used_for_mechanism_fit": False,
              "submitted_final_method_supported": False,
              "claim_boundary": "A bounded learned pi mapping avoids V50 nonfinite loss but does not beat the equal-capacity uniform-target arm. That arm supervises pi to 0.5; its learned inference pi is still input-dependent."
              }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.out.resolve())
    print(json.dumps({k: result[k] for k in
                      ("status", "v50_unbounded_physical_seed1_training_completed",
                       "v51_physical_mse_wins_vs_uniform_target",
                       "uniform_target_not_fixed_inference_pi")}, indent=2))


if __name__ == "__main__": main()

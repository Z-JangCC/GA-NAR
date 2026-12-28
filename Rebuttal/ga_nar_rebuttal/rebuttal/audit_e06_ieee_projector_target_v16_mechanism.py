"""Train-center/validation diagnostics for the projector-target factorial."""
from __future__ import annotations
import argparse
import json
import math
import statistics
from pathlib import Path
import numpy as np
import torch
from rebuttal.evaluate_e06_ieee_projector_target_v16 import MODES, source, model
from rebuttal.run_e06_ieee_projector_target_factorial_v16 import TARGETS
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays

V16_SUMMARY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_PROJECTOR_TARGET_EVAL_V16/summary.json"
V16_VERIFIER = ROOT / "audits/gypj_e06_ieee_projector_target_v16_holdout_verification.json"

def audit(output):
    summary = json.loads(V16_SUMMARY.read_text())
    verifier = json.loads(V16_VERIFIER.read_text())
    if (summary["status"] != "E06_IEEE_PROJECTOR_TARGET_V16_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_PROJECTOR_TARGET_V16_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(V16_SUMMARY)):
        raise ValueError("V16 result/verifier differs")
    raw, centers, physical_rho, physical_pi, projector, _, _, _ = system_arrays("ieee118_acpf")
    x_centers = ((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    validation = raw["val"].astype(int)[:256]
    x_val = ((raw["q"][validation] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    x_centers_t = torch.as_tensor(x_centers)
    x_val_t = torch.as_tensor(x_val)
    rows = []
    for seed in (0, 1, 2):
        with np.load(TARGETS / str(seed) / "targets.npz", allow_pickle=False) as saved:
            random_rho, random_pi = saved["rho"], saved["pi"]
        for mode in MODES[1:]:
            target_rho, target_pi = ((physical_rho, physical_pi)
                                     if mode.endswith("physical_targets") else
                                     (random_rho, random_pi))
            manifest, folder = source(mode, seed)
            checkpoint = folder / "checkpoint.pt"
            model_instance = model(mode, seed, raw, projector)
            model_instance.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                                 weights_only=False)["state_dict"], strict=True)
            model_instance.float().eval()
            rho_chunks, pi_chunks = [], []
            with torch.no_grad():
                for chunk in torch.split(x_centers_t, 256):
                    _, aux = model_instance(chunk, return_aux=True)
                    rho_chunks.append(aux["rho"].numpy())
                    pi_chunks.append(aux["pi"].numpy())
                enhanced = model_instance(x_val_t)
                baseline = model_instance.backbone(x_val_t)
            predicted_rho = np.concatenate(rho_chunks)
            predicted_pi = np.concatenate(pi_chunks)
            delta = enhanced - baseline
            relative_delta = float(delta.square().mean().sqrt() /
                                   (baseline.square().mean().sqrt() + 1e-12))
            rho_mse = float(np.mean((predicted_rho - target_rho) ** 2))
            pi_hellinger = float(.5 * np.mean(np.sum((np.sqrt(np.clip(predicted_pi, 0, 1)) -
                                                      np.sqrt(np.clip(target_pi, 0, 1))) ** 2, axis=1)))
            rows.append({"seed": seed, "mode": mode,
                         "target_rho_mean": float(np.mean(target_rho)),
                         "target_rho_sample_sd": float(np.std(target_rho, ddof=1)),
                         "predicted_rho_mean": float(np.mean(predicted_rho)),
                         "train_center_rho_mse": rho_mse,
                         "target_pi_dominant_mean": float(np.mean(target_pi[:, 0])),
                         "target_pi_dominant_sample_sd": float(np.std(target_pi[:, 0], ddof=1)),
                         "predicted_pi_dominant_mean": float(np.mean(predicted_pi[:, 0])),
                         "train_center_pi_hellinger": pi_hellinger,
                         "validation_relative_output_delta_rms": relative_delta,
                         "layer_gates_tanh": model_instance.modulator.gates.detach().tanh().numpy().tolist(),
                         "checkpoint_sha256": sha(checkpoint)})
    report = {"status": "PASS_E06_IEEE_V16_TRAIN_CENTER_VALIDATION_MECHANISM_AUDIT",
              "jobs": len(rows), "rows": rows,
              "test_or_holdout_used_for_selection": False,
              "note": "Target statistics and fit use train centers; output modulation uses original validation inputs. V16 holdout hashes are binding only, not used for diagnostics.",
              "source_hashes": {"evaluation": sha(V16_SUMMARY),
                                "verifier": sha(V16_VERIFIER),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.out.resolve())
    print(json.dumps({"status": report["status"], "jobs": report["jobs"]}, indent=2))

if __name__ == "__main__":
    main()

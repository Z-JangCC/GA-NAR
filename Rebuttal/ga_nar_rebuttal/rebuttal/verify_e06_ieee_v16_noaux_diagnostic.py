"""Replay saved V4 no-aux controls on the V16 holdout, labeled post hoc."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from ganar.systems import make_system
from rebuttal.evaluate_e06_ieee_v16_noaux_diagnostic import (
    LABELS, MANIFEST, MODES, TRAINING, V16_EVALUATION)
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, system_arrays

EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_V16_NOAUX_DIAGNOSTIC"

def verify(output):
    summary_file = EVALUATION / "summary.json"
    summary = json.loads(summary_file.read_text())
    if (summary["status"] != "E06_IEEE_V16_NOAUX_POSTHOC_DIAGNOSTIC" or
            summary["source_hashes"]["v4_manifest"] != sha(MANIFEST) or
            summary["source_hashes"]["v16_evaluation"] != sha(V16_EVALUATION) or
            summary["source_hashes"]["labels"] != sha(LABELS) or
            not summary["posthoc_after_v16_outcome"]):
        raise ValueError("posthoc no-aux summary differs")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    physical = make_system("ieee118_acpf")
    rows = []
    for seed in (0, 1, 2):
        for mode in MODES:
            folder = TRAINING / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            expected, = (row for row in summary["rows"] if row["mode"] == mode and row["seed"] == seed)
            vectors = EVALUATION / mode / str(seed) / "vectors.npz"
            if (metrics["manifest_sha256"] != sha(MANIFEST) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    expected["checkpoint_sha256"] != sha(checkpoint) or
                    expected["vectors_sha256"] != sha(vectors)):
                raise ValueError(f"posthoc checkpoint changed: {mode}/{seed}")
            with np.load(vectors, allow_pickle=False) as saved:
                prediction = saved["prediction_std"]
                state = saved["physical_prediction"]
                residual = saved["residual_per_sample"]
            model = make_network("ieee118_acpf", "physics" if mode == MODES[0] else "generic",
                                 seed, raw, projector)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            spots = [0, len(q) // 2, len(q) - 1]
            with torch.no_grad():
                replay = model(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
            pred_error = float(np.max(np.abs(replay - prediction[spots])))
            res_error = max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                      math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)
            mse, res_mean = float(np.mean((prediction - target) ** 2)), float(residual.mean())
            if (pred_error > 2e-8 or res_error > 1e-10 or
                    abs(mse - expected["standardized_mse"]) > 1e-12 or
                    abs(res_mean - expected["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"posthoc replay differs: {mode}/{seed}")
            rows.append({"mode": mode, "seed": seed, "prediction_spot_max_abs_error": pred_error})
    report = {"status": "PASS_E06_IEEE_V16_NOAUX_POSTHOC_REPLAY",
              "jobs": len(rows), "holdout_count": len(q),
              "max_prediction_spot_abs_error": max(row["prediction_spot_max_abs_error"] for row in rows),
              "posthoc_after_v16_outcome": True,
              "source_hashes": {"evaluation": sha(summary_file), "labels": sha(LABELS),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "jobs", "max_prediction_spot_abs_error")}, indent=2))

if __name__ == "__main__":
    main()

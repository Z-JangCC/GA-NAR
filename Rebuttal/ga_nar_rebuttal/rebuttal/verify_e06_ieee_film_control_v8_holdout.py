"""Independently replay original, GA-NAR and FiLM V8 predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.evaluate_e06_ieee_film_control_v8 import (
    LABELS, QUALITY, VARIANTS, VALIDATION, check_locks, network, source)
from rebuttal.run_e06_ieee_film_control_v8 import MANIFEST, ROOT
from rebuttal.run_e06_joint_operator import sha


EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FILM_EVAL_V8"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_film_holdout_locked_v8.json"


def verify(output: Path, table: Path):
    raw, projector, validation = check_locks()
    summary_path = EVALUATION / "summary.json"; summary = json.loads(summary_path.read_text())
    if (summary["status"] != "E06_IEEE_FILM_V8_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["manifest"] != sha(MANIFEST) or
            summary["source_hashes"]["holdout"] != sha(HOLDOUT) or
            summary["source_hashes"]["labels"] != sha(LABELS) or
            summary["source_hashes"]["validation"] != sha(VALIDATION) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("FiLM summary differs")
    with np.load(LABELS, allow_pickle=False) as saved: q, z = saved["q"], saved["z"]
    retained, removed = raw["retained_output_indices"].astype(int), raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]; x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]; physical = make_system("ieee118_acpf")
    rows = []
    for variant in VARIANTS:
        for seed in (0, 1, 2):
            manifest, folder = source(variant, seed); checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            expected, = (row for row in summary["rows"] if row["variant"] == variant and row["seed"] == seed)
            if metrics["manifest_sha256"] != sha(manifest) or metrics["checkpoint_sha256"] != sha(checkpoint) or expected["checkpoint_sha256"] != sha(checkpoint) or metrics["test_or_holdout_used_for_selection"]:
                raise ValueError(f"FiLM checkpoint changed: {variant}/{seed}")
            model = network(variant, seed, raw, projector); model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True); model.double().eval()
            vectors = EVALUATION / variant / str(seed) / "vectors.npz"
            if expected["vectors_sha256"] != sha(vectors): raise ValueError(f"FiLM vectors changed: {variant}/{seed}")
            with np.load(vectors, allow_pickle=False) as saved: prediction, state, residual = saved["prediction_std"], saved["physical_prediction"], saved["residual_per_sample"]
            if prediction.shape != target.shape or state.shape != z.shape or residual.shape != (len(q),): raise ValueError("FiLM vector shape mismatch")
            spots = [0, len(q)//2, len(q)-1]
            with torch.no_grad(): replay = model(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
            pred_error = float(np.max(np.abs(replay - prediction[spots])))
            transform_error = float(np.max(np.abs(state[:, retained] - (prediction * raw["z_scale"] + raw["z_mean"]))))
            fixed_error = float(np.max(np.abs(state[:, removed] - fixed)))
            residual_error = max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) / math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)
            mse, residual_mean = float(np.mean((prediction - target)**2)), float(residual.mean())
            if pred_error > 2e-8 or transform_error > 1e-10 or fixed_error > 1e-10 or residual_error > 1e-10 or abs(mse-expected["standardized_mse"])>1e-12 or abs(residual_mean-expected["physical_residual_mean"])>1e-12: raise ValueError(f"FiLM replay failed: {variant}/{seed}")
            rows.append({"variant":variant,"seed":seed,"standardized_mse":mse,"physical_residual_mean":residual_mean,"trainable_parameters":expected["trainable_parameters"],"checkpoint_sha256":sha(checkpoint),"vectors_sha256":sha(vectors),"prediction_spot_max_abs_error":pred_error,"residual_spot_max_abs_error":residual_error})
    if len(rows)!=9: raise ValueError("incomplete FiLM matrix")
    columns=("variant","seed","standardized_mse","physical_residual_mean","trainable_parameters","checkpoint_sha256","vectors_sha256")
    table.parent.mkdir(parents=True,exist_ok=True)
    with table.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader(); writer.writerows({key:row[key] for key in columns} for row in rows)
    report={"status":"PASS_E06_IEEE_FILM_V8_HOLDOUT_REPLAY","jobs":len(rows),"holdout_count":len(q),"max_prediction_spot_abs_error":max(row["prediction_spot_max_abs_error"] for row in rows),"max_residual_spot_abs_error":max(row["residual_spot_max_abs_error"] for row in rows),"test_or_holdout_used_for_selection":False,"source_hashes":{"manifest":sha(MANIFEST),"validation":sha(VALIDATION),"evaluation":sha(summary_path),"labels":sha(LABELS),"table":sha(table),"verifier":sha(Path(__file__))}}
    output.parent.mkdir(parents=True,exist_ok=True); output.write_text(json.dumps(report,indent=2)+"\n"); return report


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--out",type=Path,required=True); parser.add_argument("--table",type=Path,required=True); parser.add_argument("--evaluation",type=Path,default=EVALUATION); args=parser.parse_args(); report=verify(args.out.resolve(),args.table.resolve()); print(json.dumps({"status":report["status"],"jobs":report["jobs"],"max_prediction_spot_abs_error":report["max_prediction_spot_abs_error"]},indent=2))


if __name__ == "__main__": main()

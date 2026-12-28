"""Summarize matched Heat backbone validation and fresh confirmations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


SETTINGS=(
    ("ReLU", "relu", "LRKZ_HEAT_GAIN_NORM_VALIDATION_V2", .15, (0,1,2)),
    ("ReLU scale pilot", "relu", "LRKZ_HEAT_BACKBONE_relu_VALIDATION_V4", .05, (0,)),
    ("SiLU", "silu", "LRKZ_HEAT_BACKBONE_silu_VALIDATION_V4", .05, (0,1,2)),
    ("GELU", "gelu", "LRKZ_HEAT_BACKBONE_gelu_VALIDATION_V4", .05, (0,1,2)),
    ("Softplus pilot", "softplus", "LRKZ_HEAT_BACKBONE_softplus_VALIDATION_V4", .05, (0,)),
    ("SwiGLU", "swiglu", "LRKZ_HEAT_SWIGLU_GAIN_NORM_VALIDATION_V4", .05, (0,1,2)),
)


def aggregate(values):
    x=np.asarray(values,dtype=float)
    return {"mean":float(x.mean()),
            "sample_sd":float(x.std(ddof=1)) if len(x)>1 else None,
            "by_seed":x.tolist()}


def build(root,out):
    runs=root/"Rebuttal/ga_nar_rebuttal/rebuttal_runs"
    rows=[]
    for label,activation,dirname,scale,seeds in SETTINGS:
        folder=runs/dirname/"nonlinear_heat_fem"/activation
        physical=[];control=[]
        for seed in seeds:
            pair=[]
            for variant in ("physical","prediction_only"):
                metric=json.loads((folder/variant/str(seed)/"metrics.json").read_text())
                if (metric["activation"]!=activation or metric["seed"]!=seed or
                        metric["variant"]!=variant or metric.get("modulation_scale",.15)!=scale or
                        metric.get("solution_label_count",10000)!=10000 or
                        metric["aux_loss_mode"]!="variance_normalized" or
                        not metric["learnable_layer_gain"] or "test_mse" in metric):
                    raise ValueError(f"Heat backbone validation mismatch: {dirname}/{seed}/{variant}")
                pair.append(metric)
            if pair[0]["source_sha256"]!=pair[1]["source_sha256"] or pair[0]["projector_sha256"]!=pair[1]["projector_sha256"]:
                raise ValueError("Heat backbone pair sources differ")
            physical.append(pair[0]["val_mse"]);control.append(pair[1]["val_mse"])
        p,c=aggregate(physical),aggregate(control)
        rows.append({"label":label,"activation":activation,"scale":scale,
                     "validation_physical_mse":p,"validation_prediction_only_mse":c,
                     "paired_wins":int(np.sum(np.asarray(physical)<np.asarray(control))),
                     "relative_reduction_pct":100*(1-p["mean"]/c["mean"]),
                     "seeds":list(seeds)})
    fresh={}
    for label,relative in (("ReLU","lrkz_matched_supervision_fresh_v3/nonlinear_heat_fem"),
                           ("SiLU","lrkz_heat_silu_fresh_v4/nonlinear_heat_fem")):
        record=json.loads((root/"Rebuttal/ga_nar_rebuttal/outputs"/relative/"results.json").read_text())
        p=np.asarray([next(r for r in record["rows"] if r["variant"]=="physical" and r["seed"]==s)["mse"] for s in (0,1,2)])
        c=np.asarray([next(r for r in record["rows"] if r["variant"]=="prediction_only" and r["seed"]==s)["mse"] for s in (0,1,2)])
        fresh[label]={"physical_mse":aggregate(p),"prediction_only_mse":aggregate(c),
                      "paired_wins":int(np.sum(p<c)),
                      "relative_reduction_pct":float(100*(1-p.mean()/c.mean())),
                      "fresh_seed":record["fresh_seed"]}
    result={"protocol":"LRKZ_HEAT_BACKBONE_SELECTION_V4",
            "validation_settings":rows,"fresh_confirmations":fresh,
            "conclusion":"ReLU is best for matched physical-supervision benefit among validated choices; SwiGLU has lower absolute prediction error but physical supervision loses on validation."}
    lines=["# Heat FEM: Backbone Selection for Matched Local Supervision", "",
           "Every physical/prediction-only pair uses the same Heat solution labels, seed-matched frozen backbone, physical projector, active four-gate path, 200-epoch budget, and variance-normalized physical auxiliary loss only in the physical arm. Validation settings include two distinct gate scales for ReLU; pilot rows have one seed and were not promoted to test.",
           "", "| Backbone | Gate scale | Physical validation MSE | Prediction-only validation MSE | Physical wins | Relative reduction |",
           "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['label']} | {row['scale']:.2f} | "
                     f"{row['validation_physical_mse']['mean']:.6e} | "
                     f"{row['validation_prediction_only_mse']['mean']:.6e} | "
                     f"{row['paired_wins']}/{len(row['seeds'])} | "
                     f"{row['relative_reduction_pct']:.2f}% |")
    lines += ["", "## Fresh Original-Distribution Test", "",
              "| Backbone | Physical test MSE | Prediction-only test MSE | Physical wins | Relative reduction |",
              "|---|---:|---:|---:|---:|"]
    for label,row in fresh.items():
        lines.append(f"| {label} | {row['physical_mse']['mean']:.6e} | "
                     f"{row['prediction_only_mse']['mean']:.6e} | "
                     f"{row['paired_wins']}/3 | {row['relative_reduction_pct']:.2f}% |")
    lines += ["", "SwiGLU has the lowest absolute validation MSE but physical supervision loses 0/3 matched seeds; it was not selected for a fresh test. SiLU provides a positive fresh paired comparison, but both its absolute physical MSE and relative supervision gain are worse than ReLU. Thus the preferred backbone for this specific attribution experiment is ReLU. The improvement is still small because local response variation under the original Heat forcing is small; choosing a different backbone did not produce a larger effect. No manuscript file was changed."]
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=build(a.root.resolve(),a.out.resolve())
    print(result["protocol"],len(result["validation_settings"]))


if __name__=="__main__":main()

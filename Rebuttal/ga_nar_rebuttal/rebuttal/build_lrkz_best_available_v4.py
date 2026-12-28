"""Consolidate the strongest validated matched comparisons without mixing arms."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SOURCES={
    "IEEE-118":("lrkz_ieee_low_label_fresh_v4/ieee118_acpf",
                "lrkz_ieee_low_label_fresh_v4.json","ReLU; 256 matched correction labels"),
    "Kuramoto-64":("lrkz_kuramoto_smooth_fresh_v4/kuramoto64",
                    "lrkz_kuramoto_smooth_fresh_v4.json","SiLU; original solution-label budget"),
    "Heat FEM":("lrkz_matched_supervision_fresh_v3/nonlinear_heat_fem",
                 "lrkz_matched_supervision_fresh_v3.json","ReLU; original solution-label budget"),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    x=np.asarray(values,dtype=float)
    return {"mean":float(x.mean()),"sample_sd":float(x.std(ddof=1)),
            "by_seed":x.tolist()}


def build(root,out):
    base=root/"Rebuttal/ga_nar_rebuttal"
    summary={"protocol":"LRKZ_BEST_AVAILABLE_FOUR_SYSTEM_V4",
             "scope":"system-specific validation-selected matched comparisons",
             "systems":{}}
    lines=["# Best Available Matched Physical-Supervision Comparisons", "",
           "Each physical/prediction-only pair shares its system's projector, active four-gate architecture, frozen initial predictor, identical solution-state labels, optimizer budget, and fresh test inputs. Only the physical arm uses training-side rho/pi targets. Configurations differ across systems and cannot be interpreted as a single universal hyperparameter protocol.",
           "", "| System / setting | Physical MSE, mean +/- SD | Prediction-only MSE, mean +/- SD | MSE reduction | Paired wins | Equation residual RMS, physical / prediction-only |",
           "|---|---:|---:|---:|---:|---:|"]
    for name,(relative,config_name,note) in SOURCES.items():
        folder=base/"outputs"/relative
        record=json.loads((folder/"results.json").read_text())
        config_path=base/"configs"/config_name
        config=json.loads(config_path.read_text())
        if (record["sources"]["config"]!=sha(config_path) or
                record["sources"]["vectors"]!=sha(folder/"vectors.npz") or
                record["physical_mse_seed_wins"]!=3):
            raise ValueError(f"incomplete paired result: {name}")
        system=record["system"]
        setting=config["systems"][system]
        seeds=setting["model_seeds"]
        arms={}
        residual={}
        for variant in ("physical","prediction_only"):
            rows=[next(row for row in record["rows"] if row["variant"]==variant
                       and row["seed"]==seed) for seed in seeds]
            arms[variant]=stats([row["mse"] for row in rows])
            residual[variant]=stats([row["equation_residual_rms"] for row in rows])
        delta=stats(np.asarray(arms["physical"]["by_seed"])-
                    np.asarray(arms["prediction_only"]["by_seed"]))
        if not np.allclose(delta["by_seed"],record["paired_mse_delta"],
                           rtol=1e-10,atol=1e-12):
            raise ValueError(f"paired delta mismatch: {name}")
        reduction=100*(1-arms["physical"]["mean"]/
                        arms["prediction_only"]["mean"])
        summary["systems"][name]={"setting":note,"physical_mse":arms["physical"],
                                  "prediction_only_mse":arms["prediction_only"],
                                  "paired_delta":delta,"mse_reduction_pct":reduction,
                                  "wins":3,"residual":residual,
                                  "sources":{"config":sha(config_path),
                                             "results":sha(folder/"results.json"),
                                             "vectors":sha(folder/"vectors.npz")}}
        lines.append(f"| {name} ({note}) | "
                     f"{arms['physical']['mean']:.5e} +/- {arms['physical']['sample_sd']:.5e} | "
                     f"{arms['prediction_only']['mean']:.5e} +/- "
                     f"{arms['prediction_only']['sample_sd']:.5e} | "
                     f"{reduction:.2f}% | 3/3 | "
                     f"{residual['physical']['mean']:.5e} / "
                     f"{residual['prediction_only']['mean']:.5e} |")
    prior=json.loads((base/"outputs/lrkz_four_system_matched_supervision_v3/summary.json").read_text())
    implicit=prior["systems"]["controlled_implicit"]
    if (implicit["wins"]!=3 or
            any(bank["physical_vs_shuffled_wins"]!=3 for bank in implicit["banks"])):
        raise ValueError("implicit active-head confirmation incomplete")
    p=implicit["physical_mse"];c=implicit["prediction_only_mse"]
    rp=implicit["physical_residual"];rc=implicit["prediction_only_residual"]
    lines.append(f"| Controlled implicit (two fresh banks; 128 matched labels) | "
                 f"{p['mean']:.5e} +/- {p['sample_sd']:.5e} | "
                 f"{c['mean']:.5e} +/- {c['sample_sd']:.5e} | "
                 f"{implicit['mse_reduction_pct']:.2f}% | 3/3 | "
                 f"{rp['mean']:.5e} / {rc['mean']:.5e} |")
    summary["systems"]["Controlled implicit"]={"setting":"two fresh banks; 128 matched labels",
                                                   **implicit}
    lines += ["", "IEEE uses an anchor shared by both arms that was pretrained with the same 20,000 solution labels; its continuation arms each receive the same 256 solution labels. In this low-label continuation the physical arm still has higher MSE than the unmodified anchor, so the 19% figure is a matched-arm benefit, not an improvement over the best unmodulated predictor. Kuramoto's SiLU arm uses the original 10,000 solution labels but its physical-head descriptor RMSE is not better than the constant physical mean; its jointly shuffled-target control and frozen sample interventions are mixed. Heat's 0.73% gain is small. These results support only the stated physical-target-versus-prediction-only comparison for the selected revised adapters, not universal samplewise physical attribution or the originally submitted architecture.",
              "", "The original full-label IEEE comparison (0.97%), ReLU Kuramoto comparison (-0.89%), failed Heat alternatives, and rank-3 Kuramoto state-feature attempt remain available in their separate audit archives. No manuscript file was edited."]
    out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=build(a.root.resolve(),a.out.resolve())
    print(result["protocol"],list(result["systems"]))


if __name__=="__main__":main()

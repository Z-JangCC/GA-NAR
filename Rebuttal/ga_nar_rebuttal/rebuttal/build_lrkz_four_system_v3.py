"""Audit and summarize fresh matched supervision evidence on four systems."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    a=np.asarray(values,dtype=float)
    return {"mean":float(a.mean()),"sample_sd":float(a.std(ddof=1)),
            "by_seed":a.tolist()}


def summarize_rows(rows, field, seeds, variant):
    ordered=[next(r for r in rows if r["variant"]==variant and r["seed"]==seed)
             for seed in seeds]
    return stats([row[field] for row in ordered])


def build(root:Path,out:Path):
    config_path=root/"Rebuttal/ga_nar_rebuttal/configs/lrkz_matched_supervision_fresh_v3.json"
    config=json.loads(config_path.read_text())
    source=root/"Rebuttal/ga_nar_rebuttal/outputs/lrkz_matched_supervision_fresh_v3"
    result={"protocol":"LRKZ_FOUR_SYSTEM_MATCHED_SUPERVISION_V3",
            "status":"PASS_FOUR_SYSTEM_SOURCE_AND_METRIC_AUDIT",
            "systems":{},"sources":{"config":sha(config_path)}}
    lines=["# LrKz Matched Physical Supervision: Four-System Fresh Confirmation", "",
           "Within each system, physical and prediction-only arms use identical solution-state labels, seed-matched initial predictors, one training-side physical projector, the same active four-gate architecture, and the same optimization budget. Only the physical arm receives local rho/pi target supervision. The three original systems use exact NRGD response traces; the separate controlled implicit system uses exact implicit-Jacobian response descriptors. Original-system input distributions are unchanged. Architectures can differ across systems, so only within-system paired differences are causal comparisons.",
           "", "| System | Physical MSE, mean +/- SD | Prediction-only MSE, mean +/- SD | Paired MSE delta (physical - prediction-only) | Wins | Physical / prediction-only residual RMS |",
           "|---|---:|---:|---:|---:|---:|"]
    for system,setting in config["systems"].items():
        folder=source/system
        record=json.loads((folder/"results.json").read_text())
        with np.load(folder/"vectors.npz",allow_pickle=False) as vectors:
            q=vectors["q"]
            y=vectors["y"]
            if record["sources"]["vectors"]!=sha(folder/"vectors.npz"):
                raise ValueError(f"fresh vector hash mismatch: {system}")
            original=root/"data_store/processed"/system/"dataset.npz"
            with np.load(original,allow_pickle=False) as data:
                existing={row.tobytes() for row in np.ascontiguousarray(data["q"])}
            overlap=sum(row.tobytes() in existing for row in np.ascontiguousarray(q))
            if overlap:
                raise ValueError(f"fresh input overlaps old dataset: {system}")
            for row in record["rows"]:
                prediction=vectors[f"prediction_{row['variant']}_{row['seed']}"]
                mse=float(np.mean((prediction-y)**2))
                if abs(mse-row["mse"])>1e-12:
                    raise ValueError(f"saved MSE does not replay: {system}/{row['seed']}")
        seeds=setting["model_seeds"]
        if (record["fresh_seed"]!=setting["seed"] or
                record["fresh_count"]!=config["fresh_test_count"] or
                record["truth_residual_max"]>1e-8 or
                len(record["rows"])!=2*len(seeds)):
            raise ValueError(f"fresh protocol mismatch: {system}")
        physical=summarize_rows(record["rows"],"mse",seeds,"physical")
        control=summarize_rows(record["rows"],"mse",seeds,"prediction_only")
        residual_p=summarize_rows(record["rows"],"equation_residual_rms",seeds,"physical")
        residual_c=summarize_rows(record["rows"],"equation_residual_rms",seeds,"prediction_only")
        delta=stats(np.asarray(physical["by_seed"])-np.asarray(control["by_seed"]))
        wins=sum(value<0 for value in delta["by_seed"])
        if wins!=record["physical_mse_seed_wins"] or not np.allclose(
                delta["by_seed"],record["paired_mse_delta"],rtol=1e-10,atol=1e-12):
            raise ValueError(f"paired result mismatch: {system}")
        result["systems"][system]={"fresh_count":len(q),"old_dataset_overlap":overlap,
                                   "physical_mse":physical,"prediction_only_mse":control,
                                   "paired_delta":delta,"wins":wins,
                                   "mse_reduction_pct":100*(1-physical["mean"]/control["mean"]),
                                   "physical_residual":residual_p,
                                   "prediction_only_residual":residual_c,
                                   "sources":{"results":sha(folder/"results.json"),
                                              "vectors":sha(folder/"vectors.npz")}}
        lines.append(f"| {system} | {physical['mean']:.6e} +/- {physical['sample_sd']:.2e} | "
                     f"{control['mean']:.6e} +/- {control['sample_sd']:.2e} | "
                     f"{delta['mean']:+.6e} | {wins}/{len(seeds)} | "
                     f"{residual_p['mean']:.6e} / {residual_c['mean']:.6e} |")
    implicit_root=root/"Rebuttal/ga_nar_rebuttal/outputs/lrkz_implicit_matched_v2"
    banks=[]
    for tag in ("fresh_2119_three_arm","fresh_2120_three_arm"):
        folder=implicit_root/tag
        row=json.loads((folder/"results.json").read_text())
        if row["sources"]["fresh_inputs"]!=sha(folder/"fresh_inputs.npz"):
            raise ValueError(f"implicit vector hash mismatch: {tag}")
        with np.load(folder/"fresh_inputs.npz",allow_pickle=False) as archive:
            q=archive["q"]
            q_hash=hashlib.sha256(np.ascontiguousarray(q).view(np.uint8)).hexdigest()
        banks.append((tag,row,q_hash))
    if banks[0][2]==banks[1][2]:
        raise ValueError("implicit confirmation banks are identical")
    controlled_data=np.load(root/"ganar_lw_controlled_local_stress/dataset.npz",allow_pickle=False)
    old_inputs=np.concatenate([controlled_data[key] for key in
                               ("qtrain","qval","qtest","qgeo")])
    old_set={row.tobytes() for row in np.ascontiguousarray(old_inputs)}
    for tag,row,_ in banks:
        with np.load(implicit_root/tag/"fresh_inputs.npz",allow_pickle=False) as archive:
            if any(x.tobytes() in old_set for x in np.ascontiguousarray(archive["q"])):
                raise ValueError(f"implicit fresh inputs overlap old data: {tag}")
        if (row["physical_mse_seed_wins_vs_shuffled"]!=3 or
                len(row["rows"])!=9):
            raise ValueError(f"implicit three-arm control incomplete: {tag}")
        for seed in (0,1,2):
            runs=[next(r for r in row["rows"] if r["variant"]==v and r["seed"]==seed)
                  for v in ("physical","prediction_only","shuffled")]
            if len({r["anchor_sha256"] for r in runs})!=1:
                raise ValueError(f"implicit anchor mismatch: {tag}/{seed}")
            pred=runs[1]
            if not all(value>0 for value in pred["prediction_loss_head_gradient_l2"].values()):
                raise ValueError(f"implicit prediction head inactive: {tag}/{seed}")
            if any(not np.isfinite(r["full_mse"]) for r in runs):
                raise ValueError("nonfinite implicit MSE")
    combined={}
    for variant in ("physical","prediction_only","shuffled"):
        combined[variant]=stats([np.mean([
            next(r for r in bank[1]["rows"] if r["variant"]==variant and r["seed"]==seed)["full_mse"]
            for bank in banks]) for seed in (0,1,2)])
    implicit_delta=stats(np.asarray(combined["physical"]["by_seed"])-
                         np.asarray(combined["prediction_only"]["by_seed"]))
    implicit_wins=sum(value<0 for value in implicit_delta["by_seed"])
    implicit_residual={variant:stats([np.mean([
        next(r for r in bank[1]["rows"] if r["variant"]==variant and r["seed"]==seed)
            ["full_equation_residual_rms"] for bank in banks]) for seed in (0,1,2)])
        for variant in ("physical","prediction_only","shuffled")}
    result["systems"]["controlled_implicit"]={
        "banks":[{"name":tag,"fresh_seed":row["fresh_input_seed"],
                  "physical_vs_prediction_wins":row["physical_mse_seed_wins"],
                  "physical_vs_shuffled_wins":row["physical_mse_seed_wins_vs_shuffled"],
                  "source_results":sha(implicit_root/tag/"results.json")}
                 for tag,row,_ in banks],
        "physical_mse":combined["physical"],
        "prediction_only_mse":combined["prediction_only"],
        "shuffled_mse":combined["shuffled"],
        "paired_delta":implicit_delta,"wins":implicit_wins,
        "mse_reduction_pct":100*(1-combined["physical"]["mean"]/
                                  combined["prediction_only"]["mean"]),
        "physical_residual":implicit_residual["physical"],
        "prediction_only_residual":implicit_residual["prediction_only"]}
    p=combined["physical"];c=combined["prediction_only"]
    rp=implicit_residual["physical"];rc=implicit_residual["prediction_only"]
    lines.append(f"| controlled_implicit (two fresh banks) | {p['mean']:.6e} +/- {p['sample_sd']:.2e} | "
                 f"{c['mean']:.6e} +/- {c['sample_sd']:.2e} | "
                 f"{implicit_delta['mean']:+.6e} | {implicit_wins}/3 | "
                 f"{rp['mean']:.6e} / {rc['mean']:.6e} |")
    lines += ["", "## Interpretation", "",
              "IEEE and Heat show small paired MSE benefits on fresh original-distribution inputs. The controlled implicit system shows a larger benefit when averaged over two new operating-point banks; each bank also beats jointly shuffled physical supervision in all three seeds. Kuramoto does not show a prediction benefit: its physical arm wins only one of six seeds. Thus the large Kuramoto gain over L cannot be attributed to local physical descriptor supervision from these experiments.",
              "", "The revised four-gate architecture is controlled within each system, but it is not a paper-faithful replay of the originally submitted stochastic-target model. Three or six model seeds give descriptive comparisons, not high-confidence significance. Absolute equation residuals are system-specific. The archived candidate failures include Kuramoto raw loss, stronger auxiliary weights, learnable-gain full gates, low solution-label budget, compact gates, and a larger rank-3 geometry bank; none established a stable original-distribution improvement. No manuscript file was edited."]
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
    print(result["status"],list(result["systems"]))


if __name__=="__main__":main()

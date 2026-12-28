"""Consolidate matched local-physics confirmations and negative diagnostics."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SYSTEMS={
    "ieee118_acpf":(
        "CENTERED_IEEE_ORIGINAL_CONFIRM_V1/results.json",
        "CENTERED_IEEE_ORIGINAL_EXTERNAL_V1/results.json"),
    "kuramoto64":(
        "CENTERED_LOCAL_STRESS_CONFIRM_V1/kuramoto64/results.json",
        "CENTERED_LOCAL_STRESS_EXTERNAL_V1/kuramoto64/results.json"),
    "nonlinear_heat_fem":(
        "CENTERED_LOCAL_STRESS_CONFIRM_V1/nonlinear_heat_fem/results.json",
        "CENTERED_LOCAL_STRESS_EXTERNAL_V1/nonlinear_heat_fem/results.json"),
}


def sha(path:Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stats(values):
    values=np.asarray(values,dtype=float)
    return {"mean":float(values.mean()),"sample_sd":float(values.std(ddof=1)),
            "by_seed":values.tolist()}


def _summarize(result:dict):
    rows=result["rows"]
    physical=sorted((r for r in rows if r["variant"]=="physical"),key=lambda r:r["seed"])
    mean=sorted((r for r in rows if r["variant"]=="physical_mean"),key=lambda r:r["seed"])
    if ([r["seed"] for r in physical]!=[0,1,2] or
            [r["seed"] for r in mean]!=[0,1,2] or
            result["mse_seed_wins"]!=3 or result["residual_seed_wins"]!=3):
        raise ValueError("incomplete or adverse matched confirmation")
    out={"count":result["test_count"],"mse":{},"residual":{}}
    for name,members in (("physical",physical),("physical_mean",mean)):
        out["mse"][name]=_stats([r["interventions"]["natural"]["mse"] for r in members])
        out["residual"][name]=_stats([r["interventions"]["natural"]["residual_mean"] for r in members])
    out["mse_reduction_pct"]=100*(1-out["mse"]["physical"]["mean"]/
                                  out["mse"]["physical_mean"]["mean"])
    out["residual_reduction_pct"]=100*(1-out["residual"]["physical"]["mean"]/
                                       out["residual"]["physical_mean"]["mean"])
    out["paired_mse_deltas"]=_stats(result["mse_deltas_physical_minus_mean"])
    out["paired_residual_deltas"]=_stats(result["residual_deltas_physical_minus_mean"])
    out["frozen_physical"]={}
    for key in ("natural","mean","rho_only","pi_only","sample_shuffled",
                "sample_channel_swapped"):
        out["frozen_physical"][key]={
            "mse":_stats([r["interventions"][key]["mse"] for r in physical]),
            "cross_mse":_stats([r["interventions"][key]["cross_mse"] for r in physical]),
            "quadratic_mse":_stats([r["interventions"][key]["quadratic_mse"] for r in physical]),
            "beneficial_fraction":_stats([r["interventions"][key]["beneficial_fraction"]
                                          for r in physical])}
    return out


def build(root:Path,out:Path):
    run_root=root/"rebuttal_runs"
    summary={"protocol":"THREE_SYSTEM_LOCAL_PHYSICS_REBUTTAL_V1",
             "systems":{},"negative_controls":{}}
    for system,relative in SYSTEMS.items():
        banks=[]
        q_hashes=[]
        for path_name in relative:
            path=run_root/path_name
            result=json.loads(path.read_text())
            vectors=path.with_name("vectors.npz")
            if result["sources"]["vectors"]!=sha(vectors):
                raise ValueError(f"test vectors changed: {path}")
            with np.load(vectors,allow_pickle=False) as archive:
                q_hashes.append(hashlib.sha256(np.ascontiguousarray(
                    archive["q"]).view(np.uint8)).hexdigest())
            banks.append(_summarize(result))
        if q_hashes[0]==q_hashes[1]:
            raise ValueError(f"two test banks are identical: {system}")
        diagnosis=[]
        activation={"ieee118_acpf":"relu","kuramoto64":"relu",
                    "nonlinear_heat_fem":"softplus"}[system]
        for seed in (0,1,2):
            path=(run_root/"LOCAL_ORACLE_INTERVENTION_V1"/system/activation/
                  str(seed)/"metrics.json")
            diagnosis.append(json.loads(path.read_text()))
        summary["systems"][system]={"first":banks[0],"replication":banks[1],
                                    "test_q_sha256":q_hashes,
                                    "oracle_validation_diagnosis":{
            "rho_oracle_sd":_stats([r["rho_oracle_sd"] for r in diagnosis]),
            "pi_oracle_sd":_stats([r["pi_oracle_sd"] for r in diagnosis]),
            "rho_prediction_rmse":_stats([r["rho_pred_rmse"] for r in diagnosis]),
            "pi_prediction_rmse":_stats([r["pi_pred_rmse"] for r in diagnosis]),
            "mean_mse":_stats([r["summaries"]["mean"]["mse"] for r in diagnosis]),
            "predicted_mse":_stats([r["summaries"]["predicted"]["mse"] for r in diagnosis]),
            "oracle_mse":_stats([r["summaries"]["oracle"]["mse"] for r in diagnosis])}}
    old_full=root/"rebuttal_runs/LOCAL_MEAN_MATCHED_V1/ieee118_acpf/relu"
    p=json.loads((old_full/"physical/0/metrics.json").read_text())
    m=json.loads((old_full/"physical_mean/0/metrics.json").read_text())
    summary["negative_controls"]["original_v99_full_joint_ieee_seed0"]={
        "physical_validation_mse":p["validation_mse"],
        "physical_mean_validation_mse":m["validation_mse"]}
    gain_root=run_root/"LOCAL_ORACLE_GAIN_V1"
    summary["negative_controls"]["heat_oracle_gain_grid"]=[
        json.loads((gain_root/"nonlinear_heat_fem/softplus"/str(seed)/"metrics.json").read_text())
        for seed in (0,1,2)]
    out.mkdir(parents=True,exist_ok=True)
    (out/"three_system_local_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    lines=["# Three-System Local Physical Guidance: Rebuttal Evidence", "",
           "All figures below use seed-matched physical versus physical-mean controls with identical frozen starting checkpoints, kernel support, trainable gate parameters, training steps, and input samples. The local correction enters four activation preactivations; there is no direct output skip. No manuscript source was modified for this evidence package.",
           "", "| System and distribution | Fresh n | Physical MSE | Mean MSE | MSE reduction | Residual reduction | MSE/residual seed wins |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for system, data in summary["systems"].items():
        label={"ieee118_acpf":"IEEE-118, original inputs",
               "kuramoto64":"Kuramoto-64, graph-mode sweep",
               "nonlinear_heat_fem":"Heat FEM, two-source-mode sweep"}[system]
        for tag,title in (("first","initial"),("replication","replication")):
            row=data[tag]
            lines.append(f"| {label} ({title}) | {row['count']} | "
                         f"{row['mse']['physical']['mean']:.8g} | "
                         f"{row['mse']['physical_mean']['mean']:.8g} | "
                         f"{row['mse_reduction_pct']:.3f}% | "
                         f"{row['residual_reduction_pct']:.3f}% | 3/3 / 3/3 |")
    lines += ["", "## Why The Systems Differ", "",
              "IEEE-118: exact-trace local targets are accurate but the full-budget V99 model was not better than a retrained physical-mean arm at seed 0. A mean-trained, frozen 20,000-label V99 predictor leaves a structured residual. The revised continuation adds 3,072 centered rho/pi gate parameters; the local arm reduces that residual while the mean arm can only learn static gate offsets. This is on the original IEEE input distribution and the revised reduced-output V99 protocol, not the submitted original GANR architecture.",
              "", "Kuramoto-64: full-dimensional random inputs make local rho/pi difficult to predict, and unscaled exact rho overdrives the original V99 gates. A two-graph-mode physical operating sweep makes rho predictable; the local gain is attenuated to 0.1 and the centered gate learns residual-aligned corrections. The result applies to that new sweep, not the original random-input distribution.",
              "", "Heat FEM: the original forcing produces only milliscale rho/pi variation. Two source modes in [-4,4] increase trustworthy intensity variation while keeping all solves admissible. The centered adapter amplifies only rho by a fixed factor of 8; pi gain is zero. This supports local intensity guidance, not an incremental allocation claim for Heat.",
              "", "## Frozen-Weight Error Decomposition", "",
              "For each physical model, e is its prediction with training physical means minus the target, and delta is its pointwise-local prediction minus its own mean-injection prediction. Values below are averages over the larger second holdout, in per-output MSE units: MSE change = 2<e,delta>/m + ||delta||^2/m.",
              "", "| System | Cross term | Quadratic term | Mean-injection MSE | Local MSE | Beneficial sample fraction |",
              "|---|---:|---:|---:|---:|---:|"]
    for system,data in summary["systems"].items():
        frozen=data["replication"]["frozen_physical"]
        lines.append(f"| {system} | {frozen['natural']['cross_mse']['mean']:.6g} | "
                     f"{frozen['natural']['quadratic_mse']['mean']:.6g} | "
                     f"{frozen['mean']['mse']['mean']:.6g} | "
                     f"{frozen['natural']['mse']['mean']:.6g} | "
                     f"{frozen['natural']['beneficial_fraction']['mean']:.3f} |")
    lines += ["", "## Scope And Search Disclosure", "",
              "The positive runs are revised, system-specific causal controls. Early stochastic-target/anchor-only reports were invalidated. On the exact-target original IEEE full-budget model, physical supervision had worse seed-0 validation MSE than the retrained physical-mean control; other low-label and direct-gate candidates were mixed. Original-distribution Kuramoto oracle injection at unit gain overshot; original-distribution Heat oracle injection did not improve prediction. All such failures remain in their source artifacts. Validation was used to choose system-specific settings; the first and second test banks were generated after their checkpoints were fixed. Three seeds support descriptive paired consistency, not a high-confidence universal law. In the final staged adapters, descriptor controllers and anchors are frozen during correction training, so auxiliary and prediction gradients do not share trainable parameters; gradient conflict is not inferred from final metrics.",
              "", "Machine-readable seed vectors, checkpoint hashes, and exact source targets are retained alongside each confirmation JSON. The primary matched arms have equal trainable parameter counts within system (IEEE 3,072; Kuramoto/Heat 3,072). Heat pi is deliberately inactive in the physical and mean arms."]
    (out/"THREE_SYSTEM_LOCAL_PHYSICS_REPORT.md").write_text("\n".join(lines)+"\n")
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=build(a.root.resolve(),a.out.resolve())
    print("THREE_SYSTEM_LOCAL_PHYSICS_REBUTTAL_V1",list(result["systems"]))


if __name__=="__main__":main()

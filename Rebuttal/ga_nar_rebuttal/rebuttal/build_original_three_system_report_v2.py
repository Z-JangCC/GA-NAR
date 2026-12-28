"""Audit and summarize three original-distribution local-physics controls."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SOURCES={
    "ieee118_acpf":("CENTERED_IEEE_ORIGINAL_CONFIRM_V1",
                     "CENTERED_IEEE_ORIGINAL_EXTERNAL_V1",
                     "CENTERED_ORIGINAL_ORACLE_VALIDATION_V1/ieee118_acpf/relu",
                     "data_store/processed/ieee118_acpf_v2/dataset.npz",3072),
    "kuramoto64":("KURAMOTO_GEOMETRY_ALIGNED_CONFIRM_V1",
                   "KURAMOTO_GEOMETRY_ALIGNED_EXTERNAL_V1",
                   "GEOMETRY_ALIGNED_ORACLE_VALIDATION_V1/kuramoto64/relu",
                   "../../GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/kuramoto64/dataset.npz",1032),
    "nonlinear_heat_fem":("CENTERED_HEAT_ORIGINAL_CONFIRM_V1",
                          "CENTERED_HEAT_ORIGINAL_EXTERNAL_V1",
                          "CENTERED_ORIGINAL_ORACLE_VALIDATION_V1/nonlinear_heat_fem/softplus",
                          "../../GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/nonlinear_heat_fem/dataset.npz",3072),
}


def sha(path:Path):return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    x=np.asarray(values,dtype=float)
    return {"mean":float(x.mean()),"sample_sd":float(x.std(ddof=1)),
            "by_seed":x.tolist()}


def summarize_test(path:Path,source_dataset:Path,expected_params:int):
    result=json.loads((path/"results.json").read_text())
    if result["test_count"] not in (1000,2000) or len(result["rows"])!=6:
        raise ValueError(f"test bank incomplete: {path}")
    vectors_path=path/"vectors.npz"
    if result["sources"]["vectors"]!=sha(vectors_path):
        raise ValueError(f"test vector hash mismatch: {path}")
    with np.load(vectors_path,allow_pickle=False) as vectors:
        q=vectors["q"]
        q_hash=hashlib.sha256(np.ascontiguousarray(q).view(np.uint8)).hexdigest()
    with np.load(source_dataset,allow_pickle=False) as source:
        source_rows={row.tobytes() for row in np.ascontiguousarray(source["q"])}
    overlap=sum(row.tobytes() in source_rows for row in np.ascontiguousarray(q))
    if overlap:
        raise ValueError(f"fresh inputs overlap original data: {path}")
    arms={}
    for variant in ("physical","physical_mean"):
        rows=sorted([row for row in result["rows"] if row["variant"]==variant],
                    key=lambda row:row["seed"])
        if [row["seed"] for row in rows]!=[0,1,2]:
            raise ValueError(f"seed triplet incomplete: {path}/{variant}")
        arms[variant]=rows
    output={"test_count":result["test_count"],"fresh_q_sha256":q_hash,
            "source_overlap":overlap,"mse":{},"residual_mean":{},
            "matched_checkpoint_pairs":3}
    for variant,rows in arms.items():
        output["mse"][variant]=stats([row["interventions"]["natural"]["mse"]
                                      for row in rows])
        output["residual_mean"][variant]=stats([
            row["interventions"]["natural"]["residual_mean"] for row in rows])
    output["mse_reduction_pct"]=100*(1-output["mse"]["physical"]["mean"]/
                                      output["mse"]["physical_mean"]["mean"])
    output["residual_reduction_pct"]=100*(1-output["residual_mean"]["physical"]["mean"]/
                                           output["residual_mean"]["physical_mean"]["mean"])
    output["mse_seed_wins"]=result["mse_seed_wins"]
    output["residual_seed_wins"]=result["residual_seed_wins"]
    output["paired_mse_deltas"]=stats(result["mse_deltas_physical_minus_mean"])
    output["paired_residual_deltas"]=stats(result["residual_deltas_physical_minus_mean"])
    if result["mse_seed_wins"]!=3 or not result["success_rule_pass"]:
        raise ValueError(f"locked MSE success rule failed: {path}")
    output["frozen_physical"]={}
    for name in ("natural","mean","rho_only","pi_only","sample_shuffled",
                 "sample_channel_swapped"):
        rows=arms["physical"]
        output["frozen_physical"][name]={key:stats([
            row["interventions"][name][key] for row in rows])
            for key in ("mse","residual_mean","cross_mse","quadratic_mse",
                        "beneficial_fraction")}
    return output


def build(root:Path,out:Path):
    run_root=root/"rebuttal_runs"
    summary={"protocol":"ORIGINAL_THREE_SYSTEM_LOCAL_PHYSICS_V2",
             "systems":{},"manuscript_modified":False}
    lines=["# Local Physical Guidance: Original Systems and Controlled Implicit Experiment", "",
           "For each of the three original-distribution systems, the comparison starts from the same seed-matched mean-trained frozen predictor. Both arms use identical geometry centers, global projector, kernel hyperparameters, gate graph, trainable parameter tensors, prediction labels, training steps, and evaluation inputs. Only one arm receives operating-point-specific physical rho/pi; the other receives their physical training-center means. All local corrections enter four activation preactivations, with no output correction branch. The separate controlled implicit experiment is described below the shared results table.",
           "", "| System | Test bank | MSE: with sample-specific local-response guidance | MSE: without sample-specific guidance (physical mean) | MSE reduction | Residual: with sample-specific local-response guidance | Residual: without sample-specific guidance (physical mean) | Residual reduction |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for system,(first_name,second_name,oracle_name,source_name,expected_params) in SOURCES.items():
        dataset_path=(root/source_name).resolve()
        if not dataset_path.exists():
            raise FileNotFoundError(dataset_path)
        first=summarize_test(run_root/first_name,dataset_path,expected_params)
        second=summarize_test(run_root/second_name,dataset_path,expected_params)
        if first["fresh_q_sha256"]==second["fresh_q_sha256"]:
            raise ValueError(f"replication input bank not independent: {system}")
        oracle=[]
        for seed in (0,1,2):
            path=run_root/oracle_name/str(seed)/"metrics.json"
            row=json.loads(path.read_text())
            if row["sources"]["vectors"]!=sha(path.with_name("vectors.npz")):
                raise ValueError("oracle validation vector hash mismatch")
            oracle.append(row)
        oracle_summary={name:stats([row["interventions"][name]["mse"]
                                    for row in oracle])
                        for name in ("mean","predicted","oracle",
                                     "oracle_rho_mean_pi","mean_rho_oracle_pi")}
        oracle_summary["rho_prediction_rmse"]=stats([row["rho_prediction_rmse"]
                                                       for row in oracle])
        oracle_summary["pi_prediction_rmse"]=stats([row["pi_prediction_rmse"]
                                                      for row in oracle])
        oracle_summary["rho_oracle_sd"]=stats([row["rho_oracle_sd"] for row in oracle])
        oracle_summary["pi_oracle_sd"]=stats([row["pi_oracle_sd"] for row in oracle])
        summary["systems"][system]={"first":first,"replication":second,
                                    "oracle_validation":oracle_summary,
                                    "active_gate_parameter_count":expected_params,
                                    "original_dataset_sha256":sha(dataset_path)}
        for tag,record in (("first",first),("replication",second)):
            lines.append(f"| {system} | {tag} | "
                         f"{record['mse']['physical']['mean']:.5e} | "
                         f"{record['mse']['physical_mean']['mean']:.5e} | "
                         f"{record['mse_reduction_pct']:.3f}% | "
                         f"{record['residual_mean']['physical']['mean']:.5e} | "
                         f"{record['residual_mean']['physical_mean']['mean']:.5e} | "
                         f"{record['residual_reduction_pct']:.3f}% |")
    main_table_end=len(lines)
    lines += ["", "## Original-System Paired Seed Deltas", "",
              "Negative deltas favor the physical pointwise arm. Equation residual is the independent raw-equation norm divided by sqrt(state dimension).",
              "", "| System | Bank | Seed | MSE physical - mean | Residual physical - mean |",
              "|---|---|---:|---:|---:|"]
    for system,data in summary["systems"].items():
        for bank in ("first","replication"):
            record=data[bank]
            for seed in (0,1,2):
                dm=record["paired_mse_deltas"]["by_seed"][seed]
                dr=record["paired_residual_deltas"]["by_seed"][seed]
                lines.append(f"| {system} | {bank} | {seed} | {dm:+.8g} | {dr:+.8g} |")
    controlled_root=root.parents[1]/"ganar_lw_controlled_local_stress"
    controlled={}
    controlled_sources={}
    for tag,path in (("first",controlled_root/"confirmation/results.json"),
                     ("replication",controlled_root/"confirmation_external_1005/results.json")):
        result=json.loads(path.read_text())
        vectors_path=path.with_name("test_vectors.npz")
        controlled_sources[tag]={"dataset":result["dataset_sha256"],
                                 "config":result["config_sha256"],
                                 "vectors":sha(vectors_path)}
        if (not result["success_rule_pass"] or result["primary_test_count"]<200 or
                result["full_test_count"]!=1000 or
                result["dataset_sha256"]!=sha(controlled_root/"dataset.npz")):
            raise ValueError(f"controlled implicit confirmation incomplete: {path}")
        arms={}
        residual_arms={}
        rows_by_variant={}
        for variant in ("physical","physical_mean","shuffled","prediction_only"):
            rows=sorted((row for row in result["rows"] if row["variant"]==variant),
                        key=lambda row:row["seed"])
            if [row["seed"] for row in rows]!=[0,1,2]:
                raise ValueError("controlled implicit seed triplet incomplete")
            for row in rows:
                checkpoint=(controlled_root/"runs/kernel_descriptor/128/scale_0.6/aux_0"/
                            variant/str(row["seed"])/"checkpoint.pt")
                if row["checkpoint_sha256"]!=sha(checkpoint):
                    raise ValueError(f"controlled implicit checkpoint hash mismatch: {checkpoint}")
            arms[variant]=stats([row["natural"]["primary_mse"] for row in rows])
            residual_arms[variant]=stats([row["natural"]["primary_residual_rms"]
                                         for row in rows])
            rows_by_variant[variant]=rows
        for variant in ("physical_mean","shuffled"):
            deltas=[rows_by_variant["physical"][seed]["natural"]["primary_mse"]-
                    rows_by_variant[variant][seed]["natural"]["primary_mse"]
                    for seed in (0,1,2)]
            saved=result["comparisons"][variant]
            if (not np.allclose(deltas,saved["primary_mse_delta"]["by_seed"],
                                rtol=1e-10,atol=1e-12) or
                    sum(delta<0 for delta in deltas)!=saved["primary_mse_wins"]):
                raise ValueError(f"controlled implicit paired comparison mismatch: {path}")
        controlled[tag]={"primary_count":result["primary_test_count"],"arms":arms,
                         "residual_arms":residual_arms,
                         "physical_vs_mean_wins":result["comparisons"]["physical_mean"]["primary_mse_wins"],
                         "physical_vs_shuffled_wins":result["comparisons"]["shuffled"]["primary_mse_wins"],
                         "physical_vs_mean_reduction_pct":100*(1-arms["physical"]["mean"]/
                                                              arms["physical_mean"]["mean"]),
                         "physical_vs_mean_residual_reduction_pct":100*(
                             1-residual_arms["physical"]["mean"]/
                             residual_arms["physical_mean"]["mean"])}
    if (controlled_sources["first"]["dataset"]!=controlled_sources["replication"]["dataset"] or
            controlled_sources["first"]["config"]!=controlled_sources["replication"]["config"] or
            controlled_sources["first"]["vectors"]==controlled_sources["replication"]["vectors"]):
        raise ValueError("controlled implicit replication source mismatch")
    selection=json.loads((controlled_root/"confirmation/validation_selection.json").read_text())
    if len(selection)!=15 or len({(row["scale"],row["stratum"]) for row in selection})!=15:
        raise ValueError("controlled implicit validation search incomplete")
    summary["additional_controlled_implicit"]={"banks":controlled,
                                               "sources":controlled_sources,
                                               "validation_comparisons":len(selection),
                                               "primary_stratum":"train-center rho lower quartile"}
    item=controlled["first"]
    arms=item["arms"]
    residual=item["residual_arms"]
    lines.insert(main_table_end,"| controlled implicit, low-rho | confirmation | "
                 f"{arms['physical']['mean']:.5e} | "
                 f"{arms['physical_mean']['mean']:.5e} | "
                 f"{item['physical_vs_mean_reduction_pct']:.3f}% | "
                 f"{residual['physical']['mean']:.5e} | "
                 f"{residual['physical_mean']['mean']:.5e} | "
                 f"{item['physical_vs_mean_residual_reduction_pct']:.3f}% |")
    main_table_end+=1
    lines[main_table_end+1:main_table_end+1]=[
        "Residuals use each system's independent governing equations. Original-system rows average per-sample residual norms divided by the square root of state dimension; the controlled implicit row gives RMS over selected samples and state coordinates. Absolute residual values are not directly comparable across systems.",
        ""]
    lines += ["", "## Additional Controlled Implicit-System Ablation", "",
              "This is a separate eight-state, two-control physical operating sweep. The physical, physical-mean, and jointly shuffled-training-target arms share the global projector, frozen anchor, kernel support, four gate paths, 2,048 trainable direction parameters, 128 prediction labels, 300 epochs, and three seeds. Shuffling is restricted to training geometry centers, so its targets preserve the physical marginal distribution while breaking sample correspondence. The primary low-rho rule was selected among 15 validation comparisons and locked before both independent test banks; it is not a full-domain claim. The archived `prediction_only` identifier denotes a fixed neutral constant controller in this experiment, not a learned no-auxiliary head.",
              "", "The controlled implicit confirmation appears in the main table. Shuffled-target MSE was 0.004118264 in that confirmation and 0.003634038 in a separate replication; physical beat both mean and shuffled controls in 3/3 seeds on each. The replication shows a 6.66% MSE reduction against the physical mean. This stress test directly checks whether the correct input-to-physical-target pairing matters beyond an input-varying gate. Its low-response result complements the three original-distribution mean controls; it does not establish a universal full-domain gain or certify the submitted model."]
    lines += ["", "## System-Specific Corrections", "",
              "IEEE-118 uses the original load-sampling range and the revised 180-output V99 data contract (the omitted physical state coordinate is reconstructed for residual evaluation). A 20,000-label physical-mean predictor is frozen. The physical and mean continuation arms train the same 3,072 centered gate parameters for 100 epochs. A projected-input kernel trained on exact-trace training centers recovers local rho/pi; both controls are active in the physical arm.",
              "", "Heat FEM uses the original 16-coefficient uniform[-1,1] source distribution and the same mean-pretrained continuation design. Original-rho variation is small but predictable from the first two source coefficients. Its physical arm normalizes and amplifies only centered rho by a fixed factor of eight. Pi dynamic gain is zero, so this is an intensity-specific result.",
              "", "Kuramoto-64 uses the original 63-coordinate phase/inverse-forcing distribution. Its true local response is not weak: exact rho/pi standard deviations are about 0.229/0.124 on independent validation points. What is weak is the recoverable signal from these graph-coupled inputs with the available geometry bank: predicted rho/pi RMSE is about 0.223/0.129, close to the true variation. Free 4x256 dynamic directions have capacity to fit training residuals but failed one validation seed; restricting each layer to two coefficients along fixed dominant/complement geometry directions passed. This is consistent with overfitting risk from free directions and offers a system-and-protocol-specific explanation for the small 0.276% replicated MSE gain. A train-validation gap was not measured for that candidate, and the result does not prove an intrinsic physical limit. Residual wins are 2/3 in each bank.",
              "", "## Same-Checkpoint Error Decomposition", "",
              "For the physical checkpoint, e is the mean-injection prediction minus the target, and delta is pointwise-local minus mean-injection prediction. Terms below average over the larger independent bank and divide by output dimension m, so MSE(local)-MSE(mean)=2<e,delta>/m+||delta||^2/m.",
              "", "| System | Cross term | Quadratic term | Mean-injection MSE | Local MSE | Beneficial sample fraction |",
              "|---|---:|---:|---:|---:|---:|"]
    for system,data in summary["systems"].items():
        frozen=data["replication"]["frozen_physical"]
        lines.append(f"| {system} | {frozen['natural']['cross_mse']['mean']:.6g} | "
                     f"{frozen['natural']['quadratic_mse']['mean']:.6g} | "
                     f"{frozen['mean']['mse']['mean']:.6g} | "
                     f"{frozen['natural']['mse']['mean']:.6g} | "
                     f"{frozen['natural']['beneficial_fraction']['mean']:.3f} |")
    lines += ["", "## Validation Oracle And Negative Results", "",
              "On 64 fixed original-validation points per system, exact rho/pi were recomputed with both complete orthonormal response bases and independent governing-equation residual checks. The table compares the same final physical checkpoint with its own mean, predicted-local, and high-precision-oracle injections.",
              "", "| System | Mean MSE | Predicted-local MSE | Oracle-local MSE | True rho/pi SD | Predicted rho/pi RMSE |",
              "|---|---:|---:|---:|---:|---:|"]
    for system,data in summary["systems"].items():
        o=data["oracle_validation"]
        lines.append(f"| {system} | {o['mean']['mean']:.7g} | "
                     f"{o['predicted']['mean']:.7g} | {o['oracle']['mean']:.7g} | "
                     f"{o['rho_oracle_sd']['mean']:.4g} / {o['pi_oracle_sd']['mean']:.4g} | "
                     f"{o['rho_prediction_rmse']['mean']:.4g} / "
                     f"{o['pi_prediction_rmse']['mean']:.4g} |")
    lines += ["", "Development failures remain available: the original full-budget IEEE physical arm was worse than a retrained mean arm before the mean-pretrained residual continuation; low-label and direct-gate candidates on IEEE were mixed. Kuramoto free-direction continuation failed seed 1 at 100 and 200 epochs; only the low-capacity geometry-aligned variant passed validation. Heat original V99 oracle injection at unit gain did not help; centered intensity calibration was required. The initial stochastic-target anchor-only report was invalidated. No test outcome was used to select the final adapter settings, and every second test bank was generated with frozen weights after the first confirmation. Three model seeds support descriptive paired consistency, not a high-confidence universal claim.",
              "", "The final correction stages freeze the descriptor controller and mean-pretrained predictor; auxiliary-target and prediction-loss gradients do not share trainable parameters in these runs. We do not infer gradient conflict in earlier joint training from endpoint results alone. None of these revised controls retroactively certifies the submitted original architecture, and the manuscript was not edited in this work.",
              "", "## Reproduction And Audit", "",
              "The frozen protocols are `configs/centered_ieee_original_confirm_v1.json`, `configs/centered_heat_original_confirm_v1.json`, and `configs/kuramoto_geometry_aligned_confirm_v1.json`, with separate external-replication configs. Full raw vectors and checkpoint hashes are under the corresponding `rebuttal_runs/` folders named in the machine-readable summary. `verification.json` checks all 18 original-system matched checkpoints, six independent test banks, exact validation target reliability, frozen base/kernel equality, and every saved samplewise error identity. The separate controlled implicit evidence is under `ganar_lw_controlled_local_stress/confirmation/`; this report builder checks its checkpoint hashes, paired deltas, validation search, and replication inputs. Validation failures are under `LOCAL_MEAN_MATCHED_V1`, `LOCAL_MEAN_IEEE_LOWLABEL_*`, `KERNEL_LOCAL_STRESS_VALIDATION_V1`, `CENTERED_MEAN_ORIGINAL_V2`, and `KURAMOTO_CENTERED_STAGE2_V1`."]
    out.mkdir(parents=True,exist_ok=True)
    (out/"original_three_system_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    (out/"ORIGINAL_THREE_SYSTEM_LOCAL_PHYSICS_REPORT.md").write_text("\n".join(lines)+"\n")
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    result=build(a.root.resolve(),a.out.resolve())
    print(result["protocol"],list(result["systems"]))


if __name__=="__main__":main()

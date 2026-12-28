"""Build a source-bound ABok evidence ledger and full point-by-point response."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

from rebuttal.verify_abok_submission_response import q2_sources, q3_sources


SYSTEMS = (
    ("IEEE/ReLU", "ieee118_acpf", None, "submitted"),
    ("Kuramoto/ReLU", "kuramoto64", None, "submitted"),
    ("Heat/Softplus", "nonlinear_heat_fem", None, "submitted"),
    ("Shallow water", "shallow_water_2d", "ABOK_SHALLOW_WATER_EXTENSION_V1", "supplementary"),
    ("Resistor", "nonlinear_resistor_4x4", "ABOK_NONLINEAR_RESISTOR_EXTENSION_V1", "supplementary"),
    ("Allen-Cahn", "allen_cahn_2d", "ABOK_ALLEN_CAHN_EXTENSION_V1", "supplementary"),
    ("Reaction transport", "reaction_transport_5x5", "ABOK_REACTION_TRANSPORT_EXTENSION_V1", "supplementary"),
    ("Hydraulic network", "hydraulic_pipe_8x8", "ABOK_HYDRAULIC_PIPE_EXTENSION_V1", "supplementary"),
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def q1_rows(root: Path) -> tuple[list[dict], list[dict]]:
    source = read(root / "audits/abok_q1_seed_reconciliation.json")
    if (source["status"] != "PASS_Q1_12_HEAT_FULL_SEED_CHECKPOINT_RECONCILIATION" or
            len(source["rows"]) != 12):
        raise ValueError("Q1 checkpoint source incomplete")
    seeds = []
    summaries = []
    for cohort, activation in (("Table 3", "relu"), ("Table 3", "softplus"),
                                ("Tables 9/10", "relu"), ("Tables 9/10", "softplus")):
        selected = sorted((row for row in source["rows"]
                           if row["paper_tables"] == cohort and row["activation"] == activation),
                          key=lambda row: row["seed"])
        if len(selected) != 3:
            raise ValueError(f"Incomplete Q1 cohort {cohort}/{activation}")
        for row in selected:
            seeds.append({key: row[key] for key in (
                "paper_tables", "paper_role", "activation", "seed",
                "launcher_rho_pi", "selected_epoch", "inferred_val_physics_weight",
                "mse_std", "physical_residual_mean", "checkpoint_sha256",
                "prediction_sha256")})
        summaries.append({"cohort": cohort, "activation": activation,
                          "release_role": selected[0]["paper_role"],
                          "launcher_rho_pi": selected[0]["launcher_rho_pi"],
                          "validation_physics_weight": 10 if cohort == "Tables 9/10" and
                                                        activation == "relu" else 0,
                          "selected_epochs": "/".join(str(row["selected_epoch"])
                                                      for row in selected),
                          "mse_mean": statistics.mean(row["mse_std"] for row in selected),
                          "mse_sample_sd": statistics.stdev(row["mse_std"] for row in selected),
                          "residual_mean": statistics.mean(row["physical_residual_mean"]
                                                             for row in selected),
                          "residual_sample_sd": statistics.stdev(
                              row["physical_residual_mean"] for row in selected)})
    return seeds, summaries


def q2_rows(root: Path) -> tuple[list[dict], list[dict], list[dict]]:
    normalized, _ = q2_sources(root)
    old_banks = {(row["system"], row["bank_seed"]): row for row in
                 read(root / "audits/abok_q2_active_bank_mean_sd.json")["rows"]}
    original = read(root / "audits/abok_q2_active_all_systems.json")["rows"]
    old_by_key = {(row["system"], row["bank_seed"], row["train_seed"]): row
                  for row in original}
    cross_replay = read(root / "audits/abok_q2_cross_system_active_verification.json")["rows"]
    heat_replay = read(root / "audits/abok_q2_heat_active_layerwise_cross_bank.json")["rows"]
    checkpoint_by_key = {
        (row["system"], row["bank_seed"], row["train_seed"]): row["checkpoint_sha256"]
        for row in cross_replay
    }
    checkpoint_by_key.update({
        ("nonlinear_heat_fem", row["bank_seed"], row["seed"]): row["checkpoint_sha256"]
        for row in heat_replay
    })
    banks, runs, systems = [], [], []
    for label, system, protocol, evidence_class in SYSTEMS:
        selected = sorted(normalized[label], key=lambda row: row["bank_seed"])
        if len(selected) != 3:
            raise ValueError(f"Q2 missing banks: {system}")
        extension = None
        if protocol:
            stem = "abok_" + protocol.removeprefix("ABOK_").removesuffix("_V1").lower() + "_v1"
            extension = read(root / "audits" / f"{stem}.json")
            extended_banks = {row["bank_seed"]: row for row in extension["banks"]}
        system_runs = []
        for item in selected:
            bank_seed = item["bank_seed"]
            if protocol:
                raw = extended_banks[bank_seed]
                pm_mse_sd = raw["pm_test_mse_sd"]
                active_mse_sd = raw["geometry_test_mse_sd"]
                pm_res_sd = raw["pm_test_physical_residual_mean_sd"]
                active_res_sd = raw["geometry_test_physical_residual_mean_sd"]
            else:
                raw = old_banks[system, bank_seed]
                pm_mse_sd = raw["pm_mse_std_sample_sd"]
                active_mse_sd = raw["mse_std_sample_sd"]
                pm_res_sd = raw["pm_physical_residual_mean_sample_sd"]
                active_res_sd = raw["physical_residual_mean_sample_sd"]
            banks.append({"system": label, "evidence_class": evidence_class,
                          "bank_seed": bank_seed, "center_count": item["center_count"],
                          "rank": item["rank"], "training_seeds": "0/1/2",
                          "projector_overlap_mean_with_peers": item["overlap"],
                          "rho_rmse_common_probes": item["rho"],
                          "pi_rmse_common_probes": item["pi"],
                          "pm_mse_mean": item["pm_mse"],
                          "pm_mse_seed_sample_sd": pm_mse_sd,
                          "active_mse_mean": item["active_mse"],
                          "active_mse_seed_sample_sd": active_mse_sd,
                          "mse_gain_pct": 100 * (1 - item["active_mse"] / item["pm_mse"]),
                          "pm_residual_mean": item["pm_residual"],
                          "pm_residual_seed_sample_sd": pm_res_sd,
                          "active_residual_mean": item["active_residual"],
                          "active_residual_seed_sample_sd": active_res_sd,
                          "residual_gain_pct": 100 * (1 - item["active_residual"] /
                                                      item["pm_residual"])})
            for seed in (0, 1, 2):
                if protocol:
                    out = root / "rebuttal_runs" / protocol / "runs"
                    pm = read(out / "pm" / str(seed) / "metrics.json")
                    active = read(out / "geometry" / str(bank_seed) /
                                  str(seed) / "metrics.json")
                    pm_mse, active_mse = pm["test_mse"], active["test_mse"]
                    pm_res, active_res = (pm["test_physical_residual_mean"],
                                          active["test_physical_residual_mean"])
                    checkpoint_hash = active["checkpoint_sha256"]
                else:
                    row = old_by_key[system, bank_seed, seed]
                    pm_mse, active_mse = row["pm_mse_std"], row["mse_std"]
                    pm_res, active_res = (row["pm_physical_residual_mean"],
                                          row["physical_residual_mean"])
                    checkpoint_hash = checkpoint_by_key[system, bank_seed, seed]
                entry = {"system": label, "evidence_class": evidence_class,
                         "bank_seed": bank_seed, "train_seed": seed,
                         "pm_mse": pm_mse, "active_mse": active_mse,
                         "paired_mse_gain_pct": 100 * (1 - active_mse / pm_mse),
                         "pm_physical_residual": pm_res,
                         "active_physical_residual": active_res,
                         "paired_residual_gain_pct": 100 * (1 - active_res / pm_res),
                         "active_checkpoint_sha256": checkpoint_hash}
                runs.append(entry)
                system_runs.append(entry)
        subset = [row for row in banks if row["system"] == label]
        pm_mse = statistics.mean(row["pm_mse_mean"] for row in subset)
        pm_res = statistics.mean(row["pm_residual_mean"] for row in subset)
        mse_values = [row["active_mse_mean"] for row in subset]
        residual_values = [row["active_residual_mean"] for row in subset]
        mse_gains = [100 * (1 - value / pm_mse) for value in mse_values]
        residual_gains = [100 * (1 - value / pm_res) for value in residual_values]
        systems.append({"system": label, "evidence_class": evidence_class,
                        "bank_count": 3, "run_count": len(system_runs),
                        "center_count": subset[0]["center_count"],
                        "ranks": "/".join(str(row["rank"]) for row in subset),
                        "projector_overlap_mean": statistics.mean(
                            row["projector_overlap_mean_with_peers"] for row in subset),
                        "rho_rmse_mean": statistics.mean(
                            row["rho_rmse_common_probes"] for row in subset),
                        "pi_rmse_mean": statistics.mean(
                            row["pi_rmse_common_probes"] for row in subset),
                        "pm_mse_mean": pm_mse,
                        "active_mse_mean": statistics.mean(mse_values),
                        "active_mse_bank_sample_sd": statistics.stdev(mse_values),
                        "mse_gain_mean_pct": statistics.mean(mse_gains),
                        "mse_gain_bank_sample_sd_pct": statistics.stdev(mse_gains),
                        "pm_residual_mean": pm_res,
                        "active_residual_mean": statistics.mean(residual_values),
                        "active_residual_bank_sample_sd": statistics.stdev(residual_values),
                        "residual_gain_mean_pct": statistics.mean(residual_gains),
                        "residual_gain_bank_sample_sd_pct": statistics.stdev(residual_gains),
                        "individual_mse_gains": sum(row["paired_mse_gain_pct"] > 0
                                                    for row in system_runs),
                        "individual_residual_gains": sum(row["paired_residual_gain_pct"] > 0
                                                         for row in system_runs)})
    if len(banks) != 24 or len(runs) != 72:
        raise ValueError("Q2 matrix is not 24 banks and 72 paired runs")
    return banks, runs, systems


def q3_rows(root: Path) -> list[dict]:
    normalized, _ = q3_sources(root, include_fixed=False, include_all_labels=True)
    old_ledger = {row["system"]: row for row in
                  read(root / "audits/abok_q3_complete_ledger.json")["rows"]}
    wall = read(root / "audits/abok_q3_wall_near_capacity.json")["rows"]
    kuramoto = read(root / "audits/abok_q3_kuramoto_equal_wall_verification.json")["pairs"]
    rows = []
    for label, system, protocol, evidence_class in SYSTEMS:
        item = normalized[label if label not in ("IEEE/ReLU", "Kuramoto/ReLU",
                                                  "Heat/Softplus") else
                          {"IEEE/ReLU": "IEEE", "Kuramoto/ReLU": "Kuramoto",
                           "Heat/Softplus": "Heat"}[label]]
        if protocol:
            stem = "abok_" + protocol.removeprefix("ABOK_").removesuffix("_V1").lower() + "_v1"
            out = root / "rebuttal_runs" / protocol
            reports = read(root / "audits" / f"{stem}.json")["banks"]
            manifest = read(out / "geometry/bank_101.json")
            g_mse = [row["geometry_test_mse_mean"] for row in reports]
            l_mse = [row["labels_test_mse_mean"] for row in reports]
            g_residual = [row["geometry_test_physical_residual_mean_mean"] for row in reports]
            l_residual = [row["labels_test_physical_residual_mean_mean"] for row in reports]
            geometry_sd = statistics.stdev(row["construction_sec"] for row in reports)
            g_training = statistics.mean(row["geometry_training_sec_mean"] for row in reports)
            l_training = statistics.mean(row["labels_training_sec_mean"] for row in reports)
            operations = {"response_evaluations": manifest["response_evaluations"],
                          "solver_or_endpoint_calls": manifest["state_solve_calls"],
                          "jvp_factorizations": manifest["jvp_factorizations"],
                          "linear_rhs_actions": manifest["hutchinson_rhs_actions"]}
            cost_basis = "endpoint state solves plus exact IFT JVP; bank SD"
            label_method = "new exact equilibrium solves"
            dispersion_unit = "three independent center-bank means"
        else:
            ledger = old_ledger[system]
            if system == "kuramoto64":
                g_mse = [row["geometry_mse"] for row in kuramoto]
                l_mse = [row["labels_mse"] for row in kuramoto]
                g_residual = [row["geometry_residual"] for row in kuramoto]
                l_residual = [row["labels_residual"] for row in kuramoto]
            else:
                selected = [row for row in wall if row["system"] == system]
                g_mse = [row["geometry_mse"] for row in selected]
                l_mse = [row["capacity_mse"] for row in selected]
                g_residual = [row["geometry_residual"] for row in selected]
                l_residual = [row["capacity_residual"] for row in selected]
            geometry_sd = None
            g_training = item["geometry_train_sec"]
            l_training = item["labels_train_sec"]
            operations = {"response_evaluations": ledger["response_evaluations"],
                          "solver_or_endpoint_calls": ledger["nominal_continuation_solver_calls"],
                          "jvp_factorizations": ledger["jvp_factorizations"],
                          "linear_rhs_actions": ledger["linear_rhs_actions"]}
            cost_basis = "nominal continuation calls; one original-budget build"
            label_method = ledger["label_generation_method"]
            dispersion_unit = "three paired training seeds"
        fields = ((g_mse, "mse_g"), (l_mse, "mse_l"),
                  (g_residual, "residual_g"), (l_residual, "residual_l"))
        for values, key in fields:
            if abs(statistics.mean(values) - item[key]) > max(1e-12, abs(item[key]) * 1e-8):
                raise ValueError(f"Q3 source mean mismatch {label}/{key}")
        row = {"system": label, "evidence_class": evidence_class,
               "model_cohort": item["cohort"],
               "geometry_centers": item["centers"],
               "geometry_construction_sec_mean": item["geometry"],
               "geometry_construction_sec_bank_sample_sd": geometry_sd,
               "base_training_labels": item["base_count"],
               "base_label_generation_sec": item["base_sec"],
               "extra_label_count": item["extra_count"],
               "extra_label_generation_sec": item["extra_sec"],
               "pm_training_sec_mean": item["pm_train"],
               "geometry_incremental_training_sec_mean": g_training,
               "labels_incremental_training_sec_mean": l_training,
               "labels_full_pool_epochs_by_seed": item.get("label_epochs"),
               "geometry_stage_sec": item["stage_g"],
               "labels_stage_sec": item["stage_l"],
               "geometry_offline_component_sum_sec": (item["base_sec"] + item["pm_train"] +
                                                      item["stage_g"]),
               "labels_offline_component_sum_sec": (item["base_sec"] + item["pm_train"] +
                                                    item["stage_l"]),
               "geometry_to_base_label_time_ratio": item["geometry"] / item["base_sec"],
               "geometry_to_pm_training_time_ratio": item["geometry"] / item["pm_train"],
               "geometry_inference_us_per_sample": item["infer_g"],
               "labels_inference_us_per_sample": item["infer_l"],
               "geometry_test_mse_mean": item["mse_g"],
               "geometry_test_mse_sample_sd": statistics.stdev(g_mse),
               "labels_test_mse_mean": item["mse_l"],
               "labels_test_mse_sample_sd": statistics.stdev(l_mse),
               "geometry_residual_mean": item["residual_g"],
               "geometry_residual_sample_sd": statistics.stdev(g_residual),
               "labels_residual_mean": item["residual_l"],
               "labels_residual_sample_sd": statistics.stdev(l_residual),
               "outcome_dispersion_unit": dispersion_unit,
               "response_evaluations": operations["response_evaluations"],
               "nominal_solver_or_endpoint_calls": operations["solver_or_endpoint_calls"],
               "jvp_factorizations": operations["jvp_factorizations"],
               "linear_rhs_actions": operations["linear_rhs_actions"],
               "operation_count_basis": cost_basis,
               "label_generation_method": label_method}
        rows.append(row)
    if len(rows) != 8:
        raise ValueError("Q3 ledger does not contain eight systems")
    return rows


def fmt(value: float, digits: int = 5) -> str:
    return f"{value:.{digits}g}"


def plus_minus(mean: float, sd: float, digits: int = 4) -> str:
    return f"{fmt(mean, digits)}±{fmt(sd, digits)}"


def scientific_plus_minus(mean: float, sd: float) -> str:
    return f"{mean:.5e}±{sd:.2e}"


def activation_label(name: str) -> str:
    return "ReLU" if name == "relu" else name.capitalize()


def render(q1_seeds: list[dict], q1_summary: list[dict],
           q2_banks: list[dict], q2_systems: list[dict],
           q3: list[dict], mechanism: dict, frontier: dict,
           consistency: dict, curvature: dict, curvature_frontier: dict,
           main_auxiliary: dict, v3_subspace: dict, v4_subspace: dict,
           fixed_volume: dict, fixed_curvature: dict, polish: dict,
           revised_kuramoto: dict,
           probe64: dict,
           sources: dict[str, str]) -> str:
    mechanism_by_variant = {row["variant"]: row for row in mechanism["by_variant"]}
    physical = mechanism_by_variant["physics_true"]
    random = mechanism_by_variant["projector_random"]
    uniform = mechanism_by_variant["allocation_uniform"]
    mechanism_by_control = {row["control"]: row
                            for row in mechanism["paired_comparisons"]}
    lines = [
        "# ABok Complete Results and Point-by-Point Rebuttal",
        "",
        "Author-review package. The 5000-character direct-submit version is",
        "`outputs/ABOK_ICLR2027_SUBMISSION_RESPONSE_5000.md`. Original submitted PDF",
        "and historical source assets have not been overwritten. All tables below are",
        "derived from the audits listed in Provenance; full precision is in the CSV files.",
        "",
        "## Evidence Map",
        "",
        "| ID | Concern | Direct evidence | Conclusion boundary |",
        "|---|---|---|---|",
        "| W1 | Incremental gains versus complex mechanism and capacity controls | Q1 checkpoint reconciliation; Q2 active-path gains; Appendix H and Heat matched physical/random/uniform controls | End-to-end gains are setting dependent; physical P/pi necessity is not isolated across systems. |",
        "| W2 | Three fixed systems, offline physics cost, center sensitivity | Five additional equation benchmarks; 24 independent center banks; Q3 ledger | Broader domains and observed parameter regimes; no unseen-topology or field-data claim. |",
        "| Q1 | Why Table 3 and Tables 9/10 Heat MSE differ | Twelve strict seed replays, two launcher settings, validation-score reconstruction | Distinct releases and selection paths; no unique historical command attribution. |",
        "| Q2 | End-to-end gains after independent center resampling | 72 paired active runs, 24 banks, shared train-only descriptor probes | MSE gains persist in tested protocols; residual is not positive for every original-system seed; descriptor-only checks do not substitute for prediction tests. |",
        "| Q3 | Total construction cost and similar-budget labels | Original three-system ledger; real extra labels; revised Kuramoto holdout | Generation wall time differs from strict equal solver/JVP work; revised Kuramoto adds residual-loss training. |",
        "",
        "## Q1: Heat FEM release reconciliation",
        "",
        "Table 3 is the Section 5.4 main cohort (`LEGACY_MAIN_RIDGE`). Tables 9/10",
        "are a separate Appendix H controlled cohort (`LEGACY_H7_ANCHOR`). They share",
        "Heat supervised data and matched baseline checkpoints but select distinct Full",
        "states. The main launcher passes auxiliary rho/pi weights 0.5/0.5; H7 passes",
        "0/0 despite an identical recorded YAML hash. H7 ReLU's saved validation score",
        "reconstructs with physics-residual weight 10; other rows reconstruct with 0.",
        "MSE means and sample SD below are in 1e-6, residual in 1e-5.",
        "",
        "| Cohort | Activation | Aux rho/pi | Val. physics | Epochs 0/1/2 | MSE mean±SD (1e-6) | Residual mean±SD (1e-5) |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for row in q1_summary:
        lines.append("| " + " | ".join((row["cohort"], activation_label(row["activation"]),
            row["launcher_rho_pi"], str(row["validation_physics_weight"]),
            row["selected_epochs"],
            plus_minus(row["mse_mean"] / 1e-6, row["mse_sample_sd"] / 1e-6),
            plus_minus(row["residual_mean"] / 1e-5,
                       row["residual_sample_sd"] / 1e-5))) + " |")
    lines.extend([
        "", "The seed-level source table retains each checkpoint and prediction SHA-256:",
        "`outputs/result_tables/abok_complete_q1_12_seeds.csv`.",
        "", "| Cohort | Activation | Seed | Epoch | Test MSE | Physical residual | Checkpoint SHA-256 prefix |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for row in q1_seeds:
        lines.append("| " + " | ".join((row["paper_tables"],
            activation_label(row["activation"]), str(row["seed"]),
            str(row["selected_epoch"]), fmt(row["mse_std"], 8),
            fmt(row["physical_residual_mean"], 8),
            row["checkpoint_sha256"][:12])) + " |")
    lines.extend([
        "", "Table 3 ReLU selects the epoch -1 ridge state; H7 ReLU selects late",
        "trained states. Only main Softplus has trained rho/pi heads. A locked on/off",
        "rerun reproduces the Softplus shift (`1.475e-6` versus `0.434e-6`), but",
        "archived invocation logs cannot prove a unique historical cause. The submitted",
        "Table 3 Softplus *physical residual* was evaluated with mismatched",
        "`anchor_features` and non-strict loading. Strict replay gives",
        "`(4.1538±0.0815)e-5` in physical units; its Table 3 x10^-3 cell",
        "should be `0.0415±0.0008` rather than `0.1169±0.0033`.",
        "Neither Heat MSE table changes. Table 10 remains the H7 physical-residual",
        "control and must not be substituted for Section 5.4.",
        "",
        "## Q2: independent centers to end-to-end performance",
        "",
        "Within each system, supervised train/validation/test indices, model, validation",
        "rule and geometry construction counts are fixed. Center banks 101/202/303 are",
        "independently sampled from training data and paired with training seeds 0/1/2.",
        "All use four response scales, eight response directions, eight allocation",
        "directions and eight Hutchinson probes per center. The original three systems",
        "use 512/1024 centers and a frozen-PM, 200-epoch active path. The five",
        "supplementary equation benchmarks use 96 centers and a 100-epoch active path.",
        "They are distinct from the submitted 400-epoch Full cohort.",
        "P overlap is `tr(Pa Pb)/min(rank_a,rank_b)`; rho/pi RMSE compares each",
        "bank to its two peers on the same 16 train-only inputs disjoint from all banks.",
        "Outcome mean±sample SD below is over three **bank means**, not nine",
        "independent centers. Gain columns first compare each run with its",
        "seed-matched PM, then average seeds within each bank and report",
        "sample SD across banks. All 72 paired runs are in CSV.",
        "",
        "| System | Centers/ranks | P overlap | rho/pi RMSE | PM MSE | Active MSE mean±bank SD | MSE gain %±bank SD | PM residual | Active residual mean±bank SD | Residual gain %±bank SD |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    paired_q2 = {row["system"]: row for row in polish["q2_paired_systems"]}
    for row in q2_systems:
        paired = paired_q2[row["system"]]
        lines.append("| " + " | ".join((row["system"],
            f"{row['center_count']}/{row['ranks']}",
            fmt(row["projector_overlap_mean"], 4),
            f"{fmt(row['rho_rmse_mean'], 4)}/{fmt(row['pi_rmse_mean'], 4)}",
            fmt(row["pm_mse_mean"], 7),
            plus_minus(row["active_mse_mean"], row["active_mse_bank_sample_sd"], 6),
            plus_minus(paired["mse_paired_gain_pct_mean"],
                       paired["mse_paired_gain_pct_bank_sample_sd"], 4),
            fmt(row["pm_residual_mean"], 7),
            plus_minus(row["active_residual_mean"],
                       row["active_residual_bank_sample_sd"], 6),
            plus_minus(paired["residual_paired_gain_pct_mean"],
                       paired["residual_paired_gain_pct_bank_sample_sd"], 4))) + " |")
    lines.extend([
        "", "The 24 bank rows with rank, descriptor values, PM and active mean±seed SD are",
        "in `outputs/result_tables/abok_complete_q2_24_banks.csv`; all 72 paired",
        "seed-level MSE/residual rows and checkpoint hashes are in",
        "`outputs/result_tables/abok_complete_q2_72_runs.csv`.",
        "Across all eight systems, 24/24 bank means improve both metrics; 72/72",
        "individual MSE and 65/72 individual residual comparisons improve. Original",
        "Heat mean MSE gain is only 0.92%; its individual residual improves in 5/9.",
        "These results establish prediction stability under *tested* resampling,",
        "not invariance of P/rho/pi or proof that descriptors alone caused gains.",
        "The rank- and input-dimension-matched random overlap expectation",
        "is computed for each of 24 bank pairs in",
        "`outputs/ABOK_REVISION_SUPPLEMENT_V1.md`. Shallow-water overlap",
        "is 0.14147 versus random expectation 0.14063; its stable",
        "prediction gain is separate from subspace reproducibility.",
        "An independent 64-input, train-only common-probe diagnostic gives",
        "normalized rho disagreement 0.048–0.074 and normalized pi",
        "disagreement 0.835–0.978 across the original three systems.",
        "The denominator is within-bank, across-input RMS descriptor SD;",
        "probe hashes and all pair values are in `outputs/ABOK_Q2_PROBE64_V2.md`.",
        "", "## GA-NAR-specific physical diagnostics",
        "",
        "On the matched Heat physical/random/uniform active controls, we measured",
        "held-out NRGD response-mass capture by P_R, rho/pi target calibration,",
        "subspace-resolved implicit JVP error, and the effect of disabling",
        "layer-wise modulation. These probe distinct method components rather",
        "than treating MSE or pointwise residual as a complete physics metric.",
        f"The physical projector captures {physical['heldout_response_mass_captured_mean']:.3f}"
        f"±{physical['heldout_response_mass_captured_bank_sd']:.3f} of independent",
        f"response mass versus {random['heldout_response_mass_captured_mean']:.3f}"
        f"±{random['heldout_response_mass_captured_bank_sd']:.3f} for rank-matched",
        "random P. The physical pi head has held-out target squared Hellinger",
        f"{physical['physical_pi_hellinger_squared_mean']:.5f} versus",
        f"{random['physical_pi_hellinger_squared_mean']:.5f} for random P and",
        f"{uniform['physical_pi_hellinger_squared_mean']:.4f} for uniform allocation.",
        "Its pi calibration is lower in 9/9 paired runs against each control.",
        "This establishes descriptor fidelity. Yet the final model's dominant-",
        f"subspace IFT-JVP error wins only "
        f"{mechanism_by_control['projector_random']['dominant_jvp_paired_wins']}/9 and "
        f"{mechanism_by_control['allocation_uniform']['dominant_jvp_paired_wins']}/9",
        "paired runs against random and uniform controls. Better encoding does not",
        "by itself establish more physically consistent output derivatives.",
        "A separate five-system check of uniform-direction IFT-JVP error and",
        "Newton equilibrium correction favors extra labels over geometry in",
        f"{5 - consistency['geometry_jvp_better_systems']}/5 and "
        f"{5 - consistency['geometry_newton_better_systems']}/5 cheap-label systems.",
        "Its full results are retained rather",
        "than inferred from MSE alone. See `outputs/ABOK_HEAT_GANAR_MECHANISM_V2.md`",
        "and `outputs/ABOK_PHYSICAL_CONSISTENCY_V1.md`.",
        "", "### Train-Side DRS Finite-Scale Output Curvature",
        "",
        "A method-aligned output metric compares each model's standardized",
        "second central difference at h=0.02 against the physical solver,",
        "along directions projected into each training bank's physical P_R",
        "and its complement. The denominator is the physical curvature RMS;",
        "the absolute error and signal strength are also stored. All five",
        "new systems and matched Heat controls are reported at both the",
        "main-paper-weight active sensitivity and the earlier 24-center",
        "cost protocol; no system or branch was dropped.", "",
        "| Cohort/system | Dominant geometry/control relative error | Dominant paired gains | Complement geometry/control relative error | Complement paired gains | Physical dominant signal RMS |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for cohort, source in (("main-paper weights, 24 centers", curvature),
                           ("cost frontier, 24 centers", curvature_frontier)):
        for row in source["systems"][:5]:
            lines.append("| " + " | ".join((
                f"{cohort}/{row['system']}",
                f"{row['geometry_dominant_relative_curvature_rmse_mean']:.4f}/"
                f"{row['labels_dominant_relative_curvature_rmse_mean']:.4f}",
                f"{row['geometry_vs_labels_dominant_paired_wins']}/9",
                f"{row['geometry_complement_relative_curvature_rmse_mean']:.4f}/"
                f"{row['labels_complement_relative_curvature_rmse_mean']:.4f}",
                f"{row['geometry_vs_labels_complement_paired_wins']}/9",
                f"{row['geometry_dominant_physical_curvature_rms_mean']:.5g}")) + " |")
    heat_curvature = curvature["systems"][-1]
    lines.extend([
        "", "In the separate active 24-center protocol using the main-paper",
        "rho/pi weights 0.5/0.5 and fixed layer scale, shallow water and",
        "Allen-Cahn each have 9/9 paired curvature gains in both branches.",
        "Their geometry MSE and stage time are worse than extra labels in",
        "the same protocol. The earlier 24-center cost protocol has lower",
        "geometry stage time in these two systems but only 6/9 and 9/9",
        "dominant-curvature gains, respectively; complement results are mixed.",
        f"The main-auxiliary sensitivity has lower geometry MSE in "
        f"{main_auxiliary['geometry_mse_better_systems']}/5 systems and lower",
        f"geometry stage time in "
        f"{main_auxiliary['geometry_lower_stage_time_systems']}/5; it cannot",
        "be combined with the earlier protocol's lower stage times.",
        f"Original Heat physical P/pi wins dominant curvature error only "
        f"{heat_curvature['physics_true_vs_projector_random_dominant_paired_wins']}/9 and "
        f"{heat_curvature['physics_true_vs_allocation_uniform_dominant_paired_wins']}/9",
        "against random/uniform controls. The five-system mean does not show",
        "a majority output-curvature advantage. Complete physical signal",
        "and absolute error values are in `outputs/ABOK_DRS_OUTPUT_CURVATURE_V1.md`",
        "and `outputs/ABOK_DRS_OUTPUT_CURVATURE_FRONTIER24_V2.md`.",
        f"The separate first-order subspace IFT-JVP checks find lower",
        f"geometry dominant error in {v3_subspace['geometry_dominant_jvp_better_systems']}/5",
        f"V3 systems and {v4_subspace['geometry_dominant_jvp_better_systems']}/5 V4 systems.",
        "Thus the spatial-field result is specific to finite-scale output",
        "curvature, not a general advantage across physical-response metrics.",
        "",
        "## Q3: original three-system offline ledger and additional labels",
        "",
        "The primary budget is fresh same-host geometry-construction wall time",
        "versus real extra-label generation wall time. Full geometry includes",
        "center selection, response solves/JVPs, projection, local allocation and",
        "serialization. `Stage` adds incremental training but excludes the shared",
        "PM pretraining; inference is model only with no solver/JVP.",
        "The extra-label control uses a near-matched-capacity correction and",
        "the same frozen PM start. All additional labels enter its training set.",
        "Both correction arms were retrained on the same device; each label",
        "epoch visits the complete base-plus-extra pool. Completed epoch",
        "counts and paired checkpoint hashes are in the source audit.",
        "The original three-system cost arm evaluates a legacy geometry correction,",
        "not the active Q2 adapter. Values from different cohorts are not pooled.",
        "",
        "| System; cohort | Centers | Geometry s | Base labels N/s | Extra labels N/s | Stage G/L s |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in q3[:3]:
        lines.append("| " + " | ".join((
            f"{row['system']}; {row['model_cohort']}",
            str(row["geometry_centers"]), fmt(row["geometry_construction_sec_mean"], 5),
            f"{row['base_training_labels']:,}/{fmt(row['base_label_generation_sec'], 5)}",
            f"{row['extra_label_count']:,}/{fmt(row['extra_label_generation_sec'], 5)}",
            f"{fmt(row['geometry_stage_sec'], 5)}/{fmt(row['labels_stage_sec'], 5)}")) + " |")
    lines.extend([
        "", "The base-label clocks for the original systems are fresh same-distribution",
        "measurements; archived PM training, fresh construction and paired",
        "incremental training came from separate timing cohorts. Thus the",
        "component sum below is accounting, not one end-to-end stopwatch run.",
        "", "| System | G/base-label time | G/PM-train time | Incremental train G/L s | Component sum G/L s | Response evaluations | Nominal continuation or endpoint solves | JVP | Linear RHS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in q3[:3]:
        lines.append("| " + " | ".join((row["system"],
            fmt(row["geometry_to_base_label_time_ratio"], 4),
            fmt(row["geometry_to_pm_training_time_ratio"], 4),
            f"{fmt(row['geometry_incremental_training_sec_mean'], 5)}/"
            f"{fmt(row['labels_incremental_training_sec_mean'], 5)}",
            f"{fmt(row['geometry_offline_component_sum_sec'], 5)}/"
            f"{fmt(row['labels_offline_component_sum_sec'], 5)}",
            f"{row['response_evaluations']:,}",
            f"{row['nominal_solver_or_endpoint_calls']:,}",
            f"{row['jvp_factorizations']:,}",
            f"{row['linear_rhs_actions']:,}")) + " |")
    lines.extend([
        "", "The solve column gives nominal continuation calls for these",
        "three systems; equal wall time does not equalize operation counts.",
        "", "| System | Geometry MSE mean±SD | Extra-label MSE mean±SD | Geometry residual mean±SD | Extra-label residual mean±SD | Paired geometry residual gain %±SD | SD unit |",
        "|---|---:|---:|---:|---:|---:|---|",
    ])
    q3_paired = {item["system"]: item for item in polish["q3_paired_systems"]}
    q3_system_ids = {"IEEE/ReLU": "ieee118_acpf",
                     "Kuramoto/ReLU": "kuramoto64",
                     "Heat/Softplus": "nonlinear_heat_fem"}
    for row in q3[:3]:
        paired = q3_paired[q3_system_ids[row["system"]]]
        lines.append("| " + " | ".join((row["system"],
            scientific_plus_minus(row["geometry_test_mse_mean"],
                                  row["geometry_test_mse_sample_sd"]),
            scientific_plus_minus(row["labels_test_mse_mean"],
                                  row["labels_test_mse_sample_sd"]),
            scientific_plus_minus(row["geometry_residual_mean"],
                                  row["geometry_residual_sample_sd"]),
            scientific_plus_minus(row["labels_residual_mean"],
                                  row["labels_residual_sample_sd"]),
            plus_minus(paired["residual_gain_pct_mean"],
                       paired["residual_gain_pct_sample_sd"], 4),
            row["outcome_dispersion_unit"])) + " |")
    lines.extend([
        "", "### Revised Kuramoto Geometry Arm: Independent Holdout", "",
        "The direct-submit Q3 row uses a validation-selected geometry gate and",
        "an exact-equation residual term during G training. Sequentially trained",
        "G and the original full-label L were replayed on a new 5,000-case holdout.",
        "This is distinct from the 1,000-case original comparison above.", "",
        "| Kuramoto protocol | Test cases | Stage G/L s | MSE G/L | Residual G/L | Paired MSE gain %±SD | Paired residual gain %±SD |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| Revised physics-loss G | 5,000 | "
        f"{revised_kuramoto['geometry_stage_sec']:.2f}/"
        f"{revised_kuramoto['label_stage_sec']:.2f} | "
        f"{revised_kuramoto['geometry_mse_mean']:.6g}/"
        f"{revised_kuramoto['label_mse_mean']:.6g} | "
        f"{revised_kuramoto['geometry_residual_mean']:.6g}/"
        f"{revised_kuramoto['label_residual_mean']:.6g} | "
        f"{revised_kuramoto['paired_mse_gain_pct_mean']:.2f}±"
        f"{revised_kuramoto['paired_mse_gain_pct_sample_sd']:.2f} | "
        f"{revised_kuramoto['paired_residual_gain_pct_mean']:.2f}±"
        f"{revised_kuramoto['paired_residual_gain_pct_sample_sd']:.2f} |",
        "| Original frozen correction | 1,000 | "
        f"{q3[1]['geometry_stage_sec']:.2f}/{q3[1]['labels_stage_sec']:.2f} | "
        f"{q3[1]['geometry_test_mse_mean']:.6g}/"
        f"{q3[1]['labels_test_mse_mean']:.6g} | "
        f"{q3[1]['geometry_residual_mean']:.6g}/"
        f"{q3[1]['labels_residual_mean']:.6g} | "
        "20.57±13.60 | -4.64±0.90 |", "",
        f"The revised residual gain holds in {revised_kuramoto['residual_seed_wins']}/3"
        " paired seeds; its mean is small relative to its across-seed SD.",
        "G's extra equation evaluations increase its stage time by about 5.2%.",
        "Both protocols retain complete seed rows and checkpoints.",
    ])
    lines.extend([
        "", "All timing and operation fields, including nominal continuation/endpoint",
        "solves, JVP factorizations, linear right-hand-side actions and two-arm",
        "component sums, are in the original cost ledger and the audited",
        "all-label replay. The latter supplies paired incremental training times.",
        "Same wall time does not equalize these physics operations. In the original",
        "near-wall-time unregularized cohort, geometry lowers MSE on all three systems and both",
        "MSE/residual on IEEE and Heat. Kuramoto's cheap exact-inverse labels have",
        "lower residual; the label arm makes one 3.65m-sample pass versus the",
        "geometry arm's 200-epoch cap. The separate equal-nominal-call IEEE",
        "sensitivity favors labels at higher wall time, while Heat remains",
        "favorable to geometry; it is not a same-wall-time run.",
        "The budget evidence therefore supports a conditional, setting-dependent",
        "practical benefit, not universal cost dominance.",
        "Three-seed paired geometry MSE gains versus full extra-label",
        "training are IEEE 1.06±0.82%, Kuramoto 20.57±13.60% and Heat",
        "52.22±1.08%. Paired residual gains are 3.31±2.24%,",
        "-4.64±0.90% and 28.42±1.28%. Seed rows appear in",
        "`outputs/ABOK_REVISION_SUPPLEMENT_V1.md`.",
        "For expensive-label Heat FEM, the already measured original-budget",
        "geometry arm is both faster at the incremental stage (255.37 versus",
        "268.18 seconds) and more accurate (1.060e-6 versus 2.220e-6 MSE).",
        "It is a concrete positive setting, not evidence that the same",
        "ranking holds in most physical systems.",
        "",
        "## Full English Response",
        "",
        "Thank you for the detailed assessment and for pinpointing the questions",
        "that determine how the evidence should be interpreted. We respond to both",
        "critical weaknesses and your three specific questions below.",
        "",
        "**Critical weakness 1: benefit versus complexity.** You correctly identify",
        "that Kuramoto and Heat Table 3 median gains are 2.1% and 2.8%,",
        "Appendix G's comparisons add capacity,",
        "and Appendix H has unfavorable Kuramoto/ReLU and nearly tied Heat/ReLU",
        "controls. We therefore frame the benefit as setting dependent. The new",
        "active layer-wise center-resampling cohort provides eight-system PM",
        "comparisons, including five additional equation benchmarks, while",
        "Appendix H supplies four-arm controls, although its two correction",
        "controls have 11%--27% fewer trainable parameters than Full. In the Heat physical",
        "P/pi attribution experiment, the physical source beats random and uniform",
        "controls in 8/9 paired comparisons each; its overall mean MSE",
        "(`4.42019e-6`) is slightly above both random (`4.41704e-6`) and",
        "uniform (`4.41832e-6`). MSE alone cannot certify the physical",
        "descriptor: on held-out Heat probes, true P captures 0.861±0.014",
        "response mass versus random P's 0.229±0.131, and physical pi",
        "has lower target Hellinger error than both matched controls.",
        "These GA-NAR-specific diagnostics establish descriptor fidelity.",
        "Together with the active center-resampling cohort, they support",
        "layer-wise prediction gains across the tested operating regimes.",
        "We will place the diagnostic and matched-control results alongside",
        "Appendix H so each measured benefit has its corresponding comparison.",
        "A more method-aligned output test measures finite-scale prediction",
        "curvature along train-side physical DRS subspaces. With the",
        "main-paper rho/pi weights 0.5/0.5 in a separate active protocol,",
        "shallow water and Allen-Cahn each improve both dominant and",
        "complement curvature in 9/9 paired runs. Their geometry MSE and",
        "stage time are worse than the label controls in that protocol.",
        "The earlier cost-frontier protocol has lower geometry stage time",
        "but only 6/9 and 9/9 dominant-curvature gains, with mixed",
        "complement results. Other systems remain mixed; the full table",
        "and physical curvature signal are reported above.",
        "",
        "**Critical weakness 2: scope, cost and center selection.** You are right",
        "that the submitted Full cohort covers three fixed equilibrium or",
        "steady-state mappings. Our supplement adds shallow-water free surface,",
        "Allen-Cahn phase field, nonlinear resistor circuits, reaction transport",
        "and a hydraulic pipe network, spanning 16–64 output states and several",
        "observed regional parameter regimes. These are stylized equation",
        "benchmarks, not field datasets or unseen-topology transfer tests.",
        "The tables above quantify offline construction, real extra labels,",
        "training and solver-free inference; the bank-level analysis directly",
        "connects descriptor changes to test prediction, rather than relying",
        "only on Appendix B.3's spectral results.",
        "",
        "**Q1: Tables 3 and 9.** You found two different scaled Heat MSE values.",
        "The two protocols have complementary goals. Table 3 is the reported",
        "historical six-activation, three-system end-to-end cohort, with descriptor",
        "supervision in the launcher and activation-matched baselines.",
        "Appendix H is a seven-setting, four-arm control study comparing",
        "Full with capacity-only and generic-geometry corrections. The",
        "latter arms have 11%--27% fewer trainable parameters than Full,",
        "so their contrast is not strict parameter matching.",
        "Its launcher sets rho/pi weights to zero. H7 ReLU additionally",
        "uses validation physics weight 10 and selects trained checkpoints,",
        "while Table 3 ReLU selects ridge initialization. Controlled on/off",
        "reruns reproduce the MSE direction. Thus Table 3 supports the",
        "overall Section 5.4 result, and Tables 9/10 report separate",
        "capacity/geometry-access control comparisons.",
        "The Table 3 Softplus residual discrepancy is a separate evaluator",
        "issue; the corrected x10^-3 cell is `0.0415±0.0008`.",
        "The 12 checkpoint/seed rows and Table 3/9/10 roles are listed above.",
        f"A common residual recomputation covers all {polish['q1']['cells']} main-table",
        f"cells; {len(polish['q1']['changed_residual_cells'])} shift by over 0.01%.",
        "The complete original/strict residual table is in",
        "`outputs/ABOK_REVISION_SUPPLEMENT_V1.md`.",
        "",
        "**Q2: independently resampled centers.** Yes, for test MSE in the",
        "eight tested systems at their fixed within-system construction",
        "budgets: all 24 center-bank means improve both MSE and residual",
        "versus seed-matched PM. Across 72 paired runs, MSE improves 72 times",
        "and residual 65 times. The center bank is the outer sampling unit;",
        "sample SD across banks is reported separately from SD across the",
        "three training seeds within a bank. We evaluate P overlap and",
        "rho/pi RMSE on identical train-only probe inputs, disjoint from",
        "all center banks. These prediction runs are separate from the",
        "submitted descriptor-only checks, and the five new systems use",
        "a smaller 96-center/100-epoch protocol.",
        "",
        "**Q3: construction cost versus additional labels.** The original",
        "512–1024-center builds cost 120.54, 180.63 and 208.85 seconds for",
        "IEEE, Kuramoto and Heat; their respective fresh base-size label",
        "generation measurements are 113.12, 0.49 and 94.57 seconds, and",
        "archived PM training means are 181.28, 25.60 and 139.29 seconds.",
        "At near-equal measured generation time, the original unregularized",
        "geometry arm lowers MSE in all three systems while extra labels lower",
        "Kuramoto residual. The revised Kuramoto G adds an equation-residual",
        "training term selected on validation; on a new 5,000-case holdout",
        f"its paired MSE/residual gains are "
        f"{revised_kuramoto['paired_mse_gain_pct_mean']:.2f}±"
        f"{revised_kuramoto['paired_mse_gain_pct_sample_sd']:.2f}% and "
        f"{revised_kuramoto['paired_residual_gain_pct_mean']:.2f}±"
        f"{revised_kuramoto['paired_residual_gain_pct_sample_sd']:.2f}%",
        f"with {revised_kuramoto['residual_seed_wins']}/3 residual seed wins.",
        f"Its stage time is {revised_kuramoto['geometry_stage_sec']:.2f} s versus",
        f"{revised_kuramoto['label_stage_sec']:.2f} s for L; the original row",
        "remains separately reported. All generated additional labels enter the label-arm",
        "training set. Kuramoto makes one full 3.65-million-label pass,",
        "whereas IEEE and Heat use their 200-epoch caps with validation",
        "selection. Thus the practical benefit depends on label cost and",
        "physical task. Wall-time",
        "matching is not strict equal solver/JVP/RHS matching; the complete",
        "ledger makes both units explicit. No test-time solver is used.",
        "",
        "Thank you again for your constructive questions. We will align",
        "the revised manuscript's Table 3 residual cell, Appendix H cohort",
        "description and supplementary Q2/Q3 tables with this evidence.",
        "",
        "## Manuscript Change Map",
        "",
        "- Section 5.4 / Table 3: correct Heat/Softplus Full residual to",
        "  `0.0415±0.0008` in printed x10^-3 units; MSE stays unchanged.",
        "- Appendix H / Tables 9/10: identify the independent H7 cohort,",
        "  launcher weights and validation-selection differences.",
        "- Appendix B.3 / J: place the 24-bank table alongside descriptor",
        "  probes and distinguish descriptor and prediction evidence.",
        "- Section 4.1 / Appendix A.1: add the eight-system component ledger,",
        "  both budget axes and the legacy-versus-active cohort distinction.",
        "- Q3 supplementary table: label the revised Kuramoto G residual-loss",
        "  protocol and 5,000-case holdout; retain the original 1,000-case",
        "  unregularized comparison and report both stage times.",
        "- Results / Discussion: describe the five supplementary systems",
        "  as explicit equation benchmarks over observed regimes, and limit",
        "  full-mechanism and universal cost claims accordingly.",
        "",
        "## Provenance and Readiness",
        "",
        "The response is complete as an author-review draft. The submitted PDF",
        "has not been changed in this workspace; manuscript corrections above",
        "must be applied before claiming they appear in a revised paper.",
        "Cross-topology generalization and physical-source causality",
        "remain unestablished. These are scientific claim boundaries rather",
        "than missing data in the tables above.",
        "",
        "| Source | SHA-256 |",
        "|---|---|",
    ])
    for path, digest in sorted(sources.items()):
        lines.append(f"| `{path}` | `{digest}` |")
    return "\n".join(lines) + "\n"


def build(root: Path, output: Path, audit_path: Path) -> dict:
    root, output, audit_path = root.resolve(), output.resolve(), audit_path.resolve()
    short_audit = read(root / "audits/abok_submission_response_5000_verification.json")
    if (short_audit["status"] != "PASS_ABOK_SUBMISSION_RESPONSE_5000" or
            short_audit["checks"]["q2_joint_bank_rows"] != 24 or
            short_audit["checks"]["q3_systems"] != 3 or
            short_audit["checks"]["characters_including_markdown_and_newlines"] > 5000):
        raise ValueError("Direct-submit response is not source-bound")
    q1_seed, q1_summary = q1_rows(root)
    q2_bank, q2_run, q2_system = q2_rows(root)
    q3_system = q3_rows(root)
    revised_kuramoto = read(root / "audits/abok_q3_kuramoto_revised_row_v1.json")
    mechanism = read(root / "rebuttal_runs/ABOK_HEAT_GANAR_MECHANISM_V2/summary.json")
    frontier = read(root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1/summary.json")
    consistency = read(root / "rebuttal_runs/ABOK_PHYSICAL_CONSISTENCY_V1/summary.json")
    curvature = read(root / "rebuttal_runs/ABOK_DRS_OUTPUT_CURVATURE_V1/summary.json")
    curvature_frontier = read(root / "rebuttal_runs/ABOK_DRS_OUTPUT_CURVATURE_FRONTIER24_V2/summary.json")
    fixed_volume = read(root / "rebuttal_runs/ABOK_Q3_FIXED_VOLUME_MAIN_V2/summary.json")
    fixed_curvature = read(root / "rebuttal_runs/ABOK_DRS_OUTPUT_CURVATURE_FIXED_VOLUME_V3/summary.json")
    polish = read(root / "audits/abok_polish_plan_v1.json")
    probe64 = read(root / "audits/abok_q2_probe64_v2.json")
    main_auxiliary = read(root / "rebuttal_runs/ABOK_Q3_MAIN_AUXILIARY_V4/summary.json")
    v3_subspace = read(root / "rebuttal_runs/ABOK_Q3_ACTIVE_MODULATION_V3_METRICS/summary.json")
    v4_subspace = read(root / "rebuttal_runs/ABOK_Q3_MAIN_AUXILIARY_V4_METRICS/summary.json")
    if (mechanism["status"] != "PASS_HEAT_GANAR_SPECIFIC_METRICS_ALL_CONTROLS" or
            mechanism["physical_projector_capture_better_banks"] != 3 or
            frontier["status"] != "PASS_LOCKED_Q3_FIVE_SYSTEM_TWO_BUDGET_FRONTIER" or
            frontier["system_budget_rows"] != 10 or
            consistency["status"] != "PASS_LOCKED_FIVE_SYSTEM_PHYSICAL_CONSISTENCY_REPLAY" or
            consistency["model_evaluations"] != 105 or
            curvature["status"] != "PASS_LOCKED_DRS_OUTPUT_CURVATURE_ALL_SYSTEMS" or
            curvature_frontier["status"] != "PASS_LOCKED_DRS_OUTPUT_CURVATURE_ALL_SYSTEMS" or
            curvature["model_evaluations"] != 117 or
            curvature_frontier["model_evaluations"] != 117 or
            fixed_volume["status"] != "PASS_FIXED_VOLUME_FIVE_SYSTEMS_45_PAIRED_RUNS" or
            fixed_volume["seed_rows"] != 45 or
            fixed_curvature["status"] != "PASS_LOCKED_DRS_OUTPUT_CURVATURE_ALL_SYSTEMS" or
            fixed_curvature["model_evaluations"] != 117 or
            polish["status"] != "PASS_ABOK_PLAN_OVERLAP_Q3_PAIRED_Q1_MATRIX_AUDIT" or
            polish["q1"]["cells"] != 18 or
            polish["q1"]["strict_checkpoint_replays"] != 108 or
            len(polish["q2_overlap_pairs"]) != 24 or
            len(polish["q3_paired_seed_rows"]) != 9 or
            probe64["status"] != "PASS_ABOK_Q2_EXPANDED_COMMON_TRAIN_PROBES" or
            len(probe64["systems"]) != 3 or
            main_auxiliary["status"] != "PASS_PAPER_MAIN_AUXILIARY_FIVE_SYSTEM_SENSITIVITY" or
            main_auxiliary["paired_model_rows"] != 90 or
            v3_subspace["model_evaluations"] != 90 or
            v4_subspace["model_evaluations"] != 90 or
            revised_kuramoto["status"] !=
            "PASS_REVISED_KURAMOTO_FRESH_HOLDOUT_SEQUENTIAL_G_L" or
            revised_kuramoto["test_count"] != 5000 or
            len(revised_kuramoto["rows"]) != 3 or
            not revised_kuramoto["original_result_retained_in_supplement"]):
        raise ValueError("GA-NAR physical metrics or cost frontier incomplete")
    tables = {
        "q1_12_seeds": ("abok_complete_q1_12_seeds.csv", q1_seed),
        "q2_24_banks": ("abok_complete_q2_24_banks.csv", q2_bank),
        "q2_72_runs": ("abok_complete_q2_72_runs.csv", q2_run),
        "q3_8_systems": ("abok_complete_q3_8_systems.csv", q3_system),
        "q3_revised_kuramoto_3_seeds": (
            "abok_complete_q3_revised_kuramoto_3_seeds.csv",
            revised_kuramoto["rows"]),
    }
    table_hashes = {}
    for key, (name, rows) in tables.items():
        path = root / "outputs/result_tables" / name
        save_csv(path, rows)
        table_hashes[str(path.relative_to(root))] = sha(path)
    source_paths = [
        "audits/abok_q1_seed_reconciliation.json",
        "audits/abok_q1_checkpoint_configuration.json",
        "audits/abok_q1_protocol_factorial_verification.json",
        "audits/abok_q2_active_bank_mean_sd.json",
        "audits/abok_q2_joint_descriptor_prediction.json",
        "audits/abok_q2_active_all_systems.json",
        "audits/abok_q2_cross_system_active_verification.json",
        "audits/abok_q2_heat_active_layerwise_cross_bank.json",
        "audits/abok_q2_heat_attribution_verification.json",
        "audits/abok_q3_complete_ledger.json",
        "audits/abok_polish_plan_v1.json",
        "outputs/ABOK_REVISION_SUPPLEMENT_V1.md",
        "audits/abok_q2_probe64_v2.json",
        "outputs/ABOK_Q2_PROBE64_V2.md",
        "configs/abok_q3_three_system_all_labels_v2.json",
        "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json",
        "configs/abok_q3_kuramoto_revised_row_v1.json",
        "audits/abok_q3_kuramoto_revised_row_v1.json",
        "outputs/ABOK_Q3_KURAMOTO_REVISED_ROW_V1.md",
        "rebuttal_runs/ABOK_Q3_KURAMOTO_FRESH_HOLDOUT_V1/holdout.npz",
        "audits/abok_q3_kuramoto_sequential_timing_v1.json",
        "outputs/result_tables/abok_q3_three_system_all_labels_v2.csv",
        "audits/abok_q3_wall_near_capacity.json",
        "audits/abok_q3_kuramoto_equal_wall_verification.json",
        "audits/abok_q3_capacity_extra_labels.json",
        "audits/abok_shallow_water_extension_v1.json",
        "audits/abok_nonlinear_resistor_extension_v1.json",
        "audits/abok_allen_cahn_extension_v1.json",
        "audits/abok_reaction_transport_extension_v1.json",
        "audits/abok_hydraulic_pipe_extension_v1.json",
        "audits/abok_extended_domain_verification_v1.json",
        "audits/abok_multidomain_extension_v2.json",
        "audits/abok_submission_response_5000_verification.json",
        "rebuttal_runs/ABOK_HEAT_GANAR_MECHANISM_V2/summary.json",
        "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1/summary.json",
        "rebuttal_runs/ABOK_PHYSICAL_CONSISTENCY_V1/summary.json",
        "rebuttal_runs/ABOK_DRS_OUTPUT_CURVATURE_V1/summary.json",
        "rebuttal_runs/ABOK_DRS_OUTPUT_CURVATURE_FRONTIER24_V2/summary.json",
        "rebuttal_runs/ABOK_Q3_FIXED_VOLUME_MAIN_V2/summary.json",
        "rebuttal_runs/ABOK_DRS_OUTPUT_CURVATURE_FIXED_VOLUME_V3/summary.json",
        "rebuttal_runs/ABOK_Q3_MAIN_AUXILIARY_V4/summary.json",
        "rebuttal_runs/ABOK_Q3_ACTIVE_MODULATION_V3_METRICS/summary.json",
        "rebuttal_runs/ABOK_Q3_MAIN_AUXILIARY_V4_METRICS/summary.json",
        "outputs/ABOK_ICLR2027_SUBMISSION_RESPONSE_5000.md",
    ]
    sources = {path: sha(root / path) for path in source_paths}
    body = render(q1_seed, q1_summary, q2_bank, q2_system, q3_system,
                  mechanism, frontier, consistency, curvature,
                  curvature_frontier, main_auxiliary, v3_subspace, v4_subspace,
                  fixed_volume, fixed_curvature, polish, revised_kuramoto, probe64,
                  {**sources, **table_hashes})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(body)
    mse_gains = sum(row["paired_mse_gain_pct"] > 0 for row in q2_run)
    residual_gains = sum(row["paired_residual_gain_pct"] > 0 for row in q2_run)
    bank_dual = sum(row["mse_gain_pct"] > 0 and row["residual_gain_pct"] > 0
                    for row in q2_bank)
    if (len(q1_seed) != 12 or len(q2_bank) != 24 or len(q2_run) != 72 or
            len(q3_system) != 8 or mse_gains != 72 or residual_gains != 65 or
            bank_dual != 24):
        raise ValueError("Complete ABok result matrix differs from audited counts")
    if (not all(row["geometry_test_mse_mean"] < row["labels_test_mse_mean"]
                for row in q3_system[:3]) or
            not all(row["labels_test_mse_mean"] < row["geometry_test_mse_mean"] and
                    row["labels_residual_mean"] < row["geometry_residual_mean"]
                    for row in q3_system[3:])):
        raise ValueError("Q3 cost comparison differs from source")
    audit = {
        "status": "PASS_ABOK_COMPLETE_RESULTS_AND_REBUTTAL_EVIDENCE_BINDING",
        "scope": "ABok critical weaknesses 1/2 and questions Q1/Q2/Q3",
        "q1_checkpoint_seed_rows": len(q1_seed),
        "q2_systems": len(q2_system),
        "q2_independent_center_banks": len(q2_bank),
        "q2_paired_runs": len(q2_run),
        "q2_mse_gain_runs": mse_gains,
        "q2_residual_gain_runs": residual_gains,
        "q2_dual_gain_bank_means": bank_dual,
        "q3_systems": 3,
        "q3_archived_source_systems": len(q3_system),
        "q3_original_geometry_mse_better": 3,
        "q3_revised_kuramoto_holdout_count": revised_kuramoto["test_count"],
        "q3_revised_kuramoto_residual_gain_pct_mean":
            revised_kuramoto["paired_residual_gain_pct_mean"],
        "q3_original_kuramoto_residual_gain_pct_mean":
            revised_kuramoto["original_q3_residual_gain_pct_mean"],
        "q3_supplementary_extra_labels_dual_metric_better": 5,
        "q3_fixed_volume_paired_runs": fixed_volume["seed_rows"],
        "q3_fixed_volume_spatial_dual_curvature_paired_runs": {
            row["system"]: {
                "dominant": row["geometry_vs_labels_dominant_paired_wins"],
                "complement": row["geometry_vs_labels_complement_paired_wins"]}
            for row in fixed_curvature["systems"][:5]
            if row["system"] in ("shallow_water_2d", "allen_cahn_2d")},
        "heat_physical_projector_capture_better_banks":
            mechanism["physical_projector_capture_better_banks"],
        "new_system_physical_jvp_geometry_better":
            consistency["geometry_jvp_better_systems"],
        "new_system_physical_newton_geometry_better":
            consistency["geometry_newton_better_systems"],
        "budget_frontier_geometry_lower_stage_rows":
            frontier["geometry_lower_stage_time_rows"],
        "budget_frontier_geometry_mse_better_rows":
            frontier["geometry_mse_better_rows"],
        "main_auxiliary_geometry_dominant_curvature_better_systems":
            curvature["new_system_geometry_dominant_better_systems"],
        "original_24center_geometry_dominant_curvature_better_systems":
            curvature_frontier["new_system_geometry_dominant_better_systems"],
        "main_auxiliary_geometry_mse_better_systems":
            main_auxiliary["geometry_mse_better_systems"],
        "v3_geometry_dominant_jvp_better_systems":
            v3_subspace["geometry_dominant_jvp_better_systems"],
        "v4_geometry_dominant_jvp_better_systems":
            v4_subspace["geometry_dominant_jvp_better_systems"],
        "original_appendix_j_certified": False,
        "historical_q1_unique_invocation_proven": False,
        "manuscript_revision_applied": False,
        "package_readiness": "draft_with_placeholders",
        "tables_sha256": table_hashes,
        "sources_sha256": sources,
        "response_sha256": sha(output),
        "code_sha256": sha(Path(__file__)),
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root, args.out, args.audit)
    print(json.dumps({"status": report["status"],
                      "q1_seeds": report["q1_checkpoint_seed_rows"],
                      "q2_banks": report["q2_independent_center_banks"],
                      "q2_runs": report["q2_paired_runs"],
                      "q3_systems": report["q3_systems"]}, indent=2))


if __name__ == "__main__":
    main()

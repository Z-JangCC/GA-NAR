"""Recompute ABok Q1-Q3 summaries from frozen replay and run audits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"empty output: {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def q1(root: Path) -> tuple[list[dict], list[Path]]:
    paths = [root / "audits/replay_main_heat.csv", root / "audits/replay_h7_heat.csv"]
    protocols = ("LEGACY_MAIN_RIDGE", "LEGACY_H7_ANCHOR")
    rows = []
    baselines = {}
    for path, protocol in zip(paths, protocols):
        source = read_csv(path)
        if len(source) != 12 or {r["protocol_id"] for r in source} != {protocol}:
            raise ValueError(f"incomplete Heat replay: {path}")
        for activation in ("relu", "softplus"):
            for role, model in (("baseline", f"pm_{activation}"),
                                ("full_label", f"ganar_{activation}")):
                group = sorted((r for r in source if r["activation"] == activation
                                and r["model"] == model), key=lambda r: int(r["seed"]))
                if [int(r["seed"]) for r in group] != [0, 1, 2]:
                    raise ValueError(f"missing Heat seed: {protocol}/{model}")
                if max(float(r["mse_relative_error"]) for r in group) > 1e-10:
                    raise ValueError(f"Heat MSE replay mismatch: {protocol}/{model}")
                predictions = tuple(r["prediction_sha256"] for r in group)
                if role == "baseline":
                    if activation in baselines and predictions != baselines[activation]:
                        raise ValueError(f"Heat baseline differs across protocols: {activation}")
                    baselines[activation] = predictions
                rows.append({
                    "protocol": protocol, "activation": activation, "model_role": role,
                    "seeds": "0;1;2", "mse_mean": statistics.mean(
                        float(r["replayed_mse"]) for r in group),
                    "mse_sample_sd": statistics.stdev(
                        float(r["replayed_mse"]) for r in group),
                    "residual_mean": statistics.mean(
                        float(r["replayed_residual_norm_mean"]) for r in group),
                    "residual_sample_sd": statistics.stdev(
                        float(r["replayed_residual_norm_mean"]) for r in group),
                    "prediction_hashes": ";".join(predictions),
                    "source_csv_sha256": digest(path),
                })
    for activation in ("relu", "softplus"):
        full = [r for r in rows if r["activation"] == activation
                and r["model_role"] == "full_label"]
        if full[0]["prediction_hashes"] == full[1]["prediction_hashes"]:
            raise ValueError(f"Heat Full predictions unexpectedly identical: {activation}")
    return rows, paths


def q2(root: Path) -> tuple[list[dict], list[dict], list[dict], list[Path]]:
    model_path = root / "audits/e04r_exploratory_verification.json"
    overlap_path = root / "audits/e04r_rank_aligned_v1.json"
    model = json.loads(model_path.read_text())
    overlap = json.loads(overlap_path.read_text())
    if (model["jobs"] != 27 or model["paper_faithful_result"] or
            not model["physical_residual_result"] or overlap["bank_rows"] != 9):
        raise ValueError("E04-R is not a verified 27-run exploratory matrix")
    expected = {(s, b, t) for s in model["systems"] for b in (101, 202, 303)
                for t in (0, 1, 2)}
    actual = {(r["system"], r["bank_seed"], r["train_seed"]) for r in model["rows"]}
    if actual != expected or len(model["rows"]) != 27:
        raise ValueError("E04-R factorial matrix has missing or duplicate rows")
    by_bank = {(r["system"], r["bank_seed"]): r for r in overlap["bank_rows_data"]}
    if set(by_bank) != {(s, b) for s in model["systems"] for b in (101, 202, 303)}:
        raise ValueError("E04-R projector rows do not match model banks")
    bank_rows = []
    system_rows = []
    same_rank_rows = []
    for system in model["systems"]:
        for bank in (101, 202, 303):
            members = [r for r in model["rows"] if r["system"] == system
                       and r["bank_seed"] == bank]
            linked = by_bank[(system, bank)]
            mse_mean = statistics.mean(r["mse_std"] for r in members)
            residual_mean = statistics.mean(r["prediction_residual_mean"] for r in members)
            if (abs(mse_mean - linked["mse_mean"]) > 1e-12 or
                    abs(residual_mean - linked["residual_mean"]) > 1e-12 or
                    {r["rank"] for r in members} != {linked["rank"]}):
                raise ValueError(f"E04-R bank summary mismatch: {system}/{bank}")
            bank_rows.append({"system": system, "bank_seed": bank,
                              "rank": linked["rank"], "train_seed_count": 3,
                              "mse_mean": mse_mean,
                              "mse_within_bank_sample_sd": statistics.stdev(
                                  r["mse_std"] for r in members),
                              "residual_mean": residual_mean,
                              "residual_within_bank_sample_sd": statistics.stdev(
                                  r["prediction_residual_mean"] for r in members),
                              "mean_min_rank_overlap": linked["mean_min_rank_overlap"]})
        selected = [r for r in bank_rows if r["system"] == system]
        for i, left in enumerate(selected):
            for right in selected[i + 1:]:
                if left["rank"] != right["rank"]:
                    continue
                pair_mse_mean = (left["mse_mean"] + right["mse_mean"]) / 2
                same_rank_rows.append({
                    "system": system, "bank_a": left["bank_seed"],
                    "bank_b": right["bank_seed"], "common_rank": left["rank"],
                    "bank_a_mse_mean": left["mse_mean"],
                    "bank_b_mse_mean": right["mse_mean"],
                    "absolute_mse_mean_difference": abs(left["mse_mean"] - right["mse_mean"]),
                    "mse_range_pct_of_pair_mean": 100 * abs(
                        left["mse_mean"] - right["mse_mean"]) / pair_mse_mean,
                    "bank_a_residual_mean": left["residual_mean"],
                    "bank_b_residual_mean": right["residual_mean"],
                    "posthoc_same_rank_pair": True,
                })
        means = [r["mse_mean"] for r in selected]
        residuals = [r["residual_mean"] for r in selected]
        system_rows.append({
            "system": system, "bank_count": 3, "train_seeds_per_bank": 3,
            "ranks": ";".join(str(r["rank"]) for r in selected),
            "grand_mse_mean": statistics.mean(means),
            "bank_mse_min": min(means), "bank_mse_max": max(means),
            "bank_mse_sample_sd": statistics.stdev(means),
            "bank_mse_range_pct_of_grand_mean": 100 * (max(means) - min(means)) / statistics.mean(means),
            "grand_residual_mean": statistics.mean(residuals),
            "bank_residual_min": min(residuals), "bank_residual_max": max(residuals),
            "bank_residual_sample_sd": statistics.stdev(residuals),
            "bank_residual_range_pct_of_grand_mean": 100 * (max(residuals) - min(residuals)) / statistics.mean(residuals),
            "minimum_pairwise_rank_aligned_overlap": min(
                r["min_rank_overlap"] for r in overlap["pairwise"] if r["system"] == system),
            "paper_faithful": False,
        })
    if len(same_rank_rows) != 3:
        raise ValueError("expected exactly one same-rank bank pair per system")
    return bank_rows, system_rows, same_rank_rows, [model_path, overlap_path]


def q3(root: Path) -> tuple[list[dict], list[Path]]:
    ieee_path = root / "audits/e05_ieee_cost_v2_training.json"
    heat_path = root / "audits/e05_heat_equal_solver_training_verification.json"
    ieee_v3_path = root / "audits/abok_e05_ieee_equal_calls_training_verification.json"
    geometry_paths = [root / "audits/e05_v2_geometry_cost.json",
                      root / "audits/e05_heat_geometry_cost_verification.json"]
    entries = [(ieee_path, "ieee118_acpf", 200000, 327680, "IEEE_V2_NEAR_WALL"),
               (ieee_v3_path, "ieee118_acpf", 327680, 327680, "IEEE_V3_EQUAL_NOMINAL_CALLS"),
               (heat_path, "nonlinear_heat_fem", 163840, 163840, "HEAT_EQUAL_NOMINAL_CALLS")]
    audits = [json.loads(path.read_text()) for path, *_ in entries]
    if any(a["jobs"] != 9 or a["test_used_for_selection"] or a["paper_faithful_result"]
           or len(a["rows"]) != 9 for a in audits):
        raise ValueError("E05 comparison has incomplete or unqualified cohorts")
    if (audits[1]["status"] != "PASS_IEEE_V3_NOMINAL_CALL_MATCHED_TRAINING_NOT_PAPER_CLAIM" or
            not audits[1]["nominal_solver_calls_matched"] or
            audits[1]["strict_wall_time_matched"]):
        raise ValueError("IEEE v3 call-matched cohort is not verified")
    rows = []
    for audit, (source_path, system, label_calls, geometry_calls, protocol) in zip(
            audits, entries):
        cohorts = audit["by_cohort"]
        baseline = cohorts["baseline_n"]
        extra = (cohorts.get("baseline_nplus_v2") or
                 cohorts.get("baseline_nplus_v3") or
                 cohorts.get("baseline_nplus"))
        candidate = cohorts["candidate_n_locked"]
        if extra is None:
            raise ValueError(f"E05 extra-label cohort missing: {system}")
        rows.append({
            "system": system, "budget_protocol": protocol,
            "comparison_type": "structural_candidate_vs_no_geometry_extra_labels",
            "extra_labels": audit.get("label_count", audit.get("extra_label_count")),
            "geometry_wall_sec": audit["geometry_wall_sec"],
            "labels_wall_sec": audit["label_wall_sec"],
            "label_to_geometry_wall_ratio": audit["label_wall_sec"] / audit["geometry_wall_sec"],
            "geometry_nominal_solver_calls": geometry_calls,
            "labels_nominal_solver_calls": label_calls,
            "label_to_geometry_call_ratio": label_calls / geometry_calls,
            "baseline_n_training_wall_mean_sec": baseline["training_wall_mean_sec"],
            "baseline_nplus_training_wall_mean_sec": extra["training_wall_mean_sec"],
            "candidate_n_training_wall_mean_sec": candidate["training_wall_mean_sec"],
            "geometry_plus_candidate_training_wall_sec": (
                audit["geometry_wall_sec"] + candidate["training_wall_mean_sec"]),
            "labels_plus_baseline_nplus_training_wall_sec": (
                audit["label_wall_sec"] + extra["training_wall_mean_sec"]),
            "baseline_n_mse_mean": baseline["mse_mean"],
            "baseline_nplus_mse_mean": extra["mse_mean"],
            "candidate_n_mse_mean": candidate["mse_mean"],
            "baseline_n_residual_mean": baseline["residual_mean"],
            "baseline_nplus_residual_mean": extra["residual_mean"],
            "candidate_n_residual_mean": candidate["residual_mean"],
            "candidate_over_extra_mse_ratio": candidate["mse_mean"] / extra["mse_mean"],
            "candidate_over_extra_residual_ratio": candidate["residual_mean"] / extra["residual_mean"],
            "paper_faithful": False,
            "source_audit_sha256": digest(source_path),
        })
    legacy_path = root / "audits/abok_e05_legacy_heat_verification.json"
    legacy = json.loads(legacy_path.read_text())
    if (legacy["status"] != "PASS_HEAT_LEGACY_EQUAL_NOMINAL_CALLS_REPLAY" or
            legacy["jobs"] != 6 or not legacy["nominal_solver_calls_matched"] or
            legacy["strict_wall_time_matched"] or legacy["test_used_for_selection"]):
        raise ValueError("legacy Heat Q3 audit is incomplete")
    legacy_extra = legacy["by_variant"]["legacy_nplus"]
    legacy_base = legacy["by_variant"]["legacy_n"]
    rows.append({
        "system": "nonlinear_heat_fem", "budget_protocol": "HEAT_LEGACY_EQUAL_NOMINAL_CALLS",
        "comparison_type": "geometry_model_plus_extra_labels_not_budget_alternative",
        "extra_labels": legacy["label_count"],
        "geometry_wall_sec": legacy["geometry_wall_sec"],
        "labels_wall_sec": legacy["label_wall_sec"],
        "label_to_geometry_wall_ratio": legacy["label_wall_sec"] / legacy["geometry_wall_sec"],
        "geometry_nominal_solver_calls": 163840,
        "labels_nominal_solver_calls": 163840,
        "label_to_geometry_call_ratio": 1.0,
        "baseline_n_training_wall_mean_sec": legacy_base["training_wall_mean_sec"],
        "baseline_nplus_training_wall_mean_sec": legacy_extra["training_wall_mean_sec"],
        "candidate_n_training_wall_mean_sec": None,
        "geometry_plus_candidate_training_wall_sec": None,
        "labels_plus_baseline_nplus_training_wall_sec": legacy["label_wall_sec"] + legacy_extra["training_wall_mean_sec"],
        "baseline_n_mse_mean": legacy_base["mse_mean"],
        "baseline_nplus_mse_mean": legacy_extra["mse_mean"],
        "candidate_n_mse_mean": None,
        "baseline_n_residual_mean": legacy_base["residual_mean"],
        "baseline_nplus_residual_mean": legacy_extra["residual_mean"],
        "candidate_n_residual_mean": None,
        "candidate_over_extra_mse_ratio": None,
        "candidate_over_extra_residual_ratio": None,
        "paper_faithful": False,
        "source_audit_sha256": digest(legacy_path),
    })
    ieee_legacy_path = root / "audits/abok_e05_legacy_ieee_verification.json"
    ieee_legacy = json.loads(ieee_legacy_path.read_text())
    if (ieee_legacy["status"] != "PASS_IEEE_LEGACY_EQUAL_NOMINAL_CALLS_REPLAY" or
            ieee_legacy["jobs"] != 6 or not ieee_legacy["nominal_solver_calls_matched"] or
            ieee_legacy["strict_wall_time_matched"] or ieee_legacy["test_used_for_selection"]):
        raise ValueError("legacy IEEE Q3 audit is incomplete")
    ieee_extra = ieee_legacy["by_variant"]["legacy_nplus"]
    ieee_base = ieee_legacy["by_variant"]["legacy_n"]
    rows.append({
        "system": "ieee118_acpf", "budget_protocol": "IEEE_LEGACY_EQUAL_NOMINAL_CALLS",
        "comparison_type": "geometry_model_plus_extra_labels_not_budget_alternative",
        "extra_labels": ieee_legacy["label_count"],
        "geometry_wall_sec": ieee_legacy["geometry_wall_sec"],
        "labels_wall_sec": ieee_legacy["label_wall_sec"],
        "label_to_geometry_wall_ratio": ieee_legacy["label_wall_sec"] / ieee_legacy["geometry_wall_sec"],
        "geometry_nominal_solver_calls": 327680,
        "labels_nominal_solver_calls": 327680,
        "label_to_geometry_call_ratio": 1.0,
        "baseline_n_training_wall_mean_sec": ieee_base["training_wall_mean_sec"],
        "baseline_nplus_training_wall_mean_sec": ieee_extra["training_wall_mean_sec"],
        "candidate_n_training_wall_mean_sec": None,
        "geometry_plus_candidate_training_wall_sec": None,
        "labels_plus_baseline_nplus_training_wall_sec": ieee_legacy["label_wall_sec"] + ieee_extra["training_wall_mean_sec"],
        "baseline_n_mse_mean": ieee_base["mse_mean"],
        "baseline_nplus_mse_mean": ieee_extra["mse_mean"],
        "candidate_n_mse_mean": None,
        "baseline_n_residual_mean": ieee_base["residual_mean"],
        "baseline_nplus_residual_mean": ieee_extra["residual_mean"],
        "candidate_n_residual_mean": None,
        "candidate_over_extra_mse_ratio": None,
        "candidate_over_extra_residual_ratio": None,
        "paper_faithful": False,
        "source_audit_sha256": digest(ieee_legacy_path),
    })
    fair_path = root / "audits/abok_q3_fair_warm_baseline.json"
    fair = json.loads(fair_path.read_text())
    if (fair["status"] != "PASS_FAIR_WARM_BASELINE_SIX_RUNS_EXPLORATORY" or
            len(fair["rows"]) != 6 or fair["test_used_for_selection"] or
            fair["paper_faithful_result"]):
        raise ValueError("warm-start no-geometry budget alternative is incomplete")
    for cohort in fair["by_system"]:
        system = cohort["system"]
        geometry_wall = cohort["geometry_build_sec"]
        label_wall = cohort["extra_label_generation_sec"]
        calls = cohort["nominal_calls_each"]
        extra_n = 32768 if system == "ieee118_acpf" else 40960
        rows.append({
            "system": system,
            "budget_protocol": "FAIR_WARM_NO_GEOMETRY_EQUAL_NOMINAL_CALLS",
            "comparison_type": "legacy_geometry_n_vs_no_geometry_warm_baseline_nplus",
            "extra_labels": extra_n,
            "geometry_wall_sec": geometry_wall,
            "labels_wall_sec": label_wall,
            "label_to_geometry_wall_ratio": label_wall / geometry_wall,
            "geometry_nominal_solver_calls": calls,
            "labels_nominal_solver_calls": calls,
            "label_to_geometry_call_ratio": 1.0,
            "baseline_n_training_wall_mean_sec": None,
            "baseline_nplus_training_wall_mean_sec": (
                cohort["labels_plus_training_sec"] - label_wall),
            "candidate_n_training_wall_mean_sec": (
                cohort["geometry_plus_training_sec"] - geometry_wall),
            "geometry_plus_candidate_training_wall_sec": cohort["geometry_plus_training_sec"],
            "labels_plus_baseline_nplus_training_wall_sec": cohort["labels_plus_training_sec"],
            "baseline_n_mse_mean": cohort["baseline_n_mse_mean"],
            "baseline_nplus_mse_mean": cohort["baseline_nplus_mse_mean"],
            "candidate_n_mse_mean": cohort["geometry_legacy_n_mse_mean"],
            "baseline_n_residual_mean": cohort["baseline_n_residual_mean"],
            "baseline_nplus_residual_mean": cohort["baseline_nplus_residual_mean"],
            "candidate_n_residual_mean": cohort["geometry_legacy_n_residual_mean"],
            "candidate_over_extra_mse_ratio": (cohort["geometry_legacy_n_mse_mean"] /
                                               cohort["baseline_nplus_mse_mean"]),
            "candidate_over_extra_residual_ratio": (cohort["geometry_legacy_n_residual_mean"] /
                                                    cohort["baseline_nplus_residual_mean"]),
            "paper_faithful": False,
            "source_audit_sha256": digest(fair_path),
        })
    capacity_path = root / "audits/abok_q3_capacity_extra_labels.json"
    capacity = json.loads(capacity_path.read_text())
    if (capacity["status"] != "PASS_CAPACITY_MATCHED_EXTRA_LABELS_SIX_RUNS_EXPLORATORY" or
            len(capacity["rows"]) != 6 or capacity["test_used_for_selection"] or
            capacity["paper_faithful_result"]):
        raise ValueError("capacity-matched no-geometry budget alternative is incomplete")
    fair_by_system = {r["system"]: r for r in fair["by_system"]}
    for cohort in capacity["by_system"]:
        system = cohort["system"]
        reference = fair_by_system[system]
        geometry_wall = reference["geometry_build_sec"]
        label_wall = reference["extra_label_generation_sec"]
        calls = cohort["nominal_calls_each"]
        rows.append({
            "system": system,
            "budget_protocol": "CAPACITY_MATCHED_NO_GEOMETRY_EQUAL_NOMINAL_CALLS",
            "comparison_type": "legacy_geometry_n_vs_no_geometry_capacity_nplus",
            "extra_labels": 32768 if system == "ieee118_acpf" else 40960,
            "geometry_wall_sec": geometry_wall,
            "labels_wall_sec": label_wall,
            "label_to_geometry_wall_ratio": label_wall / geometry_wall,
            "geometry_nominal_solver_calls": calls,
            "labels_nominal_solver_calls": calls,
            "label_to_geometry_call_ratio": 1.0,
            "baseline_n_training_wall_mean_sec": None,
            "baseline_nplus_training_wall_mean_sec": (
                cohort["labels_plus_training_sec"] - label_wall),
            "candidate_n_training_wall_mean_sec": (
                cohort["geometry_plus_training_sec"] - geometry_wall),
            "geometry_plus_candidate_training_wall_sec": cohort["geometry_plus_training_sec"],
            "labels_plus_baseline_nplus_training_wall_sec": cohort["labels_plus_training_sec"],
            "baseline_n_mse_mean": reference["baseline_n_mse_mean"],
            "baseline_nplus_mse_mean": cohort["capacity_nplus_mse_mean"],
            "candidate_n_mse_mean": cohort["geometry_legacy_n_mse_mean"],
            "baseline_n_residual_mean": reference["baseline_n_residual_mean"],
            "baseline_nplus_residual_mean": cohort["capacity_nplus_residual_mean"],
            "candidate_n_residual_mean": cohort["geometry_legacy_n_residual_mean"],
            "candidate_over_extra_mse_ratio": (cohort["geometry_legacy_n_mse_mean"] /
                                               cohort["capacity_nplus_mse_mean"]),
            "candidate_over_extra_residual_ratio": (cohort["geometry_legacy_n_residual_mean"] /
                                                    cohort["capacity_nplus_residual_mean"]),
            "paper_faithful": False,
            "source_audit_sha256": digest(capacity_path),
        })
    return rows, [ieee_path, ieee_v3_path, heat_path, legacy_path, ieee_legacy_path, fair_path, capacity_path, *geometry_paths,
                  root / "configs/abok_e04r_legacy_path_v1.json",
                  root / "audits/e05_heat_equal_solver_label_quality.json",
                  root / "audits/abok_e05_ieee_equal_calls_label_quality.json",
                  root / "audits/abok_e05_ieee_equal_calls_label_quality_recheck.json",
                  root / "configs/abok_e05_ieee_equal_calls_v3.json"]


def build(root: Path) -> dict:
    root = root.resolve()
    out = root / "outputs/result_tables"
    out.mkdir(parents=True, exist_ok=True)
    heat, heat_paths = q1(root)
    q1_diag_path = root / "audits/abok_q1_protocol_factorial_verification.json"
    q1_launcher_path = root / "audits/abok_q1_protocol_diagnostic.json"
    q1_checkpoint_path = root / "audits/abok_q1_checkpoint_configuration.json"
    q1_checkpoint = json.loads(q1_checkpoint_path.read_text())
    if (q1_checkpoint["status"] != "PASS_HEAT_CHECKPOINT_SELECTION_TERMS" or
            len(q1_checkpoint["rows"]) != 12):
        raise ValueError("original Heat checkpoint selection terms are incomplete")
    q1_relu_path = root / "audits/abok_q1_relu_aux_physics_v2_verification.json"
    q1_relu = json.loads(q1_relu_path.read_text())
    if (q1_relu["status"] != "PASS_TWELVE_RELU_AUX_PHYSICS_CHECKPOINT_REPLAYS" or
            len(q1_relu["rows"]) != 12 or len(q1_relu["paired_differences"]) != 3 or
            not all(row["aux05_physics0_and_10_same_checkpoint"]
                    for row in q1_relu["paired_differences"]) or
            q1_relu["test_used_for_selection"] or q1_relu["historical_command_proven"]):
        raise ValueError("paired Heat/ReLU auxiliary-physics diagnosis is incomplete")
    q1_launcher = json.loads(q1_launcher_path.read_text())
    if q1_launcher["status"] != "PASS_Q1_LAUNCHER_FLAGS_AND_INIT_ORDER_DIAGNOSTIC":
        raise ValueError("Q1 launcher audit is incomplete")
    q1_diag = json.loads(q1_diag_path.read_text())
    if (q1_diag["status"] != "PASS_Q1_FACTORIAL_CHECKPOINT_REPLAY" or
            q1_diag["jobs"] != 4 or q1_diag["test_used_for_selection"] or
            q1_diag["historical_command_proven"]):
        raise ValueError("Q1 launcher-factorial diagnostic is incomplete")
    q1_seeds_path = root / "audits/abok_q1_seed_reconciliation.json"
    q1_seeds = json.loads(q1_seeds_path.read_text())
    q1_seeds_table = out / "abok_q1_seed_reconciliation.csv"
    if (q1_seeds["status"] != "PASS_Q1_12_HEAT_FULL_SEED_CHECKPOINT_RECONCILIATION" or
            len(q1_seeds["rows"]) != 12 or
            q1_seeds["section_5_4_source"] != "Table 3 / LEGACY_MAIN_RIDGE" or
            q1_seeds["source_sha256"]["table"] != digest(q1_seeds_table)):
        raise ValueError("Q1 per-seed Heat Table 3/9/10 audit is incomplete")
    banks, systems, same_rank, stability_paths = q2(root)
    legacy_path = root / "audits/abok_e04r_legacy_path_verification.json"
    legacy = json.loads(legacy_path.read_text())
    if (legacy["status"] != "PASS_27_LEGACY_PATH_CHECKPOINT_REPLAY_NOT_PAPER_FAITHFUL" or
            legacy["jobs"] != 27 or legacy["bank_count"] != 9 or
            legacy["test_used_for_selection"] or legacy["paper_faithful_result"]):
        raise ValueError("legacy-path E04-R audit is incomplete")
    legacy_tables = [out / f"abok_q2_legacy_path_{suffix}.csv" for suffix in
                     ("per_seed", "per_seed_by_bank", "per_seed_by_system")]
    if any(not path.is_file() for path in legacy_tables):
        raise ValueError("legacy-path E04-R tables are missing")
    budget, budget_paths = q3(root)
    wall_near_path = root / "audits/abok_q3_wall_near_capacity.json"
    wall_near_table = out / "abok_q3_wall_near_capacity_per_seed.csv"
    wall_near = json.loads(wall_near_path.read_text())
    if (wall_near["status"] != "PASS_SIX_WALL_NEAR_CAPACITY_REPLAYS_EXPLORATORY" or
            len(wall_near["rows"]) != 6 or len(wall_near["by_system"]) != 2 or
            wall_near["test_used_for_selection"] or wall_near["paper_faithful_result"] or
            wall_near["source_sha256"]["table"] != digest(wall_near_table)):
        raise ValueError("Q3 wall-near capacity audit is incomplete")
    kuramoto_path = root / "audits/abok_q3_kuramoto_equal_wall_verification.json"
    kuramoto = json.loads(kuramoto_path.read_text())
    q3_three_path = root / "audits/abok_q3_three_system_budget.json"
    q3_three = json.loads(q3_three_path.read_text())
    q3_three_table = out / "abok_q3_three_system_budget.csv"
    if (kuramoto["status"] != "PASS_KURAMOTO_EQUAL_WALL_SIX_CHECKPOINT_REPLAYS_EXPLORATORY" or
            len(kuramoto["pairs"]) != 3 or kuramoto["test_used_for_selection"] or
            abs(kuramoto["labels_generation_wall_sec"] /
                kuramoto["geometry_construction_wall_sec"] - 1) > .05 or
            not kuramoto["geometry_mse_mean"] < kuramoto["labels_mse_mean"] or
            not kuramoto["geometry_residual_mean"] > kuramoto["labels_residual_mean"] or
            q3_three["status"] != "PASS_THREE_SYSTEM_ORIGINAL_BUDGET_COST_AND_OUTCOMES" or
            len(q3_three["rows"]) != 3 or
            q3_three["source_sha256"]["kuramoto"] != digest(kuramoto_path) or
            q3_three["source_sha256"]["prior"] != digest(wall_near_path) or
            q3_three["source_sha256"]["table"] != digest(q3_three_table)):
        raise ValueError("Q3 three-system original-budget audit is incomplete")
    q3_ledger_path = root / "audits/abok_q3_complete_ledger.json"
    q3_ledger = json.loads(q3_ledger_path.read_text())
    q3_ledger_table = out / "abok_q3_complete_ledger.csv"
    if (q3_ledger["status"] != "PASS_Q3_THREE_SYSTEM_PHYSICAL_OPERATION_AND_TIME_LEDGER" or
            len(q3_ledger["rows"]) != 3 or
            q3_ledger["source_sha256"]["budget"] != digest(q3_three_path) or
            q3_ledger["source_sha256"]["table"] != digest(q3_ledger_table)):
        raise ValueError("Q3 physical cost ledger is incomplete")
    v21_budget_path = root / "audits/abok_q3_v21_wall_capacity_verification.json"
    v21_budget = json.loads(v21_budget_path.read_text())
    if (v21_budget["status"] != "PASS_V21_WALL_CAPACITY_SIX_CHECKPOINT_REPLAYS_EXPLORATORY" or
            len(v21_budget["pairs"]) != 3 or v21_budget["geometry_mse_wins"] != 0 or
            v21_budget["geometry_residual_wins"] != 0 or
            v21_budget["geometry_plus_training_sec"] >= v21_budget["labels_plus_training_sec"] or
            v21_budget["test_used_for_selection"]):
        raise ValueError("V21 cost/accuracy tradeoff audit is incomplete")
    total_stage_path = root / "audits/abok_q3_v21_total_stage_time_verification.json"
    total_stage = json.loads(total_stage_path.read_text())
    if (total_stage["status"] != "PASS_V21_90_EPOCH_LABEL_CHECKPOINT_REPLAY_EXPLORATORY" or
            len(total_stage["rows"]) != 3 or not total_stage["time_matched_within_five_percent"] or
            total_stage["geometry_mse_wins"] != 0 or
            total_stage["geometry_residual_wins"] != 0 or
            total_stage["test_used_for_selection"]):
        raise ValueError("V21 matched-total-stage comparison is incomplete")
    base_cost_path = root / "audits/abok_q3_base_label_cost.json"
    base_cost = json.loads(base_cost_path.read_text())
    if (base_cost["status"] != "PASS_BASE_LABEL_GEOMETRY_TRAIN_COST_LEDGER" or
            len(base_cost["rows"]) != 2):
        raise ValueError("training-size label versus geometry cost ledger is incomplete")
    full_ieee_cost_path = (root / "rebuttal_runs/ABOK_Q3_IEEE_FULL_GEOMETRY_V1/"
                           "data_store/geometry/ieee118_acpf_v2/cost_summary.json")
    full_ieee_cost = json.loads(full_ieee_cost_path.read_text())
    if (full_ieee_cost["status"] != "PASS_FULL_FRESH_IEEE_V2_GEOMETRY_COST" or
            not full_ieee_cost["center_indices_match_reference"] or
            full_ieee_cost["max_projector_difference"] > 1e-9):
        raise ValueError("full fresh IEEE geometry timing is incomplete")
    gain_path = root / "audits/abok_q2_paired_gains.json"
    gains = json.loads(gain_path.read_text())
    if (gains["status"] != "PASS_27_PAIRED_LEGACY_CENTER_BANK_GAINS" or
            gains["rows"] != 27 or not gains["all_mse_gains_positive"] or
            not gains["all_residual_gains_positive"]):
        raise ValueError("Q2 paired gain audit is incomplete")
    heat_main_path = root / "audits/abok_q2_heat_mainstyle_verification.json"
    heat_main_table = out / "abok_q2_heat_mainstyle_per_seed.csv"
    heat_main = json.loads(heat_main_path.read_text())
    if (heat_main["status"] != "PASS_NINE_HEAT_MAINSTYLE_CHECKPOINT_REPLAYS_EXPLORATORY" or
            heat_main["jobs"] != 9 or heat_main["independent_banks"] != 3 or
            len(heat_main["rows"]) != 9 or not heat_main["all_mse_gains_positive"] or
            not heat_main["all_residual_gains_positive"] or
            heat_main["test_used_for_selection"] or heat_main["paper_faithful_result"] or
            heat_main["source_sha256"]["table"] != digest(heat_main_table)):
        raise ValueError("Q2 Heat main-style checkpoint audit is incomplete")
    mainstyle_path = root / "audits/abok_q2_mainstyle_cross_system.json"
    mainstyle_table = out / "abok_q2_mainstyle_cross_system.csv"
    mainstyle = json.loads(mainstyle_path.read_text())
    if (mainstyle["status"] != "PASS_27_MAINSTYLE_LEGACY_REPLAYS_EXPLORATORY" or
            mainstyle["model_runs"] != 27 or mainstyle["systems"] != 3 or
            mainstyle["independent_banks"] != 9 or
            not mainstyle["all_mse_gains_positive"] or
            not mainstyle["all_residual_gains_positive"] or
            mainstyle["test_used_for_selection"] or mainstyle["paper_faithful_result"] or
            mainstyle["source_sha256"]["table"] != digest(mainstyle_table)):
        raise ValueError("Q2 cross-system main-style audit is incomplete")
    layerwise_path = root / "audits/abok_q2_heat_active_layerwise_cross_bank.json"
    layerwise = json.loads(layerwise_path.read_text())
    if (layerwise["status"] != "PASS_NINE_ACTIVE_LAYERWISE_HEAT_CENTER_REPLAYS_EXPLORATORY" or
            len(layerwise["rows"]) != 9 or layerwise["test_used_for_selection"] or
            layerwise["paper_faithful_result"] or layerwise["geometry_gate_certified"] or
            not layerwise["all_mse_gains_positive"] or
            not layerwise["all_bank_mean_residual_gains_positive"] or
            layerwise["residual_win_count"] != 5 or layerwise["residual_loss_count"] != 4 or
            layerwise["source_sha256"]["table"] != digest(out / "abok_q2_heat_active_layerwise_cross_bank.csv")):
        raise ValueError("Q2 active layerwise audit is incomplete")
    active_cross_path = root / "audits/abok_q2_cross_system_active_verification.json"
    active_cross = json.loads(active_cross_path.read_text())
    active_all_path = root / "audits/abok_q2_active_all_systems.json"
    active_all = json.loads(active_all_path.read_text())
    active_table = out / "abok_q2_cross_system_active_per_seed.csv"
    if (active_cross["status"] != "PASS_18_ORIGINAL_BUDGET_ACTIVE_CHECKPOINT_REPLAYS_EXPLORATORY" or
            len(active_cross["rows"]) != 18 or
            active_cross["source_sha256"]["table"] != digest(active_table) or
            active_cross["test_used_for_selection"] or
            active_all["status"] != "ABOK_Q2_ACTIVE_THREE_SYSTEM_ORIGINAL_BUDGET_SUMMARY" or
            len(active_all["rows"]) != 27 or
            not active_all["all_systems_mean_mse_gain"] or
            not active_all["all_center_banks_mean_mse_gain"] or
            not active_all["all_center_banks_mean_dual_metric_gain"] or
            not active_all["all_27_seed_mse_gains"] or
            active_all["source_sha256"]["cross_active"] != digest(active_cross_path) or
            active_all["source_sha256"]["heat_active"] != digest(layerwise_path) or
            active_all["original_appendix_j_certified"] or
            active_all["test_used_for_selection"]):
        raise ValueError("Q2 active three-system original-budget audit is incomplete")
    bank_sd_path = root / "audits/abok_q2_active_bank_mean_sd.json"
    bank_sd = json.loads(bank_sd_path.read_text())
    bank_sd_table = out / "abok_q2_active_bank_mean_sd.csv"
    if (bank_sd["status"] != "PASS_NINE_ACTIVE_CENTER_BANK_MEAN_AND_SAMPLE_SD" or
            bank_sd["bank_count"] != 9 or bank_sd["seed_count_per_bank"] != 3 or
            not bank_sd["all_bank_mean_dual_metric_gains"] or
            bank_sd["source_sha256"]["active_all_systems"] != digest(active_all_path) or
            bank_sd["source_sha256"]["table"] != digest(bank_sd_table)):
        raise ValueError("Q2 center-bank mean/SD audit is incomplete")
    q2_joint_path = root / "audits/abok_q2_joint_descriptor_prediction.json"
    q2_joint = json.loads(q2_joint_path.read_text())
    q2_joint_table = out / "abok_q2_joint_descriptor_prediction.csv"
    if (q2_joint["status"] != "PASS_Q2_NINE_BANK_COMMON_PROBE_DESCRIPTOR_PREDICTION_JOIN" or
            len(q2_joint["rows"]) != 9 or
            not q2_joint["all_bank_mean_dual_metric_gains"] or
            q2_joint["source_sha256"]["active_bank_sd"] != digest(bank_sd_path) or
            q2_joint["source_sha256"]["table"] != digest(q2_joint_table)):
        raise ValueError("Q2 three-system descriptor/prediction join is incomplete")
    attribution_path = root / "audits/abok_q2_heat_attribution_verification.json"
    attribution = json.loads(attribution_path.read_text())
    active_path_effect = root / "audits/abok_q2_active_path_effect.json"
    path_effect = json.loads(active_path_effect.read_text())
    variants = {row["variant"]: row for row in attribution["by_variant"]}
    if (attribution["status"] != "PASS_27_MATCHED_ACTIVE_HEAT_ATTRIBUTION_REPLAYS_EXPLORATORY" or
            len(attribution["rows"]) != 27 or len(attribution["paired"]) != 18 or
            attribution["true_mse_wins_vs_random"] != 8 or
            attribution["true_mse_wins_vs_uniform"] != 8 or
            not variants["physics_true"]["mse_mean"] > max(
                variants["projector_random"]["mse_mean"],
                variants["allocation_uniform"]["mse_mean"]) or
            attribution["test_used_for_selection"] or
            path_effect["status"] != "PASS_NINE_ACTIVE_HEAT_MODULATION_INTERVENTIONS" or
            path_effect["active_better_than_modulation_off_count"] != 9):
        raise ValueError("Q2 physical attribution boundary differs")
    v18_path = root / "audits/gypj_v18_revised_gate_verification.json"
    v18 = json.loads(v18_path.read_text())
    if (v18["status"] != "PASS_GYPJ_V18_REVISED_NUMERIC_GATE_TRAIN_ONLY_NOT_ORIGINAL_APPENDIX_J"
            or not v18["all_numeric_pass"] or v18["test_data_used"]
            or v18["original_appendix_j_certified"]):
        raise ValueError("V18 revised numeric gate is incomplete")
    v19_path = root / "audits/abok_v19_ieee_independent_gate_verification.json"
    v19 = json.loads(v19_path.read_text())
    if (v19["status"] != "PASS_V19_INDEPENDENT_GATE_REPLAY" or
            v19["numeric_gate_pass"] or v19["passes"]["Q_sub"] or
            sum(v19["passes"].values()) != 11 or
            v19["center_overlap_with_previous_banks"] != 0 or
            v19["test_used_for_selection"] or v19["original_appendix_j_certified"]):
        raise ValueError("V19 disjoint-center gate replay is incomplete")
    v20_path = root / "audits/abok_v20_ieee_direction_extension_verification.json"
    v20 = json.loads(v20_path.read_text())
    v21_path = root / "audits/abok_v21_ieee_independent_gate_verification.json"
    v21 = json.loads(v21_path.read_text())
    if (v20["status"] != "PASS_V20_DIRECTION_BUDGET_PHYSICAL_REPLAY_NOT_GATE" or
            [row["directions_per_center"] for row in v20["rows"]] != [256, 512, 1024] or
            v20["rows"][-1]["Q_sub_pass"] is not True or
            v20["test_used"] or v20["gate_certification"] or
            v21["status"] != "PASS_V21_INDEPENDENT_PHYSICAL_GATE_REPLAY" or
            not v21["numeric_gate_pass"] or v21["rank"] != 4 or
            v21["center_overlap_with_previous_banks"] != 0 or
            v21["test_used_for_selection"] or v21["original_appendix_j_certified"]):
        raise ValueError("V20/V21 high-direction revised gate evidence is incomplete")
    fixed_path = root / "audits/abok_e04r_fixed_rank_verification.json"
    fixed = json.loads(fixed_path.read_text())
    if (fixed["status"] != "PASS_27_FIXED_RANK_EXPLORATORY_RUNS_NOT_PAPER_CLAIM" or
            fixed["runs"] != 27 or fixed["bank_count"] != 9 or
            fixed["paper_faithful_result"] or fixed["test_used_for_selection"]):
        raise ValueError("fixed-rank E04-R audit is incomplete")
    fixed_tables = [out / f"abok_q2_fixed_rank_{suffix}.csv" for suffix in
                    ("per_seed", "by_bank", "by_system")]
    if any(not path.is_file() for path in fixed_tables):
        raise ValueError("fixed-rank E04-R tables are missing")
    outputs = {
        "q1": out / "abok_q1_heat_replay.csv",
        "q1_protocol": out / "abok_q1_protocol_factorial.csv",
        "q2_banks": out / "abok_q2_bank_seed_summary.csv",
        "q2_systems": out / "abok_q2_system_summary.csv",
        "q2_same_rank": out / "abok_q2_same_rank_pairs.csv",
        "q3": out / "abok_q3_budget_outcomes.csv",
    }
    for path, rows in ((outputs["q1"], heat),
                       (outputs["q1_protocol"], q1_diag["rows"]),
                       (outputs["q2_banks"], banks),
                       (outputs["q2_systems"], systems),
                       (outputs["q2_same_rank"], same_rank), (outputs["q3"], budget)):
        write_csv(path, rows)
    report = {
        "status": "ABOK_Q1_REPLAYED_Q2_MAINSTYLE_THREE_SYSTEM_Q3_WALL_NEAR_EXPLORATORY",
        "q1_heat_rows": len(heat), "q1_protocol_jobs": 4,
        "q1_checkpoint_config_rows": len(q1_checkpoint["rows"]),
        "q1_relu_factorial_rows": len(q1_relu["rows"]),
        "q1_full_seed_reconciliation_rows": len(q1_seeds["rows"]),
        "q2_model_runs": 153, "q2_banks": len(banks),
        "q2_paired_gain_rows": gains["rows"],
        "q2_heat_mainstyle_rows": heat_main["jobs"],
        "q2_mainstyle_three_system_rows": mainstyle["model_runs"],
        "q2_active_layerwise_rows": len(layerwise["rows"]),
        "q2_active_three_system_rows": len(active_all["rows"]),
        "q2_active_bank_mean_sd_rows": bank_sd["bank_count"],
        "q2_joint_descriptor_prediction_rows": len(q2_joint["rows"]),
        "q2_active_three_system_all_mse_gains": active_all["all_27_seed_mse_gains"],
        "q2_active_three_system_all_bank_mean_mse_gains": active_all["all_center_banks_mean_mse_gain"],
        "q2_active_three_system_all_bank_mean_dual_metric_gains": active_all["all_center_banks_mean_dual_metric_gain"],
        "q2_active_three_system_residual_wins": sum(row["residual_wins"] for row in active_all["systems"]),
        "q2_active_layerwise_residual_win_count": layerwise["residual_win_count"],
        "q2_active_layerwise_residual_loss_count": layerwise["residual_loss_count"],
        "q2_matched_active_attribution_rows": len(attribution["rows"]),
        "q2_true_mse_wins_vs_random": attribution["true_mse_wins_vs_random"],
        "q2_true_mse_wins_vs_uniform": attribution["true_mse_wins_vs_uniform"],
        "q2_true_mean_mse_better_than_controls": False,
        "q2_v18_pilot_numeric_pass": v18["all_numeric_pass"],
        "q2_revised_gate_independent_pass": v19["numeric_gate_pass"],
        "q2_revised_gate_independent_Q_sub": v19["values"]["Q_sub"],
        "q2_high_direction_revised_gate_independent_pass": v21["numeric_gate_pass"],
        "q2_high_direction_revised_gate_independent_Q_sub": v21["values"]["Q_sub"],
        "q2_heat_mainstyle_mse_bank_range_pct": heat_main["mse_bank_mean_range_pct"],
        "q2_same_rank_pairs": len(same_rank),
        "q3_verified_comparison_records": 72,
        "q3_distinct_model_runs": 66,
        "q3_original_budget_systems": len(q3_three["rows"]),
        "q3_complete_physical_cost_ledger_systems": len(q3_ledger["rows"]),
        "q3_kuramoto_geometry_mse_mean": kuramoto["geometry_mse_mean"],
        "q3_kuramoto_labels_residual_mean": kuramoto["labels_residual_mean"],
        "q3_v21_high_budget_geometry_mse_wins": v21_budget["geometry_mse_wins"],
        "q3_v21_high_budget_geometry_staged_time_sec": v21_budget["geometry_plus_training_sec"],
        "q3_v21_high_budget_labels_staged_time_sec": v21_budget["labels_plus_training_sec"],
        "q3_v21_total_stage_label_time_sec": total_stage["label_total_stage_sec"],
        "q3_v21_total_stage_geometry_time_sec": total_stage["geometry_total_stage_sec"],
        "q3_v21_total_stage_geometry_mse_wins": total_stage["geometry_mse_wins"],
        "q3_wall_near_capacity_rows": len(wall_near["rows"]),
        "q3_training_size_cost_rows": len(base_cost["rows"]),
        "q3_full_ieee_geometry_wall_sec": full_ieee_cost["full_wall_sec"],
        "source_sha256": {str(path.relative_to(root)): digest(path)
                          for path in heat_paths + [q1_launcher_path, q1_diag_path, q1_checkpoint_path, q1_relu_path] + stability_paths + [legacy_path, gain_path, heat_main_path, mainstyle_path, layerwise_path, v18_path, root / "audits/abok_heat_warm_backbone_identity.json", root / "audits/abok_q2_ieee_mainstyle_verification.json", root / "audits/abok_q2_kuramoto_mainstyle_verification.json", root / "configs/abok_q2_heat_mainstyle_bank_targets_v1.json", root / "configs/abok_q2_ieee_mainstyle_bank_targets_v1.json", root / "configs/abok_q2_kuramoto_mainstyle_bank_targets_v1.json", root / "configs/abok_q2_heat_paperfaithful_layerwise_v5.json", root / "configs/abok_q2_heat_paperfaithful_layerwise_v6.json", root / "configs/abok_q2_heat_paperfaithful_layerwise_bank202_v1.json", root / "configs/abok_q2_heat_paperfaithful_layerwise_bank303_v1.json", root / "audits/abok_q2_heat_paperfaithful_layerwise_v5_verification.json", root / "audits/abok_q2_heat_paperfaithful_layerwise_bank202_verification.json", root / "audits/abok_q2_heat_paperfaithful_layerwise_bank303_verification.json", root / "rebuttal_runs/ABOK_Q2_HEAT_MAINSTYLE_TARGETS_V1/summary.json", root / "rebuttal_runs/ABOK_Q2_HEAT_MAINSTYLE_V1/summary.json", root / "rebuttal_runs/ABOK_Q2_IEEE_MAINSTYLE_TARGETS_V1/summary.json", root / "rebuttal_runs/ABOK_Q2_IEEE_MAINSTYLE_V1/summary.json", root / "rebuttal_runs/ABOK_Q2_KURAMOTO_MAINSTYLE_TARGETS_V1/summary.json", root / "rebuttal_runs/ABOK_Q2_KURAMOTO_MAINSTYLE_V1/summary.json"] + budget_paths + [wall_near_path, root / "configs/abok_q3_wall_near_capacity_v1.json", root / "rebuttal_runs/ABOK_Q3_HEAT_WALL_NEAR_LABELS_V1/summary.json", root / "rebuttal_runs/ABOK_Q3_WALL_NEAR_CAPACITY_V1/summary.json", base_cost_path, full_ieee_cost_path] +
                          [fixed_path, root / "configs/abok_e04r_fixed_rank_v1.json"]},
        "output_sha256": {key: digest(path) for key, path in outputs.items()},
        "fixed_rank_output_sha256": {str(path.relative_to(root)): digest(path)
                                     for path in fixed_tables},
        "legacy_path_output_sha256": {str(path.relative_to(root)): digest(path)
                                      for path in legacy_tables},
        "q2_paired_gain_table_sha256": digest(out / "abok_q2_paired_gains_per_seed.csv"),
        "q2_heat_mainstyle_table_sha256": digest(heat_main_table),
        "q2_mainstyle_three_system_table_sha256": digest(mainstyle_table),
        "q3_wall_near_capacity_table_sha256": digest(wall_near_table),
        "q1_relu_factorial_table_sha256": digest(out / "abok_q1_relu_aux_physics_v2.csv"),
        "code_sha256": digest(Path(__file__)),
        "claim_boundary": "Q1 checkpoint replay and paired reruns identify launcher auxiliary-loss and model-selection differences; historical commands remain unavailable. Q2 reports all nine prespecified active center banks with paired percentage-gain mean and sample SD; MSE improves in 27/27 runs and physical residual in 20/27. Original Appendix J remains uncertified and physical-source causality is not established. Q3 original-budget wall-time comparisons cover IEEE, Heat and Kuramoto. IEEE/Heat legacy geometry beats capacity-matched labels in both metrics; Kuramoto geometry has lower MSE but labels have lower residual. Kuramoto uses cheap inverse labels and a one-pass label arm, so training budgets differ. No universal cost dominance follows. Higher-budget revisions remain internal sensitivity records.",
    }
    report["source_sha256"][str(v19_path.relative_to(root))] = digest(v19_path)
    for relative in ("configs/abok_v19_ieee_independent_gate.json",
                     "rebuttal_runs/ABOK_V19_IEEE_INDEPENDENT_GATE/summary.json"):
        report["source_sha256"][relative] = digest(root / relative)
    for path in (v20_path, v21_path):
        report["source_sha256"][str(path.relative_to(root))] = digest(path)
    for relative in ("configs/abok_v20_ieee_direction_extension.json",
                     "configs/abok_v21_ieee_independent_high_direction_gate.json",
                     "rebuttal_runs/ABOK_V20_IEEE_DIRECTION_EXTENSION/summary.json",
                     "rebuttal_runs/ABOK_V21_IEEE_INDEPENDENT_GATE/summary.json"):
        report["source_sha256"][relative] = digest(root / relative)
    for path in (attribution_path, active_path_effect, v21_budget_path):
        report["source_sha256"][str(path.relative_to(root))] = digest(path)
    for path in (active_cross_path, active_all_path, active_table):
        report["source_sha256"][str(path.relative_to(root))] = digest(path)
    for path in (q1_seeds_path, q1_seeds_table, bank_sd_path, bank_sd_table,
                 q2_joint_path, q2_joint_table, kuramoto_path, q3_three_path,
                 q3_three_table, q3_ledger_path, q3_ledger_table):
        report["source_sha256"][str(path.relative_to(root))] = digest(path)
    for relative in ("audits/abok_q3_physical_components.json",
                     "audits/abok_q3_paired_inference.json",
                     "outputs/ABOK_Q1_Q2_Q3_COMPLETE_EVIDENCE_20261110.md",
                     "rebuttal/build_abok_q1_seed_reconciliation.py",
                     "rebuttal/run_abok_q2_shared_probe_descriptor.py",
                     "rebuttal/build_abok_q2_joint_descriptor_prediction.py",
                     "rebuttal/measure_abok_q3_physical_components.py",
                     "rebuttal/measure_abok_q3_paired_inference.py",
                     "rebuttal/build_abok_q3_complete_ledger.py"):
        report["source_sha256"][relative] = digest(root / relative)
    for relative in ("configs/abok_q3_kuramoto_cost_pilot_v1.json",
                     "configs/abok_q3_kuramoto_equal_wall_v1.json",
                     "audits/abok_q3_kuramoto_cost_pilot.json",
                     "rebuttal_runs/ABOK_Q3_KURAMOTO_EQUAL_WALL_V1/label_quality.json",
                     "rebuttal_runs/ABOK_Q3_KURAMOTO_EQUAL_WALL_V1/summary.json",
                     "rebuttal/summarize_abok_q2_bank_sd.py",
                     "rebuttal/summarize_abok_q3_three_system_budget.py",
                     "rebuttal/verify_abok_q3_kuramoto_equal_wall.py"):
        report["source_sha256"][relative] = digest(root / relative)
    for relative in ("configs/abok_q2_cross_system_active_v1.json",
                     "rebuttal_runs/ABOK_Q2_CROSS_SYSTEM_ACTIVE_V1/summary.json",
                     "rebuttal/run_abok_q2_cross_system_active.py",
                     "rebuttal/verify_abok_q2_cross_system_active.py",
                     "rebuttal/summarize_abok_q2_active_all_systems.py"):
        report["source_sha256"][relative] = digest(root / relative)
    report["source_sha256"][str(total_stage_path.relative_to(root))] = digest(total_stage_path)
    for relative in ("configs/abok_q2_heat_physical_attribution_v1.json",
                     "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1/summary.json",
                     "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_V1/summary.json",
                     "configs/abok_q3_ieee_v21_wall_budget_labels_v1.json",
                     "rebuttal_runs/ABOK_Q3_IEEE_V21_WALL_LABELS_V1/summary.json",
                     "configs/abok_q3_v21_wall_capacity_v1.json",
                     "rebuttal_runs/ABOK_Q3_V21_WALL_CAPACITY_V1/summary.json"):
        report["source_sha256"][relative] = digest(root / relative)
    report["source_sha256"]["configs/abok_q3_v21_total_stage_time_labels_v1.json"] = digest(
        root / "configs/abok_q3_v21_total_stage_time_labels_v1.json")
    audit_path = root / "audits/abok_evidence_summary.json"
    audit_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.root), indent=2))


if __name__ == "__main__":
    main()

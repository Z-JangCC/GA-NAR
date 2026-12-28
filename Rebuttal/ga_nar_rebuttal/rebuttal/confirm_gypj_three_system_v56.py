"""Prelocked third holdout for all frozen same-backbone GypJ arms."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal import run_gypj_kuramoto_centered_pi_v53 as kuramoto
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_heat_rank3_fno_v42 import checkpoint as heat_checkpoint
from rebuttal.verify_gypj_stable_rank4_v25 import checkpoint as ieee_checkpoint

CONFIG = ROOT / "configs/gypj_three_system_frozen_confirm_v56.json"
LOCK = ROOT / "configs/gypj_three_system_frozen_confirm_locked_v56.json"
RUN = ROOT / "rebuttal_runs/E06_GYPJ_THREE_SYSTEM_CONFIRM_V56"
SOURCES = {
    "ieee_training": ROOT / "configs/gypj_e06_ieee_stable_rank4_training_locked_v25.json",
    "heat_training": ROOT / "configs/gypj_heat_rank3_fno_locked_v42.json",
    "kuramoto_training": ROOT / "configs/gypj_kuramoto_centered_pi_locked_v53.json",
    "ieee_loader": ROOT / "rebuttal/verify_gypj_stable_rank4_v25.py",
    "heat_loader": ROOT / "rebuttal/run_gypj_heat_rank3_fno_v42.py",
    "kuramoto_loader": ROOT / "rebuttal/run_gypj_kuramoto_centered_pi_v53.py",
    "operator_model": ROOT / "rebuttal/operator_backbone_ganar.py",
    "kuramoto_model": ROOT / "rebuttal/operator_backbone_ganar_centered_pi.py",
}
ALIASES = {
    "ieee118_acpf": ("physical_exact4", "random_exact4"),
    "nonlinear_heat_fem": ("physical", "rank_matched_random"),
    "kuramoto64": ("physical", "rank_matched_random"),
}
EXPECTED_PRIOR_STATUS = {
    "ieee118_acpf": "GYPJ_STABLE_RANK4_V26_FROZEN_CONFIRMATION_EVALUATED",
    "nonlinear_heat_fem": "GYPJ_HEAT_RANK3_FNO_V44_FROZEN_CONFIRMATION_EVALUATED",
    "kuramoto64": "GYPJ_CENTERED_PI_V54_FROZEN_CONFIRMATION_EVALUATED",
}


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def inputs(system):
    raw, _, _, _, projector, dataset, _, _ = system_arrays(system)
    return raw, projector, dataset


def checkpoint(system, variant, seed, raw, projector):
    if system == "ieee118_acpf":
        return ieee_checkpoint(variant, seed, raw, projector)
    if system == "nonlinear_heat_fem":
        return heat_checkpoint(variant, seed, raw)
    return kuramoto.checkpoint(variant, seed, raw)


def config():
    cfg = json.loads(CONFIG.read_text())
    if (cfg["status"] != "PRESPECIFIED_GYPJ_V56_BEFORE_NEW_HOLDOUT_GENERATION" or
            cfg["trained_seeds"] != [0, 1, 2] or
            not cfg["all_arms_and_seeds_required"] or
            cfg["model_retraining_or_reselection"] or
            cfg["test_or_holdout_used_for_selection"] or
            not cfg["prior_prelocked_mechanism_failure_retained"] or
            set(cfg["systems"]) != set(ALIASES)):
        raise ValueError("V56 protocol differs")
    expected_counts = {"ieee118_acpf": 3, "nonlinear_heat_fem": 4, "kuramoto64": 5}
    for system, spec in cfg["systems"].items():
        if (len(spec["variants"]) != expected_counts[system] or
                spec["variants"][0] != "original" or
                tuple(spec["variants"][1:3]) != ALIASES[system] or
                spec["count"] != 1000 or spec["physical_label_residual_max"] != 1e-8):
            raise ValueError(f"V56 incomplete arm contract: {system}")
    return cfg


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = config()
    paths = {"config": CONFIG, "runner": Path(__file__), **SOURCES}
    records = []
    for system, spec in cfg["systems"].items():
        prior = ROOT / spec["prior_evaluation"]
        if json.loads(prior.read_text())["status"] != EXPECTED_PRIOR_STATUS[system]:
            raise ValueError(f"V56 prior evaluation differs: {system}")
        paths[f"{system}:prior"] = prior
        raw, projector, dataset = inputs(system)
        paths[f"{system}:dataset"] = dataset
        for seed in cfg["trained_seeds"]:
            capacities = {}
            for variant in spec["variants"]:
                _, metrics, file = checkpoint(system, variant, seed, raw, projector)
                capacities[variant] = metrics["trainable_parameters"]
                records.append({"system": system, "variant": variant, "seed": seed,
                                "checkpoint_sha256": sha(file),
                                "trainable_parameters": capacities[variant],
                                "best_epoch": metrics["best_epoch"]})
            physical, random = ALIASES[system]
            if capacities[physical] != capacities[random]:
                raise ValueError(f"V56 capacity mismatch: {system}/{seed}")
    lock = {"status": "LOCKED_GYPJ_V56_ALL_FROZEN_MODELS_HOLDOUT_UNREAD",
            "config": cfg, "records": records,
            "source_hashes": {key: sha(path) for key, path in paths.items()},
            "model_evaluation_started": False,
            "test_or_holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def checked_lock():
    cfg = config()
    lock = json.loads(LOCK.read_text())
    paths = {"config": CONFIG, "runner": Path(__file__), **SOURCES}
    for system, spec in cfg["systems"].items():
        paths[f"{system}:prior"] = ROOT / spec["prior_evaluation"]
        paths[f"{system}:dataset"] = inputs(system)[2]
    if (lock["status"] != "LOCKED_GYPJ_V56_ALL_FROZEN_MODELS_HOLDOUT_UNREAD" or
            lock["config"] != cfg or lock["model_evaluation_started"] or
            lock["test_or_holdout_used_for_selection"] or
            len(lock["records"]) != 36 or
            any(lock["source_hashes"][key] != sha(path) for key, path in paths.items())):
        raise ValueError("V56 frozen source lock differs")
    return cfg, lock


def generate(system):
    cfg, lock = checked_lock()
    if system not in cfg["systems"]:
        raise ValueError(system)
    folder = RUN / system
    if folder.exists():
        raise FileExistsError(folder)
    spec = cfg["systems"][system]
    rng = np.random.default_rng(spec["seed"])
    physical = make_system(system)
    if system == "ieee118_acpf":
        scale = rng.uniform(.85, 1.15, (spec["count"], 1))
        q = scale * (1 + rng.uniform(-.05, .05, (spec["count"], 99)))
    elif system == "nonlinear_heat_fem":
        q = rng.uniform(-1, 1, (spec["count"], 16))
    else:
        z = rng.uniform(-.3, .3, (spec["count"], 63))
        q = np.asarray([physical.parameter_from_state(state) for state in z])
    if system != "kuramoto64":
        with ProcessPoolExecutor(max_workers=8) as pool:
            z = np.concatenate(list(pool.map(_generate_chunk,
                          [(system, part) for part in np.array_split(q, 8)])))
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension)
                           for state, parameter in zip(z, q)])
    if (z.shape != (spec["count"], physical.state_dimension) or
            not np.isfinite(q).all() or not np.isfinite(z).all() or
            residual.max() > spec["physical_label_residual_max"]):
        raise ValueError(f"V56 physical labels invalid: {system}")
    fresh = row_hashes(q)
    raw, _, _ = inputs(system)
    overlap = {part: len(fresh & row_hashes(raw["q"][raw[part].astype(int)]))
               for part in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == q.shape[1]:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError(f"V56 new input overlap: {system}")
    folder.mkdir(parents=True)
    labels = folder / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    quality = {"status": "PASS_GYPJ_V56_REAL_PHYSICAL_LABELS_UNEVALUATED",
               "system": system, "count": len(q), "seed": spec["seed"],
               "max_physical_label_residual": float(residual.max()),
               "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
               "lock_sha256": sha(LOCK), "model_evaluation_started": False}
    (folder / "label_quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def holdout(system):
    folder = RUN / system
    labels = folder / "labels.npz"
    quality = json.loads((folder / "label_quality.json").read_text())
    if (quality["status"] != "PASS_GYPJ_V56_REAL_PHYSICAL_LABELS_UNEVALUATED" or
            quality["system"] != system or quality["labels_sha256"] != sha(labels) or
            quality["lock_sha256"] != sha(LOCK) or
            quality["model_evaluation_started"] or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError(f"V56 holdout provenance differs: {system}")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    raw, projector, _ = inputs(system)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    if system == "ieee118_acpf":
        retained = raw["retained_output_indices"].astype(int)
        y = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    else:
        y = (z - raw["z_mean"]) / raw["z_scale"]
    return raw, projector, q, z, x, y


def state_from_prediction(system, prediction, z, raw):
    if system != "ieee118_acpf":
        return prediction * raw["z_scale"] + raw["z_mean"]
    state = np.empty_like(z)
    state[:, raw["retained_output_indices"].astype(int)] = (
        prediction * raw["z_scale"] + raw["z_mean"])
    state[:, raw["removed_output_indices"].astype(int)] = raw["fixed_output_values"]
    return state


def summarize(cfg, system, rows):
    spec = cfg["systems"][system]
    physical, random = ALIASES[system]
    means = {variant: {metric: statistics.mean(row[field] for row in rows
                                            if row["variant"] == variant)
                       for metric, field in (("mse", "standardized_mse"),
                                             ("residual", "physical_residual_mean"))}
             for variant in spec["variants"]}
    paired = {}
    for other in spec["variants"]:
        if other == physical:
            continue
        paired[other] = {metric: [
            next(row[field] for row in rows if row["variant"] == physical and row["seed"] == seed)
            - next(row[field] for row in rows if row["variant"] == other and row["seed"] == seed)
            for seed in cfg["trained_seeds"]]
            for metric, field in (("mse", "standardized_mse"),
                                  ("residual", "physical_residual_mean"))}
    wins = {other: {metric: sum(value < 0 for value in metrics[metric])
                    for metric in ("mse", "residual")}
            for other, metrics in paired.items()}
    passed = all(means[physical]["mse"] < means[other]["mse"] and
                 wins[other]["mse"] >= 2 for other in ("original", random))
    return means, paired, wins, passed


def evaluate(system):
    cfg, lock = checked_lock()
    raw, projector, q, z, x, y = holdout(system)
    folder = RUN / system / "evaluation"
    if folder.exists():
        raise FileExistsError(folder)
    spec = cfg["systems"][system]
    frozen = {(r["variant"], r["seed"]): r for r in lock["records"]
              if r["system"] == system}
    physics = make_system(system)
    torch.set_num_threads(4)
    rows = []
    for seed in cfg["trained_seeds"]:
        for variant in spec["variants"]:
            net, metrics, file = checkpoint(system, variant, seed, raw, projector)
            record = frozen[(variant, seed)]
            if (sha(file) != record["checkpoint_sha256"] or
                    metrics["trainable_parameters"] != record["trainable_parameters"] or
                    metrics["best_epoch"] != record["best_epoch"]):
                raise ValueError(f"V56 frozen model changed: {system}/{variant}/{seed}")
            net.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                             for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = state_from_prediction(system, prediction, z, raw)
            residual = np.asarray([np.linalg.norm(physics.residual(value, parameter)) /
                                   math.sqrt(physics.state_dimension)
                                   for value, parameter in zip(state, q)])
            vector = folder / variant / str(seed) / "vectors.npz"
            vector.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(vector, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"variant": variant, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "checkpoint_sha256": sha(file), "vectors_sha256": sha(vector)})
    means, paired, wins, passed = summarize(cfg, system, rows)
    report = {"status": "GYPJ_V56_ALL_FROZEN_ARMS_EVALUATED",
              "system": system, "rows": rows, "means": means,
              "physical_minus_comparator_by_seed": paired,
              "physical_paired_wins": wins,
              "prospective_primary_rule_pass": passed,
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_final_method_or_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK),
                                "labels": sha(RUN / system / "labels.npz"),
                                "code": sha(Path(__file__))}}
    (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def replay(system):
    cfg, lock = checked_lock()
    raw, projector, q, z, x, y = holdout(system)
    folder = RUN / system / "evaluation"
    summary_file = folder / "summary.json"
    summary = json.loads(summary_file.read_text())
    audit_file = ROOT / f"audits/gypj_three_system_v56_{system}_replay.json"
    if audit_file.exists():
        raise FileExistsError(audit_file)
    if (summary["status"] != "GYPJ_V56_ALL_FROZEN_ARMS_EVALUATED" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            summary["source_hashes"]["labels"] != sha(RUN / system / "labels.npz") or
            summary["source_hashes"]["code"] != sha(Path(__file__))):
        raise ValueError(f"V56 evaluation chain differs: {system}")
    physics = make_system(system)
    torch.set_num_threads(4)
    rows = []
    frozen = {(r["variant"], r["seed"]): r for r in lock["records"]
              if r["system"] == system}
    for row in summary["rows"]:
        variant, seed = row["variant"], row["seed"]
        net, _, file = checkpoint(system, variant, seed, raw, projector)
        vector = folder / variant / str(seed) / "vectors.npz"
        if (sha(file) != frozen[(variant, seed)]["checkpoint_sha256"] or
                sha(vector) != row["vectors_sha256"]):
            raise ValueError(f"V56 frozen vector changed: {system}/{variant}/{seed}")
        with np.load(vector, allow_pickle=False) as saved:
            prediction, state, residual = (saved[key] for key in
                ("prediction_std", "physical_prediction", "residual_per_sample"))
        if prediction.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
            raise ValueError(f"V56 vector shape differs: {system}/{variant}/{seed}")
        spots = [0, len(q) // 2, len(q) - 1]
        net.double().eval()
        with torch.no_grad():
            fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
        expected_state = state_from_prediction(system, prediction, z, raw)
        errors = [float(np.max(np.abs(fresh - prediction[spots]))),
                  float(np.max(np.abs(state - expected_state))),
                  max(abs(float(np.linalg.norm(physics.residual(state[i], q[i])) /
                                math.sqrt(physics.state_dimension)) - residual[i]) for i in spots)]
        mse = float(np.mean((prediction - y) ** 2))
        residual_mean = float(residual.mean())
        if (max(errors) > 2e-8 or
                abs(mse - row["standardized_mse"]) > 1e-12 or
                abs(residual_mean - row["physical_residual_mean"]) > 1e-12):
            raise ValueError(f"V56 replay differs: {system}/{variant}/{seed}")
        rows.append({"variant": variant, "seed": seed,
                     "standardized_mse": mse, "physical_residual_mean": residual_mean,
                     "max_replay_error": max(errors)})
    means, paired, wins, passed = summarize(cfg, system, rows)
    if (any(abs(means[variant][metric] - summary["means"][variant][metric]) > 1e-12
            for variant in means for metric in ("mse", "residual")) or
            wins != summary["physical_paired_wins"] or
            passed != summary["prospective_primary_rule_pass"]):
        raise ValueError(f"V56 summary differs: {system}")
    result = {"status": "PASS_GYPJ_V56_ALL_ARMS_INDEPENDENT_REPLAY",
              "system": system, "jobs": len(rows),
              "max_replay_error": max(row["max_replay_error"] for row in rows),
              "means": means, "physical_paired_wins": wins,
              "prospective_primary_rule_pass": passed,
              "test_or_holdout_used_for_selection": False,
              "submitted_final_method_or_appendix_j_certified": False,
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "labels": sha(RUN / system / "labels.npz"),
                                "evaluation": sha(summary_file),
                                "verifier": sha(Path(__file__))}}
    audit_file.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "generate", "evaluate", "replay"), required=True)
    parser.add_argument("--system", choices=tuple(ALIASES))
    args = parser.parse_args()
    if args.phase != "prepare" and args.system is None:
        parser.error("--system required")
    result = {"prepare": prepare, "generate": generate,
              "evaluate": evaluate, "replay": replay}[args.phase](
                  *(() if args.phase == "prepare" else (args.system,)))
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "count", "jobs", "means",
                       "physical_paired_wins", "prospective_primary_rule_pass")
                      if key in result}, indent=2))


if __name__ == "__main__":
    main()

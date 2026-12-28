"""Independently replay every V58 same-system model and physical residual."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.confirm_gypj_three_system_v56 import state_from_prediction
from rebuttal.evaluate_gypj_nine_cell_v58 import (
    CONFIG, EVAL, HOLDOUT, KINDS, LOCK, SYSTEMS, VARIANTS, checkpoint, locked,
)
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays


def verify(output):
    if output.exists():
        raise FileExistsError(output)
    cfg, lock = locked()
    audits = {}
    all_rows = []
    torch.set_num_threads(4)
    for system in SYSTEMS:
        file = EVAL / system / "summary.json"
        report = json.loads(file.read_text())
        labels = HOLDOUT / system / "labels.npz"
        quality = json.loads((labels.parent / "quality.json").read_text())
        if (report["status"] != "GYPJ_V58_NINE_CELL_SYSTEM_EVALUATED" or
                len(report["rows"]) != 27 or report["source_hashes"]["lock"] != sha(LOCK) or
                report["source_hashes"]["labels"] != sha(labels) or
                quality["labels_sha256"] != sha(labels) or
                any(quality["exact_input_overlaps"].values())):
            raise ValueError(f"V58 missing source or model row: {system}")
        with np.load(labels, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        raw, *_ = system_arrays(system)
        x = (q - raw["q_mean"]) / raw["q_scale"]
        y = ((z[:, raw["retained_output_indices"].astype(int)]
              if system == "ieee118_acpf" else z) - raw["z_mean"]) / raw["z_scale"]
        physics = make_system(system)
        max_error = 0.0
        for row in report["rows"]:
            kind, variant, seed = row["kind"], row["variant"], row["seed"]
            net, checkpoint_file, count = checkpoint(system, kind, variant, seed, raw)
            vector = EVAL / system / kind / variant / str(seed) / "vectors.npz"
            if (sha(checkpoint_file) != row["checkpoint_sha256"] or
                    sha(vector) != row["vector_sha256"] or count != row["parameters"]):
                raise ValueError(f"V58 checkpoint/vector changed: {system}/{kind}/{variant}/{seed}")
            with np.load(vector, allow_pickle=False) as data:
                pred, state, residual = (data[k] for k in
                    ("prediction_std", "state", "residual_per_sample"))
            if pred.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError(f"V58 vector shape: {system}/{kind}/{variant}/{seed}")
            spots = [0, len(q) // 2, len(q) - 1]
            net.double().eval()
            with torch.no_grad():
                fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
            errors = [float(np.max(np.abs(fresh - pred[spots]))),
                      float(np.max(np.abs(state - state_from_prediction(system, pred, z, raw)))),
                      max(abs(float(np.linalg.norm(physics.residual(state[i], q[i])) /
                                    math.sqrt(physics.state_dimension)) - residual[i]) for i in spots)]
            mse, residual_mean = float(np.mean((pred - y) ** 2)), float(residual.mean())
            if (max(errors) > 2e-8 or abs(mse - row["mse"]) > 1e-12 or
                    abs(residual_mean - row["residual"]) > 1e-12):
                raise ValueError(f"V58 numeric replay: {system}/{kind}/{variant}/{seed}")
            max_error = max(max_error, *errors)
            all_rows.append({"system": system, "kind": kind, "variant": variant,
                             "seed": seed, "mse": mse, "residual": residual_mean,
                             "parameters": count})
        audits[system] = {"jobs": len(report["rows"]), "max_replay_error": max_error,
                          "holdout_quality_sha256": sha(labels.parent / "quality.json"),
                          "evaluation_sha256": sha(file)}
    summaries = {}
    for system in SYSTEMS:
        summaries[system] = {}
        for kind in KINDS:
            group = {(r["variant"], r["seed"]): r for r in all_rows
                     if r["system"] == system and r["kind"] == kind}
            means = {variant: {metric: statistics.mean(group[(variant, seed)][metric]
                                                       for seed in cfg["seeds"])
                               for metric in ("mse", "residual")}
                     for variant in VARIANTS}
            wins = {other: {metric: sum(group[("physical", seed)][metric] <
                                        group[(other, seed)][metric] for seed in cfg["seeds"])
                            for metric in ("mse", "residual")}
                    for other in ("original", "rank_matched_random")}
            summaries[system][kind] = {"means": means, "physical_wins": wins,
                                       "adapted_parameters": group[("physical", 0)]["parameters"],
                                       "random_parameters": group[("rank_matched_random", 0)]["parameters"]}
            if (summaries[system][kind]["adapted_parameters"] !=
                    summaries[system][kind]["random_parameters"]):
                raise ValueError(f"V58 adapted capacity mismatch: {system}/{kind}")
            prior = json.loads((EVAL / system / "summary.json").read_text())["summary"][kind]
            if (any(abs(means[v][m] - prior["means"][v][m]) > 1e-12
                    for v in VARIANTS for m in ("mse", "residual")) or
                    wins != prior["physical_wins"]):
                raise ValueError(f"V58 summary changed: {system}/{kind}")
    result = {"status": "PASS_GYPJ_V58_NINE_CELL_ALL_ARM_REPLAY",
              "jobs": len(all_rows), "holdouts": len(SYSTEMS),
              "system_audits": audits, "summaries": summaries,
              "no_cross_family_absolute_ranking": True,
              "submitted_final_method_certified": False,
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.out.resolve())
    print(json.dumps({key: result[key] for key in ("status", "jobs", "holdouts")}, indent=2))


if __name__ == "__main__":
    main()

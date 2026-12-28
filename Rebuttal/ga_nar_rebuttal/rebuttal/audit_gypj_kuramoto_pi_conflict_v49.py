"""Validation-only audit of Kuramoto physical pi fit versus prediction error."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal import run_gypj_kuramoto_rank1_deeponet_v40 as strong
from rebuttal import run_gypj_kuramoto_rank1_deeponet_v43 as weak


def cohort(module, name, raw):
    cfg = json.loads(module.CONFIG.read_text())
    rows = []
    hashes = {"config": sha(module.CONFIG), "lock": sha(module.LOCK)}
    for mode in ("physical", "physical_projector_uniform_pi"):
        for seed in cfg["seeds"]:
            net, metrics, file = module.checkpoint(mode, seed, raw)
            ids, centers, rho, pi, _ = module.variant_arrays(mode, seed)
            x = torch.as_tensor(((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float64))
            with torch.no_grad():
                _, aux = net(x, return_aux=True)
                pi_hat = aux["pi"][:, 0].cpu().numpy()
            pi_target = pi[:, 0]
            target_var = float(np.var(pi_target))
            ratio = (float(np.mean((pi_hat - pi_target) ** 2) / target_var)
                     if target_var > 1e-12 else None)
            rows.append({"protocol": name, "mode": mode, "seed": seed,
                         "validation_mse": metrics["best_validation_mse"],
                         "best_epoch": metrics["best_epoch"],
                         "pi_target_mean": float(pi_target.mean()),
                         "pi_target_sd": float(pi_target.std(ddof=1)),
                         "pi_prediction_mean": float(pi_hat.mean()),
                         "pi_prediction_sd": float(pi_hat.std(ddof=1)),
                         "pi_mse_over_target_variance": ratio,
                         "pi_constant_absolute_mse": float(np.mean((pi_hat - pi_target) ** 2))
                         if ratio is None else None,
                         "checkpoint_sha256": sha(file)})
            hashes[f"{mode}_{seed}"] = sha(file)
    physical = [r for r in rows if r["mode"] == "physical"]
    uniform = [r for r in rows if r["mode"] == "physical_projector_uniform_pi"]
    summary = {"physical_validation_mse_mean": statistics.mean(r["validation_mse"] for r in physical),
               "uniform_validation_mse_mean": statistics.mean(r["validation_mse"] for r in uniform),
               "physical_pi_fit_ratio_mean": statistics.mean(r["pi_mse_over_target_variance"] for r in physical),
               "physical_pi_target_mean": physical[0]["pi_target_mean"],
               "physical_pi_target_sd": physical[0]["pi_target_sd"],
               "physical_validation_mse_wins_vs_uniform": sum(
                   p["validation_mse"] < u["validation_mse"] for p, u in zip(physical, uniform))}
    return rows, summary, hashes


def audit(output):
    if output.exists():
        raise FileExistsError(output)
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    torch.set_num_threads(8)
    rows_a, summary_a, hash_a = cohort(strong, "V40_strong_pi", raw)
    rows_b, summary_b, hash_b = cohort(weak, "V43_weak_pi", raw)
    source_audit = ROOT / "audits/gypj_kuramoto_allocation_temperature_v48_replay.json"
    scan = ROOT / "audits/gypj_kuramoto_alloc_temperature_v48_validation_selection.json"
    v48 = json.loads(source_audit.read_text())
    selected = json.loads(scan.read_text())
    if (v48["status"] != "PASS_GYPJ_KURAMOTO_V48_SELECTION_AND_HOLDOUT_REPLAY" or
            selected["selected_value"] != {"physical": 1.0,
                                            "rank_matched_random": .65,
                                            "physical_projector_constant_pi": .5} or
            summary_a["physical_pi_fit_ratio_mean"] >= .1 or
            summary_b["physical_pi_fit_ratio_mean"] <= 1.0):
        raise ValueError("V40/V43/V48 pi-fit conflict evidence changed")
    result = {"status": "PASS_GYPJ_KURAMOTO_PI_FIT_PREDICTION_CONFLICT_V49",
              "rows": rows_a + rows_b,
              "summaries": {"V40_strong_pi": summary_a, "V43_weak_pi": summary_b},
              "v48_selected_value": selected["selected_value"],
              "v48_physical_mse_wins_vs_constant": v48["physical_win_counts"]["physical_projector_constant_pi"]["mse"],
              "v48_physical_mean_mse_minus_constant":
                  v48["means"]["physical"]["mse"] - v48["means"]["physical_projector_constant_pi"]["mse"],
              "source_hashes": {"dataset": sha(dataset),
                                "v48_replay": sha(source_audit), "v48_selection": sha(scan),
                                **{f"v40_{k}": v for k, v in hash_a.items()},
                                **{f"v43_{k}": v for k, v in hash_b.items()},
                                "auditor": sha(Path(__file__))},
              "test_or_holdout_used_for_mechanism_fit": False,
              "system_only_explanation_supported": False,
              "claim_boundary": "Kuramoto rank-1 physical direction helps against random, but stronger pi-target fit lowers predictive competitiveness versus same-projector uniform control. This is a representation-allocation mapping limitation, not proof that the system itself is deficient."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"], "summaries": result["summaries"],
                      "v48_physical_mse_wins_vs_constant": result["v48_physical_mse_wins_vs_constant"]}, indent=2))


if __name__ == "__main__": main()

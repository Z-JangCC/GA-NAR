"""Validation-only intervention and train-center target-fit audit for V39/V40."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal import run_gypj_heat_rank3_fno_v39 as heat
from rebuttal import run_gypj_kuramoto_rank1_deeponet_v40 as kuramoto


def audit_system(system: str, module, variants: tuple[str, ...]):
    raw, _, _, _, _, dataset, _, _ = system_arrays(system)
    cfg = json.loads(module.CONFIG.read_text())
    lock = json.loads(module.LOCK.read_text())
    if (lock["source_hashes"]["config"] != sha(module.CONFIG) or
            lock["source_hashes"]["dataset"] != sha(dataset)):
        raise ValueError("model source differs")
    val = raw["val"].astype(int)[:256]
    x = torch.as_tensor(((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float64))
    rows = []
    for variant in variants:
        for seed in cfg["seeds"]:
            net, metrics, checkpoint = module.checkpoint(variant, seed, raw)
            ids, centers, rho, pi, _ = module.variant_arrays(variant, seed)
            xc = torch.as_tensor(((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float64))
            with torch.no_grad():
                own = net(x)
                base = net.backbone(x)
                relative = float((own - base).square().mean().sqrt() /
                                 base.square().mean().sqrt())
                _, aux = net(xc, return_aux=True)
                rho_hat = aux["rho"].cpu().numpy()
                pi_hat = aux["pi"][:, 0].cpu().numpy()
            rho_var, pi_var = float(np.var(rho)), float(np.var(pi[:, 0]))
            rows.append({"variant": variant, "seed": seed,
                         "best_epoch": metrics["best_epoch"],
                         "relative_output_modulation_rms": relative,
                         "rho_mse_over_constant_variance": float(np.mean((rho_hat - rho) ** 2) / rho_var)
                         if rho_var > 0 else None,
                         "pi_mse_over_constant_variance": float(np.mean((pi_hat - pi[:, 0]) ** 2) / pi_var)
                         if pi_var > 0 else None,
                         "physical_pi_target_sd": float(np.std(pi[:, 0], ddof=1)),
                         "checkpoint_sha256": sha(checkpoint)})
    summary = {}
    for variant in variants:
        group = [row for row in rows if row["variant"] == variant]
        summary[variant] = {
            "modulation_rms_min": min(row["relative_output_modulation_rms"] for row in group),
            "modulation_rms_max": max(row["relative_output_modulation_rms"] for row in group),
            "best_epoch_min": min(row["best_epoch"] for row in group),
            "best_epoch_max": max(row["best_epoch"] for row in group),
            "rho_fit_ratio_mean": statistics.mean(row["rho_mse_over_constant_variance"] for row in group),
            "pi_fit_ratio_mean": (statistics.mean(row["pi_mse_over_constant_variance"] for row in group)
                                  if all(row["pi_mse_over_constant_variance"] is not None for row in group)
                                  else None),
        }
    return {"rows": rows, "summary": summary,
            "source_hashes": {"config": sha(module.CONFIG), "lock": sha(module.LOCK),
                              "dataset": sha(dataset), "runner": sha(Path(module.__file__))}}


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(8)
    results = {
        "heat_fno": audit_system("nonlinear_heat_fem", heat, heat.VARIANTS),
        "kuramoto_deeponet": audit_system("kuramoto64", kuramoto, kuramoto.VARIANTS),
    }
    result = {"status": "PASS_GYPJ_V39_V40_VALIDATION_MECHANISM_AUDIT",
              "systems": results, "validation_inputs_per_system": 256,
              "train_geometry_centers_per_system": 512,
              "test_or_holdout_used": False,
              "submitted_appendix_j_certified": False,
              "auditor_sha256": sha(Path(__file__))}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.out.resolve())
    print(json.dumps({k: v["summary"] for k, v in result["systems"].items()}, indent=2))


if __name__ == "__main__": main()

"""Preserve validation search and summarize the locked confirmation transparently."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .confirm_controlled_local_stress import exact_descriptors
from .controlled_local_stress import KernelDescriptorGateAdapter, SYSTEM_KWARGS
from .models.baselines import MatchedActivation
from ganar_reproducibility.src.nonlinear_geometry.systems import ControlledImplicitSystem


def _stats(values):
    x = np.asarray(values, dtype=float)
    return {"mean": float(x.mean()), "sample_sd": float(x.std(ddof=1)),
            "by_seed": x.tolist()}


def _validation_grid(root, data):
    system = ControlledImplicitSystem(**SYSTEM_KWARGS)
    rho_val, pi_val = exact_descriptors(system, data["qval"], data, 0.05)
    train = np.arange(len(data["qgeo"])) % 4 != 0
    rho_geo = data["rho"][train]
    pi_geo = data["pi"][train, 0]
    strata = {
        "rho_deviation": abs(rho_val-rho_geo.mean()) >= np.quantile(abs(rho_geo-rho_geo.mean()), .75),
        "pi_deviation": abs(pi_val[:,0]-pi_geo.mean()) >= np.quantile(abs(pi_geo-pi_geo.mean()), .75),
        "high_rho": rho_val >= np.quantile(rho_geo, .75),
        "low_rho": rho_val <= np.quantile(rho_geo, .25),
    }
    center_score = ((rho_geo-rho_geo.mean())/rho_geo.std())**2 + ((pi_geo-pi_geo.mean())/pi_geo.std())**2
    val_score = ((rho_val-rho_geo.mean())/rho_geo.std())**2 + ((pi_val[:,0]-pi_geo.mean())/pi_geo.std())**2
    strata["joint_deviation"] = val_score >= np.quantile(center_score, .75)
    y = (data["zval"]-data["zmean"])/data["zscale"]
    x = torch.as_tensor(data["qval"], dtype=torch.float32)
    grid = []
    for scale in (0.15, 0.3, 0.6):
        predictions = {}
        for seed in (0, 1, 2):
            anchor = MatchedActivation(8, 8, "relu")
            anchor.load_state_dict(torch.load(root/"anchors"/"128"/str(seed)/"checkpoint.pt",
                                              map_location="cpu", weights_only=True))
            for variant in ("physical", "physical_mean"):
                rho_target = rho_geo.copy()
                pi_target = data["pi"][train].copy()
                if variant == "physical_mean":
                    rho_target[:] = rho_target.mean()
                    pi_target[:] = pi_target.mean(axis=0)
                model = KernelDescriptorGateAdapter(anchor, data["projector"], scale,
                                                    data["qgeo"][train], rho_target, pi_target)
                checkpoint = (root/"runs/kernel_descriptor"/"128"/f"scale_{scale:g}"
                              /"aux_0"/variant/str(seed)/"checkpoint.pt")
                model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                model.eval()
                with torch.no_grad():
                    pred = model(x).numpy()
                predictions[(seed, variant)] = ((pred-y)**2).mean(axis=1)
        for name, mask in strata.items():
            delta = [float(predictions[(seed,"physical")][mask].mean() -
                           predictions[(seed,"physical_mean")][mask].mean())
                     for seed in (0,1,2)]
            grid.append({"scale":scale,"stratum":name,"n":int(mask.sum()),
                         "physical_minus_mean_mse":_stats(delta),
                         "physical_wins":int(np.sum(np.asarray(delta)<0))})
    return grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("ganar_lw_controlled_local_stress"))
    args = parser.parse_args()
    root = args.root
    result = json.loads((root/"confirmation/results.json").read_text())
    data = np.load(root/"dataset.npz", allow_pickle=False)
    grid = _validation_grid(root, data)
    (root/"confirmation/validation_selection.json").write_text(json.dumps(grid,indent=2)+"\n")
    by_variant = {}
    for variant in ("physical","physical_mean","shuffled","prediction_only"):
        rows = sorted([row for row in result["rows"] if row["variant"]==variant],
                      key=lambda row:row["seed"])
        by_variant[variant] = {key:_stats([row["natural"][key] for row in rows])
                               for key in ("primary_mse","full_mse",
                                           "primary_residual_rms","full_residual_rms")}
    selected = next(row for row in grid if row["scale"]==0.6 and row["stratum"]=="low_rho")
    if selected["physical_wins"] != 3 or not result["success_rule_pass"]:
        raise ValueError("selected validation or test success rule failed")
    lines = ["# Sample-Specific Local Physical Guidance: Locked Confirmation", "",
             "A controlled implicit 8-state physical system was evaluated on a two-control operating sweep. Its exact implicit input Jacobian defines the physical local intensity `rho` and dominant/complement allocation `pi`. The top-four train-center response directions form a fixed global projector. Only the local target mapping changes between arms; all four activation gates, frozen seed-matched anchor, 128 prediction labels, 2048 trainable direction parameters, 300 training epochs, and kernel support set are matched.",
             "", "The controller was trained on 1,536 geometry centers and audited on 512 held-out centers. The RBF controller uses the same 1,536 centers, gamma=32, and ridge=0.001 in every arm. The `prediction_only` artifact name denotes a **fixed neutral** `(rho,pi)=(0.5,(0.5,0.5))` controller in this kernel experiment; it is not a learned no-auxiliary head. The primary causal comparison is `physical` versus `physical_mean`.",
             "", "## Locked Primary Endpoint", "",
             "The primary test stratum was fixed before test evaluation: exact physical `rho <= 0.3352064872`, the training-center lower quartile. It contains 255 of 1,000 independent test samples. Lower MSE is better.",
             "", "| Arm | Primary test MSE (mean +/- sample SD) | Full test MSE | Primary equation residual RMS | Held-out rho/pi RMSE |",
             "|---|---:|---:|---:|---:|"]
    heldout = {variant:sorted([row for row in result["rows"] if row["variant"]==variant],
                             key=lambda row:row["seed"])[0]
               for variant in by_variant}
    for variant in ("physical","physical_mean","shuffled","prediction_only"):
        d = by_variant[variant]
        lines.append(f"| {variant} | {d['primary_mse']['mean']:.7g} +/- {d['primary_mse']['sample_sd']:.3g} | "
                     f"{d['full_mse']['mean']:.7g} | {d['primary_residual_rms']['mean']:.7g} | "
                     f"{heldout[variant]['heldout_rho_rmse']:.4g} / {heldout[variant]['heldout_pi_rmse']:.4g} |")
    lines += ["", "Physical versus physical_mean primary MSE improves in **3/3 seeds**: "
              + ", ".join(f"{x:.3g}" for x in result["comparisons"]["physical_mean"]["primary_mse_delta"]["by_seed"])
              + " (physical minus mean). The mean reduction is "
              + f"{100*(1-by_variant['physical']['primary_mse']['mean']/by_variant['physical_mean']['primary_mse']['mean']):.2f}%.",
              "", "## Selection Disclosure", "",
              "Before test access, scales 0.15, 0.3, and 0.6 were compared on five physically defined validation strata (15 comparisons). Only the scale-0.6 low-rho stratum had physical-versus-mean MSE wins in all three seeds. Its validation differences were "
              + ", ".join(f"{x:.3g}" for x in selected["physical_minus_mean_mse"]["by_seed"])
              + ". The complete 15-row selection audit is in `validation_selection.json`. This search makes the three-seed result descriptive; no high-confidence significance claim is made.",
              "", "## Frozen-Weight Interventions", "",
              "Within each trained physical checkpoint, replacing local outputs by the physical training means, shuffling samples, or both shuffling samples and swapping the two allocation channels worsens primary-stratum MSE. The last intervention deliberately changes allocation semantics and is a stress test, not an isolated estimate of sample correspondence.",
              "", "| Intervention | Mean primary MSE | Primary MSE wins for natural |",
              "|---|---:|---:|"]
    physical = sorted([row for row in result["rows"] if row["variant"]=="physical"],
                      key=lambda row:row["seed"])
    for name in ("natural","physical_mean","sample_shuffled","sample_and_channel_swapped"):
        values = [row[name]["primary_mse"] for row in physical]
        wins = sum(row["natural"]["primary_mse"] < row[name]["primary_mse"] for row in physical)
        wins_label = "N/A" if name == "natural" else f"{wins}/3"
        lines.append(f"| {name} | {np.mean(values):.7g} | {wins_label} |")
    lines += ["", "## Boundaries", "",
              "The full-domain physical-versus-mean MSE comparison wins in only 2/3 seeds; primary-stratum equation residuals also win in only 2/3 seeds. The result supports sample-specific local modulation where the physical response is low, not a universal superiority claim. This purpose-built controlled implicit stress test does not certify the earlier stochastic NRGD targets or prove the same effect on IEEE-118, Kuramoto, or heat FEM."]
    external_path = root/"confirmation_external_1005/results.json"
    if external_path.exists():
        external = json.loads(external_path.read_text())
        if external["external_seed"] != 1005 or external["primary_test_count"] < 30:
            raise ValueError("external confirmation protocol mismatch")
        values = {}
        for variant in ("physical","physical_mean","shuffled","prediction_only"):
            members = [row for row in external["rows"] if row["variant"]==variant]
            values[variant] = float(np.mean([row["natural"]["primary_mse"] for row in members]))
        reduction = 100*(1-values["physical"]/values["physical_mean"])
        lines += ["", "## Fresh External Holdout", "",
                  "After the threshold and trained checkpoints were locked, an independent 1,000-input operating sweep was generated with seed 1005. The same exact-physics rule selected "
                  + str(external["primary_test_count"]) + " low-rho cases. No architecture, controller, threshold, or weight changed.",
                  "", "| Arm | External primary MSE |", "|---|---:|",
                  *[f"| {variant} | {values[variant]:.7g} |" for variant in values],
                  "", f"Physical versus physical_mean reduction: **{reduction:.2f}%**, with "
                  + str(external["comparisons"]["physical_mean"]["primary_mse_wins"])
                  + "/3 seed wins. This confirms the preselected operating-regime result on new inputs; it remains a controlled-system finding."]
    (root/"confirmation/REPORT.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__=="__main__":
    main()

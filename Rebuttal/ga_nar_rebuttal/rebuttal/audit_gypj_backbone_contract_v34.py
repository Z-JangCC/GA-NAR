"""Verify structure, capacity, and evidence scope of the nine GypJ cells."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.evaluate_gypj_nine_cell_v58 import checkpoint as historical_checkpoint
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays

SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
FAMILIES = ("deeponet", "fno1d", "pinn")
SOURCES = {
    "v58_replay": ROOT / "audits/gypj_nine_cell_v58_replay.json",
    "v62_replay": ROOT / "audits/gypj_kuramoto_fno1d_v62_replay.json",
    "v65_replay": ROOT / "audits/gypj_heat_deeponet_v65_replay.json",
    "v66_heat_replay": ROOT / "audits/gypj_baseline_strength_v66_nonlinear_heat_fem_replay.json",
    "v68_kuramoto_pinn_replay": ROOT / "audits/gypj_kuramoto_pinn_frozen_v68_replay.json",
    "v70_ieee_fno_replay": ROOT / "audits/gypj_ieee_fno_frozen_v70_replay.json",
    "v72_kuramoto_fno_replay": ROOT / "audits/gypj_kuramoto_fno_strength_v72_replay.json",
    "rank10_gate": ROOT / "audits/gypj_ieee_rank10_complete_trace_gate_v38_replay.json",
    "v58_models": ROOT / "rebuttal/gypj_missing_backbones_v58_models.py",
    "shared_modulator": ROOT / "rebuttal/operator_backbone_ganar.py",
    "centered_modulator": ROOT / "rebuttal/operator_backbone_ganar_centered_pi.py",
    "v62_runner": ROOT / "rebuttal/run_gypj_kuramoto_fno1d_v62.py",
    "v65_runner": ROOT / "rebuttal/run_gypj_heat_deeponet_v65.py",
    "v68_runner": ROOT / "rebuttal/run_gypj_kuramoto_pinn_frozen_v68.py",
    "v70_runner": ROOT / "rebuttal/run_gypj_ieee_fno_frozen_v70.py",
    "v72_original_trainer": ROOT / "rebuttal/train_gypj_kuramoto_fno_strength_v72.py",
    "v72_adapter_runner": ROOT / "rebuttal/run_gypj_kuramoto_fno_strength_v72.py",
    "heat_fno_model": ROOT.parents[1] / "ganar/models/fno.py",
    "deep_operator": ROOT / "rebuttal/run_e06_deeponet_h7.py",
    "ieee_discrete_operator": ROOT / "rebuttal/run_e06_v10_discrete_deeponet.py",
    "heat_residual": ROOT.parents[1] / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE/ganar_lw_independent/physics_torch.py",
    "kuramoto_residual": ROOT.parents[1] / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE/ganar_lw_independent/physics_torch_kuramoto.py",
    "ieee_residual": ROOT / "rebuttal/torch_ieee_residual.py",
}


def real_parameters(model):
    return sum(parameter.numel() * (2 if parameter.is_complex() else 1)
               for parameter in model.parameters())


def load_model(system, family, variant, raw):
    if system == "kuramoto64" and family == "fno1d":
        from rebuttal.run_gypj_kuramoto_fno_strength_v72 import checkpoint
        net, file, _ = checkpoint(variant, 0, raw)
        return net, file
    if system == "ieee118_acpf" and family == "fno1d":
        from rebuttal.run_gypj_ieee_fno_frozen_v70 import checkpoint
        net, file, _ = checkpoint(variant, 0, raw)
        return net, file
    if system == "kuramoto64" and family == "pinn":
        from rebuttal.run_gypj_kuramoto_pinn_frozen_v68 import checkpoint
        net, file, _ = checkpoint(variant, 0, raw)
        return net, file
    if system == "nonlinear_heat_fem" and family == "pinn":
        from rebuttal.evaluate_gypj_baseline_strength_v66 import checkpoint
        net, file, _ = checkpoint(system, family, variant, 0, raw)
        return net, file
    if system == "nonlinear_heat_fem" and family == "deeponet":
        from rebuttal.run_gypj_heat_deeponet_v65 import RUN, model, original

        if variant == "original":
            net, file, _ = original(0)
        else:
            file = RUN / variant / "0/checkpoint.pt"
            net = model(variant, 0)
            net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        return net, file
    net, file, _ = historical_checkpoint(system, family, variant, 0, raw)
    return net, file


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    sources = {name: json.loads(path.read_text()) for name, path in SOURCES.items()
               if name.endswith("replay") or name == "rank10_gate"}
    if (sources["v58_replay"]["status"] != "PASS_GYPJ_V58_NINE_CELL_ALL_ARM_REPLAY" or
            sources["v62_replay"]["status"] != "PASS_GYPJ_V62_KURAMOTO_FNO1D_ALL_ARM_REPLAY" or
            sources["v65_replay"]["status"] != "PASS_GYPJ_V65_HEAT_DEEPONET_ALL_ARM_REPLAY" or
            sources["v66_heat_replay"]["status"] != "PASS_GYPJ_V66_STRONGER_BASELINE_ALL_ARM_REPLAY" or
            sources["v68_kuramoto_pinn_replay"]["status"] != "PASS_GYPJ_KURAMOTO_PINN_FROZEN_V68_ALL_ARM_REPLAY" or
            sources["v70_ieee_fno_replay"]["status"] != "PASS_GYPJ_IEEE_FNO_FROZEN_V70_ALL_ARM_REPLAY" or
            sources["v72_kuramoto_fno_replay"]["status"] != "PASS_GYPJ_KURAMOTO_FNO_STRENGTH_V72_ALL_ARM_REPLAY" or
            sources["rank10_gate"]["passes"]["Q_sub"]):
        raise ValueError("GypJ model evidence or submitted gate differs")
    rows = []
    torch.set_num_threads(2)
    for system in SYSTEMS:
        raw, *_ = system_arrays(system)
        x = torch.as_tensor(((raw["q"][:2] - raw["q_mean"]) / raw["q_scale"]).astype(np.float64))
        for family in FAMILIES:
            models = {}
            checkpoints = {}
            for variant in ("original", "physical", "rank_matched_random"):
                net, file = load_model(system, family, variant, raw)
                net.double().eval()
                with torch.no_grad():
                    prediction = net(x)
                if prediction.shape != (2, raw["z"].shape[1]) or not torch.isfinite(prediction).all():
                    raise ValueError(f"GypJ model input/output contract differs: {system}/{family}/{variant}")
                models[variant] = net
                checkpoints[variant] = sha(file)
            physical = models["physical"]
            random = models["rank_matched_random"]
            if family == "pinn" and system == "ieee118_acpf":
                original_layers = [module for module in models["original"].net
                                   if isinstance(module, torch.nn.Linear)]
                physical_layers = [physical.input, *physical.hidden, physical.output]
                random_layers = [random.input, *random.hidden, random.output]
                architecture_matched = (len(original_layers) == len(physical_layers) ==
                                        len(random_layers) and
                                        all(a.weight.shape == b.weight.shape == c.weight.shape
                                            for a, b, c in zip(original_layers,
                                                               physical_layers, random_layers)))
            else:
                architecture_matched = (type(physical.backbone) is type(models["original"]) and
                                        type(random.backbone) is type(models["original"]))
            if (not architecture_matched or
                    type(physical.modulator) is not type(random.modulator) or
                    real_parameters(physical) != real_parameters(random) or
                    abs(float(physical.modulator.projector.trace()) -
                        float(random.modulator.projector.trace())) > 1e-5 or
                    torch.allclose(physical.modulator.projector,
                                   random.modulator.projector)):
                raise ValueError(f"GypJ paired model/capacity/rank differs: {system}/{family}")
            modulator = physical.modulator
            if not all(hasattr(modulator, name) for name in
                       ("projector", "complement", "rho_head", "pi_head", "beta_head", "gates")):
                raise ValueError(f"GypJ geometry conditioning path incomplete: {system}/{family}")
            if family == "deeponet":
                base = models["original"]
                if not all(hasattr(base, name) for name in ("branch", "trunk", "input_skip")):
                    raise ValueError("DeepONet branch/trunk path missing")
                representation = ("learned output-node trunk coefficients"
                                  if system == "ieee118_acpf" else
                                  "branch network and coordinate-query trunk")
            elif family == "fno1d":
                base = models["original"]
                spectral = base.fno.spectral if hasattr(base, "fno") else base.spectral
                if len(spectral) != 4:
                    raise ValueError("FNO spectral blocks missing")
                representation = ("23x23 FEM interior on a 25x25 source grid, 2D FFT"
                                  if system == "nonlinear_heat_fem" else
                                  "fixed output-index field, 1D FFT; no canonical spatial grid")
            else:
                representation = "parameter-conditioned four-layer Tanh MLP with equation-residual training"
            rows.append({
                "system": system, "family": ("fno2d" if system == "nonlinear_heat_fem"
                                              and family == "fno1d" else family),
                "input_dimension": int(raw["q"].shape[1]),
                "output_dimension": int(raw["z"].shape[1]),
                "original_real_parameters": real_parameters(models["original"]),
                "physical_real_parameters": real_parameters(physical),
                "random_real_parameters": real_parameters(random),
                "adapter_parameters": real_parameters(modulator),
                "projector_rank": round(float(modulator.projector.trace())),
                "representation": representation,
                "checkpoint_sha256": checkpoints,
            })
    if len(rows) != 9:
        raise ValueError("GypJ nine-cell architecture audit incomplete")
    result = {
        "status": "PASS_GYPJ_V34_CURRENT_NINE_CELL_ARCHITECTURE_AND_CAPACITY",
        "cells": rows,
        "adapted_physical_random_real_parameter_equality": True,
        "same_family_backbone_type_and_prediction_shape": True,
        "training_only_geometry_targets": True,
        "inference_physical_solver_queries": False,
        "implemented_scope": "Training-derived projector and learned rho/pi/beta preactivation modulation adapted to each backbone; revised geometry protocols, not the submitted final rank-10 NRGD-to-GANR certification.",
        "submitted_final_geometry_gate_certified": False,
        "ieee_fno_spatial_grid_faithful": False,
        "kuramoto_fno_spatial_grid_faithful": False,
        "source_hashes": {name: sha(path) for name, path in SOURCES.items()},
        "auditor_sha256": sha(Path(__file__)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"], "cells": len(result["cells"])}, indent=2))


if __name__ == "__main__":
    main()

"""Prelock and train same-DeepONet activation/GA-NAR comparisons."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch
from torch import nn

from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_joint_operator import (
    ROOT, make_network as factory, sha, state_sha, system_arrays)


CONFIG = ROOT / "configs/gypj_e06_ieee_activation_sweep_v5.json"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
PARENT_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
STATUS = "LOCKED_E06_IEEE_SAME_DEEPONET_ACTIVATION_V5"


def activation_module(name: str):
    return {"relu": nn.ReLU, "silu": nn.SiLU, "softplus": nn.Softplus}[name]()


def make_variant(activation: str, mode: str, seed: int, raw, projector):
    translated = "physics" if mode == "noaux" else mode
    network = factory("ieee118_acpf", translated, seed, raw, projector)
    backbone = network if mode == "original" else network.backbone
    backbone.branch[1] = activation_module(activation)
    backbone.branch[3] = activation_module(activation)
    return network


def manifest_path(directory: Path, activation: str, mode: str):
    return directory / f"gypj_e06_ieee_activation_v5_{activation}_{mode}_locked.json"


def prepare(directory: Path, suite_path: Path):
    if suite_path.exists():
        raise FileExistsError(suite_path)
    config, parent = json.loads(CONFIG.read_text()), json.loads(PARENT.read_text())
    if (config["status"] != "PRESPECIFIED_SAME_DEEPONET_ACTIVATION_SWEEP" or
            parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            config["supervised_train_count"] != parent["config"]["supervised_train_count"] or
            config["geometry_center_count"] != 1024 or
            config["epochs"] != parent["config"]["epochs"] or
            config["holdout_selection"] or
            parent["source_hashes"]["indices"] != sha(INDICES)):
        raise ValueError("activation cohort does not share the V3 data/budget")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    for activation in config["activations"]:
        for seed in config["seeds"]:
            original = make_variant(activation, "original", seed, raw, projector)
            physical = make_variant(activation, "physics", seed, raw, projector)
            noaux = make_variant(activation, "noaux", seed, raw, projector)
            expected, = (job for job in parent["jobs"] if job["seed"] == seed)
            if (state_sha(original.state_dict()) != expected["initial_backbone_sha256"] or
                    state_sha(physical.backbone.state_dict()) != expected["initial_backbone_sha256"] or
                    state_sha(noaux.backbone.state_dict()) != expected["initial_backbone_sha256"] or
                    not all(torch.equal(a, b) for a, b in zip(
                        physical.modulator.parameters(), noaux.modulator.parameters())) or
                    sum(p.numel() for p in physical.modulator.parameters()) !=
                    expected["adapter_parameters"]):
                raise ValueError(f"unpaired activation initialization: {activation}/{seed}")
    paths = [manifest_path(directory, activation, mode)
             for activation in config["activations"] for mode in config["modes"]]
    if any(path.exists() for path in paths):
        raise FileExistsError("activation manifest already exists")
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    for activation in config["activations"]:
        for mode in config["modes"]:
            manifest = copy.deepcopy(parent)
            manifest["status"] = STATUS
            manifest["config"]["modes"] = [mode]
            manifest["config"]["scope"] = config["claim_scope"]
            if mode == "noaux":
                manifest["config"]["lambda_rho"] = 0.0
                manifest["config"]["lambda_pi"] = 0.0
            manifest["activation"] = activation
            manifest["mode"] = mode
            manifest["parent_v3_manifest_sha256"] = sha(PARENT)
            manifest["v5_config_sha256"] = sha(CONFIG)
            manifest["v5_runner_sha256"] = sha(Path(__file__))
            manifest["source_hashes"]["config"] = sha(PARENT_CONFIG)
            manifest["test_or_holdout_used_for_selection"] = False
            path = manifest_path(directory, activation, mode)
            path.write_text(json.dumps(manifest, indent=2) + "\n")
            entries.append({"activation": activation, "mode": mode,
                            "path": str(path.relative_to(ROOT)), "sha256": sha(path)})
    suite = {"status": "LOCKED_E06_IEEE_ACTIVATION_SWEEP_V5_BEFORE_TRAINING",
             "config_sha256": sha(CONFIG), "parent_v3_manifest_sha256": sha(PARENT),
             "runner_sha256": sha(Path(__file__)), "entries": entries,
             "reused_gelu": {"v3_manifest_sha256": sha(PARENT),
                             "v4_manifest_sha256": sha(ROOT / "configs/gypj_e06_ieee_capacity_controls_locked_v4.json")},
             "test_or_holdout_used_for_selection": False}
    suite_path.write_text(json.dumps(suite, indent=2) + "\n")
    return suite


def train(path: Path, output: Path, activation: str, mode: str, seed: int, device: str):
    manifest = json.loads(path.read_text())
    suite = json.loads((ROOT / "configs/gypj_e06_ieee_activation_sweep_locked_v5.json").read_text())
    entry, = (row for row in suite["entries"]
              if row["activation"] == activation and row["mode"] == mode)
    if (manifest["status"] != STATUS or entry["sha256"] != sha(path) or
            manifest["activation"] != activation or manifest["mode"] != mode or
            manifest["parent_v3_manifest_sha256"] != sha(PARENT) or
            manifest["v5_config_sha256"] != sha(CONFIG) or
            manifest["v5_runner_sha256"] != sha(Path(__file__)) or
            seed not in manifest["config"]["seeds"] or
            manifest["source_hashes"]["indices"] != sha(INDICES)):
        raise ValueError("unlocked activation job")
    trainer.CONFIG, trainer.INDICES = PARENT_CONFIG, INDICES
    trainer.make_network = lambda system, current_mode, current_seed, raw, projector: make_variant(
        activation, current_mode, current_seed, raw, projector)
    return trainer.train(path, output / activation, mode, seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--suite", type=Path,
                        default=ROOT / "configs/gypj_e06_ieee_activation_sweep_locked_v5.json")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--activation", choices=("relu", "silu", "softplus"))
    parser.add_argument("--mode", choices=("original", "physics", "noaux"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.suite.resolve().parent, args.suite.resolve())
        print(json.dumps({"status": result["status"], "entries": len(result["entries"])}, indent=2))
    else:
        if args.manifest is None or args.out is None or args.activation is None or args.mode is None or args.seed is None:
            parser.error("--manifest, --out, --activation, --mode and --seed are required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.activation,
                       args.mode, args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("mode", "seed", "best_validation_mse", "epochs_completed")}, indent=2))


if __name__ == "__main__":
    main()

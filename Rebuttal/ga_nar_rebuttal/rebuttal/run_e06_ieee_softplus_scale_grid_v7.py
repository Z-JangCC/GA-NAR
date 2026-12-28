"""Train newly locked Softplus scale-grid adapter jobs."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_ieee_softplus_scale_v6 import network
from rebuttal.run_e06_ieee_activation_sweep_v5 import make_variant
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays


CONFIG = ROOT / "configs/gypj_e06_ieee_softplus_scale_grid_v7.json"
PARENT_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
PARENT = ROOT / "configs/gypj_e06_ieee_activation_v5_softplus_physics_locked.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
SUITE = ROOT / "configs/gypj_e06_ieee_softplus_scale_grid_locked_v7.json"
STATUS = "LOCKED_E06_IEEE_SOFTPLUS_SCALE_GRID_V7"


def manifest_path(scale: float, mode: str):
    label = str(scale).replace(".", "p")
    return ROOT / f"configs/gypj_e06_ieee_softplus_grid_v7_{label}_{mode}_locked.json"


def network_at(scale, mode, seed, raw, projector):
    result = make_variant("softplus", mode, seed, raw, projector)
    result.modulator.adapter_scale = scale
    return result


def prepare(path: Path):
    if path.exists():
        raise FileExistsError(path)
    config = json.loads(CONFIG.read_text())
    parent = json.loads(PARENT.read_text())
    if (config["status"] != "PRESPECIFIED_SOFTPLUS_SCALE_GRID" or
            parent["status"] != "LOCKED_E06_IEEE_SAME_DEEPONET_ACTIVATION_V5" or
            config["holdout_used_for_selection"] or
            parent["source_hashes"]["indices"] != sha(INDICES)):
        raise ValueError("V7 scale grid is not compatible with the locked V3 cohort")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    entries = []
    for scale in config["adapter_scales"]:
        for mode in config["modes"]:
            for seed in config["seeds"]:
                physical = network_at(scale, "physics", seed, raw, projector)
                noaux = network_at(scale, "noaux", seed, raw, projector)
                expected, = (job for job in parent["jobs"] if job["seed"] == seed)
                if (state_sha(physical.backbone.state_dict()) != expected["initial_backbone_sha256"] or
                        state_sha(noaux.backbone.state_dict()) != expected["initial_backbone_sha256"] or
                        not all((a == b).all() for a, b in zip(
                            physical.modulator.parameters(), noaux.modulator.parameters()))):
                    raise ValueError(f"V7 pair initialization differs: {scale}/{mode}/{seed}")
            manifest = copy.deepcopy(parent)
            manifest["status"] = STATUS
            manifest["adapter_scale"] = scale
            manifest["mode"] = mode
            manifest["parent_v5_manifest_sha256"] = sha(PARENT)
            manifest["v7_config_sha256"] = sha(CONFIG)
            manifest["v7_runner_sha256"] = sha(Path(__file__))
            manifest["config"]["scope"] = config["scope"]
            manifest["config"]["modes"] = [mode]
            if mode == "noaux":
                manifest["config"]["lambda_rho"] = 0.0
                manifest["config"]["lambda_pi"] = 0.0
            target = manifest_path(scale, mode)
            target.write_text(json.dumps(manifest, indent=2) + "\n")
            entries.append({"scale": scale, "mode": mode,
                            "path": str(target.relative_to(ROOT)), "sha256": sha(target)})
    report = {"status": "LOCKED_E06_IEEE_SOFTPLUS_SCALE_GRID_V7_BEFORE_TRAINING",
              "config_sha256": sha(CONFIG), "parent_v5_manifest_sha256": sha(PARENT),
              "runner_sha256": sha(Path(__file__)), "entries": entries,
              "test_or_holdout_used_for_selection": False}
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def train(path: Path, output: Path, scale: float, mode: str, seed: int, device: str):
    manifest = json.loads(path.read_text())
    suite = json.loads(SUITE.read_text())
    entry, = (row for row in suite["entries"]
              if row["scale"] == scale and row["mode"] == mode)
    config = json.loads(CONFIG.read_text())
    if (manifest["status"] != STATUS or entry["sha256"] != sha(path) or
            manifest["adapter_scale"] != scale or manifest["mode"] != mode or
            manifest["parent_v5_manifest_sha256"] != sha(PARENT) or
            manifest["v7_config_sha256"] != sha(CONFIG) or
            manifest["v7_runner_sha256"] != sha(Path(__file__)) or
            seed not in config["seeds"] or manifest["source_hashes"]["indices"] != sha(INDICES)):
        raise ValueError("unlocked V7 scale job")
    trainer.CONFIG, trainer.INDICES = PARENT_CONFIG, INDICES
    trainer.make_network = lambda system, current_mode, current_seed, raw, projector: network_at(
        scale, current_mode, current_seed, raw, projector)
    return trainer.train(path, output / str(scale).replace(".", "p"), mode, seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scale", type=float)
    parser.add_argument("--mode", choices=("physics", "noaux"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(SUITE)
        print(json.dumps({"status": result["status"], "entries": len(result["entries"])}, indent=2))
    else:
        if args.manifest is None or args.out is None or args.scale is None or args.mode is None or args.seed is None:
            parser.error("--manifest, --out, --scale, --mode and --seed are required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.scale,
                       args.mode, args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("mode", "seed", "best_validation_mse", "epochs_completed")}, indent=2))


if __name__ == "__main__":
    main()

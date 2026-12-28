"""Train locked Softplus DeepONet adapters at contract-scale 0.1."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_ieee_activation_sweep_v5 import make_variant
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays


CONFIG = ROOT / "configs/gypj_e06_ieee_softplus_scale_v6.json"
PARENT_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
SUITE = ROOT / "configs/gypj_e06_ieee_softplus_scale_locked_v6.json"
STATUS = "LOCKED_E06_IEEE_SOFTPLUS_SCALE_V6"


def parent(mode: str):
    return ROOT / f"configs/gypj_e06_ieee_activation_v5_softplus_{mode}_locked.json"


def manifest_path(mode: str):
    return ROOT / f"configs/gypj_e06_ieee_softplus_scale_v6_{mode}_locked.json"


def network(mode: str, seed: int, raw, projector, scale: float):
    result = make_variant("softplus", mode, seed, raw, projector)
    result.modulator.adapter_scale = scale
    return result


def prepare(path: Path):
    if path.exists() or any(manifest_path(mode).exists() for mode in ("physics", "noaux")):
        raise FileExistsError("Softplus scale lock already exists")
    config = json.loads(CONFIG.read_text())
    v5 = json.loads((ROOT / "configs/gypj_e06_ieee_activation_sweep_locked_v5.json").read_text())
    if (config["status"] != "PRESPECIFIED_SOFTPLUS_OPERATOR_SCALE_SENSITIVITY" or
            config["new_adapter_scale"] != 0.1 or
            config["reused_adapter_scale"] != 0.01 or
            config["holdout_used_for_selection"] or
            v5["status"] != "LOCKED_E06_IEEE_ACTIVATION_SWEEP_V5_BEFORE_TRAINING"):
        raise ValueError("Softplus scale cohort not prelocked")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    for seed in config["seeds"]:
        physical = network("physics", seed, raw, projector, config["new_adapter_scale"])
        noaux = network("noaux", seed, raw, projector, config["new_adapter_scale"])
        expected, = (job for job in json.loads(parent("physics").read_text())["jobs"]
                     if job["seed"] == seed)
        if (state_sha(physical.backbone.state_dict()) != expected["initial_backbone_sha256"] or
                state_sha(noaux.backbone.state_dict()) != expected["initial_backbone_sha256"] or
                not all((a == b).all() for a, b in zip(
                    physical.modulator.parameters(), noaux.modulator.parameters())) or
                sum(p.numel() for p in physical.modulator.parameters()) != expected["adapter_parameters"]):
            raise ValueError("Softplus scale variants are not paired")
    entries = []
    for mode in config["modes"]:
        source = parent(mode)
        manifest = copy.deepcopy(json.loads(source.read_text()))
        manifest["status"] = STATUS
        manifest["adapter_scale"] = config["new_adapter_scale"]
        manifest["parent_v5_manifest_sha256"] = sha(source)
        manifest["v6_config_sha256"] = sha(CONFIG)
        manifest["v6_runner_sha256"] = sha(Path(__file__))
        manifest["config"]["scope"] = config["scope"]
        manifest["test_or_holdout_used_for_selection"] = False
        target = manifest_path(mode)
        target.write_text(json.dumps(manifest, indent=2) + "\n")
        entries.append({"mode": mode, "path": str(target.relative_to(ROOT)),
                        "sha256": sha(target)})
    report = {"status": "LOCKED_E06_IEEE_SOFTPLUS_SCALE_V6_BEFORE_TRAINING",
              "config_sha256": sha(CONFIG),
              "runner_sha256": sha(Path(__file__)),
              "parent_v5_suite_sha256": sha(ROOT / "configs/gypj_e06_ieee_activation_sweep_locked_v5.json"),
              "entries": entries, "seeds": config["seeds"],
              "test_or_holdout_used_for_selection": False}
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def train(path: Path, output: Path, mode: str, seed: int, device: str):
    manifest = json.loads(path.read_text())
    suite = json.loads(SUITE.read_text())
    entry, = (row for row in suite["entries"] if row["mode"] == mode)
    config = json.loads(CONFIG.read_text())
    if (manifest["status"] != STATUS or entry["sha256"] != sha(path) or
            manifest["parent_v5_manifest_sha256"] != sha(parent(mode)) or
            manifest["v6_config_sha256"] != sha(CONFIG) or
            manifest["v6_runner_sha256"] != sha(Path(__file__)) or
            manifest["adapter_scale"] != config["new_adapter_scale"] or
            seed not in config["seeds"] or manifest["source_hashes"]["indices"] != sha(INDICES)):
        raise ValueError("unlocked Softplus scale job")
    trainer.CONFIG, trainer.INDICES = PARENT_CONFIG, INDICES
    trainer.make_network = lambda system, current_mode, current_seed, raw, projector: network(
        current_mode, current_seed, raw, projector, config["new_adapter_scale"])
    return trainer.train(path, output, mode, seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("physics", "noaux"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(SUITE)
        print(json.dumps({"status": result["status"], "entries": len(result["entries"])}, indent=2))
    else:
        if args.manifest is None or args.out is None or args.mode is None or args.seed is None:
            parser.error("--manifest, --out, --mode and --seed are required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.mode, args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("mode", "seed", "best_validation_mse", "epochs_completed")}, indent=2))


if __name__ == "__main__":
    main()

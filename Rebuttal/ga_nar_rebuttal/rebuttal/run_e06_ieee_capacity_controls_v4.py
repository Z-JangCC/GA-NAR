"""No-auxiliary-loss controls for the V3 center-included DeepONet cohort."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_joint_operator import ROOT, make_network as original_factory, sha


CONFIG = ROOT / "configs/gypj_e06_ieee_capacity_controls_v4.json"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"


def prepare(path: Path):
    if path.exists():
        raise FileExistsError(path)
    control = json.loads(CONFIG.read_text())
    parent = json.loads(PARENT.read_text())
    if (parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            not parent["all_geometry_centers_supervised"] or
            control["lambda_rho"] != 0 or control["lambda_pi"] != 0 or
            control["test_or_holdout_used_for_selection"]):
        raise ValueError("unlabeled controls do not match V3")
    manifest = copy.deepcopy(parent)
    manifest["status"] = "LOCKED_E06_IEEE_LOWLABEL_NO_AUX_CAPACITY_V4"
    manifest["config"]["modes"] = control["modes"]
    manifest["config"]["lambda_rho"] = 0.0
    manifest["config"]["lambda_pi"] = 0.0
    manifest["config"]["scope"] = control["scope"]
    manifest["parent_v3_manifest_sha256"] = sha(PARENT)
    manifest["v4_control_config_sha256"] = sha(CONFIG)
    manifest["v4_wrapper_sha256"] = sha(Path(__file__))
    manifest["test_or_holdout_used_for_selection"] = False
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def make_control(system, mode, seed, raw, projector):
    translated = ("physics" if mode == "true_projector_no_aux" else
                  "generic" if mode == "random_projector_no_aux" else mode)
    return original_factory(system, translated, seed, raw, projector)


def train(manifest_path: Path, output: Path, mode: str, seed: int, device: str):
    manifest = json.loads(manifest_path.read_text())
    if (manifest["status"] != "LOCKED_E06_IEEE_LOWLABEL_NO_AUX_CAPACITY_V4" or
            manifest["parent_v3_manifest_sha256"] != sha(PARENT) or
            manifest["v4_control_config_sha256"] != sha(CONFIG) or
            manifest["v4_wrapper_sha256"] != sha(Path(__file__)) or
            manifest["source_hashes"]["indices"] != sha(INDICES) or
            mode not in manifest["config"]["modes"] or
            seed not in manifest["config"]["seeds"]):
        raise ValueError("unlocked V4 control job")
    trainer.CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
    trainer.INDICES = INDICES
    trainer.make_network = make_control
    return trainer.train(manifest_path, output, mode, seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("true_projector_no_aux", "random_projector_no_aux"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "modes": result["config"]["modes"]}, indent=2))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode and --seed required")
        result = train(args.manifest.resolve(), args.out.resolve(),
                       args.mode, args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse",
                           "best_epoch", "epochs_completed")}, indent=2))


if __name__ == "__main__":
    main()

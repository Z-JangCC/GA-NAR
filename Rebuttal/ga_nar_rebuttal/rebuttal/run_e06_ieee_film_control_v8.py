"""Train a prelocked explicit FiLM control on the same Softplus DeepONet."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.operator_backbone_film import DeepONetWithFiLM
from rebuttal.run_e06_ieee_activation_sweep_v5 import make_variant
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays


CONFIG = ROOT / "configs/gypj_e06_ieee_film_control_v8.json"
PARENT = ROOT / "configs/gypj_e06_ieee_activation_v5_softplus_original_locked.json"
PARENT_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
MANIFEST = ROOT / "configs/gypj_e06_ieee_film_control_locked_v8.json"
STATUS = "LOCKED_E06_IEEE_SOFTPLUS_FILM_CONTROL_V8"


def make_film(seed, raw):
    backbone = make_variant("softplus", "original", seed, raw, None).backbone if False else make_variant(
        "softplus", "original", seed, raw, None)
    return DeepONetWithFiLM(backbone)


def prepare(path: Path):
    if path.exists():
        raise FileExistsError(path)
    config = json.loads(CONFIG.read_text())
    parent = json.loads(PARENT.read_text())
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (config["status"] != "PRESPECIFIED_SAME_SOFTPLUS_DEEPONET_FILM_CONTROL" or
            parent["status"] != "LOCKED_E06_IEEE_SAME_DEEPONET_ACTIVATION_V5" or
            parent["source_hashes"]["indices"] != sha(INDICES) or
            parent["source_hashes"]["dataset"] != sha(dataset) or
            parent["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("FiLM control is not bound to the V3 cohort")
    jobs = []
    for seed in config["seeds"]:
        original = make_variant("softplus", "original", seed, raw, projector)
        film = make_film(seed, raw)
        expected, = (job for job in parent["jobs"] if job["seed"] == seed)
        film_count = sum(p.numel() for p in film.modulator.parameters())
        if (state_sha(film.backbone.state_dict()) != expected["initial_backbone_sha256"] or
                abs(film_count - expected["adapter_parameters"]) / expected["adapter_parameters"] > .002):
            raise ValueError("FiLM capacity or paired backbone contract failed")
        jobs.append({"seed": seed, "initial_backbone_sha256": expected["initial_backbone_sha256"],
                     "original_trainable_parameters": sum(p.numel() for p in original.parameters()),
                     "film_adapter_parameters": film_count, "film_total_trainable_parameters":
                     sum(p.numel() for p in film.parameters())})
    manifest = copy.deepcopy(parent)
    manifest["status"] = STATUS
    manifest["config"]["modes"] = ["film"]
    manifest["config"]["lambda_rho"] = 0.0
    manifest["config"]["lambda_pi"] = 0.0
    manifest["config"]["scope"] = config["scope"]
    manifest["jobs"] = jobs
    manifest["source_hashes"]["config"] = sha(CONFIG)
    manifest["source_hashes"]["indices"] = sha(INDICES)
    manifest["parent_v5_manifest_sha256"] = sha(PARENT)
    manifest["v8_runner_sha256"] = sha(Path(__file__))
    manifest["film_wrapper_sha256"] = sha(ROOT / "rebuttal/operator_backbone_film.py")
    manifest["test_or_holdout_used_for_selection"] = False
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train(path: Path, output: Path, seed: int, device: str):
    manifest = json.loads(path.read_text())
    if (manifest["status"] != STATUS or manifest["source_hashes"]["config"] != sha(CONFIG) or
            manifest["parent_v5_manifest_sha256"] != sha(PARENT) or
            manifest["v8_runner_sha256"] != sha(Path(__file__)) or
            manifest["film_wrapper_sha256"] != sha(ROOT / "rebuttal/operator_backbone_film.py") or
            manifest["source_hashes"]["indices"] != sha(INDICES) or seed not in manifest["config"]["seeds"]):
        raise ValueError("unlocked FiLM control job")
    trainer.CONFIG, trainer.INDICES = CONFIG, INDICES
    trainer.make_network = lambda system, mode, current_seed, raw, projector: make_film(current_seed, raw)
    return trainer.train(path, output.resolve(), "film", seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["jobs"])}, indent=2))
    else:
        if args.out is None or args.seed is None:
            parser.error("--out and --seed are required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "seed", "best_validation_mse", "epochs_completed")}, indent=2))


if __name__ == "__main__":
    main()

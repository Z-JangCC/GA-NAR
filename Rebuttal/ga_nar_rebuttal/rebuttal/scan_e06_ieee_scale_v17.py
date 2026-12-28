"""Lock and run equal-budget validation-only scale scans of fixed adapters."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, system_arrays

CONFIG = ROOT / "configs/gypj_e06_ieee_scale_scan_v17.json"
LOCK = ROOT / "configs/gypj_e06_ieee_scale_scan_locked_v17.json"
V3 = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
V14 = ROOT / "configs/gypj_e06_ieee_aligned_random_training_locked_v14.json"
PHYSICAL_TRAIN = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_CENTERS_V3/physics"
RANDOM_TRAIN = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_V14/aligned_random"
V3_AUDIT = ROOT / "audits/gypj_e06_ieee_lowlabel_v3_training_verification.json"
V14_AUDIT = ROOT / "audits/gypj_e06_ieee_aligned_random_v14_training_verification.json"
STATUS = "LOCKED_E06_IEEE_SCALE_SCAN_V17_BEFORE_VALIDATION"

def source(mode, seed):
    return ((V3, PHYSICAL_TRAIN / str(seed)) if mode == "physical"
            else (V14, RANDOM_TRAIN / str(seed)))

def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    config = json.loads(CONFIG.read_text())
    if (config["status"] != "PROSPECTIVE_AFTER_V16_VALIDATION_ONLY_SCALE_SCAN" or
            config["holdout_used_for_selection"] or
            len(config["adapter_scales"]) != 8 or
            sorted(set(config["adapter_scales"])) != config["adapter_scales"]):
        raise ValueError("scale grid invalid")
    jobs = []
    for mode in config["modes"]:
        for seed in config["seeds"]:
            manifest, folder = source(mode, seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(manifest) or
                    metrics["checkpoint_sha256"] != sha(checkpoint)):
                raise ValueError(f"checkpoint source differs: {mode}/{seed}")
            jobs.append({"mode": mode, "seed": seed,
                         "checkpoint_sha256": sha(checkpoint)})
    report = {"status": STATUS, "config": config, "jobs": jobs,
              "source_hashes": {"config": sha(CONFIG), "v3": sha(V3), "v14": sha(V14),
                                "v3_validation": sha(V3_AUDIT), "v14_validation": sha(V14_AUDIT),
                                "scanner": sha(Path(__file__))},
              "holdout_used_for_selection": False}
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report

def scan(path, output):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(path.read_text())
    config = manifest["config"]
    if (manifest["status"] != STATUS or
            manifest["source_hashes"]["scanner"] != sha(Path(__file__)) or
            manifest["source_hashes"]["config"] != sha(CONFIG) or
            manifest["source_hashes"]["v3_validation"] != sha(V3_AUDIT) or
            manifest["source_hashes"]["v14_validation"] != sha(V14_AUDIT)):
        raise ValueError("scale scan lock differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    val = raw["val"].astype(int)
    x = (raw["q"][val] - raw["q_mean"]) / raw["q_scale"]
    target = (raw["z"][val] - raw["z_mean"]) / raw["z_scale"]
    rows = []
    for mode in config["modes"]:
        for seed in config["seeds"]:
            source_manifest, folder = source(mode, seed)
            checkpoint = folder / "checkpoint.pt"
            job, = (row for row in manifest["jobs"] if row["mode"] == mode and row["seed"] == seed)
            if job["checkpoint_sha256"] != sha(checkpoint):
                raise ValueError("scanned checkpoint changed")
            network = make_network("ieee118_acpf", "physics" if mode == "physical" else "generic",
                                   seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            network.double().eval()
            for scale in config["adapter_scales"]:
                network.modulator.adapter_scale = scale
                with torch.no_grad():
                    prediction = np.concatenate([
                        network(torch.as_tensor(part, dtype=torch.float64)).numpy()
                        for part in np.array_split(x, math.ceil(len(x) / 256))])
                rows.append({"mode": mode, "seed": seed, "adapter_scale": scale,
                             "validation_mse": float(np.mean((prediction - target) ** 2)),
                             "checkpoint_sha256": sha(checkpoint)})
    selected = {}
    for mode in config["modes"]:
        means = {str(scale): float(np.mean([row["validation_mse"] for row in rows
                                           if row["mode"] == mode and row["adapter_scale"] == scale]))
                 for scale in config["adapter_scales"]}
        chosen = min(config["adapter_scales"], key=lambda scale: means[str(scale)])
        selected[mode] = {"scale": chosen, "validation_mse_mean_by_scale": means}
    report = {"status": "PASS_E06_IEEE_SCALE_V17_VALIDATION_SCAN_HOLDOUT_UNREAD",
              "rows": rows, "selected": selected, "test_or_holdout_used_for_selection": False,
              "source_hashes": {"lock": sha(path), "scanner": sha(Path(__file__)),
                                "dataset": sha(dataset), "geometry": sha(geometry)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = prepare(args.lock.resolve()) if args.prepare else scan(args.lock.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "selected": result.get("selected")}, indent=2))

if __name__ == "__main__":
    main()

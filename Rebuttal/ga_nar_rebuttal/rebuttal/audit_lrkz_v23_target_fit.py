"""Compare frozen V23 head fit on train centers with V25 external geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_h7_revised_400e_v23.json"
    config = json.loads(config_path.read_text())
    probe_path = root / "rebuttal_runs/LRKZ_V24_DESCRIPTOR_PROBES_V25/summary.json"
    probe = json.loads(probe_path.read_text())
    if (probe["status"] != "LRKZ_V25_EXTERNAL_PHYSICAL_DESCRIPTOR_PROBE_COMPLETE" or
            probe["source_hashes"]["model_config"] != sha(config_path) or
            probe["appendix_j_certified"]):
        raise ValueError("V25 external geometry probe not bound to frozen V23 models")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for system, activations in config["systems"].items():
        for activation in activations:
            for seed in config["seeds"]:
                original, dataset_path, centers, center_ids, rho, pi, projector, _ = load_assets(
                    workspace, root, config, system, "physics_true", seed)
                checkpoint = root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23" / system / activation / "physics_true" / str(seed) / "checkpoint.pt"
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(centers.shape[1], original["z"].shape[1],
                                          projector, activation,
                                          adapter_scale=config["training"]["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                x = ((centers - original["q_mean"]) / original["q_scale"]).astype(np.float32)
                with torch.no_grad():
                    _, aux = model(torch.from_numpy(x).double(), return_aux=True)
                rho_hat, pi_hat = aux["rho"].numpy(), aux["pi"].numpy()
                rho_mse = float(np.mean((rho_hat - rho) ** 2))
                pi_hellinger = float(.5 * np.mean(np.sum((np.sqrt(pi_hat) - np.sqrt(pi)) ** 2, axis=1)))
                rho_constant = float(np.mean((rho.mean() - rho) ** 2))
                pi_mean = pi.mean(axis=0)
                pi_constant = float(.5 * np.mean(np.sum((np.sqrt(pi_mean) - np.sqrt(pi)) ** 2, axis=1)))
                external = next(row for row in probe["model_rows"] if
                                (row["system"], row["activation"], row["seed"]) ==
                                (system, activation, seed))
                rows.append({"system": system, "activation": activation, "seed": seed,
                             "train_rho_mse": rho_mse,
                             "train_rho_constant_mean_mse": rho_constant,
                             "train_pi_hellinger": pi_hellinger,
                             "train_pi_constant_mean_hellinger": pi_constant,
                             "external_rho_mse": external["rho_mse"],
                             "external_rho_constant_mean_mse": external["rho_constant_mean_mse"],
                             "external_pi_hellinger": external["pi_hellinger"],
                             "external_pi_constant_mean_hellinger": external["pi_constant_mean_hellinger"],
                             "checkpoint_sha256": sha(checkpoint),
                             "dataset_sha256": sha(dataset_path)})
    if len(rows) != 21:
        raise ValueError("V23 train-target fit audit did not cover 21 models")
    summary = {}
    for system in config["systems"]:
        members = [row for row in rows if row["system"] == system]
        summary[system] = {
            "models": len(members),
            "train_rho_beats_constant": sum(row["train_rho_mse"] < row["train_rho_constant_mean_mse"] for row in members),
            "train_pi_beats_constant": sum(row["train_pi_hellinger"] < row["train_pi_constant_mean_hellinger"] for row in members),
            "external_rho_beats_constant": sum(row["external_rho_mse"] < row["external_rho_constant_mean_mse"] for row in members),
            "external_pi_beats_constant": sum(row["external_pi_hellinger"] < row["external_pi_constant_mean_hellinger"] for row in members),
        }
    return {"status": "LRKZ_V23_TRAIN_VS_EXTERNAL_TARGET_FIT_AUDITED",
            "models": len(rows), "rows": rows, "by_system": summary,
            "appendix_j_certified": False,
            "source_hashes": {"model_protocol": sha(config_path),
                              "external_probe": sha(probe_path),
                              "audit_code": sha(Path(__file__))},
            "scope": "Frozen V23 physics-true heads evaluated at their geometry training centers and at separately generated V24 physical inputs. This distinguishes weak target fit from external generalization failure; no model is selected by this audit."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "by_system": result["by_system"]}, indent=2))


if __name__ == "__main__":
    main()

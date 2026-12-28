"""Replay V43/V44 controller geometry-validation outputs and constant controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.train_lrkz_v26_controller_pilot import heads


VARIANTS = ("physics_true", "projector_random", "random_quantile_matched")
PROTOCOLS = {
    "V43": ("LRKZ_IEEE_EXPANDED_CONTROLLER_V43",
            "LRKZ_V43_CONTROLLER_GEOMETRY_VALIDATION_ONLY",
            "configs/lrkz_ieee_expanded_controller_v43.json"),
    "V44": ("LRKZ_IEEE_PI_ONLY_CONTROLLER_V44",
            "LRKZ_V44_PI_ONLY_GEOMETRY_VALIDATION_CONTROLLER",
            "configs/lrkz_ieee_pi_only_controller_v44.json"),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    target_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_EXPANSION_V43/targets.npz"
    old_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"
    with np.load(target_path, allow_pickle=False) as new, np.load(old_path, allow_pickle=False) as old:
        validation_indices = new["center_indices"][2048:]
        projectors = old["projectors"]
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale, output_dim = (data[key] for key in
                                          ("q", "q_mean", "q_scale", "z"))
        output_dim = output_dim.shape[1]
    x = torch.from_numpy(((q[validation_indices] - q_mean) / q_scale).astype(np.float32)).double()
    torch.set_num_threads(4)
    rows = []
    for protocol, (relative, status, config_relative) in PROTOCOLS.items():
        config_path = root / config_relative
        config = json.loads(config_path.read_text())
        if config["geometry_train_centers"] != 3072 or config["geometry_validation_centers"] != 256:
            raise ValueError("V43/V44 controller split changed")
        for variant in VARIANTS:
            for seed in (0, 1, 2):
                folder = root / "rebuttal_runs" / relative / variant / str(seed)
                metric_path, checkpoint_path, vector_path = (folder / name for name in
                    ("metrics.json", "checkpoint.pt", "geometry_validation.npz"))
                metric = json.loads(metric_path.read_text())
                if (metric["status"] != status or
                        metric["source_hashes"]["config"] != sha(config_path) or
                        metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric["source_hashes"]["vectors"] != sha(vector_path) or
                        metric["geometry_train_count"] != 3072 or
                        metric["geometry_validation_count"] != 256 or
                        metric["prediction_backbone_trained"] or
                        metric["supervised_validation_or_test_used_for_selection"] or
                        metric["external_confirmation_used"]):
                    raise ValueError(f"{protocol} source or split invalid: {folder}")
                with np.load(vector_path, allow_pickle=False) as vectors:
                    indices = vectors["center_indices"]
                    pi_hat, pi_target = vectors["pi_prediction"], vectors["pi_target"]
                    rho_hat = vectors["rho_prediction"] if protocol == "V43" else None
                    rho_target = vectors["rho_target"] if protocol == "V43" else None
                if not np.array_equal(indices, validation_indices):
                    raise ValueError(f"{protocol} controller validation indices changed")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                projector = projectors[0 if variant == "physics_true" else seed + 1]
                model = PaperFaithfulGANR(x.shape[1], output_dim, projector, "relu",
                                          adapter_scale=config["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    rho_replay, pi_replay = heads(model, x)
                if not np.allclose(pi_replay.numpy(), pi_hat, rtol=0, atol=1e-10):
                    raise ValueError(f"{protocol} pi controller replay differs: {folder}")
                rmse = math.sqrt(float(np.mean((pi_hat - pi_target) ** 2)))
                if (abs(rmse - metric["geometry_val_pi_rmse"]) > 1e-10 or
                        not np.isfinite(pi_hat).all()):
                    raise ValueError(f"{protocol} pi RMSE does not replay")
                if protocol == "V43":
                    if not np.allclose(rho_replay.numpy(), rho_hat, rtol=0, atol=1e-10):
                        raise ValueError("V43 rho replay differs")
                    rho_mse = float(np.mean((rho_hat - rho_target) ** 2))
                    if abs(rho_mse - metric["geometry_val_rho_mse"]) > 1e-10:
                        raise ValueError("V43 rho MSE does not replay")
                rows.append({"protocol": protocol, "variant": variant, "seed": seed,
                             "pi_rmse_over_train_constant": rmse / metric["geometry_val_pi_constant_rmse"],
                             "checkpoint_sha256": sha(checkpoint_path),
                             "vectors_sha256": sha(vector_path)})
    if len(rows) != 18:
        raise ValueError("V43/V44 controller verification did not cover all 18 models")
    by_protocol = {}
    for protocol in PROTOCOLS:
        part = [row for row in rows if row["protocol"] == protocol]
        by_protocol[protocol] = {
            "models": len(part),
            "physical_pi_rmse_over_constant": [row["pi_rmse_over_train_constant"]
                                               for row in part if row["variant"] == "physics_true"],
        }
    return {
        "status": "PASS_LRKZ_V43_V44_18_CONTROLLER_GEOMETRY_VALIDATION_REPLAYS",
        "models": len(rows),
        "geometry_train_centers": 3072,
        "geometry_validation_centers": 256,
        "by_protocol": by_protocol,
        "rows": rows,
        "external_test_used": False,
        "prediction_backbone_trained": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"new_targets": sha(target_path), "old_targets": sha(old_path),
                          "dataset": sha(dataset_path), "verification_code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "by_protocol": result["by_protocol"]}, indent=2))


if __name__ == "__main__":
    main()

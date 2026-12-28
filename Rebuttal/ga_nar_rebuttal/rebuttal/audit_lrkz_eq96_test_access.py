"""Audit Appendix H Eq. 96 generic control's held-out geometry access."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch


SETTINGS = {
    "ieee118_acpf": ("relu", "gelu", "swiglu"),
    "kuramoto64": ("relu", "gelu"),
    "nonlinear_heat_fem": ("relu", "softplus"),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(release: Path) -> dict:
    release = release.resolve()
    sys.path.insert(0, str(release))
    from ganar_lw_independent.physics_satisfaction import _model

    torch.set_num_threads(min(torch.get_num_threads(), 8))
    old_cwd = Path.cwd()
    rows = []
    try:
        os.chdir(release)
        for system, activations in SETTINGS.items():
            dataset_path = release / "data_store/processed" / system / "dataset.npz"
            geometry_path = release / "data_store/geometry" / system / "geometry.npz"
            geometry_meta_path = geometry_path.with_suffix(".json")
            with np.load(dataset_path, allow_pickle=False) as data, np.load(geometry_path, allow_pickle=False) as bank:
                train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
                q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
                centers = bank["centers"]
            train_rows = {row.tobytes() for row in np.ascontiguousarray(q[train])}
            center_rows = [row.tobytes() for row in np.ascontiguousarray(centers)]
            if len(center_rows) != len(set(center_rows)) or any(row not in train_rows for row in center_rows):
                raise ValueError(f"geometry centers are not unique train inputs: {system}")
            test_rows = {row.tobytes() for row in np.ascontiguousarray(q[test])}
            if any(row in test_rows for row in center_rows):
                raise ValueError(f"geometry center has exact test-input overlap: {system}")
            metadata = json.loads(geometry_meta_path.read_text())
            expected_x = (centers - q_mean) / q_scale
            expected_rho = np.asarray(metadata["rho"])
            expected_pi = np.asarray(metadata["allocation"])
            for activation in activations:
                for seed in (0, 1, 2):
                    name = f"generic_geometry_{activation}"
                    data, model = _model(system, name, seed)
                    checkpoint = release / "ganar_lw_independent/results" / system / name / str(seed) / "checkpoint.pt"
                    if (not np.array_equal(data.test, test) or model.mode != "generic" or
                            not np.allclose(model.geometry_x.numpy(), expected_x, rtol=0, atol=1e-6) or
                            not np.allclose(model.rho_target.numpy(), expected_rho, rtol=0, atol=1e-6) or
                            not np.allclose(model.pi_target.numpy(), expected_pi, rtol=0, atol=1e-6)):
                        raise ValueError(f"checkpoint geometry bank differs from frozen train-only source: {system}/{activation}/{seed}")
                    x = torch.as_tensor(data.x[test[:32]], dtype=torch.float64)
                    with torch.no_grad():
                        rho, pi = model._targets(x)
                        distances = torch.cdist(x, model.geometry_x.to(x))
                        values, indices = torch.topk(distances, k=min(4, len(model.geometry_x)), largest=False)
                        weights = 1 / (values + 1e-6)
                        weights /= weights.sum(dim=1, keepdim=True)
                        manual_rho = (weights * model.rho_target.to(x)[indices]).sum(dim=1)
                        manual_pi = (weights[:, :, None] * model.pi_target.to(x)[indices]).sum(dim=1)
                        implicit = model(x)
                        explicit = model(x, rho=manual_rho, pi=manual_pi)
                    error = max(float((rho - manual_rho).abs().max()),
                                float((pi - manual_pi).abs().max()),
                                float((implicit - explicit).abs().max()))
                    if error > 1e-11:
                        raise ValueError(f"Eq. 96 interpolation replay differs: {system}/{activation}/{seed}: {error}")
                    rows.append({
                        "system": system, "activation": activation, "seed": seed,
                        "train_centers": len(centers), "heldout_inputs_checked": len(x),
                        "nearest_neighbors": min(4, len(centers)),
                        "max_abs_replay_difference": error,
                        "checkpoint_sha256": sha(checkpoint),
                        "dataset_sha256": sha(dataset_path),
                        "geometry_sha256": sha(geometry_path),
                        "geometry_metadata_sha256": sha(geometry_meta_path),
                    })
    finally:
        os.chdir(old_cwd)
    if len(rows) != 21:
        raise ValueError(f"expected 21 generic-control checkpoints, found {len(rows)}")
    return {
        "status": "LRKZ_EQ96_21_CHECKPOINT_TRAIN_BANK_INTERPOLATION_REPLAY",
        "checkpoints": len(rows), "settings": 7,
        "geometry_centers_train_only": True,
        "test_targets_directly_evaluated": False,
        "test_time_geometry_information": "frozen train-center rho/pi bank, accessed by four-nearest-neighbor interpolation of standardized test x",
        "test_time_physics_solver_or_jvp": False,
        "is_full_ganar_inference_path": False,
        "rows": rows,
        "source_code_hashes": {
            "ablation": sha(release / "ganar_lw_independent/models/ablation.py"),
            "data": sha(release / "ganar_lw_independent/data.py"),
            "evaluator": sha(release / "ganar_lw_independent/physics_satisfaction.py"),
        },
        "claim_boundary": "The Eq. 96 notation suggests true held-out rho*/pi*, but archived Generic Geometry Control actually interpolates frozen train-center descriptors. This grants offline train-derived physics information at inference; it does not query test targets or a test-time solver. It is not the Full GA-NAR path.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.release)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "checkpoints": result["checkpoints"],
                      "settings": result["settings"]}, indent=2))


if __name__ == "__main__":
    main()

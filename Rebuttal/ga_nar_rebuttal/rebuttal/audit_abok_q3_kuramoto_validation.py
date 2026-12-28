"""Compare Kuramoto G/L and physics-weight variants on the original validation split."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.ablation import GenericAblation
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.audit_abok_polish_plan import sha


VARIANTS = {
    "geometry_original": ("ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2", "legacy_n"),
    "geometry_physics_v1": ("ABOK_Q3_KURAMOTO_PHYSICS_V1", "legacy_n"),
    "geometry_physics_v2": ("ABOK_Q3_KURAMOTO_PHYSICS_V2", "legacy_n"),
    "labels_full_pool": ("ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2", "capacity_warm_nplus"),
}


def run(root: Path, workspace: Path, output: Path) -> dict:
    root, workspace, output = root.resolve(), workspace.resolve(), output.resolve()
    torch.set_num_threads(1)
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    val = raw["val"].astype(int)
    x = ((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"][val] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    q = raw["q"][val]
    system = make_system("kuramoto64")
    rows = []
    for name, (protocol, variant) in VARIANTS.items():
        for seed in (0, 1, 2):
            folder = root / "rebuttal_runs" / protocol / "kuramoto64" / variant / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if metrics["checkpoint_sha256"] != sha(checkpoint):
                raise ValueError(f"Kuramoto checkpoint hash differs: {name}/{seed}")
            if variant == "legacy_n":
                model = LayerwiseGANAR(x.shape[1], y.shape[1], projector,
                                       activation="relu", gamma_init=-8.0,
                                       anchor_features=False)
                model.anchor_only = True
            else:
                model = GenericAblation(x.shape[1], y.shape[1],
                                        np.eye(x.shape[1]), "relu",
                                        mode="capacity", correction_width=1887)
                model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            with torch.no_grad():
                pred = np.concatenate([
                    model(torch.as_tensor(x[start:start + 256],
                                          dtype=torch.float64)).numpy()
                    for start in range(0, len(x), 256)])
            mse = float(np.mean((pred - y) ** 2))
            physical = pred * raw["z_scale"] + raw["z_mean"]
            residual_values = [float(np.linalg.norm(system.residual(state, parameter)) /
                                     math.sqrt(system.state_dimension))
                               for state, parameter in zip(physical, q)]
            rows.append({"variant": name, "seed": seed,
                         "val_mse": mse,
                         "val_residual_mean": statistics.mean(residual_values),
                         "val_residual_squared": statistics.mean(
                             value * value for value in residual_values),
                         "checkpoint_sha256": sha(checkpoint)})
    result = {"status": "PASS_KURAMOTO_VALIDATION_FOUR_VARIANT_THREE_SEED_REPLAY",
              "rows": rows, "by_variant": [
                  {"variant": name, "val_mse_mean": statistics.mean(
                      row["val_mse"] for row in rows if row["variant"] == name),
                   "val_residual_mean": statistics.mean(
                      row["val_residual_mean"] for row in rows if row["variant"] == name),
                   "val_residual_squared_mean": statistics.mean(
                      row["val_residual_squared"] for row in rows if row["variant"] == name)}
                  for name in VARIANTS],
              "source_sha256": {"dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.out)
    print(json.dumps(result["by_variant"], indent=2))


if __name__ == "__main__":
    main()

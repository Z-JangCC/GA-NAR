"""Apply the same one-step physical correction to archived Kuramoto G and L."""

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
from rebuttal.run_abok_q3_kuramoto_symmetric_calibration import sha


def run(root: Path, workspace: Path, output: Path, device: str) -> dict:
    root, workspace, output = (p.resolve() for p in (root, workspace, output))
    torch.set_num_threads(1)
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    system = make_system("kuramoto64")
    adjacency = torch.as_tensor(system.A[:63], dtype=torch.float64, device=device)

    def corrected(prediction: np.ndarray, q: np.ndarray) -> np.ndarray:
        chunks = []
        for start in range(0, len(q), 128):
            state = torch.as_tensor(prediction[start:start + 128],
                                    dtype=torch.float64, device=device)
            force = torch.as_tensor(q[start:start + 128],
                                    dtype=torch.float64, device=device)
            theta = torch.cat((state, torch.zeros((len(state), 1),
                               dtype=state.dtype, device=device)), dim=1)
            delta = theta[:, :63, None] - theta[:, None, :]
            weights = adjacency[None] * torch.cos(delta)
            jacobian = torch.diag_embed(weights.sum(dim=2)) - weights[:, :, :63]
            residual = force - (adjacency[None] * torch.sin(delta)).sum(dim=2)
            update = torch.linalg.solve(jacobian, residual)
            chunks.append((state + update).cpu().numpy())
        return np.concatenate(chunks)

    def score(prediction: np.ndarray, ids: np.ndarray) -> tuple[float, float]:
        y = raw["z"][ids]
        mse = float(np.mean(((prediction - y) / raw["z_scale"]) ** 2))
        residual = statistics.mean(float(np.linalg.norm(
            system.residual(state, q)) / math.sqrt(system.state_dimension))
            for state, q in zip(prediction, raw["q"][ids]))
        return mse, residual

    rows = []
    for seed in (0, 1, 2):
        pair = {"seed": seed}
        for arm, variant in (("G", "legacy_n"), ("L", "capacity_warm_nplus")):
            folder = (root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/kuramoto64" /
                      variant / str(seed))
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if metrics["checkpoint_sha256"] != sha(checkpoint):
                raise ValueError(f"Source checkpoint differs: {arm}/{seed}")
            if arm == "G":
                model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                       gamma_init=-8.0, anchor_features=False)
            else:
                model = GenericAblation(63, 63, np.eye(63), "relu",
                                        mode="capacity", correction_width=1887)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            for split in ("val", "test"):
                ids = raw[split].astype(int)
                x = ((raw["q"][ids] - raw["q_mean"]) / raw["q_scale"]).astype(np.float64)
                with torch.no_grad():
                    pred_std = np.concatenate([
                        model(torch.as_tensor(x[start:start + 256])).numpy()
                        for start in range(0, len(x), 256)])
                prediction = pred_std * raw["z_scale"] + raw["z_mean"]
                initial = score(prediction, ids)
                if split == "test" and (not np.isclose(
                        initial[0], metrics["standardized_test_mse"], rtol=1e-8) or
                        not np.isclose(initial[1], metrics["physical_residual_mean"],
                                       rtol=1e-8)):
                    raise ValueError(f"Original checkpoint replay differs: {arm}/{seed}")
                after = score(corrected(prediction, raw["q"][ids]), ids)
                pair[f"{arm.lower()}_{split}_initial_mse"] = initial[0]
                pair[f"{arm.lower()}_{split}_initial_residual"] = initial[1]
                pair[f"{arm.lower()}_{split}_corrected_mse"] = after[0]
                pair[f"{arm.lower()}_{split}_corrected_residual"] = after[1]
        pair["paired_corrected_residual_gain_pct"] = 100 * (
            1 - pair["g_test_corrected_residual"] /
            pair["l_test_corrected_residual"])
        rows.append(pair)
    gains = [row["paired_corrected_residual_gain_pct"] for row in rows]
    result = {"status": "PASS_SHARED_ONE_STEP_NEWTON_DIAGNOSTIC",
              "protocol": "ABOK_Q3_KURAMOTO_SHARED_NEWTON_V1",
              "rows": rows,
              "paired_corrected_residual_gain_pct_mean": statistics.mean(gains),
              "paired_corrected_residual_gain_pct_sample_sd": statistics.stdev(gains),
              "extra_inference_physics": "one exact residual and dense 63x63 Jacobian solve per sample per arm",
              "eligible_for_original_q3_table": False,
              "source_sha256": {"dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "workspace", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.out, args.device)
    print(json.dumps({"status": result["status"], "paired_gain_pct":
                      result["paired_corrected_residual_gain_pct_mean"]}))


if __name__ == "__main__":
    main()

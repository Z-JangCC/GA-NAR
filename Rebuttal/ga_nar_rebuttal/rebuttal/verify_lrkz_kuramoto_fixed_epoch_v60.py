from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_kuramoto_stronger_v55 import ACTIVATIONS


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    evaluation_root = root / "rebuttal_runs/LRKZ_KURAMOTO_FIXED_EPOCH_EVAL_V60"
    evaluation = json.loads((evaluation_root / "summary.json").read_text())
    label_root = root / "rebuttal_runs/LRKZ_KURAMOTO_FIXED_EPOCH_HOLDOUT_V60"
    label_path = label_root / "labels.npz"
    training_root = root / "rebuttal_runs/LRKZ_KURAMOTO_FIXED_EPOCH_TRAIN_V59_RETRY"
    target_path = root / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_TARGETS_V53/targets.npz"
    dataset_path = root.parent.parent / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/kuramoto64/dataset.npz"
    if len(evaluation["rows"]) != 54 or len(evaluation["paired"]) != 36:
        raise ValueError("V60 coverage invalid")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
    with np.load(label_path, allow_pickle=False) as labels:
        q, z, label_residuals = labels["q"], labels["z"], labels["physical_residuals"]
    with np.load(target_path, allow_pickle=False) as targets:
        projectors = targets["projectors"]
    system = make_system("kuramoto64")
    replay_labels = np.asarray([
        np.linalg.norm(system.residual(state, parameter)) / math.sqrt(system.state_dimension)
        for state, parameter in zip(z, q)])
    if not np.allclose(replay_labels, label_residuals, rtol=0, atol=1e-12):
        raise ValueError("V60 labels fail physical replay")
    x = ((q[:16] - q_mean) / q_scale).astype(np.float32)
    torch.set_num_threads(4)
    for row in evaluation["rows"]:
        vector_path = (evaluation_root / row["activation"] / row["variant"] /
                       str(row["seed"]) / "predictions.npz")
        checkpoint = (training_root / row["activation"] / row["variant"] /
                      str(row["seed"]) / "checkpoint.pt")
        if (row["labels_sha256"] != sha(label_path) or
                row["prediction_vectors_sha256"] != sha(vector_path) or
                row["checkpoint_sha256"] != sha(checkpoint)):
            raise ValueError("V60 source hash mismatch")
        with np.load(vector_path, allow_pickle=False) as vectors:
            prediction = vectors["prediction_std"]
            physical = vectors["physical_prediction"]
            residuals = vectors["physical_residuals"]
        replay_residuals = np.asarray([
            np.linalg.norm(system.residual(state, parameter)) / math.sqrt(system.state_dimension)
            for state, parameter in zip(physical, q)])
        if not np.allclose(replay_residuals, residuals, rtol=0, atol=1e-10):
            raise ValueError("V60 residual vector mismatch")
        projector_index = row["seed"] + 1 if row["variant"] == "projector_random" else 0
        model = PaperFaithfulGANR(63, 63, projectors[projector_index],
                                  row["activation"], adapter_scale=0.1)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["state_dict"], strict=True)
        model = model.double().eval()
        with torch.no_grad():
            replay_prediction = model(torch.from_numpy(x).double()).numpy()
        if not np.allclose(replay_prediction, prediction[:16], rtol=0, atol=1e-10):
            raise ValueError("V60 checkpoint output replay mismatch")
    comparisons = {}
    for comparator in ("projector_random", "allocation_uniform"):
        pairs = [row for row in evaluation["paired"] if row["comparator"] == comparator]
        comparisons[comparator] = {
            "physical_residual_seed_wins": sum(row["control_minus_physical_residual"] > 0 for row in pairs),
            "physical_mse_seed_wins": sum(row["control_minus_physical_mse"] > 0 for row in pairs),
            "physical_residual_mean_cell_wins": sum(
                sum(row["control_minus_physical_residual"] for row in pairs
                    if row["activation"] == activation) > 0 for activation in ACTIVATIONS),
            "physical_mse_mean_cell_wins": sum(
                sum(row["control_minus_physical_mse"] for row in pairs
                    if row["activation"] == activation) > 0 for activation in ACTIVATIONS),
        }
    result = {
        "status": "PASS_LRKZ_V60_FIXED_EPOCH_54_CHECKPOINT_VECTOR_REPLAY",
        "models": 54, "settings": 6, "checkpoint_replays": 54,
        "comparisons": comparisons, "original_appendix_j_certified": False,
        "source_hashes": {
            "evaluation": sha(evaluation_root / "summary.json"),
            "labels": sha(label_path), "target_bank": sha(target_path),
            "checkpoint_root_launch": sha(training_root / "launch_summary.json"),
            "verification_code": sha(Path(__file__)),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

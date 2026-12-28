"""Strictly replay all nine warm-PM fine-tuning checkpoints for ABok Q3."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.baselines import MatchedActivation, MatchedReLU
from rebuttal.audit_abok_polish_plan import sha


PROTOCOL = "ABOK_Q3_LABEL_FT_V1"


def run(workspace: Path, root: Path, output: Path) -> dict:
    workspace, root, output = (path.resolve() for path in (workspace, root, output))
    torch.set_num_threads(1)
    summary_path = root / "rebuttal_runs" / PROTOCOL / "summary.json"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "PASS_ABOK_Q3_LABEL_FT_THREE_SYSTEM_NINE_SEED_REPLAY" or
            len(summary["records"]) != 9 or summary["test_used_for_selection"]):
        raise ValueError("ABok L-FT source matrix incomplete")
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    results = []
    for record in summary["records"]:
        system, seed = record["system"], record["seed"]
        dataset_path = release / "data_store/processed" / system / "dataset.npz"
        with np.load(dataset_path, allow_pickle=False) as dataset:
            test = dataset["test"].astype(int)
            x = ((dataset["q"][test] - dataset["q_mean"]) /
                 dataset["q_scale"]).astype(np.float32)
            y = ((dataset["z"][test] - dataset["z_mean"]) /
                 dataset["z_scale"]).astype(np.float32)
            q = dataset["q"][test]
            z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
            input_dim, output_dim = dataset["q"].shape[1], dataset["z"].shape[1]
        activation = "softplus" if system == "nonlinear_heat_fem" else "relu"
        model = (MatchedActivation(input_dim, output_dim, activation, ff_width=256)
                 if activation == "softplus" else
                 MatchedReLU(input_dim, output_dim, ff_width=256))
        folder = root / "rebuttal_runs" / PROTOCOL / system / "baseline_warm_nplus" / str(seed)
        checkpoint, vectors_path, metrics_path = (folder / name for name in
                                                 ("checkpoint.pt", "predictions_test.npz",
                                                  "metrics.json"))
        metrics = json.loads(metrics_path.read_text())
        if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                metrics["vectors_sha256"] != sha(vectors_path) or
                metrics["dataset_sha256"] != sha(dataset_path) or
                metrics["test_used_for_selection"]):
            raise ValueError(f"L-FT source hashes differ: {system}/{seed}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.double().eval()
        with torch.no_grad():
            predicted = np.concatenate([
                model(torch.as_tensor(x[start:start + 256],
                                      dtype=torch.float64)).numpy()
                for start in range(0, len(x), 256)])
        with np.load(vectors_path, allow_pickle=False) as vectors:
            saved = vectors["prediction_std"]
            physical_saved = vectors["physical_prediction"]
            if not np.array_equal(vectors["test_index"], test):
                raise ValueError(f"L-FT test indices differ: {system}/{seed}")
        if not np.allclose(predicted, saved, rtol=0, atol=1e-10):
            raise ValueError(f"L-FT checkpoint prediction differs: {system}/{seed}")
        mse = float(np.mean((predicted - y) ** 2))
        physical = predicted * z_scale + z_mean
        if system == "ieee118_acpf":
            with np.load(dataset_path, allow_pickle=False) as dataset:
                # The original IEEE dataset includes the fixed reference state.
                if "original_output_dimension" in dataset.files:
                    full = np.empty((len(test), int(dataset["original_output_dimension"])))
                    full[:, dataset["retained_output_indices"].astype(int)] = physical
                    full[:, dataset["removed_output_indices"].astype(int)] = (
                        dataset["fixed_output_values"])
                    physical = full
        if not np.allclose(physical, physical_saved, rtol=0, atol=1e-10):
            raise ValueError(f"L-FT physical prediction differs: {system}/{seed}")
        physics = make_system(system)
        residual = statistics.mean(float(np.linalg.norm(physics.residual(state, forcing)) /
                                         math.sqrt(physics.state_dimension))
                                   for state, forcing in zip(physical, q))
        if (not np.isclose(mse, metrics["standardized_test_mse"], rtol=1e-7,
                           atol=1e-12) or
                not np.isclose(residual, metrics["physical_residual_mean"],
                               rtol=1e-7, atol=1e-12)):
            raise ValueError(f"L-FT physical metrics differ: {system}/{seed}")
        results.append({"system": system, "seed": seed, "mse": mse,
                        "residual": residual,
                        "checkpoint_sha256": sha(checkpoint),
                        "prediction_sha256": hashlib.sha256(
                            np.ascontiguousarray(predicted).tobytes()).hexdigest()})
    if len(results) != 9:
        raise ValueError("L-FT strict replay count differs")
    result = {"status": "PASS_ABOK_Q3_LABEL_FT_NINE_STRICT_CHECKPOINT_REPLAYS",
              "rows": results, "test_used_for_selection": False,
              "source_sha256": {"summary": sha(summary_path),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.workspace, args.root, args.out)
    print(json.dumps({"status": result["status"], "rows": len(result["rows"])}))


if __name__ == "__main__":
    main()

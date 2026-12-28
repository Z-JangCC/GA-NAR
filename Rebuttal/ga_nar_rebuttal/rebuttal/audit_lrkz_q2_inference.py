"""Replay frozen V9 test predictions using only x, P, and checkpoint weights."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, sample_count: int) -> dict:
    config_path = root / "configs/g1_revised_exact_trace_supervision_v9.json"
    config = json.loads(config_path.read_text())
    dataset_path = root / config["dataset"]
    geometry_path = root / config["geometry_targets"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        train, val, test = (dataset[key].astype(int) for key in ("train", "val", "test"))
        q = dataset["q"]
        x = ((q[test[:sample_count]] - dataset["q_mean"]) /
             dataset["q_scale"]).astype(np.float32).astype(np.float64)
    with np.load(geometry_path, allow_pickle=False) as geometry:
        projector = geometry["projector"]
        center_ids = geometry["center_indices"].astype(int)
    if (len(np.intersect1d(center_ids, val)) or len(np.intersect1d(center_ids, test)) or
            not np.isin(center_ids, train).all()):
        raise ValueError("geometry targets cross train/validation/test boundary")
    signature = inspect.signature(PaperFaithfulGANR.forward)
    if "rho_target" in signature.parameters or "pi_target" in signature.parameters:
        raise ValueError("inference forward accepts an oracle target")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for variant in config["variants"]:
        for seed in config["seeds"]:
            folder = root / "rebuttal_runs/G1_REVISED_EXACT_TRACE_V9" / variant / str(seed)
            checkpoint_path = folder / "checkpoint.pt"
            vectors_path = folder / "predictions_test.npz"
            metrics_path = folder / "metrics.json"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                    metrics["source_hashes"]["prediction_vectors"] != sha(vectors_path) or
                    metrics["source_hashes"]["geometry_targets"] != sha(geometry_path) or
                    metrics["test_used_for_selection"] or metrics["paper_faithful_result"]):
                raise ValueError("checkpoint or prediction evidence changed")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = PaperFaithfulGANR(x.shape[1], 180, projector, "relu",
                                      adapter_scale=config["adapter_scale"])
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                replay, aux = model(torch.from_numpy(x), return_aux=True)
            replay = replay.numpy()
            with np.load(vectors_path, allow_pickle=False) as vectors:
                if not np.array_equal(vectors["test_index"][:sample_count], test[:sample_count]):
                    raise ValueError("saved test index order changed")
                saved = vectors["prediction_std"][:sample_count]
            difference = float(np.max(np.abs(replay - saved)))
            if not np.allclose(replay, saved, rtol=1e-10, atol=1e-10):
                raise ValueError(f"frozen inference replay differs for {variant}/{seed}: {difference}")
            if (not torch.all((aux["rho"] > 0) & (aux["rho"] < 1)) or
                    not torch.allclose(aux["pi"].sum(dim=-1), torch.ones(len(x), dtype=torch.float64), atol=1e-12)):
                raise ValueError("neural inference controls have invalid ranges")
            rows.append({"variant": variant, "seed": seed, "max_abs_prediction_diff": difference,
                         "rho_min": float(aux["rho"].min()), "rho_max": float(aux["rho"].max()),
                         "pi_dominant_min": float(aux["pi"][:, 0].min()),
                         "pi_dominant_max": float(aux["pi"][:, 0].max()),
                         "checkpoint_sha256": sha(checkpoint_path),
                         "saved_prediction_sha256": sha(vectors_path)})
    return {"status": "FROZEN_V9_NEURAL_INFERENCE_REPLAY_PASS_NOT_GATE_CERTIFICATE",
            "sample_count": sample_count, "jobs": len(rows), "train_only_geometry_centers": len(center_ids),
            "center_val_overlap": 0, "center_test_overlap": 0,
            "inference_inputs": ["standardized_q_test", "frozen_projector", "checkpoint_weights"],
            "rho_pi_source_at_inference": "controller heads predict rho and pi from test x and its projected branches",
            "solver_or_jvp_called_during_replay": False,
            "rho_pi_target_arrays_loaded_during_replay": False,
            "test_used_for_model_selection": False,
            "appendix_j_certified": False,
            "paper_faithful_performance_claim": False,
            "rows": rows,
            "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                              "geometry_targets_container": sha(geometry_path),
                              "model_code": sha(root / "rebuttal/model.py"),
                              "audit_code": sha(Path(__file__))},
            "scope": "This proves the available revised V9 checkpoints can be replayed without test-time rho/pi targets or a physical solver. It does not certify their training targets, the original legacy checkpoint path, or Appendix J."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=128)
    args = parser.parse_args()
    root = args.root.resolve()
    report = audit(root, args.sample_count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "sample_count", "jobs", "train_only_geometry_centers")}, indent=2))


if __name__ == "__main__":
    main()

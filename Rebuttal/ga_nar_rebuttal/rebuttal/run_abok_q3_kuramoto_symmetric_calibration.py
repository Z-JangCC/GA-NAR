"""Apply identical physics-calibration training to archived Kuramoto G and L."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.ablation import GenericAblation
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root: Path, workspace: Path, config_path: Path, out: Path,
        seed: int, arm: str, device: str) -> dict:
    root, workspace, config_path, out = (p.resolve() for p in
                                         (root, workspace, config_path, out))
    cfg = json.loads(config_path.read_text())
    if (cfg["protocol_id"] != "ABOK_Q3_KURAMOTO_SYMMETRIC_CALIBRATION_V1" or
            cfg["source_protocol_id"] != "ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2" or
            cfg["seeds"] != [0, 1, 2] or seed not in cfg["seeds"] or
            arm not in ("G", "L") or cfg["test_used_for_selection"] or
            cfg["eligible_for_original_q3_table"]):
        raise ValueError("Symmetric calibration protocol differs")
    torch.set_num_threads(1)
    torch.manual_seed(44000 + seed)
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    source_dir = (root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/kuramoto64" /
                  ("legacy_n" if arm == "G" else "capacity_warm_nplus") / str(seed))
    source_metrics = json.loads((source_dir / "metrics.json").read_text())
    source_checkpoint = source_dir / "checkpoint.pt"
    if (source_metrics["checkpoint_sha256"] != sha(source_checkpoint) or
            source_metrics["protocol"] != cfg["source_protocol_id"]):
        raise ValueError("Source checkpoint differs")
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    train, val, test = (raw[key].astype(int) for key in ("train", "val", "test"))
    if len(train) != 10000 or len(val) != 1000 or len(test) != 1000:
        raise ValueError("Original supervised split differs")
    if arm == "G":
        projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
        model = LayerwiseGANAR(x.shape[1], y.shape[1], projector,
                               activation="relu", gamma_init=-8.0,
                               anchor_features=False)
        model.anchor_only = True
    else:
        model = GenericAblation(x.shape[1], y.shape[1], np.eye(x.shape[1]),
                                "relu", mode="capacity", correction_width=1887)
        model.anchor_only = True
    model.load_state_dict(torch.load(source_checkpoint, map_location="cpu",
                                     weights_only=False)["state_dict"], strict=True)
    for parameter in model.anchor.parameters():
        parameter.requires_grad_(False)
    model.to(device).float()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=cfg["learning_rate"], weight_decay=1e-5)
    system = make_system("kuramoto64")
    adjacency = torch.as_tensor(system.A[:63], dtype=torch.float32, device=device)
    z_mean = torch.as_tensor(raw["z_mean"], dtype=torch.float32, device=device)
    z_scale = torch.as_tensor(raw["z_scale"], dtype=torch.float32, device=device)

    def residual(prediction: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        physical = prediction * z_scale + z_mean
        theta = torch.cat((physical, torch.zeros((len(physical), 1),
                          device=device, dtype=physical.dtype)), dim=1)
        return q - torch.sum(adjacency[None] * torch.sin(
            theta[:, :63, None] - theta[:, None, :]), dim=2)

    def evaluate(indices: np.ndarray) -> tuple[float, float, float]:
        model.eval()
        squared, norms, count = 0.0, 0.0, 0
        with torch.no_grad():
            for start in range(0, len(indices), 256):
                ids = indices[start:start + 256]
                xb = torch.as_tensor(x[ids], device=device)
                yb = torch.as_tensor(y[ids], device=device)
                qb = torch.as_tensor(raw["q"][ids], dtype=torch.float32, device=device)
                pred = model(xb)
                r = residual(pred, qb)
                squared += float((pred - yb).square().sum())
                norms += float(torch.linalg.vector_norm(r, dim=1).sum())
                count += len(ids)
        return (squared / (count * y.shape[1]),
                norms / (count * math.sqrt(system.state_dimension)),
                count)

    initial_mse, initial_residual, _ = evaluate(val)
    best = None
    best_state = None
    best_epoch = -1
    started = time.perf_counter()
    steps = 0
    for epoch in range(cfg["epoch_cap"]):
        model.train()
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(train)
        for start in range(0, len(order), cfg["batch_size"]):
            ids = order[start:start + cfg["batch_size"]]
            xb = torch.as_tensor(x[ids], device=device)
            yb = torch.as_tensor(y[ids], device=device)
            qb = torch.as_tensor(raw["q"][ids], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = (cfg["supervised_loss_weight"] * (pred - yb).square().mean() +
                    cfg["physical_loss_weight"] * residual(pred, qb).square().mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            steps += 1
        val_mse, val_residual, _ = evaluate(val)
        if (val_mse <= cfg["validation_mse_tolerance"] * initial_mse and
                (best is None or val_residual < best)):
            best = val_residual
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_epoch >= 0 and epoch - best_epoch >= cfg["patience"]:
            break
    if best_state is None:
        raise ValueError("No checkpoint satisfies validation MSE tolerance")
    model.load_state_dict(best_state)
    selected_mse, selected_residual, _ = evaluate(val)
    test_mse, test_residual, _ = evaluate(test)
    run_dir = out / arm / str(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    torch.save({"state_dict": best_state, "arm": arm, "seed": seed,
                "protocol_id": cfg["protocol_id"]}, checkpoint)
    result = {"status": "COMPLETE_EXPLORATORY_SYMMETRIC_CALIBRATION",
              "protocol_id": cfg["protocol_id"], "arm": arm, "seed": seed,
              "initial_val_mse": initial_mse,
              "initial_val_residual": initial_residual,
              "selected_val_mse": selected_mse,
              "selected_val_residual": selected_residual,
              "selected_epoch": best_epoch, "epochs_completed": epoch + 1,
              "extra_optimizer_steps": steps,
              "extra_train_sec": time.perf_counter() - started,
              "test_mse": test_mse, "test_residual": test_residual,
              "source_test_mse": source_metrics["standardized_test_mse"],
              "source_test_residual": source_metrics["physical_residual_mean"],
              "test_used_for_selection": False,
              "eligible_for_original_q3_table": False,
              "source_sha256": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "source_checkpoint": sha(source_checkpoint),
                                "checkpoint": sha(checkpoint),
                                "code": sha(Path(__file__))}}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "workspace", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=("G", "L"), required=True)
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.config, args.out,
                 args.seed, args.arm, args.device)
    print(json.dumps({k: result[k] for k in ("arm", "seed", "selected_epoch",
                                        "selected_val_residual", "test_mse", "test_residual")},
                     indent=2))


if __name__ == "__main__":
    main()

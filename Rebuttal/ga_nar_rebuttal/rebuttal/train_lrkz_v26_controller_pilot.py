"""Train only the active GANR rho/pi controller on expanded train geometry."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def heads(model: PaperFaithfulGANR, x: torch.Tensor):
    projector = model.projector.to(x)
    dominant = model.dominant_encoder(x @ projector.T)
    complement = model.complement_encoder(x @ (torch.eye(x.shape[1], device=x.device, dtype=x.dtype) - projector).T)
    hidden = model.controller(torch.cat((x, dominant, complement), dim=-1))
    return torch.sigmoid(model.rho_head(hidden)).squeeze(-1), torch.softmax(model.pi_head(hidden), dim=-1)


def hellinger(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return .5 * (torch.sqrt(pred.clamp_min(0)) -
                 torch.sqrt(target.clamp_min(0))).square().sum(dim=-1).mean()


def train(workspace: Path, root: Path, config_path: Path, output: Path,
          system: str, seed: int, device: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_V26_BALANCED_DESCRIPTOR_CONTROLLER_PILOT" or
            config["status"] != "LOCKED_BEFORE_V26_TARGET_RESULTS" or
            system not in config["systems"] or seed not in config["seeds"] or
            config["old_centers"] != 512 or config["new_centers"] != 2048 or
            config["epochs"] != 300 or config["batch_size"] != 128 or
            config["patience"] != 50 or config["learning_rate"] != .001 or
            config["weight_decay"] != .0001 or
            config["external_test_used_for_training_or_selection"] or
            config["prediction_backbone_trained"] or config["appendix_j_certified"]):
        raise ValueError("V26 controller protocol changed")
    if not device.startswith("cuda:") or not torch.cuda.is_available():
        raise ValueError("V26 controller pilot requires CUDA")
    folder = output / system / str(seed)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"V26 controller run exists: {folder}")
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store"
    dataset_path = release / "processed" / system / "dataset.npz"
    old_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
    new_path = root / "rebuttal_runs/LRKZ_GEOMETRY_EXPANSION_V26" / system / "targets.npz"
    new_summary_path = new_path.with_name("summary.json")
    new_summary = json.loads(new_summary_path.read_text())
    if (new_summary["status"] != "LRKZ_V26_EXPANDED_TRAIN_ONLY_EXACT_TRACE_TARGETS" or
            new_summary["source_hashes"]["new_target"] != sha(new_path) or
            new_summary["test_data_used"]):
        raise ValueError("V26 expanded target bank not verified")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        train_ids, val_ids, test_ids = (dataset[key].astype(int) for key in ("train", "val", "test"))
        output_dim = dataset["z"].shape[1]
    with np.load(old_path, allow_pickle=False) as old, np.load(new_path, allow_pickle=False) as new:
        old_centers, old_rho, old_pi = old["centers"], old["rho"], old["pi"][0]
        new_centers, new_rho, new_pi = new["centers"], new["rho"], new["pi"]
        projector = old["projectors"][0]
        if not np.array_equal(projector, new["projector"]):
            raise ValueError("expanded bank changed physical projector")
        if (not np.isin(new["center_indices"], train_ids).all() or
                np.intersect1d(new["center_indices"], val_ids).size or
                np.intersect1d(new["center_indices"], test_ids).size):
            raise ValueError("expanded geometry includes non-train IDs")
    center_train = np.concatenate((old_centers, new_centers[:1792]))
    rho_train = np.concatenate((old_rho, new_rho[:1792]))
    pi_train = np.concatenate((old_pi, new_pi[:1792]))
    center_val, rho_val, pi_val = new_centers[1792:], new_rho[1792:], new_pi[1792:]
    if len(center_train) != 2304 or len(center_val) != 256:
        raise ValueError("V26 geometry train/validation counts changed")
    x_train = ((center_train - q_mean) / q_scale).astype(np.float32)
    x_val = ((center_val - q_mean) / q_scale).astype(np.float32)
    rho_baseline = float(np.mean((rho_train.mean() - rho_train) ** 2))
    pi_mean = pi_train.mean(axis=0)
    pi_baseline = float(.5 * np.mean(np.sum((np.sqrt(pi_train) - np.sqrt(pi_mean)) ** 2, axis=1)))
    if rho_baseline <= 0 or pi_baseline <= 0:
        raise ValueError("geometry targets have no train-side variation")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = PaperFaithfulGANR(x_train.shape[1], output_dim, projector,
                              config["activation"], adapter_scale=config["adapter_scale"]).to(device)
    parameters = list(model.dominant_encoder.parameters()) + list(model.complement_encoder.parameters()) + list(model.controller.parameters()) + list(model.rho_head.parameters()) + list(model.pi_head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"], weight_decay=config["weight_decay"])
    x_tensor = torch.as_tensor(x_train, device=device)
    rho_tensor = torch.as_tensor(rho_train, dtype=torch.float32, device=device)
    pi_tensor = torch.as_tensor(pi_train, dtype=torch.float32, device=device)
    xv = torch.as_tensor(x_val, device=device)
    rv = torch.as_tensor(rho_val, dtype=torch.float32, device=device)
    pv = torch.as_tensor(pi_val, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    start_time = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(x_train))
        model.train()
        for start in range(0, len(order), config["batch_size"]):
            index = order[start:start + config["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            predicted_rho, predicted_pi = heads(model, x_tensor[index])
            loss = ((predicted_rho - rho_tensor[index]).square().mean() / rho_baseline +
                    hellinger(predicted_pi, pi_tensor[index]) / pi_baseline)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            predicted_rho, predicted_pi = heads(model, xv)
            val_loss = float(((predicted_rho - rv).square().mean() / rho_baseline +
                              hellinger(predicted_pi, pv) / pi_baseline).cpu())
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
    model.load_state_dict(best_state, strict=True)
    model = model.double().eval()
    with torch.no_grad():
        predicted_rho, predicted_pi = heads(model, torch.from_numpy(x_val).double().to(device))
    predicted_rho = predicted_rho.cpu().numpy()
    predicted_pi = predicted_pi.cpu().numpy()
    val_rho_mse = float(np.mean((predicted_rho - rho_val) ** 2))
    val_pi_hellinger = float(.5 * np.mean(np.sum((np.sqrt(predicted_pi) - np.sqrt(pi_val)) ** 2, axis=1)))
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system, "seed": seed,
                "protocol_id": config["protocol_id"]}, checkpoint)
    report = {"status": "LRKZ_V26_CONTROLLER_TRAIN_VALIDATION_ONLY",
              "system": system, "seed": seed,
              "geometry_train_count": len(x_train), "geometry_val_count": len(x_val),
              "best_epoch": best_epoch, "best_val_balanced_loss": best_val,
              "geometry_val_rho_mse": val_rho_mse,
              "geometry_val_rho_constant_baseline_mse": float(np.mean((rho_train.mean() - rho_val) ** 2)),
              "geometry_val_pi_hellinger": val_pi_hellinger,
              "geometry_val_pi_constant_baseline_hellinger": float(.5 * np.mean(np.sum((np.sqrt(pi_mean) - np.sqrt(pi_val)) ** 2, axis=1))),
              "training_wall_sec": time.perf_counter() - start_time,
              "external_test_used_for_training_or_selection": False,
              "prediction_backbone_trained": False,
              "appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "old_targets": sha(old_path), "new_targets": sha(new_path),
                                "checkpoint": sha(checkpoint), "code": sha(Path(__file__))},
              "claim_boundary": "Geometry-controller-only train/validation pilot on expanded physical labels. This is not end-to-end GANR performance and has not been evaluated on any external test inputs."}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = train(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                   args.out.resolve(), args.system, args.seed, args.device)
    print(json.dumps({key: result[key] for key in ("status", "system", "seed",
                      "best_val_balanced_loss", "geometry_val_rho_mse",
                      "geometry_val_pi_hellinger")}, indent=2))


if __name__ == "__main__":
    main()

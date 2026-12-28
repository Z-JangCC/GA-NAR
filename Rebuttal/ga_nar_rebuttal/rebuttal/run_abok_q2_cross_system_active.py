"""Train active layer-wise IEEE/Kuramoto center-bank replays at original budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.baselines import MatchedReLU
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_abok_q2_heat_paperfaithful_layerwise import copy_backbone


PROTOCOL = "ABOK_Q2_CROSS_SYSTEM_ACTIVE_V1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_paths(workspace: Path, root: Path, config: dict, system: str,
                 bank: int, seed: int) -> tuple[Path, Path, Path]:
    release = workspace / config["source_release"]
    dataset_path = release / "data_store/processed" / system / "dataset.npz"
    target_dir = root / config["target_roots"][system] / str(bank)
    target_path = target_dir / "targets.npz"
    manifest = json.loads((target_dir / "manifest.json").read_text())
    if (manifest["source_sha256"]["targets"] != sha(target_path) or
            manifest["bank_seed"] != bank or
            manifest["centers"] != config["geometry_centers"][system] or
            manifest["response_directions_per_center"] != 8 or
            manifest["allocation_directions_per_center"] != 8 or
            manifest["hutchinson_probes_per_center"] != 8 or
            not manifest["train_only"]):
        raise ValueError(f"Original-budget target manifest differs: {system}/{bank}")
    pm_path = (release / "ganar_lw_independent/results" / system /
               "pm_relu" / str(seed) / "checkpoint.pt")
    return dataset_path, target_path, pm_path


def train_one(workspace: Path, root: Path, config_path: Path, out: Path,
              system: str, bank: int, seed: int, device: str) -> dict:
    torch.set_num_threads(1)
    config = json.loads(config_path.read_text())
    dataset_path, target_path, pm_path = source_paths(workspace, root, config, system, bank, seed)
    run_dir = out / "runs" / system / str(bank) / str(seed)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(run_dir)
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    with np.load(target_path, allow_pickle=False) as target:
        centers = target["centers"]
        indices = target["center_indices"].astype(int)
        rho, pi, projector = target["rho"], target["pi"], target["projector"]
    if (len(indices) != config["geometry_centers"][system] or
            not np.isin(indices, train).all() or np.intersect1d(indices, val).size or
            np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices]) or
            rho.shape != (len(indices),) or pi.shape != (len(indices), 2) or
            not np.isfinite(rho).all() or not np.isfinite(pi).all()):
        raise ValueError(f"Targets violate fixed train-only split: {system}/{bank}")
    x = ((q - q_mean) / q_scale).astype(np.float32)
    y = ((z - z_mean) / z_scale).astype(np.float32)
    torch.manual_seed(20261109 + seed)
    np.random.seed(20261109 + seed)
    model = PaperFaithfulGANR(x.shape[1], y.shape[1], projector, "relu",
                              hidden_dim=config["hidden_dim"], ff_width=config["ff_width"],
                              layers=config["layers"], adapter_scale=config["adapter_scale"],
                              highway_seed=20261109 + seed,
                              learnable_layer_scale=config["learnable_layer_scale"]).float()
    pm = MatchedReLU(x.shape[1], y.shape[1], ff_width=config["ff_width"])
    pm.load_state_dict(torch.load(pm_path, map_location="cpu", weights_only=False)["state_dict"],
                       strict=True)
    copy_backbone(model, pm)
    if config["freeze_warm_backbone"]:
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
    model.to(torch.device(device))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=config["learning_rate"], weight_decay=config["weight_decay"])
    x_val = torch.as_tensor(x[val], device=device)
    y_val = torch.as_tensor(y[val], device=device)
    x_center = torch.as_tensor(x[indices], device=device)
    rho_target = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_target = torch.as_tensor(pi, dtype=torch.float32, device=device)
    best, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    for epoch in range(config["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(indices))
        model.train()
        for step, start in enumerate(range(0, len(order), config["batch_size"])):
            ids = train[order[start:start + config["batch_size"]]]
            begin = (step * config["geometry_batch_size"]) % len(center_order)
            gids = np.resize(center_order[begin:begin + config["geometry_batch_size"]],
                             config["geometry_batch_size"])
            xb = torch.as_tensor(x[ids], device=device)
            yb = torch.as_tensor(y[ids], device=device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            _, aux = model(x_center[gids], return_aux=True)
            mse = (pred - yb).square().mean()
            rho_loss = (aux["rho"] - rho_target[gids]).square().mean()
            pi_loss = .5 * (torch.sqrt(aux["pi"].clamp_min(0)) -
                            torch.sqrt(pi_target[gids].clamp_min(0))).square().sum(dim=-1).mean()
            loss = mse + config["rho_loss_weight"] * rho_loss + config["pi_loss_weight"] * pi_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {system}/{bank}/{seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_mse = float((model(x_val) - y_val).square().mean().cpu())
        if val_mse < best:
            best, best_epoch = val_mse, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
    if best_state is None:
        raise ValueError("No validation-selected checkpoint")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system, "bank_seed": bank,
                "train_seed": seed, "protocol_id": PROTOCOL}, checkpoint_path)
    metrics = {"status": PROTOCOL, "system": system, "bank_seed": bank,
               "train_seed": seed, "best_epoch": best_epoch, "best_validation_mse": best,
               "epochs_completed": epoch + 1, "training_wall_sec": time.perf_counter() - started,
               "train_count": len(train), "validation_count": len(val),
               "geometry_target_count": len(indices),
               "active_layerwise_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
               "test_used_for_selection": False, "paper_faithful_result": False,
               "geometry_gate_certified": False,
               "source_sha256": {"config": sha(config_path), "dataset": sha(dataset_path),
                                 "target": sha(target_path), "pm_checkpoint": sha(pm_path),
                                 "checkpoint": sha(checkpoint_path), "code": sha(Path(__file__))},
               "claim_boundary": config["scope"]}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return {"system": system, "bank_seed": bank, "train_seed": seed,
            "best_epoch": best_epoch, "best_validation_mse": best,
            "metrics_sha256": sha(run_dir / "metrics.json")}


def launch(workspace: Path, root: Path, config_path: Path, out: Path,
           devices: list[str], execute: bool) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != PROTOCOL or
            config["systems"] != ["ieee118_acpf", "kuramoto64"] or
            config["bank_seeds"] != [101, 202, 303] or config["train_seeds"] != [0, 1, 2] or
            config["epochs"] != 200 or config["physics_weight"] != 0 or
            config["test_used_for_selection"] or config["paper_faithful_result"] or
            config["geometry_gate_certified"]):
        raise ValueError("Cross-system active Q2 lock differs")
    jobs = [(system, bank, seed) for system in config["systems"]
            for bank in config["bank_seeds"] for seed in config["train_seeds"]]
    for system, bank, seed in jobs:
        source_paths(workspace, root, config, system, bank, seed)
    if not execute:
        return {"status": "DRY_RUN", "jobs": len(jobs), "devices": devices}

    def run_on_device(device: str, assigned: list[tuple[str, int, int]]) -> list[dict]:
        rows = []
        env = os.environ.copy()
        release = workspace / config["source_release"]
        env["PYTHONPATH"] = os.pathsep.join((str(workspace), str(root), str(release)))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            env[key] = "1"
        for system, bank, seed in assigned:
            run_dir = out / "runs" / system / str(bank) / str(seed)
            metrics_path = run_dir / "metrics.json"
            if metrics_path.is_file():
                metrics = json.loads(metrics_path.read_text())
                if (metrics["source_sha256"]["config"] != sha(config_path) or
                        metrics["source_sha256"]["code"] != sha(Path(__file__))):
                    raise ValueError(f"Existing active Q2 run differs: {system}/{bank}/{seed}")
                row = {"system": system, "bank_seed": bank, "train_seed": seed,
                       "status": "REUSED", "metrics_sha256": sha(metrics_path)}
            else:
                command = [sys.executable, str(Path(__file__)), "--workspace", str(workspace),
                           "--config", str(config_path), "--out", str(out),
                           "--system", system, "--bank", str(bank), "--seed", str(seed),
                           "--device", device, "--one"]
                result = subprocess.run(command, cwd=workspace, env=env,
                                        text=True, capture_output=True)
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "launcher.log").write_text(result.stdout + "\n" + result.stderr)
                row = {"system": system, "bank_seed": bank, "train_seed": seed,
                       "status": "COMPLETE" if result.returncode == 0 and metrics_path.is_file() else "FAILED",
                       "returncode": result.returncode, "log": str(run_dir / "launcher.log")}
                if metrics_path.is_file():
                    row["metrics_sha256"] = sha(metrics_path)
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(run_on_device, device, jobs[i::len(devices)])
                   for i, device in enumerate(devices)]
        results = [row for future in as_completed(futures) for row in future.result()]
    results.sort(key=lambda row: (row["system"], row["bank_seed"], row["train_seed"]))
    failures = [row for row in results if row["status"] == "FAILED"]
    summary = {"status": "COMPLETE" if not failures else "PARTIAL_FAILURE",
               "protocol_id": PROTOCOL, "jobs": len(jobs), "results": results,
               "failures": failures, "test_used_for_selection": False,
               "source_sha256": {"config": sha(config_path), "code": sha(Path(__file__))}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system")
    parser.add_argument("--bank", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--devices", default="cuda:1,cuda:5,cuda:6,cuda:7")
    parser.add_argument("--one", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    if args.one:
        config = json.loads(config_path.read_text())
        if (args.system not in config["systems"] or args.bank not in config["bank_seeds"] or
                args.seed not in config["train_seeds"]):
            raise ValueError("Job outside locked Q2 matrix")
        print(json.dumps(train_one(workspace, root, config_path, out,
                                   args.system, args.bank, args.seed, args.device), indent=2))
    else:
        print(json.dumps(launch(workspace, root, config_path, out,
                                args.devices.split(","), args.execute), indent=2))


if __name__ == "__main__":
    main()

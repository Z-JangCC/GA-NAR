"""Run the first explicitly exploratory E03 representative batch.

This command is authorized as a gate-failed exploratory run. It never writes
to historical releases and every artifact is labeled as unsuitable for a
paper-faithful claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR, supervised_loss


SYSTEMS = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
           ("nonlinear_heat_fem", "softplus"))
VARIANTS = ("physics_true", "projector_random", "allocation_uniform")
SEEDS = (0, 1, 2)
EXPERIMENT = "E03_EXPLORATORY_REPRESENTATIVE"
GATE_STATUS = "EXPLORATORY_GATE_FAILED_NOT_PAPER_CLAIM"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def random_projector(projector: np.ndarray, seed: int) -> np.ndarray:
    rank = int(round(float(np.trace(projector))))
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=projector.shape)
    q, _ = np.linalg.qr(basis)
    return q[:, :rank] @ q[:, :rank].T


def load_assets(workspace: Path, system: str):
    rebuttal = workspace / "Rebuttal/ga_nar_rebuttal"
    if system == "ieee118_acpf":
        dataset = rebuttal / "data_store/processed/ieee118_acpf_v2/dataset.npz"
        geometry = rebuttal / "data_store/geometry/ieee118_acpf_v2/geometry.json"
    else:
        release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
        dataset = release / "data_store/processed" / system / "dataset.npz"
        geometry = release / "data_store/geometry" / system / "geometry.json"
    with np.load(dataset, allow_pickle=False) as data:
        train, val, test = (data[name].astype(int) for name in ("train", "val", "test"))
        q = data["q"]
        z = data["z"]
        x_mean, x_scale = data["q_mean"], data["q_scale"]
        y_mean, y_scale = data["z_mean"], data["z_scale"]
    meta = json.loads(geometry.read_text())
    projector = np.asarray(meta["projector"], dtype=np.float64)
    return {"dataset": dataset, "geometry": geometry, "train": train, "val": val,
            "test": test, "q": q, "z": z, "x_mean": x_mean, "x_scale": x_scale,
            "y_mean": y_mean, "y_scale": y_scale, "projector": projector,
            "geometry_status": meta.get("status", meta.get("GRG_status", "UNKNOWN")),
            "geometry_gate_certified": bool(meta.get("geometry_gate_certified", False))}


def train_one(workspace: Path, out_root: Path, system: str, activation: str,
              variant: str, seed: int, epochs: int, batch_size: int, device: str,
              projector_override: np.ndarray | None = None,
              experiment_id: str = EXPERIMENT,
              gate_status: str = GATE_STATUS,
              run_relative: Path | None = None,
              adapter_scale: float = 0.1) -> dict:
    assets = load_assets(workspace, system)
    train, val, test = assets["train"], assets["val"], assets["test"]
    x_all = ((assets["q"] - assets["x_mean"]) / assets["x_scale"]).astype(np.float32)
    y_all = ((assets["z"] - assets["y_mean"]) / assets["y_scale"]).astype(np.float32)
    projector = (assets["projector"] if projector_override is None else projector_override)
    if projector_override is None and variant == "projector_random":
        projector = random_projector(assets["projector"], seed + 20261107)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    model = PaperFaithfulGANR(x_all.shape[1], y_all.shape[1], projector,
                              activation, adapter_scale=adapter_scale).float().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    x_train, y_train = torch.from_numpy(x_all[train]), torch.from_numpy(y_all[train])
    x_val, y_val = torch.from_numpy(x_all[val]).to(device), torch.from_numpy(y_all[val]).to(device)
    best_val, best_epoch, best_state = float("inf"), -1, None
    history = []
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train))
        losses = []
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            xb, yb = x_train[ids].to(device), y_train[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            controls = None
            if variant == "allocation_uniform":
                controls = {"beta": torch.full((len(ids), 4), 0.25,
                                                 dtype=xb.dtype, device=device)}
            prediction, aux = model(xb, return_aux=True, controls=controls)
            loss, _ = supervised_loss(prediction, yb, aux)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite exploratory loss {system}/{variant}/{seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_loss = float(torch.mean((model(x_val) - y_val) ** 2).cpu())
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_loss": val_loss})
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= 50:
            break
    if best_state is None:
        raise RuntimeError("exploratory training produced no checkpoint")
    model.load_state_dict(best_state, strict=True)
    model = model.double().eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(x_all[test]).to(device=device, dtype=torch.float64)).cpu().numpy()
    target = y_all[test]
    mse = float(np.mean((prediction - target) ** 2))
    physical_prediction = prediction * assets["y_scale"] + assets["y_mean"]
    physical_target = assets["z"][test]
    run_dir = (out_root / experiment_id / run_relative if run_relative is not None else
               out_root / experiment_id / system / activation / variant / str(seed))
    run_dir.mkdir(parents=True, exist_ok=True)
    vectors = run_dir / "predictions_test.npz"
    np.savez_compressed(vectors, test_index=test, prediction_std=prediction,
                        physical_prediction=physical_prediction,
                        physical_target=physical_target)
    checkpoint = run_dir / "checkpoint.pt"
    torch.save({"state_dict": model.state_dict(), "system": system,
                "activation": activation, "variant": variant, "seed": seed,
                "status": gate_status}, checkpoint)
    model_code = Path(__file__).with_name("model.py")
    metrics = {
        "experiment_id": experiment_id, "protocol_id": "REBUTTAL_EXPLORATORY_PREDICTION_ONLY",
        "implementation_id": "rebuttal_eq9_14_structural_candidate_v1",
        "gate_status": gate_status, "scientific_performance_result": False,
        "system": system, "activation": activation, "variant": variant, "seed": seed,
        "epochs_requested": epochs, "epochs_completed": len(history),
        "best_epoch": best_epoch, "best_val_loss": best_val,
        "training_wall_sec": time.perf_counter() - started,
        "batch_size": batch_size, "learning_rate": 1e-3, "weight_decay": 1e-5,
        "train_count": len(train), "val_count": len(val), "test_count": len(test),
        "test_used_for_selection": False, "rho_pi_supervision_used": False,
        "geometry_gate_certified": assets["geometry_gate_certified"],
        "geometry_status": assets["geometry_status"],
        "dataset_sha256": sha(assets["dataset"]), "geometry_sha256": sha(assets["geometry"]),
        "projector_sha256": array_sha(projector), "model_code_sha256": sha(model_code),
        "prediction_sha256": array_sha(prediction), "test_ids_sha256": array_sha(test),
        "standardized_test_mse": mse, "history": history,
        "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (run_dir / "artifact_manifest.json").write_text(json.dumps({
        "dataset_sha256": metrics["dataset_sha256"], "geometry_sha256": metrics["geometry_sha256"],
        "projector_sha256": metrics["projector_sha256"], "model_code_sha256": metrics["model_code_sha256"],
        "checkpoint_sha256": metrics["checkpoint_sha256"], "vectors_sha256": metrics["vectors_sha256"],
        "status": gate_status,
    }, indent=2) + "\n")
    print(f"{system}/{variant}/{seed}: mse={mse:.6g}, best_epoch={best_epoch}, gate={gate_status}", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--single-system")
    parser.add_argument("--single-activation")
    parser.add_argument("--single-variant")
    parser.add_argument("--single-seed", type=int)
    parser.add_argument("--adapter-scale", type=float, default=0.1)
    parser.add_argument("--experiment-id", default=EXPERIMENT)
    args = parser.parse_args()
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("exploratory E03 batch requested CUDA but CUDA is unavailable")
    if args.single_system is not None:
        if not all(value is not None for value in
                   (args.single_activation, args.single_variant, args.single_seed)):
            raise ValueError("single mode requires system, activation, variant and seed")
        jobs = [(args.single_system, args.single_activation, args.single_variant,
                 args.single_seed)]
    else:
        jobs = [(system, activation, variant, int(seed))
                for system, activation in SYSTEMS for variant in VARIANTS
                for seed in (int(item) for item in args.seeds.split(","))]
    args.out.mkdir(parents=True, exist_ok=True)
    results = [train_one(args.workspace.resolve(), args.out.resolve(), system, activation,
                          variant, seed, args.epochs, args.batch_size, args.device,
                          experiment_id=args.experiment_id, adapter_scale=args.adapter_scale)
               for system, activation, variant, seed in jobs]
    summary = {"status": GATE_STATUS, "experiment_id": args.experiment_id,
               "jobs": len(results), "systems": len(SYSTEMS),
               "variants": list(VARIANTS), "seeds": [int(item) for item in args.seeds.split(",")],
               "test_used_for_selection": False, "rho_pi_supervision_used": False,
               "scientific_performance_result": False,
               "metrics_sha256": hashlib.sha256("".join(
                   json.dumps(result, sort_keys=True) for result in results).encode()).hexdigest()}
    summary_path = args.out.resolve() / args.experiment_id / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

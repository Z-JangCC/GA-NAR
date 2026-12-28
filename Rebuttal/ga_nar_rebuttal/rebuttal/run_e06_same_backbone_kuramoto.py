"""Same-backbone Kuramoto DeepONet plug-in experiment, paired over seeds."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.operator_backbone_ganar_kuramoto import PairedDeepONetWithGANR
from rebuttal.run_e06_deeponet_h7 import PairedDeepONet
from rebuttal.run_e06_same_backbone import ROOT, SOURCE, array_sha, sha


SYSTEM = "kuramoto64"
SEEDS = (0, 1, 2)
VARIANTS = ("physics", "generic")
STATUS = "E06_KURAMOTO_SAME_BACKBONE_TRAINED_HOLDOUT_UNREAD"


def sources(seed: int) -> dict[str, Path]:
    return {"dataset": SOURCE / "data_store/processed/kuramoto64/dataset.npz",
            "geometry": SOURCE / "data_store/geometry/kuramoto64/geometry.npz",
            "geometry_meta": SOURCE / "data_store/geometry/kuramoto64/geometry.json",
            "backbone": ROOT / "rebuttal_runs/E06_DEEPONET_H7_V2/kuramoto64/deeponet" / str(seed) / "checkpoint.pt"}


def arrays():
    with np.load(sources(0)["dataset"], allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    with np.load(sources(0)["geometry"], allow_pickle=False) as geometry:
        centers = geometry["centers"]
    meta = json.loads(sources(0)["geometry_meta"].read_text())
    rho = np.asarray(meta["rho"])
    pi = np.asarray(meta["allocation"])
    projector = np.asarray(meta["projector"])
    train_hashes = {array_sha(row) for row in raw["q"][raw["train"].astype(int)]}
    if any(array_sha(row) not in train_hashes for row in centers):
        raise ValueError("Kuramoto geometry centers are not train-only")
    return raw, centers, rho, pi, projector


def random_projector(physical: np.ndarray, seed: int):
    rank = round(float(np.trace(physical)))
    d = len(physical)
    basis, _ = np.linalg.qr(np.random.default_rng(2026110830 + seed).normal(size=(d, d)))
    return basis[:, :rank] @ basis[:, :rank].T


def permutation(seed: int, count: int):
    return np.random.default_rng(2026110840 + seed).permutation(count)


def model(seed: int, projector: np.ndarray):
    manifest = json.loads((ROOT / "configs/e06_deeponet_h7_locked_v2.json").read_text())
    job, = (row for row in manifest["jobs"]
            if row["system"] == SYSTEM and row["seed"] == seed)
    torch.manual_seed(2026110850 + seed)
    base = PairedDeepONet(63, 63, "relu", job["width"], job["rank"])
    payload = torch.load(sources(seed)["backbone"], map_location="cpu", weights_only=False)
    base.load_state_dict(payload["state_dict"], strict=True)
    return PairedDeepONetWithGANR(base, projector)


def prepare(path: Path):
    if path.exists():
        raise FileExistsError(path)
    raw, centers, _, _, projector = arrays()
    jobs = []
    for seed in SEEDS:
        physical, generic = model(seed, projector), model(seed, random_projector(projector, seed))
        count = sum(p.numel() for p in physical.parameters() if p.requires_grad)
        if count != sum(p.numel() for p in generic.parameters() if p.requires_grad):
            raise ValueError("unequal adapter capacity")
        if not all(torch.equal(a, b) for a, b in
                   zip(physical.modulator.parameters(), generic.modulator.parameters())):
            raise ValueError("paired adapter initialization differs")
        x = torch.as_tensor(((raw["q"][raw["val"][:2]] - raw["q_mean"])
                             / raw["q_scale"]), dtype=torch.float32)
        with torch.no_grad():
            if not torch.allclose(physical(x), physical.backbone(x), atol=1e-6, rtol=0):
                raise ValueError("physical adapter lacks exact backbone identity")
            if not torch.allclose(generic(x), generic.backbone(x), atol=1e-6, rtol=0):
                raise ValueError("generic adapter lacks exact backbone identity")
        jobs.append({"seed": seed, "adapter_parameters": count,
                     "sources": {name: sha(file) for name, file in sources(seed).items()},
                     "physical_projector_sha256": array_sha(projector),
                     "generic_projector_sha256": array_sha(random_projector(projector, seed)),
                     "target_permutation_sha256": array_sha(permutation(seed, len(centers)))})
    report = {"status": "LOCKED_KURAMOTO_SAME_BACKBONE_EXPLORATORY",
              "jobs": jobs, "seeds": list(SEEDS), "variants": list(VARIANTS),
              "epochs": 400, "batch_size": 256, "geometry_batch_size": 64,
              "patience": 50, "learning_rate": .001, "weight_decay": 1e-5,
              "lambda_rho": .01, "lambda_pi": .0001,
              "physics_loss_weight": 0.0,
              "validation_selection": "standardized MSE including original epoch-0 function",
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "runner_sha256": sha(Path(__file__)),
              "wrapper_sha256": sha(Path(__file__).with_name("operator_backbone_ganar_kuramoto.py")),
              "claim_boundary": "Same frozen Kuramoto DeepONet backbone and equal-capacity plug-in adapters. Archived geometry gate unresolved."}
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def train(manifest_path: Path, output: Path, seed: int, variant: str, device: str):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("deterministic CuBLAS workspace is required")
    manifest = json.loads(manifest_path.read_text())
    if (seed not in SEEDS or variant not in VARIANTS or
            manifest["runner_sha256"] != sha(Path(__file__)) or
            manifest["wrapper_sha256"] != sha(Path(__file__).with_name("operator_backbone_ganar_kuramoto.py"))):
        raise ValueError("Kuramoto job differs from locked protocol")
    job, = (row for row in manifest["jobs"] if row["seed"] == seed)
    if any(job["sources"][name] != sha(file) for name, file in sources(seed).items()):
        raise ValueError("source asset changed")
    folder = output / variant / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, centers, rho, pi, projector = arrays()
    random_p = random_projector(projector, seed)
    order = permutation(seed, len(centers))
    if (job["generic_projector_sha256"] != array_sha(random_p) or
            job["target_permutation_sha256"] != array_sha(order)):
        raise ValueError("generic random sources changed")
    chosen = projector if variant == "physics" else random_p
    rho = rho if variant == "physics" else rho[order]
    pi = pi if variant == "physics" else pi[order]
    torch.manual_seed(2026110850 + seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    network = model(seed, chosen).to(device).float()
    optimizer = torch.optim.AdamW(network.modulator.parameters(), lr=manifest["learning_rate"],
                                  weight_decay=manifest["weight_decay"])
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    xc = torch.as_tensor(((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float32), device=device)
    rho_t = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_t = torch.as_tensor(pi, dtype=torch.float32, device=device)
    val = raw["val"].astype(int)
    xv = torch.as_tensor(x[val], device=device)
    yv = torch.as_tensor(y[val], device=device)
    def val_mse():
        network.eval()
        with torch.no_grad():
            return float(np.mean([((network(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                  for i in range(0, len(xv), 256)]))
    best = val_mse()
    best_epoch = -1
    best_state = {name: value.detach().cpu().clone() for name, value in network.state_dict().items()}
    started = time.perf_counter()
    train_ids = raw["train"].astype(int)
    for epoch in range(manifest["epochs"]):
        order_ids = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train_ids))
        geo_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(centers))
        network.train()
        for step, begin in enumerate(range(0, len(train_ids), manifest["batch_size"])):
            ids = train_ids[order_ids[begin:begin+manifest["batch_size"]]]
            gids = geo_order[(np.arange(manifest["geometry_batch_size"])
                              + step * manifest["geometry_batch_size"]) % len(centers)]
            xb = torch.as_tensor(x[ids], device=device)
            yb = torch.as_tensor(y[ids], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = network(xb)
            _, aux = network(xc[gids], return_aux=True)
            loss = ((prediction - yb).square().mean()
                    + manifest["lambda_rho"] * (aux["rho"] - rho_t[gids]).square().mean()
                    + manifest["lambda_pi"] * .5 * (aux["pi"].clamp_min(0).sqrt()
                        - pi_t[gids].clamp_min(0).sqrt()).square().sum(dim=-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite Kuramoto adapter loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.modulator.parameters(), 1.0)
            optimizer.step()
        current = val_mse()
        if current < best:
            best = current
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone()
                          for name, value in network.state_dict().items()}
        elif epoch - best_epoch >= manifest["patience"]:
            break
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "seed": seed, "variant": variant,
                "status": STATUS}, checkpoint)
    report = {"status": STATUS, "seed": seed, "variant": variant,
              "best_validation_mse": best, "best_epoch": best_epoch,
              "epochs_completed": epoch + 1,
              "training_wall_sec": time.perf_counter() - started,
              "adapter_parameters": job["adapter_parameters"],
              "backbone_checkpoint_sha256": job["sources"]["backbone"],
              "checkpoint_sha256": sha(checkpoint),
              "manifest_sha256": sha(manifest_path),
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_result": False,
              "claim_boundary": manifest["claim_boundary"]}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["jobs"])}))
    else:
        if args.out is None or args.variant is None or args.seed is None:
            parser.error("--out, --variant, --seed are required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.seed,
                       args.variant, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "seed", "variant", "best_validation_mse",
                           "best_epoch", "epochs_completed")}, indent=2))


if __name__ == "__main__":
    main()

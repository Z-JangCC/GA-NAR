"""Paired plug-in experiment: original operator vs physical/generic GANR.

This experiment freezes a seed-matched pretrained operator. The two adapters
have identical topology, trainable count, auxiliary-loss weights and training
budget. Only their projector and center-to-target correspondence differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.operator_backbone_ganar import DeepONetWithGANR, HeatFNOWithGANR
from rebuttal.run_e06_fno_h7 import PairedHeatFNO
from rebuttal.run_e06_v10_discrete_deeponet import DiscreteDeepONet


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parents[1] / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE"
SYSTEMS = {"ieee118_acpf": "deeponet", "nonlinear_heat_fem": "fno"}
SEEDS = (0, 1, 2)
VARIANTS = ("physics", "generic")
STATUS = "E06_SAME_BACKBONE_EXPLORATORY_TRAINED_HOLDOUT_UNREAD"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def original_checkpoint(system: str, seed: int) -> Path:
    if system == "ieee118_acpf":
        return ROOT / "rebuttal_runs/E06_V10_IEEE_DISCRETE_DEEPONET_V1" / str(seed) / "checkpoint.pt"
    return ROOT / "rebuttal_runs/E06_FNO_H7_V1/nonlinear_heat_fem/fno" / str(seed) / "checkpoint.pt"


def target_path(system: str) -> Path:
    if system == "ieee118_acpf":
        return ROOT / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.npz"
    return SOURCE / "data_store/geometry/nonlinear_heat_fem/geometry.npz"


def geometry_meta_path(system: str) -> Path | None:
    if system == "nonlinear_heat_fem":
        return SOURCE / "data_store/geometry/nonlinear_heat_fem/geometry.json"
    return None


def dataset_path(system: str) -> Path:
    if system == "ieee118_acpf":
        return ROOT / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    return SOURCE / "data_store/processed/nonlinear_heat_fem/dataset.npz"


def load_arrays(system: str):
    with np.load(dataset_path(system), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    with np.load(target_path(system), allow_pickle=False) as targets:
        centers = targets["centers"]
        if system == "ieee118_acpf":
            rho, pi, projector = targets["rho"], targets["pi"], targets["projector"]
        else:
            meta = json.loads(geometry_meta_path(system).read_text())
            rho = np.asarray(meta["rho"])
            pi = np.asarray(meta["allocation"])
            projector = np.asarray(meta["projector"])
    if rho.shape != (len(centers),) or pi.shape != (len(centers), 2):
        raise ValueError("geometry targets have the wrong shape")
    train = arrays["train"].astype(int)
    # Exact row hashes enforce that every center belongs to supervised train.
    train_rows = {array_sha(row) for row in arrays["q"][train]}
    if any(array_sha(row) not in train_rows for row in centers):
        raise ValueError("geometry centers are not confined to train")
    return arrays, centers, rho, pi, projector


def generic_projector(physical: np.ndarray, system: str, seed: int) -> np.ndarray:
    d = len(physical)
    rank = int(round(float(np.trace(physical))))
    rng = np.random.default_rng(2026110806 + seed + 100 * list(SYSTEMS).index(system))
    basis, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return basis[:, :rank] @ basis[:, :rank].T


def target_order(system: str, seed: int, n: int) -> np.ndarray:
    return np.random.default_rng(2026110816 + seed + 100 * list(SYSTEMS).index(system)).permutation(n)


def make_backbone(system: str, seed: int, arrays: dict):
    checkpoint = original_checkpoint(system, seed)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    if system == "ieee118_acpf":
        arch = json.loads((ROOT / "configs/e06_v10_discrete_deeponet_locked_v1.json").read_text())["architecture"]
        backbone = DiscreteDeepONet(arch["width"], arch["rank"])
    else:
        backbone = PairedHeatFNO(16, 529, arrays["q_mean"], arrays["q_scale"], width=20)
    backbone.load_state_dict(state, strict=True)
    return backbone


def make_model(system: str, seed: int, arrays: dict, projector: np.ndarray):
    torch.manual_seed(2026110826 + seed)
    backbone = make_backbone(system, seed, arrays)
    klass = DeepONetWithGANR if system == "ieee118_acpf" else HeatFNOWithGANR
    return klass(backbone, projector)


def prepare(path: Path) -> dict:
    if path.exists():
        raise FileExistsError(path)
    jobs = []
    for system in SYSTEMS:
        arrays, centers, _, _, projector = load_arrays(system)
        for seed in SEEDS:
            random_p = generic_projector(projector, system, seed)
            order = target_order(system, seed, len(centers))
            physical_model = make_model(system, seed, arrays, projector)
            generic_model = make_model(system, seed, arrays, random_p)
            counts = [sum(p.numel() for p in m.parameters() if p.requires_grad)
                      for m in (physical_model, generic_model)]
            if counts[0] != counts[1]:
                raise ValueError("paired adapters have unequal capacity")
            with torch.no_grad():
                x = torch.as_tensor(((arrays["q"][arrays["val"][:2]] - arrays["q_mean"])
                                     / arrays["q_scale"]), dtype=torch.float32)
                reference = physical_model.backbone(x)
                if not torch.allclose(reference, physical_model(x), rtol=0, atol=1e-6):
                    raise ValueError("physical adapter lacks epoch-0 backbone identity")
                if not torch.allclose(reference, generic_model(x), rtol=0, atol=1e-6):
                    raise ValueError("generic adapter lacks epoch-0 backbone identity")
                if system == "nonlinear_heat_fem":
                    if physical_model.backbone.fno.proj2.weight.abs().max() == 0:
                        raise ValueError("trained FNO has an inactive output projection")
            jobs.append({"system": system, "seed": seed, "adapter_parameters": counts[0],
                         "backbone_parameters": sum(p.numel() * (2 if p.is_complex() else 1)
                                                    for p in physical_model.backbone.parameters()),
                         "dataset_sha256": sha(dataset_path(system)),
                         "targets_sha256": sha(target_path(system)),
                         "geometry_meta_sha256": (sha(geometry_meta_path(system))
                                                  if geometry_meta_path(system) else None),
                         "backbone_checkpoint_sha256": sha(original_checkpoint(system, seed)),
                         "physical_projector_sha256": array_sha(projector),
                         "generic_projector_sha256": array_sha(random_p),
                         "target_permutation_sha256": array_sha(order)})
    manifest = {"status": "LOCKED_SAME_BACKBONE_OPERATOR_ADAPTER_EXPLORATORY",
                "systems": SYSTEMS, "seeds": list(SEEDS), "variants": list(VARIANTS),
                "jobs": jobs, "epochs": {"ieee118_acpf": 200, "nonlinear_heat_fem": 400},
                "batch_size": 256, "geometry_batch_size": 64, "patience": 50,
                "learning_rate": 1e-3, "weight_decay": 1e-5,
                "lambda_rho": .01, "lambda_pi": .0001,
                "optimizer": "AdamW", "physics_loss_weight": 0.0,
                "validation_selection": "standardized MSE including original epoch-0 function",
                "test_or_holdout_used_for_selection": False,
                "geometry_gate_certified": False,
                "source_code_sha256": {"runner": sha(Path(__file__)),
                                       "wrapper": sha(Path(__file__).with_name("operator_backbone_ganar.py"))},
                "claim_boundary": "Matched-backbone, matched-adapter plug-in study. IEEE geometry uses the revised rank-5 exploratory target bank; Heat uses an unresolved archived bank. No submitted Appendix J or final Full GA-NAR certification."}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train(manifest_path: Path, output: Path, system: str, seed: int,
          variant: str, device: str) -> dict:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before training")
    manifest = json.loads(manifest_path.read_text())
    if system not in SYSTEMS or seed not in SEEDS or variant not in VARIANTS:
        raise ValueError("unregistered same-backbone job")
    if any(manifest["source_code_sha256"][name] != sha(path) for name, path in
           (("runner", Path(__file__)),
            ("wrapper", Path(__file__).with_name("operator_backbone_ganar.py")))):
        raise ValueError("code differs from prelocked manifest")
    job, = (item for item in manifest["jobs"]
            if item["system"] == system and item["seed"] == seed)
    arrays, centers, rho, pi, projector = load_arrays(system)
    paths = ((dataset_path(system), "dataset_sha256"),
             (target_path(system), "targets_sha256"),
             (original_checkpoint(system, seed), "backbone_checkpoint_sha256"))
    if any(sha(path) != job[key] for path, key in paths):
        raise ValueError("source asset differs from prelocked manifest")
    if geometry_meta_path(system) and sha(geometry_meta_path(system)) != job["geometry_meta_sha256"]:
        raise ValueError("geometry metadata changed")
    order = target_order(system, seed, len(centers))
    random_p = generic_projector(projector, system, seed)
    if (array_sha(order) != job["target_permutation_sha256"] or
            array_sha(random_p) != job["generic_projector_sha256"]):
        raise ValueError("generic control random sources changed")
    chosen = projector if variant == "physics" else random_p
    targets_rho = rho if variant == "physics" else rho[order]
    targets_pi = pi if variant == "physics" else pi[order]
    folder = output / system / variant / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    torch.manual_seed(2026110826 + seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    model = make_model(system, seed, arrays, chosen).to(device).float()
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != job["adapter_parameters"]:
        raise ValueError("adapter parameter count changed")
    optimizer = torch.optim.AdamW(model.modulator.parameters(),
                                  lr=manifest["learning_rate"],
                                  weight_decay=manifest["weight_decay"])
    x = ((arrays["q"] - arrays["q_mean"]) / arrays["q_scale"]).astype(np.float32)
    y = ((arrays["z"] - arrays["z_mean"]) / arrays["z_scale"]).astype(np.float32)
    center_x = ((centers - arrays["q_mean"]) / arrays["q_scale"]).astype(np.float32)
    train_ids = arrays["train"].astype(int)
    val_ids = arrays["val"].astype(int)
    xv = torch.as_tensor(x[val_ids], device=device)
    yv = torch.as_tensor(y[val_ids], device=device)
    xc = torch.as_tensor(center_x, device=device)
    rho_tensor = torch.as_tensor(targets_rho, dtype=torch.float32, device=device)
    pi_tensor = torch.as_tensor(targets_pi, dtype=torch.float32, device=device)
    def validation_mse():
        model.eval()
        with torch.no_grad():
            return float(np.mean([((model(xv[start:start + 256]) - yv[start:start + 256])
                                   .square().mean().item())
                                  for start in range(0, len(xv), 256)]))
    best = validation_mse()
    best_epoch = -1
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    started = time.perf_counter()
    for epoch in range(manifest["epochs"][system]):
        order_ids = np.random.default_rng(seed * 1000003 + epoch).permutation(len(train_ids))
        center_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(centers))
        model.train()
        for step, start in enumerate(range(0, len(order_ids), manifest["batch_size"])):
            ids = train_ids[order_ids[start:start + manifest["batch_size"]]]
            center_positions = center_order[(np.arange(manifest["geometry_batch_size"])
                                             + step * manifest["geometry_batch_size"]) % len(centers)]
            xb = torch.as_tensor(x[ids], device=device)
            yb = torch.as_tensor(y[ids], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            _, aux = model(xc[center_positions], return_aux=True)
            loss = ((prediction - yb).square().mean()
                    + manifest["lambda_rho"] * (aux["rho"] - rho_tensor[center_positions]).square().mean()
                    + manifest["lambda_pi"] * .5 * (aux["pi"].clamp_min(0).sqrt()
                        - pi_tensor[center_positions].clamp_min(0).sqrt()).square().sum(dim=-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite same-backbone training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.modulator.parameters(), 1.0)
            optimizer.step()
        value = validation_mse()
        if value < best:
            best, best_epoch = value, epoch
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in model.state_dict().items()}
        elif epoch - best_epoch >= manifest["patience"]:
            break
    model.load_state_dict(best_state)
    # Model selection is complete here. Test and independent holdout remain unread.
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system, "variant": variant,
                "seed": seed, "status": STATUS}, checkpoint)
    report = {"status": STATUS, "system": system, "variant": variant, "seed": seed,
              "best_validation_mse": best, "best_epoch": best_epoch,
              "epochs_completed": epoch + 1, "training_wall_sec": time.perf_counter() - started,
              "adapter_parameters": job["adapter_parameters"],
              "backbone_checkpoint_sha256": job["backbone_checkpoint_sha256"],
              "dataset_sha256": job["dataset_sha256"],
              "targets_sha256": job["targets_sha256"],
              "target_permutation_sha256": job["target_permutation_sha256"],
              "manifest_sha256": sha(manifest_path),
              "checkpoint_sha256": sha(checkpoint),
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
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["jobs"])}))
        return
    if args.out is None or args.system is None or args.variant is None or args.seed is None:
        parser.error("--out, --system, --variant and --seed are required")
    result = train(args.manifest.resolve(), args.out.resolve(), args.system,
                   args.seed, args.variant, args.device)
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "variant", "seed", "best_validation_mse",
                       "best_epoch", "epochs_completed", "adapter_parameters")}, indent=2))


if __name__ == "__main__":
    main()

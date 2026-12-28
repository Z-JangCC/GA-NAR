"""Run one exploratory E05 equal-wall-budget comparison job."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from ganar_lw_independent.models.baselines import MatchedActivation, MatchedReLU
from ganar_lw_independent.models.ablation import GenericAblation
from ganar_lw_independent.run_one import _ridge_adapter_init
from rebuttal.model import PaperFaithfulGANR, ResidualBackbone, supervised_loss


STATUS = "EXPLORATORY_E05_EQUAL_BUDGET_NOT_PAPER_CLAIM"


def kuramoto_sparse_residual(prediction: torch.Tensor, parameters: torch.Tensor,
                             adjacency: torch.Tensor, z_mean: torch.Tensor,
                             z_scale: torch.Tensor, edge_i: torch.Tensor,
                             edge_j: torch.Tensor) -> torch.Tensor:
    physical = prediction * z_scale + z_mean
    theta = torch.cat((physical, torch.zeros((len(physical), 1),
                       dtype=physical.dtype, device=physical.device)), dim=1)
    edge_values = adjacency[edge_i, edge_j] * torch.sin(
        theta[:, edge_i] - theta[:, edge_j])
    force = torch.zeros_like(parameters).scatter_add(
        1, edge_i[None].expand(len(physical), -1), edge_values)
    return parameters - force


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(workspace: Path, system: str, extra_labels: Path | None = None,
              legacy: bool = False, no_geometry: bool = False,
              geometry_override: Path | None = None):
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    if system == "ieee118_acpf":
        if legacy:
            dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/ieee118_acpf/dataset.npz"
            geometry_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/ieee118_acpf/geometry.json"
            extra_path = root / "rebuttal_runs/ABOK_E05_IEEE_EQUAL_CALLS_V3_LABELS/labels.npz"
        else:
            dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
            geometry_path = root / "data_store/geometry/ieee118_acpf_v2/geometry.json"
            extra_path = root / "rebuttal_runs/E05_EQUAL_BUDGET_LABELS/ieee118_acpf/labels.npz"
    else:
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        geometry_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry" / system / "geometry.json"
        extra_path = root / "rebuttal_runs/E05_EQUAL_BUDGET_LABELS/nonlinear_heat_fem/labels.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    extra_path = extra_labels.resolve() if extra_labels is not None else extra_path
    with np.load(extra_path, allow_pickle=False) as extra:
        q_extra, z_extra = extra["q"], extra["z"]
    if system == "ieee118_acpf" and not legacy:
        removed = raw["removed_output_indices"].astype(int)
        retained = raw["retained_output_indices"].astype(int)
        z_extra = z_extra[:, retained]
        assert np.array_equal(removed, [121]) and z_extra.shape[1] == 180
    if geometry_override is not None:
        if no_geometry:
            raise ValueError("No-geometry variant cannot use geometry override")
        geometry_path = geometry_override.resolve()
    meta = {} if no_geometry else json.loads(geometry_path.read_text())
    return raw, q_extra, z_extra, meta, dataset_path, geometry_path, extra_path


def run(workspace: Path, output: Path, system: str, variant: str,
        seed: int, epochs: int, device: str, adapter_scale: float = 0.1,
        extra_labels: Path | None = None,
        protocol_id: str = "E05_WALL_CLOCK_EQUAL_BUDGET_EXPLORATORY_V1",
        label_quality_audit: Path | None = None,
        require_full_pool: bool = False,
        physics_weight: float = 0.0,
        batch_size: int = 256,
        geometry_override: Path | None = None,
        gamma_init: float = -8.0,
        learning_rate: float = 1e-3,
        sparse_physics: bool = False) -> dict:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    legacy = variant in {"legacy_n", "legacy_nplus", "baseline_warm_nplus", "capacity_warm_nplus"}
    raw, q_extra, z_extra, meta, dataset_path, geometry_path, extra_path = load_data(
        workspace, system, extra_labels, legacy=legacy,
        no_geometry=variant in {"baseline_warm_nplus", "capacity_warm_nplus"},
        geometry_override=geometry_override)
    torch.manual_seed(seed); np.random.seed(seed)
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    x_mean, x_scale, y_mean, y_scale = raw["q_mean"], raw["q_scale"], raw["z_mean"], raw["z_scale"]
    x_all = ((raw["q"] - x_mean) / x_scale).astype(np.float32)
    y_all = ((raw["z"] - y_mean) / y_scale).astype(np.float32)
    x_extra = ((q_extra - x_mean) / x_scale).astype(np.float32)
    y_extra = ((z_extra - y_mean) / y_scale).astype(np.float32)
    train = raw["train"].astype(int); val = raw["val"].astype(int); test = raw["test"].astype(int)
    if variant in {"baseline_nplus", "legacy_nplus", "baseline_warm_nplus", "capacity_warm_nplus"}:
        x_train = np.concatenate((x_all[train], x_extra), axis=0)
        y_train = np.concatenate((y_all[train], y_extra), axis=0)
    else:
        x_train, y_train = x_all[train], y_all[train]
    if require_full_pool and (variant not in {"capacity_warm_nplus", "baseline_warm_nplus"} or
                              len(x_train) != len(train) + len(q_extra) or
                              epochs < 1):
        raise ValueError("Full extra-label training pool is required")
    if variant == "candidate_n":
        model = PaperFaithfulGANR(x_train.shape[1], y_train.shape[1],
                                  np.asarray(meta["projector"]),
                                  "relu" if system == "ieee118_acpf" else "softplus",
                                  adapter_scale=adapter_scale).float()
    elif variant in {"legacy_n", "legacy_nplus"}:
        model = LayerwiseGANAR(x_train.shape[1], y_train.shape[1],
                               np.asarray(meta["projector"]),
                               activation="softplus" if system == "nonlinear_heat_fem" else "relu",
                               gamma_init=gamma_init, anchor_features=False)
        model.anchor_only = True
        warm = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE" /
                "ganar_lw_independent/results" / system /
                ("pm_softplus" if system == "nonlinear_heat_fem" else "pm_relu") /
                str(seed) / "checkpoint.pt")
        state = torch.load(warm, map_location="cpu", weights_only=False)["state_dict"]
        model.anchor.load_state_dict(state, strict=False)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for module in (model.input_skip, model.delta_output, model.gamma_head,
                       model.geometry, model.rho_head, model.pi_head,
                       model.beta_head, model.stem, model.anchor_projection):
            for parameter in module.parameters():
                parameter.requires_grad_(True)
        _ridge_adapter_init(model, x_train[:len(raw["train"])],
                            y_train[:len(raw["train"])], x_all[val], y_all[val])
    elif variant == "baseline_warm_nplus":
        activation = "softplus" if system == "nonlinear_heat_fem" else "relu"
        model = (MatchedActivation(x_train.shape[1], y_train.shape[1], activation, ff_width=256)
                 if activation == "softplus" else
                 MatchedReLU(x_train.shape[1], y_train.shape[1], ff_width=256))
        warm = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE" /
                "ganar_lw_independent/results" / system / f"pm_{activation}" /
                str(seed) / "checkpoint.pt")
        model.load_state_dict(torch.load(warm, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    elif variant == "capacity_warm_nplus":
        activation = "softplus" if system == "nonlinear_heat_fem" else "relu"
        target_count = {"nonlinear_heat_fem": 406010,
                        "ieee118_acpf": 313009,
                        "kuramoto64": 239687}[system]
        width = {"nonlinear_heat_fem": 743,
                 "ieee118_acpf": 1113,
                 "kuramoto64": 1887}[system]
        model = GenericAblation(x_train.shape[1], y_train.shape[1],
                                np.eye(x_train.shape[1]), activation,
                                mode="capacity", correction_width=width)
        warm = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE" /
                "ganar_lw_independent/results" / system / f"pm_{activation}" /
                str(seed) / "checkpoint.pt")
        model.anchor.load_state_dict(
            torch.load(warm, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        model.anchor_only = True
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.correction.parameters():
            parameter.requires_grad_(True)
        active_count = sum(parameter.numel() for parameter in model.parameters()
                           if parameter.requires_grad)
        if abs(active_count - target_count) / target_count > 0.001:
            raise ValueError(f"capacity control differs from locked legacy count: {system}")
    else:
        model = ResidualBackbone(x_train.shape[1], y_train.shape[1],
                                 "relu" if system == "ieee118_acpf" else "softplus").float()
    if physics_weight < 0 or (physics_weight and
            (system != "kuramoto64" or variant != "legacy_n")):
        raise ValueError("Physical residual training is scoped to Kuramoto legacy G")
    if sparse_physics and not physics_weight:
        raise ValueError("Sparse physics requires a nonzero physical loss")
    physics_fn = None
    if physics_weight:
        physical_system = make_system(system)
        adjacency = torch.as_tensor(physical_system.A[:63], dtype=torch.float32,
                                    device=device)
        z_mean_t = torch.as_tensor(y_mean, dtype=torch.float32, device=device)
        z_scale_t = torch.as_tensor(y_scale, dtype=torch.float32, device=device)
        if sparse_physics:
            edge_i_np, edge_j_np = np.nonzero(physical_system.A[:63])
            edge_i = torch.as_tensor(edge_i_np, dtype=torch.long, device=device)
            edge_j = torch.as_tensor(edge_j_np, dtype=torch.long, device=device)

        def physics_fn(prediction, parameters):
            if sparse_physics:
                return kuramoto_sparse_residual(
                    prediction, parameters, adjacency, z_mean_t, z_scale_t,
                    edge_i, edge_j)
            physical = prediction * z_scale_t + z_mean_t
            theta = torch.cat((physical, torch.zeros((len(physical), 1),
                dtype=physical.dtype, device=device)), dim=1)
            return parameters - torch.sum(adjacency[None] * torch.sin(
                theta[:, :63, None] - theta[:, None, :]), dim=2)
    model.to(torch.device(device)).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                  weight_decay=1e-5)
    xb_val = torch.as_tensor(x_all[val], dtype=torch.float32, device=device)
    yb_val = torch.as_tensor(y_all[val], dtype=torch.float32, device=device)
    q_val = (torch.as_tensor(raw["q"][val], dtype=torch.float32, device=device)
             if physics_fn is not None else None)
    best, best_epoch, best_state = float("inf"), -1, None
    started = time.perf_counter()
    completed_epochs = supervised_examples_seen = optimizer_steps = 0
    for epoch in range(epochs):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(x_train))
        if require_full_pool and len(order) != len(train) + len(q_extra):
            raise ValueError("Full extra-label pass was not scheduled")
        losses = []
        for start in range(0, len(order), batch_size):
            ids = order[start:start + batch_size]
            xb = torch.as_tensor(x_train[ids], dtype=torch.float32, device=device)
            yb = torch.as_tensor(y_train[ids], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            if variant == "candidate_n":
                pred, aux = model(xb, return_aux=True)
                loss, _ = supervised_loss(pred, yb, aux)
            else:
                pred = model(xb); loss = torch.mean((pred - yb) ** 2)
            if physics_fn is not None:
                parameters = torch.as_tensor(raw["q"][train[ids]],
                                             dtype=torch.float32, device=device)
                loss = loss + physics_weight * physics_fn(pred, parameters).square().mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
            optimizer_steps += 1
            losses.append(float(loss.detach().cpu()))
        supervised_examples_seen += len(order)
        completed_epochs += 1
        model.eval()
        with torch.no_grad():
            val_loss = float(torch.mean((model(xb_val) - yb_val) ** 2).cpu())
            if physics_fn is not None:
                val_loss += physics_weight * float(
                    physics_fn(model(xb_val), q_val).square().mean().cpu())
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= 50:
            break
        model.train()
    model.load_state_dict(best_state); model = model.double().eval()
    with torch.no_grad():
        prediction_std = model(torch.as_tensor(x_all[test], dtype=torch.float64, device=device)).cpu().numpy()
    target_std = y_all[test]
    physical_pred = prediction_std * y_scale + y_mean
    physical_target = raw["z"][test]
    if system == "ieee118_acpf" and "removed_output_indices" in raw:
        full_pred = np.empty((len(test), int(raw["original_output_dimension"])))
        full_target = np.empty_like(full_pred); retained = raw["retained_output_indices"].astype(int)
        removed = raw["removed_output_indices"].astype(int)
        full_pred[:, retained], full_target[:, retained] = physical_pred, physical_target
        full_pred[:, removed] = raw["fixed_output_values"]; full_target[:, removed] = raw["fixed_output_values"]
        physical_pred, physical_target = full_pred, full_target
    system_impl = make_system(system)
    residuals = [float(np.linalg.norm(system_impl.residual(pred, q)) / math.sqrt(system_impl.state_dimension))
                 for pred, q in zip(physical_pred, raw["q"][test])]
    run_dir = output / system / variant / str(seed); run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"; vectors = run_dir / "predictions_test.npz"
    torch.save({"state_dict": model.state_dict(), "system": system, "variant": variant, "seed": seed,
                "status": STATUS}, checkpoint)
    np.savez_compressed(vectors, test_index=test, prediction_std=prediction_std,
                        physical_prediction=physical_pred, physical_target=physical_target)
    metrics = {"status": STATUS, "system": system, "variant": variant, "seed": seed,
               "protocol": protocol_id,
               "test_used_for_selection": False, "paper_faithful_result": False,
               "train_count": len(x_train), "extra_label_count": len(x_extra) if variant in {"baseline_nplus", "legacy_nplus", "baseline_warm_nplus", "capacity_warm_nplus"} else 0,
               "require_full_pool": require_full_pool,
               "batch_size": batch_size,
               "epochs_completed": completed_epochs,
               "supervised_examples_seen": supervised_examples_seen,
               "optimizer_steps": optimizer_steps,
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
               "best_epoch": best_epoch, "best_val": best,
               "adapter_scale": adapter_scale if variant == "candidate_n" else None,
               "gamma_init": gamma_init if variant in {"legacy_n", "legacy_nplus"} else None,
               "learning_rate": learning_rate,
               "sparse_physics": sparse_physics,
               "physics_weight": physics_weight,
               "standardized_test_mse": float(np.mean((prediction_std - target_std) ** 2)),
               "physical_residual_mean": float(np.mean(residuals)),
               "physical_residual_sample_sd": float(np.std(residuals, ddof=1)),
               "training_wall_sec": time.perf_counter() - started,
               "dataset_sha256": sha(dataset_path),
               "geometry_sha256": None if variant in {"baseline_warm_nplus", "capacity_warm_nplus"} else sha(geometry_path),
               "extra_labels_sha256": sha(extra_path), "checkpoint_sha256": sha(checkpoint),
               "label_quality_audit_sha256": sha(label_quality_audit.resolve()) if label_quality_audit else None,
               "vectors_sha256": sha(vectors),
               "claim_boundary": ("Exploratory equal nominal continuation-call comparison; measured label and geometry wall times differ. No G1/G2 certification or paper-faithful GA-NAR claim."
                                  if protocol_id in ("E05_HEAT_EQUAL_SOLVER_CALLS_V1_TRAINING",
                                                      "ABOK_E05_IEEE_EQUAL_NOMINAL_CALLS_V3_TRAINING",
                                                      "ABOK_E05_FAIR_WARM_BASELINE_V1",
                                                      "ABOK_E05_CAPACITY_EXTRA_LABELS_V1") else
                                  "Exploratory equal-wall-budget comparison; no G1/G2 certification or paper-faithful GA-NAR claim.")}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--variant", choices=["baseline_n", "baseline_nplus", "candidate_n", "legacy_n", "legacy_nplus", "baseline_warm_nplus", "capacity_warm_nplus"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--adapter-scale", type=float, default=0.1)
    parser.add_argument("--extra-labels", type=Path)
    parser.add_argument("--protocol-id", default="E05_WALL_CLOCK_EQUAL_BUDGET_EXPLORATORY_V1")
    parser.add_argument("--label-quality-audit", type=Path)
    parser.add_argument("--require-full-pool", action="store_true")
    parser.add_argument("--physics-weight", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--geometry-path", type=Path)
    parser.add_argument("--gamma-init", type=float, default=-8.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--sparse-physics", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.workspace.resolve(), args.out.resolve(), args.system,
                          args.variant, args.seed, args.epochs, args.device,
                          args.adapter_scale, args.extra_labels,
                          args.protocol_id, args.label_quality_audit,
                          args.require_full_pool, args.physics_weight,
                          args.batch_size, args.geometry_path,
                          args.gamma_init, args.learning_rate,
                          args.sparse_physics), indent=2))


if __name__ == "__main__":
    main()

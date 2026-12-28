"""Supplementary shallow-water center-resampling and extra-label experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ganar.nrgd.dominant_subspace import (
    extract_dominant_response_subspace,
    project_response_operator,
)
from ganar_lw_independent.models.baselines import MatchedActivation
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_abok_q2_heat_paperfaithful_layerwise import copy_backbone


PROTOCOL = "ABOK_SHALLOW_WATER_EXTENSION_V1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_system(source_root: Path, config: dict):
    if config["system_name"] == "shallow_water_2d":
        sys.path.insert(0, str(source_root / "src"))
        from implicit_surrogate.systems.field_equilibria import ShallowWater2DFreeSurfaceSystem

        return ShallowWater2DFreeSurfaceSystem(side=config["side"])
    if config["system_name"] == "nonlinear_resistor_4x4":
        from rebuttal.systems.nonlinear_resistor import NonlinearResistorNetwork

        return NonlinearResistorNetwork()
    if config["system_name"] == "allen_cahn_2d":
        sys.path.insert(0, str(source_root / "src"))
        from implicit_surrogate.systems.field_equilibria import AllenCahn2DEquilibriumSystem

        return AllenCahn2DEquilibriumSystem(side=config["side"])
    if config["system_name"] == "reaction_transport_5x5":
        from rebuttal.systems.reaction_transport import ReactionTransportNetwork

        return ReactionTransportNetwork()
    if config["system_name"] == "hydraulic_pipe_8x8":
        from rebuttal.systems.hydraulic_network import HydraulicPipeNetwork

        return HydraulicPipeNetwork()
    raise ValueError("Unknown supplementary system")


def solve_checked(system, q: np.ndarray) -> np.ndarray:
    z = system.solve_states(q)
    error = np.max(np.abs(np.asarray([system.residual(zi, qi) for zi, qi in zip(z, q)])))
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError(f"Implicit-system solver residual exceeds tolerance: {error}")
    return z


def make_dataset(system, config: dict, out: Path) -> dict:
    path = out / "dataset.npz"
    if path.exists():
        return {"path": str(path), "sha256": sha(path), "reused": True}
    counts = (config["train_count"], config["validation_count"], config["test_count"])
    names = ("train", "val", "test")
    arrays = {}
    times = {}
    for name, count, seed in zip(names, counts, config["split_seeds"], strict=True):
        q = system.sample_parameters(count, seed=seed)
        started = time.perf_counter()
        z = solve_checked(system, q)
        times[name] = time.perf_counter() - started
        arrays[f"q_{name}"] = q
        arrays[f"z_{name}"] = z
    arrays["q_mean"] = arrays["q_train"].mean(axis=0)
    arrays["q_scale"] = np.maximum(arrays["q_train"].std(axis=0), 1e-8)
    arrays["z_mean"] = arrays["z_train"].mean(axis=0)
    arrays["z_scale"] = np.maximum(arrays["z_train"].std(axis=0), 1e-8)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    result = {"path": str(path), "sha256": sha(path), "reused": False,
              "generation_sec": times, "max_solver_residual": 1e-8}
    (out / "dataset_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def response_score(system, q: np.ndarray, direction: np.ndarray, h: float,
                   q_scale: np.ndarray, z_scale: np.ndarray,
                   probes: np.ndarray) -> float:
    qp = q + h * q_scale * direction
    qm = q - h * q_scale * direction
    zp = system.solve_state(qp)
    zm = system.solve_state(qm)
    directions = q_scale[:, None] * probes.T
    rhs_p = -system.parameter_jacobian(zp, qp) @ directions
    rhs_m = -system.parameter_jacobian(zm, qm) @ directions
    jp = np.linalg.solve(system.state_jacobian(zp, qp), rhs_p) / z_scale[:, None]
    jm = np.linalg.solve(system.state_jacobian(zm, qm), rhs_m) / z_scale[:, None]
    delta = (jp - jm) / (2.0 * h)
    return float(np.mean(np.sum(delta * delta, axis=0)))


def allocation(system, q: np.ndarray, projector: np.ndarray, h: float,
               q_scale: np.ndarray, z_scale: np.ndarray,
               probes: np.ndarray, rng: np.random.Generator,
               directions_per_subspace: int) -> np.ndarray:
    d = len(q)
    rank = round(np.trace(projector))
    scores = []
    for operator in (projector, np.eye(d) - projector):
        row = []
        for _ in range(directions_per_subspace):
            direction = operator @ rng.normal(size=d)
            direction /= np.linalg.norm(direction)
            row.append(response_score(system, q, direction, h, q_scale, z_scale, probes))
        scores.append(np.mean(row))
    masses = np.array([rank * scores[0], (d - rank) * scores[1]])
    if not np.isfinite(masses).all() or np.min(masses) <= 0:
        raise ValueError("Invalid response allocation masses")
    return masses / masses.sum()


def make_geometry(system, config: dict, data: dict, out: Path, bank_seed: int) -> dict:
    path = out / f"bank_{bank_seed}.npz"
    manifest_path = out / f"bank_{bank_seed}.json"
    if path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["bank_sha256"] != sha(path):
            raise ValueError(f"Geometry bank changed: {bank_seed}")
        return manifest
    rng = np.random.default_rng(bank_seed)
    q_train = data["q_train"]
    q_scale, z_scale = data["q_scale"], data["z_scale"]
    n = config["centers_per_bank"]
    indices = rng.choice(len(q_train), size=n, replace=False)
    centers = q_train[indices]
    d = q_train.shape[1]
    directions = rng.normal(size=(n, config["response_directions"], d))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    probes = rng.choice([-1.0, 1.0], size=(n, 8, d))
    scores = np.empty((n, len(config["response_scales"]), config["response_directions"]))
    started = time.perf_counter()
    for i, center in enumerate(centers):
        for j, scale in enumerate(config["response_scales"]):
            for k, direction in enumerate(directions[i]):
                scores[i, j, k] = response_score(system, center, direction, scale,
                                                  q_scale, z_scale, probes[i])
    selected = scores[:, 1]
    moment = np.einsum("nk,nki,nkj->ij", selected, directions, directions) / n
    operator, _, _ = project_response_operator(moment)
    projector, rank, _ = extract_dominant_response_subspace(
        operator, mass=config["geometry_rank_mass"])
    if not 1 <= rank < d:
        raise ValueError(f"Nontrivial response subspace unavailable: {rank}/{d}")
    tau = d * np.mean(selected, axis=-1)
    normalizer = float(np.mean(tau))
    rho = tau / (tau + normalizer)
    pi = np.empty((n, 2))
    for i, center in enumerate(centers):
        pi[i] = allocation(system, center, projector, config["response_scales"][1],
                           q_scale, z_scale, probes[i], rng,
                           config["allocation_directions_per_subspace"])
    construction_sec = time.perf_counter() - started
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, indices=indices, centers=centers, projector=projector,
                        rank=rank, rho=rho, pi=pi, normalizer=normalizer,
                        scores=scores)
    manifest = {"bank_seed": bank_seed, "centers": n, "rank": rank,
                "construction_sec": construction_sec, "bank_sha256": sha(path),
                "dataset_sha256": sha(out.parent / "dataset.npz"),
                "response_evaluations": n * (len(config["response_scales"]) *
                     config["response_directions"] +
                     2 * config["allocation_directions_per_subspace"]),
                "state_solve_calls": 2 * n * (len(config["response_scales"]) *
                     config["response_directions"] +
                     2 * config["allocation_directions_per_subspace"]),
                "jvp_factorizations": 2 * n * (len(config["response_scales"]) *
                     config["response_directions"] +
                     2 * config["allocation_directions_per_subspace"]),
                "hutchinson_rhs_actions": 16 * n * (len(config["response_scales"]) *
                     config["response_directions"] +
                     2 * config["allocation_directions_per_subspace"]),
                "test_used": False}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def make_extra_labels(system, config: dict, out: Path, geometry: list[dict]) -> dict:
    path = out / "extra_labels.npz"
    manifest_path = out / "extra_labels.json"
    if path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["label_sha256"] != sha(path):
            raise ValueError("Extra-label pool changed")
        return manifest
    pilot_count = config["extra_label_pilot_count"]
    pilot_q = system.sample_parameters(pilot_count, seed=config["extra_label_seed"])
    started = time.perf_counter()
    solve_checked(system, pilot_q)
    pilot_sec = time.perf_counter() - started
    target_sec = statistics.median(row["construction_sec"] for row in geometry)
    count = min(config["extra_label_cap"], max(1, round(target_sec * pilot_count / pilot_sec)))
    q = system.sample_parameters(count, seed=config["extra_label_seed"] + 1)
    started = time.perf_counter()
    z = solve_checked(system, q)
    wall = time.perf_counter() - started
    np.savez_compressed(path, q=q, z=z)
    manifest = {"label_count": count, "pilot_count": pilot_count,
                "pilot_sec": pilot_sec, "target_geometry_sec": target_sec,
                "label_generation_sec": wall, "label_sha256": sha(path),
                "budget_rule": config["budget_rule"], "test_used": False}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def random_projector(d: int, rank: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    basis, _ = np.linalg.qr(rng.normal(size=(d, rank)))
    return basis @ basis.T


def fixed_volume_label_ids(base_count: int, extra_count: int,
                           selection_seed: int) -> np.ndarray:
    """Lock a half-base, half-new supervised set before any training epoch."""
    base_size = base_count // 2
    extra_size = base_count - base_size
    if extra_count < extra_size:
        raise ValueError("Too few extra labels for fixed-volume comparison")
    rng = np.random.default_rng(selection_seed)
    base_ids = rng.choice(base_count, size=base_size, replace=False)
    extra_ids = rng.choice(extra_count, size=extra_size, replace=False)
    return np.concatenate((base_ids, base_count + extra_ids))


def train_one(system, config: dict, data: dict, extra: dict,
              bank: dict | None, variant: str, seed: int, device: str,
              run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text())
    torch.set_num_threads(1)
    torch.manual_seed(20261110 + seed)
    np.random.seed(20261110 + seed)
    q_mean, q_scale = data["q_mean"], data["q_scale"]
    z_mean, z_scale = data["z_mean"], data["z_scale"]
    x = {part: ((data[f"q_{part}"] - q_mean) / q_scale).astype(np.float32)
         for part in ("train", "val", "test")}
    y = {part: ((data[f"z_{part}"] - z_mean) / z_scale).astype(np.float32)
         for part in ("train", "val", "test")}
    activation = config["activation"]
    label_pool_policy = config.get("label_pool_policy", "epoch_resampled")
    fixed_ids = None
    pm = MatchedActivation(x["train"].shape[1], y["train"].shape[1], activation,
                           hidden_dim=config["hidden_dim"], ff_width=config["ff_width"],
                           blocks=config["layers"])
    if variant == "pm":
        model = pm
        x_train, y_train = x["train"], y["train"]
        center_x = rho_target = pi_target = None
        epochs = config["pm_epochs"]
    else:
        pm_path = run_dir.parents[2] / "pm" / str(seed) / "checkpoint.pt"
        pm_state = torch.load(pm_path, map_location="cpu", weights_only=True)["state_dict"]
        pm.load_state_dict(pm_state, strict=True)
        projector = bank["projector"] if variant == "geometry" else random_projector(
            x["train"].shape[1], bank["rank"], 20261110 + bank["bank_seed"])
        model = PaperFaithfulGANR(x["train"].shape[1], y["train"].shape[1],
                                  projector, activation,
                                  hidden_dim=config["hidden_dim"],
                                  ff_width=config["ff_width"], layers=config["layers"],
                                  adapter_scale=config["adapter_scale"],
                                  highway_seed=20261110 + seed,
                                  learnable_layer_scale=config["learnable_layer_scale"])
        copy_backbone(model, pm)
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
        x_train, y_train = x["train"], y["train"]
        if variant == "labels":
            x_extra = ((extra["q"] - q_mean) / q_scale).astype(np.float32)
            y_extra = ((extra["z"] - z_mean) / z_scale).astype(np.float32)
            x_train = np.concatenate((x_train, x_extra))
            y_train = np.concatenate((y_train, y_extra))
            if label_pool_policy == "fixed_volume_replacement":
                fixed_ids = fixed_volume_label_ids(
                    len(x["train"]), len(x_extra), config["fixed_label_seed"])
            elif label_pool_policy != "epoch_resampled":
                raise ValueError(f"Unknown label pool policy: {label_pool_policy}")
            center_x = rho_target = pi_target = None
        else:
            center_x = x["train"][bank["indices"]]
            rho_target = bank["rho"]
            pi_target = bank["pi"]
        epochs = config["adapter_epochs"]
    model = model.to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    x_val = torch.as_tensor(x["val"], device=device)
    y_val = torch.as_tensor(y["val"], device=device)
    if center_x is not None:
        center_t = torch.as_tensor(center_x, device=device)
        rho_t = torch.as_tensor(rho_target, dtype=torch.float32, device=device)
        pi_t = torch.as_tensor(pi_target, dtype=torch.float32, device=device)
    best_val, best_epoch, best_state = math.inf, -1, None
    started = time.perf_counter()
    for epoch in range(epochs):
        epoch_rng = np.random.default_rng(seed * 1000003 + epoch)
        if variant == "labels" and fixed_ids is not None:
            order = epoch_rng.permutation(fixed_ids)
        elif variant == "labels":
            half = len(x["train"]) // 2
            base_ids = epoch_rng.choice(len(x["train"]), size=half, replace=False)
            extra_ids = epoch_rng.choice(len(extra["q"]),
                                         size=len(x["train"]) - half, replace=False)
            order = epoch_rng.permutation(np.concatenate((base_ids,
                                            len(x["train"]) + extra_ids)))
        else:
            order = epoch_rng.permutation(len(x_train))
        center_order = (np.random.default_rng(seed * 1000003 + epoch + 700001)
                        .permutation(len(center_x)) if center_x is not None else None)
        model.train()
        for step, start in enumerate(range(0, len(order), config["batch_size"])):
            indices = order[start:start + config["batch_size"]]
            xb = torch.as_tensor(x_train[indices], device=device)
            yb = torch.as_tensor(y_train[indices], device=device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(xb)
            loss = (prediction - yb).square().mean()
            if center_order is not None:
                begin = (step * config["geometry_batch_size"]) % len(center_order)
                center_ids = np.resize(center_order[begin:begin +
                    config["geometry_batch_size"]], config["geometry_batch_size"])
                _, aux = model(center_t[center_ids], return_aux=True)
                rho_loss = (aux["rho"] - rho_t[center_ids]).square().mean()
                pi_loss = 0.5 * (torch.sqrt(aux["pi"].clamp_min(0)) -
                                 torch.sqrt(pi_t[center_ids].clamp_min(0))).square().sum(-1).mean()
                loss = (loss + config["rho_loss_weight"] * rho_loss +
                        config["pi_loss_weight"] * pi_loss)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite {variant} training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_mse = float((model(x_val) - y_val).square().mean().cpu())
        if val_mse < best_val:
            best_val, best_epoch = val_mse, epoch
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        elif epoch - best_epoch >= config["patience"]:
            break
    training_sec = time.perf_counter() - started
    model.load_state_dict(best_state, strict=True)
    model.eval()
    with torch.no_grad():
        prediction = model(torch.as_tensor(x["test"], device=device)).cpu().numpy()
    mse = float(np.mean((prediction - y["test"]) ** 2))
    physical = prediction * z_scale + z_mean
    residual = np.asarray([np.linalg.norm(system.residual(state, q)) /
                           math.sqrt(len(state)) for state, q in
                           zip(physical, data["q_test"])])
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    predictions = run_dir / "predictions_test.npz"
    torch.save({"state_dict": best_state, "protocol": PROTOCOL,
                "variant": variant, "seed": seed}, checkpoint)
    np.savez_compressed(predictions, prediction_std=prediction,
                        test_input=data["q_test"], physical_residual=residual)
    metrics = {"protocol": PROTOCOL, "variant": variant, "seed": seed,
               "bank_seed": None if bank is None else bank["bank_seed"],
               "train_count": len(fixed_ids) if fixed_ids is not None else len(x_train),
               "eligible_train_count": len(x_train),
               "label_pool_policy": label_pool_policy if variant == "labels" else None,
               "fixed_label_ids_sha256": (hashlib.sha256(
                   fixed_ids.astype(np.int64).tobytes()).hexdigest()
                   if fixed_ids is not None else None),
               "best_epoch": best_epoch,
               "optimizer_steps_per_epoch": math.ceil(len(x["train"]) /
                    config["batch_size"]),
               "equal_update_rule": config["equal_update_rule"],
               "epochs_completed": epoch + 1, "best_validation_mse": best_val,
               "test_mse": mse, "test_physical_residual_mean": float(residual.mean()),
               "training_sec": training_sec,
               "trainable_parameters": sum(p.numel() for p in model.parameters()
                                           if p.requires_grad),
               "test_used_for_selection": False,
               "checkpoint_sha256": sha(checkpoint),
               "predictions_sha256": sha(predictions)}
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def shared_probe_report(system, config: dict, data: dict,
                        banks: list[dict], out: Path) -> list[dict]:
    path = out / "shared_probe.json"
    if path.exists():
        return json.loads(path.read_text())["pairs"]
    excluded = np.concatenate([bank["indices"] for bank in banks])
    available = np.setdiff1d(np.arange(len(data["q_train"])), excluded)
    rng = np.random.default_rng(9301)
    indices = rng.choice(available, size=config["shared_train_probes"], replace=False)
    values = {}
    for bank in banks:
        rho, pi = [], []
        for probe_no, index in enumerate(indices):
            q = data["q_train"][index]
            local_rng = np.random.default_rng(9400 + probe_no)
            directions = local_rng.normal(size=(config["response_directions"], len(q)))
            directions /= np.linalg.norm(directions, axis=1, keepdims=True)
            hutch = local_rng.choice([-1.0, 1.0], size=(8, len(q)))
            scores = [response_score(system, q, direction,
                      config["response_scales"][1], data["q_scale"], data["z_scale"],
                      hutch) for direction in directions]
            tau = len(q) * np.mean(scores)
            rho.append(tau / (tau + bank["normalizer"]))
            pi.append(allocation(system, q, bank["projector"],
                      config["response_scales"][1], data["q_scale"], data["z_scale"],
                      hutch, np.random.default_rng(9500 + probe_no),
                      config["allocation_directions_per_subspace"]))
        values[bank["bank_seed"]] = (np.asarray(rho), np.asarray(pi))
    pairs = []
    for i, left in enumerate(banks):
        for right in banks[i + 1:]:
            rho_l, pi_l = values[left["bank_seed"]]
            rho_r, pi_r = values[right["bank_seed"]]
            pairs.append({"bank_a": left["bank_seed"], "bank_b": right["bank_seed"],
                          "projector_overlap": float(np.trace(left["projector"] @
                               right["projector"]) / min(left["rank"], right["rank"])),
                          "rho_rmse": float(np.sqrt(np.mean((rho_l - rho_r) ** 2))),
                          "pi_rmse": float(np.sqrt(np.mean((pi_l - pi_r) ** 2)))})
    path.write_text(json.dumps({"train_probe_indices": indices.tolist(),
                                "pairs": pairs, "test_used": False}, indent=2) + "\n")
    return pairs


def summarize(config: dict, out: Path, geometry: list[dict],
              label_manifest: dict, pairs: list[dict]) -> dict:
    rows = []
    for manifest in geometry:
        bank_seed = manifest["bank_seed"]
        metrics = {}
        for variant in ("pm", "geometry", "labels"):
            run_dir = out / "runs" / variant
            if variant != "pm":
                run_dir /= str(bank_seed)
            metrics[variant] = [json.loads((run_dir / str(seed) / "metrics.json").read_text())
                                for seed in config["train_seeds"]]
        pair_rows = [row for row in pairs if bank_seed in (row["bank_a"], row["bank_b"])]
        row = {"system": config["system_name"], "bank_seed": bank_seed,
               "center_count": manifest["centers"], "rank": manifest["rank"],
               "construction_sec": manifest["construction_sec"],
               "extra_label_count": label_manifest["label_count"],
               "extra_label_generation_sec": label_manifest["label_generation_sec"],
               "projector_overlap": statistics.mean(p["projector_overlap"] for p in pair_rows),
               "rho_rmse": statistics.mean(p["rho_rmse"] for p in pair_rows),
               "pi_rmse": statistics.mean(p["pi_rmse"] for p in pair_rows)}
        for variant, variant_metrics in metrics.items():
            for metric in ("test_mse", "test_physical_residual_mean", "training_sec"):
                observed = [item[metric] for item in variant_metrics]
                row[f"{variant}_{metric}_mean"] = statistics.mean(observed)
                row[f"{variant}_{metric}_sd"] = statistics.stdev(observed)
        row["geometry_mse_gain_pct"] = 100 * (1 -
            row["geometry_test_mse_mean"] / row["pm_test_mse_mean"])
        row["geometry_residual_gain_pct"] = 100 * (1 -
            row["geometry_test_physical_residual_mean_mean"] /
            row["pm_test_physical_residual_mean_mean"])
        rows.append(row)
    csv_path = out.parent.parent / "outputs/result_tables" / (config["artifact_stem"] + ".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"protocol_id": config["protocol_id"], "system": config["system_name"],
              "source_scope": config["source_scope"], "banks": rows,
              "probe_pairs": pairs, "test_used_for_selection": False,
              "budget_axis": "same-host measured full geometry versus new label generation wall time",
              "geometry_gate_certified": False,
              "claim_boundary": "Supplementary independently specified system; exact source equations and JVP probes, but separate architecture and smaller geometry budget than submitted three-system cohorts. This does not certify the original Appendix J gate.",
              "source_sha256": {"config": sha(out.parent.parent /
                                      "configs" / (config["artifact_stem"] + ".json")),
                                "dataset": sha(out / "dataset.npz"),
                                "extra_labels": sha(out / "extra_labels.npz"),
                                "csv": sha(csv_path), "code": sha(Path(__file__))}}
    report_path = out.parent.parent / "audits" / (config["artifact_stem"] + ".json")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--stage", choices=("prepare", "train", "report", "all"), default="all")
    args = parser.parse_args()
    root, source_root, config_path = (path.resolve() for path in
                                     (args.root, args.source_root, args.config))
    config = json.loads(config_path.read_text())
    expected = {
        "ABOK_SHALLOW_WATER_EXTENSION_V1": (
            "shallow_water_2d",
            "implicit_surrogate.systems.field_equilibria.ShallowWater2DFreeSurfaceSystem"),
        "ABOK_NONLINEAR_RESISTOR_EXTENSION_V1": (
            "nonlinear_resistor_4x4",
            "rebuttal.systems.nonlinear_resistor.NonlinearResistorNetwork"),
        "ABOK_ALLEN_CAHN_EXTENSION_V1": (
            "allen_cahn_2d",
            "implicit_surrogate.systems.field_equilibria.AllenCahn2DEquilibriumSystem"),
        "ABOK_REACTION_TRANSPORT_EXTENSION_V1": (
            "reaction_transport_5x5",
            "rebuttal.systems.reaction_transport.ReactionTransportNetwork"),
        "ABOK_HYDRAULIC_PIPE_EXTENSION_V1": (
            "hydraulic_pipe_8x8",
            "rebuttal.systems.hydraulic_network.HydraulicPipeNetwork"),
    }
    if (config["protocol_id"] not in expected or
            config["bank_seeds"] != [101, 202, 303] or
            config["train_seeds"] != [0, 1, 2] or config["test_used_for_selection"] or
            (config["system_name"], config["source_system"]) !=
            expected.get(config["protocol_id"])):
        raise ValueError("Supplementary system lock changed")
    global PROTOCOL
    PROTOCOL = config["protocol_id"]
    out = root / "rebuttal_runs" / PROTOCOL
    system = source_system(source_root, config)
    if args.stage in ("prepare", "all"):
        make_dataset(system, config, out)
        with np.load(out / "dataset.npz", allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        geometry = [make_geometry(system, config, data, out / "geometry", seed)
                    for seed in config["bank_seeds"]]
        make_extra_labels(system, config, out, geometry)
        print(json.dumps({"stage": "prepare", "geometry": geometry}, indent=2), flush=True)
    if args.stage in ("train", "all"):
        with np.load(out / "dataset.npz", allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        with np.load(out / "extra_labels.npz", allow_pickle=False) as saved:
            extra = {key: saved[key] for key in saved.files}
        for seed in config["train_seeds"]:
            row = train_one(system, config, data, extra, None, "pm", seed,
                            args.device, out / "runs/pm" / str(seed))
            print(json.dumps({"variant": "pm", "seed": seed,
                              "mse": row["test_mse"]}), flush=True)
        for bank_seed in config["bank_seeds"]:
            with np.load(out / "geometry" / f"bank_{bank_seed}.npz", allow_pickle=False) as saved:
                bank = {key: saved[key] for key in saved.files}
            bank["bank_seed"] = bank_seed
            bank["rank"] = int(bank["rank"])
            for variant in ("geometry", "labels"):
                for seed in config["train_seeds"]:
                    row = train_one(system, config, data, extra, bank, variant,
                                    seed, args.device, out / "runs" / variant /
                                    str(bank_seed) / str(seed))
                    print(json.dumps({"variant": variant, "bank": bank_seed,
                                      "seed": seed, "mse": row["test_mse"]}), flush=True)
    if args.stage in ("report", "all"):
        with np.load(out / "dataset.npz", allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        geometry = [json.loads((out / "geometry" / f"bank_{seed}.json").read_text())
                    for seed in config["bank_seeds"]]
        banks = []
        for manifest in geometry:
            with np.load(out / "geometry" / f"bank_{manifest['bank_seed']}.npz",
                         allow_pickle=False) as saved:
                bank = {key: saved[key] for key in saved.files}
            bank["bank_seed"] = manifest["bank_seed"]
            bank["rank"] = int(bank["rank"])
            banks.append(bank)
        pairs = shared_probe_report(system, config, data, banks, out)
        labels = json.loads((out / "extra_labels.json").read_text())
        report = summarize(config, out, geometry, labels, pairs)
        print(json.dumps({"status": "COMPLETE", "banks": report["banks"]}, indent=2))


if __name__ == "__main__":
    main()

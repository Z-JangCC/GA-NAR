from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .. import __version__
from ..core.artifacts import ArtifactStore
from ..core.hashing import sha256_array, sha256_file
from ..core.exceptions import ArtifactMismatchError, BranchContinuationError
from ..core.protocol import active_protocol_id
from ..core.random import RandomManager, seed_torch
from ..data.standardization import Standardizer
from ..evaluation.computational_cost import batch_one_latency, multiply_accumulate_count, parameter_count
from ..evaluation.paired_statistics import paired_summary
from ..evaluation.prediction_metrics import evaluate_predictions
from ..models.parameter_matching import find_parameter_matched_width
from ..models.registry import MODEL_SPECS, build_model
from ..pipeline.reports import write_csv, write_paper_outputs, write_verification_reports
from ..pipeline.audit import run_audit
from ..pipeline.stages import BenchmarkContext, build_context, run_jvp_preflight, run_system_sensitivity
from ..representation.representation_sensitivity import estimate_representation_sensitivity
from ..representation.sensitivity_alignment import centered_sensitivity_cosine_distance
from ..representation.whitening import fit_ridge_whitening
from ..sensitivity.directions import generate_probe_directions
from ..sensitivity.directional_jacobian_variation import estimate_directional_variation
from ..sensitivity.sensitivity_matrix import build_sensitivity_matrices
from ..solvers.continuation_power_flow import ContinuationPowerFlowSolver
from ..training.trainer import Trainer, initialize_paired_models


def _root_from_env(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default))


def _artifact_root() -> Path:
    return _root_from_env("IMPLICIT_SURROGATE_ARTIFACT_ROOT", "artifacts")


def _result_root() -> Path:
    return _root_from_env("IMPLICIT_SURROGATE_RESULTS_ROOT", "results")


def _paper_root() -> Path:
    return _root_from_env("IMPLICIT_SURROGATE_PAPER_ROOT", "paper_outputs")


def _verification_root() -> Path:
    return _root_from_env("IMPLICIT_SURROGATE_VERIFICATION_ROOT", "verification")


def _paper_assets_root() -> Path:
    return _root_from_env("IMPLICIT_SURROGATE_PAPER_ASSETS_ROOT", "paper_assets")


def environment_check() -> dict:
    values = {"software_version": __version__, "study_protocol_id": active_protocol_id(), "python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__}
    print(json.dumps(values, indent=2))
    return values


def _write_canonical_npz(path: Path, arrays: dict[str, np.ndarray], metadata: dict) -> Path:
    """Write a formal dataset view without allowing silent replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(path.suffix + ".metadata.json")
    if path.exists() or sidecar.exists():
        if not path.exists() or not sidecar.exists():
            raise ArtifactMismatchError(f"incomplete canonical artifact: {path}")
        existing = json.loads(sidecar.read_text())
        if existing.get("formal_flag") is not True or existing.get("configuration_hash") != metadata.get("configuration_hash"):
            raise ArtifactMismatchError(f"canonical artifact metadata mismatch: {path}")
        if existing.get("artifact_sha256") != sha256_file(path):
            raise ArtifactMismatchError(f"canonical artifact payload hash mismatch: {path}")
        return path
    np.savez_compressed(path, **arrays)
    payload = dict(metadata)
    payload["array_sha256"] = {name: sha256_array(value) for name, value in arrays.items()}
    payload["artifact_sha256"] = sha256_file(path)
    sidecar.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return path


def _write_canonical_json(path: Path, payload: object, metadata: dict, *, refresh_metadata: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(path.suffix + ".metadata.json")
    if path.exists() or sidecar.exists():
        if not path.exists() or not sidecar.exists():
            raise ArtifactMismatchError(f"incomplete canonical artifact: {path}")
        existing = json.loads(sidecar.read_text())
        if existing.get("formal_flag") is not True or (existing.get("configuration_hash") != metadata.get("configuration_hash") and not refresh_metadata):
            raise ArtifactMismatchError(f"canonical artifact metadata mismatch: {path}")
        if existing.get("artifact_sha256") != sha256_file(path):
            raise ArtifactMismatchError(f"canonical artifact payload hash mismatch: {path}")
        if refresh_metadata and existing.get("configuration_hash") != metadata.get("configuration_hash"):
            refreshed = dict(metadata)
            refreshed["artifact_sha256"] = sha256_file(path)
            sidecar.write_text(json.dumps(refreshed, indent=2, sort_keys=True, default=str))
        return path
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    sidecar_payload = dict(metadata)
    sidecar_payload["artifact_sha256"] = sha256_file(path)
    sidecar.write_text(json.dumps(sidecar_payload, indent=2, sort_keys=True, default=str))
    return path


def persist_context_artifacts(context: BenchmarkContext, *, mode: str, session: str) -> dict[str, str]:
    """Freeze arrays and metadata before any downstream model stage."""
    artifact_root = _artifact_root()
    store = ArtifactStore(artifact_root, mode=mode)
    metadata = store.metadata(
        benchmark_name=context.benchmark_name,
        pipeline_stage="dataset_and_random_freeze",
        random_seed=context.dataset.metadata.get("seed") if context.dataset is not None else None,
        configuration={"protocol": context.protocol.identifier, "benchmark": context.benchmark_name, "session": session},
        status="FAILED_PRECONDITION" if context.dataset is None else "FROZEN",
    )
    if mode == "formal" and context.benchmark_name == "ieee118" and hasattr(context.system, "case"):
        case = context.system.case
        case_path = artifact_root / "frozen_inputs" / "case118.npz"
        case_metadata = store.metadata(
            benchmark_name="ieee118",
            pipeline_stage="case_data_freeze",
            random_seed=None,
            configuration={"protocol": context.protocol.identifier, "case": "case118", "internal_case_sha256": case.internal_case_sha256, "state_definition": context.protocol.ieee_state_definition},
            input_artifact_hashes=[sha256_file(case_path)] if case_path.exists() else [],
            status="FROZEN",
        )
        _write_canonical_json(
            artifact_root / "datasets" / "case118_frozen.json",
            {"base_mva": case.base_mva, "source": case.source, "source_version": case.source_version, "original_file_sha256": case.original_file_sha256, "internal_case_sha256": case.internal_case_sha256, "bus": case.bus.tolist(), "generator": case.generator.tolist(), "branch": case.branch.tolist()},
            case_metadata,
        )
    if context.dataset is None:
        path = store.write_json(f"{session}/{context.benchmark_name}_status.json", context.status, metadata)
        if mode == "formal":
            status_metadata = store.metadata(
                benchmark_name=context.benchmark_name,
                pipeline_stage="dataset_precondition_status",
                random_seed=None,
                configuration={"protocol": context.protocol.identifier, "benchmark": context.benchmark_name, "status": context.status.get("dataset", "FAILED_PRECONDITION")},
                input_artifact_hashes=[],
                status="FAILED_PRECONDITION",
            )
            _write_canonical_json(artifact_root / "datasets" / context.benchmark_name / "status.json", context.status, status_metadata, refresh_metadata=True)
        return {"status": str(path)}
    dataset = context.dataset
    arrays = {
        "train_q_phys": dataset.train.q_phys,
        "train_z_phys": dataset.train.z_phys,
        "prediction_q_phys": dataset.prediction.q_phys,
        "prediction_z_phys": dataset.prediction.z_phys,
        "sensitivity_q_phys": dataset.sensitivity.q_phys,
        "sensitivity_z_phys": dataset.sensitivity.z_phys,
        "validation_q_phys": dataset.validation.q_phys,
        "validation_z_phys": dataset.validation.z_phys,
        "test_q_phys": dataset.test.q_phys,
        "test_z_phys": dataset.test.z_phys,
        "probe_q_phys": dataset.representation_probe.q_phys,
        "probe_z_phys": dataset.representation_probe.z_phys,
        "prediction_x_std": dataset.prediction.x_std,
        "prediction_y_std": dataset.prediction.y_std,
        "sensitivity_x_std": dataset.sensitivity.x_std,
        "sensitivity_y_std": dataset.sensitivity.y_std,
        "validation_x_std": dataset.validation.x_std,
        "validation_y_std": dataset.validation.y_std,
        "test_x_std": dataset.test.x_std,
        "test_y_std": dataset.test.y_std,
        "probe_x_std": dataset.representation_probe.x_std,
        "probe_y_std": dataset.representation_probe.y_std,
        "train_sample_ids": dataset.train.sample_ids,
        "prediction_sample_ids": dataset.prediction.sample_ids,
        "sensitivity_sample_ids": dataset.sensitivity.sample_ids,
        "validation_sample_ids": dataset.validation.sample_ids,
        "test_sample_ids": dataset.test.sample_ids,
        "probe_sample_ids": dataset.representation_probe.sample_ids,
        "q_mean": dataset.standardization.q_mean,
        "q_std": dataset.standardization.q_std,
        "z_mean": dataset.standardization.z_mean,
        "z_std": dataset.standardization.z_std,
        "retained_q_indices": dataset.standardization.retained_q_indices,
        "removed_q_indices": dataset.standardization.removed_q_indices,
        "reference_activation_ids": dataset.reference_activation_ids if dataset.reference_activation_ids is not None else np.empty(0, dtype=np.int64),
    }
    metadata["array_sha256"] = {name: sha256_array(value) for name, value in arrays.items()}
    data_path = store.write_npz(f"{session}/{context.benchmark_name}_dataset.npz", arrays, metadata)
    if mode == "formal":
        canonical_root = artifact_root / "datasets" / context.benchmark_name
        split_arrays = {
            "train": dataset.train,
            "prediction": dataset.prediction,
            "sensitivity": dataset.sensitivity,
            "validation": dataset.validation,
            "test": dataset.test,
            "representation_probe": dataset.representation_probe,
        }
        for split_name, split in split_arrays.items():
            split_metadata = store.metadata(
                benchmark_name=context.benchmark_name,
                pipeline_stage=f"dataset_freeze_{split_name}",
                random_seed=dataset.metadata.get("seed"),
                configuration={"protocol": context.protocol.identifier, "benchmark": context.benchmark_name, "split": split_name, "count": len(split)},
                input_artifact_hashes=[sha256_file(data_path)],
                status="FROZEN",
            )
            _write_canonical_npz(
                canonical_root / f"{context.benchmark_name}_{split_name}.npz",
                {"q_phys": split.q_phys, "z_phys": split.z_phys, "x_std": split.x_std, "y_std": split.y_std, "sample_ids": split.sample_ids},
                split_metadata,
            )
        stats_metadata = store.metadata(
            benchmark_name=context.benchmark_name,
            pipeline_stage="standardization_freeze",
            random_seed=dataset.metadata.get("seed"),
            configuration={"protocol": context.protocol.identifier, "benchmark": context.benchmark_name, "split": "training_only"},
            input_artifact_hashes=[sha256_file(data_path)],
            status="FROZEN",
        )
        _write_canonical_json(
            canonical_root / "standardization_statistics.json",
            {"q_mean": dataset.standardization.q_mean.tolist(), "q_std": dataset.standardization.q_std.tolist(), "z_mean": dataset.standardization.z_mean.tolist(), "z_std": dataset.standardization.z_std.tolist(), "retained_q_indices": dataset.standardization.retained_q_indices.tolist(), "removed_q_indices": dataset.standardization.removed_q_indices.tolist()},
            stats_metadata,
        )
    direction_arrays = {"unit_directions": context.geometry_directions.unit_directions, "rademacher_probes": context.geometry_directions.rademacher_probes}
    direction_metadata = store.metadata(benchmark_name=context.benchmark_name, pipeline_stage="random_artifacts_freeze", random_seed=context.geometry_directions.metadata["seed"], configuration=context.geometry_directions.metadata, input_artifact_hashes=[sha256_array(value) for value in arrays.values()], status="FROZEN")
    direction_metadata["array_sha256"] = {name: sha256_array(value) for name, value in direction_arrays.items()}
    direction_path = store.write_npz(f"{session}/{context.benchmark_name}_geometry_directions.npz", direction_arrays, direction_metadata)
    return {"dataset": str(data_path), "directions": str(direction_path)}


def _model_registry_names(context: BenchmarkContext) -> list[str]:
    if context.dataset is None:
        return []
    names = ["relu_mlp", "swiglu_mlp"]
    if context.subspace is None or context.status.get("system_sensitivity") != "RESOLVED":
        return names
    names.extend(["parameter_matched_swiglu", "subspace_only_sensitivity_model"])
    if context.status.get("local_nonlinearity") == "RESOLVED":
        names.extend(["random_subspace_sensitivity_model", "full_sensitivity_informed_model"])
    return names


def _build_model_for_context(context: BenchmarkContext, name: str, *, seed: int = 0, matched_width: int | None = None):
    input_dimension = context.dataset.train.x_std.shape[1]
    output_dimension = context.dataset.train.y_std.shape[1]
    basis = context.subspace.basis if context.subspace is not None else None
    seed_torch(seed)
    return build_model(name, input_dimension, output_dimension, basis, seed=seed, matched_width=matched_width)


def train_surrogates(context: BenchmarkContext, *, mode: str = "smoke", output_root: str | Path = "artifacts", model_names: tuple[str, ...] | None = None) -> tuple[list[dict], dict[str, dict]]:
    if context.dataset is None:
        return [], {}
    names = _model_registry_names(context)
    if model_names is not None:
        names = [name for name in names if name in set(model_names)]
    if context.subspace is not None:
        full_template = _build_model_for_context(context, "full_sensitivity_informed_model", seed=999)
        matched_width = find_parameter_matched_width(context.dataset.train.x_std.shape[1], context.dataset.train.y_std.shape[1], parameter_count(full_template))
    else:
        matched_width = None
    max_epochs = 4 if mode == "smoke" else 300
    patience = 2 if mode == "smoke" else 30
    formal_seeds = [0] if mode == "smoke" else [0, 1, 2]
    requested_device = os.environ.get("IMPLICIT_SURROGATE_TRAIN_DEVICE", "cpu")
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        requested_device = "cpu"
    trainer = Trainer(max_epochs=max_epochs, patience=patience, device=requested_device)
    local = context.local_nonlinearity
    activity_x = None
    activity_target = None
    if local is not None and local.status == "RESOLVED":
        activity_x = context.dataset.sensitivity.x_std[local.active_indices]
        activity_target = local.target
    lambda_value = 0.0
    if activity_x is not None and context.subspace is not None:
        # Tuning is isolated from formal seeds and uses validation MSE only.
        tuning_scores = []
        for candidate in (0.1, 0.3, 1.0):
            tuning_model = _build_model_for_context(context, "full_sensitivity_informed_model", seed=999)
            tuning_result = trainer.fit(tuning_model, context.dataset.train.x_std, context.dataset.train.y_std, context.dataset.validation.x_std, context.dataset.validation.y_std, activity_x=activity_x, activity_target=activity_target, local_nonlinearity_loss_weight=float(candidate), seed=999)
            tuning_scores.append((float(candidate), tuning_result.best_validation_mse))
        lambda_value = min(tuning_scores, key=lambda item: item[1])[0]
    rows: list[dict] = []
    records: dict[str, dict] = {}
    session = str(int(time.time() * 1e6))
    if output_root == "artifacts":
        output_root = _artifact_root()
    checkpoint_root = Path(output_root) / ("formal_runs" if mode == "formal" else "smoke_runs") / "checkpoints" / session
    artifact_store = ArtifactStore(output_root, mode=mode)
    input_artifact_hashes = [
        sha256_array(context.dataset.train.x_std),
        sha256_array(context.dataset.train.y_std),
        sha256_array(context.dataset.validation.x_std),
        sha256_array(context.dataset.validation.y_std),
    ]
    for seed in formal_seeds:
        models = {}
        # GA variants are initialized as a paired treatment family.
        paired_names = [name for name in ("full_sensitivity_informed_model", "random_subspace_sensitivity_model", "subspace_only_sensitivity_model") if name in names]
        paired_models = []
        for name in paired_names:
            paired_models.append(_build_model_for_context(context, name, seed=seed))
            models[name] = paired_models[-1]
        if paired_models:
            initialize_paired_models(paired_models, seed)
        for name in names:
            if name in models:
                model = models[name]
            else:
                model = _build_model_for_context(context, name, seed=seed, matched_width=matched_width)
            is_activity_model = name in {"full_sensitivity_informed_model", "random_subspace_sensitivity_model"}
            loss_weight = lambda_value if is_activity_model else 0.0
            checkpoint_path = checkpoint_root / f"{context.benchmark_name}_{name}_seed{seed}.pt"
            result = trainer.fit(
                model,
                context.dataset.train.x_std,
                context.dataset.train.y_std,
                context.dataset.validation.x_std,
                context.dataset.validation.y_std,
                activity_x=activity_x if is_activity_model else None,
                activity_target=activity_target if is_activity_model else None,
                local_nonlinearity_loss_weight=loss_weight,
                seed=seed,
                checkpoint_path=checkpoint_path,
                # Q1 is independent of the geometry-informed model gate.  The
                # ordinary formal baselines therefore always retain the full
                # training trajectory needed for initial/mid/best analysis.
                save_epoch_checkpoints=mode == "formal" and name in {"relu_mlp", "swiglu_mlp"},
            )
            if result.checkpoint_path is not None:
                checkpoint_configuration = {
                    "protocol": context.protocol.identifier,
                    "benchmark": context.benchmark_name,
                    "model": name,
                    "seed": seed,
                    "mode": mode,
                    "session": session,
                    "trainer": {
                        "learning_rate": trainer.learning_rate,
                        "weight_decay": trainer.weight_decay,
                        "prediction_batch_size": trainer.prediction_batch_size,
                        "local_target_batch_size": trainer.local_target_batch_size,
                        "max_epochs": trainer.max_epochs,
                        "patience": trainer.patience,
                        "device": str(trainer.device),
                    },
                    "lambda": loss_weight,
                }
                checkpoint_metadata = artifact_store.metadata(
                    benchmark_name=context.benchmark_name,
                    pipeline_stage="formal_training_checkpoint" if mode == "formal" else "smoke_training_checkpoint",
                    random_seed=seed,
                    configuration=checkpoint_configuration,
                    input_artifact_hashes=input_artifact_hashes,
                    status="CHECKPOINT_BEST",
                )
                artifact_store.write_metadata_sidecar(result.checkpoint_path, checkpoint_metadata)
                epoch_directory = Path(result.checkpoint_path).with_suffix("")
                if epoch_directory.exists():
                    initial_path = epoch_directory / "initial.pt"
                    if initial_path.exists():
                        initial_metadata = dict(checkpoint_metadata)
                        initial_metadata["status"] = "CHECKPOINT_INITIAL"
                        initial_metadata["checkpoint_kind"] = "initial"
                        artifact_store.write_metadata_sidecar(initial_path, initial_metadata)
                    for epoch_path in sorted(epoch_directory.glob("epoch_*.pt")):
                        epoch_metadata = dict(checkpoint_metadata)
                        epoch_metadata["pipeline_stage"] = checkpoint_metadata["pipeline_stage"]
                        epoch_metadata["status"] = "CHECKPOINT_EPOCH"
                        epoch_metadata["checkpoint_epoch"] = int(epoch_path.stem.split("_")[-1])
                        artifact_store.write_metadata_sidecar(epoch_path, epoch_metadata)
            metrics = evaluate_predictions(model, context.dataset.test, context.system, context.dataset.standardization)
            row = {"benchmark": context.benchmark_name, "model": name, "seed": seed, "display_name": next(spec.display_name for spec in MODEL_SPECS if spec.registry_name == name), "best_epoch": result.best_epoch, "lambda": loss_weight, "test_mse": metrics["mse"], "test_physical_residual": metrics["physical_residual"], "validation_mse": result.best_validation_mse, "parameters": parameter_count(model), "macs": multiply_accumulate_count(model, context.dataset.train.x_std.shape[1]), "latency_us": batch_one_latency(model, context.dataset.train.x_std.shape[1], warmup=2 if mode == "smoke" else 100, measurements=5 if mode == "smoke" else 1000), "status": "RESOLVED"}
            rows.append(row)
            records[f"{name}:{seed}"] = {"model": model, "training_result": result, "row": row}
    return rows, records


def run_representation_analysis(
    context: BenchmarkContext,
    records: dict[str, dict],
    *,
    mode: str = "smoke",
    artifact_session: str | None = None,
    output_root: str | Path = "artifacts",
) -> list[dict]:
    if output_root == "artifacts":
        output_root = _artifact_root()
    protocol = context.protocol
    def unavailable_rows(reason: str, scales: tuple[float | None, ...] = (None,)) -> list[dict]:
        return [
            {"benchmark": context.benchmark_name, "model": model, "seed": seed, "layer": layer, "checkpoint": checkpoint, "scale": scale, "alignment": np.nan, "D_align": np.nan, "split_half_relative_error": np.nan, "split_half_snr": np.nan, "system_split_half_relative_error": np.nan, "system_split_half_snr": np.nan, "status": "NOT_APPLICABLE", "reason": reason}
            for scale in scales
            for model in ("relu_mlp", "swiglu_mlp")
            for seed in (0, 1, 2)
            for layer in ("Early", "Middle", "Late")
            for checkpoint in ("initial", "mid", "best")
        ]
    if context.dataset is None:
        return unavailable_rows("dataset precondition failed")
    model_names = ["relu_mlp", "swiglu_mlp"]
    available = [key for key in records if any(key.startswith(name + ":") for name in model_names)]
    if not available:
        return unavailable_rows("ordinary baseline checkpoints unavailable")
    if context.final_variation is None:
        return unavailable_rows("system probe variation unavailable")
    if context.status.get("system_sensitivity") != "RESOLVED":
        return unavailable_rows(
            "system sensitivity reliability gate unresolved; representation alignment is not applicable"
        )

    # A resolved system gate selects h*; only then may representation probes
    # consume the system-derived supervision.
    analysis_scales = (
        (float(context.selected_scale),)
        if context.selected_scale is not None
        else tuple(float(scale) for scale in context.final_variation.scales)
    )
    probe_centers = min(protocol.representation_probe_centers if mode == "formal" else 16, len(context.dataset.representation_probe))
    probe_x = context.dataset.representation_probe.x_std[:probe_centers]
    probe_states = context.dataset.representation_probe.z_phys[:probe_centers]
    probe_parameters = context.dataset.representation_probe.q_phys[:probe_centers]
    input_dimension = probe_x.shape[1]
    probe_dirs = generate_probe_directions(probe_centers, input_dimension, directions_per_center=protocol.representation_directions_per_center, seed=7000 if context.benchmark_name == "synthetic" else 7001)
    manager = RandomManager(7100 if context.benchmark_name == "synthetic" else 7101)
    probes = manager.rademacher((probe_centers, protocol.representation_directions_per_center, protocol.representation_num_rademacher_probes, input_dimension))
    if artifact_session is not None:
        store = ArtifactStore(output_root, mode=mode)
        metadata = store.metadata(
            benchmark_name=context.benchmark_name,
            pipeline_stage="representation_probe_freeze",
            random_seed=7000 if context.benchmark_name == "synthetic" else 7001,
            configuration={"protocol": protocol.identifier, "probe_centers": probe_centers, "directions_per_center": protocol.representation_directions_per_center, "num_rademacher_probes": protocol.representation_num_rademacher_probes, "direction_seed": 7000 if context.benchmark_name == "synthetic" else 7001, "probe_seed": 7100 if context.benchmark_name == "synthetic" else 7101, "analysis_scales": analysis_scales, "mode": mode},
            status="FROZEN",
        )
        store.write_npz(
            f"{artifact_session}/{context.benchmark_name}_representation_probes.npz",
            {"unit_directions": probe_dirs, "rademacher_probes": probes},
            metadata,
        )
    stats = context.dataset.standardization
    # System side is recomputed on exactly the retained probe pair population.
    if context.benchmark_name == "ieee118":
        solve_target = lambda parameter, initial_state, center_parameter: context.system.continue_between(center_parameter, initial_state, parameter)
    else:
        solve_target = lambda parameter, initial_state, center_parameter: context.system.solve_state(parameter, initial_state=initial_state)
    system_variation = estimate_directional_variation(
        context.system, probe_x, probe_states, probe_parameters, stats.q_std, stats.z_std,
        stats.retained_q_indices, probe_dirs, probes, scales=analysis_scales,
        solve_target=solve_target,
        estimator=protocol.ieee_geometry_estimator if context.benchmark_name == "ieee118" else protocol.geometry_estimator,
        parallel_workers=protocol.geometry_parallel_workers if context.benchmark_name == "ieee118" else 1,
    )
    probe_flat_directions = probe_dirs.reshape(-1, input_dimension)
    directions_per_center = protocol.representation_directions_per_center
    half_pairs = (probe_centers // 2) * directions_per_center

    def split_metrics(energies: np.ndarray, mask: np.ndarray, centered: np.ndarray) -> tuple[float, float]:
        first_mask = np.zeros(mask.size, dtype=bool)
        first_mask[:half_pairs] = True
        second_mask = np.zeros(mask.size, dtype=bool)
        second_mask[half_pairs:] = True
        _, _, first_centered = build_sensitivity_matrices(energies, probe_flat_directions, mask & first_mask)
        _, _, second_centered = build_sensitivity_matrices(energies, probe_flat_directions, mask & second_mask)
        error = float(np.linalg.norm(first_centered - second_centered) / (0.5 * (np.linalg.norm(first_centered) + np.linalg.norm(second_centered)) + 1e-12))
        snr = float(np.linalg.norm(centered) / (0.5 * np.linalg.norm(first_centered - second_centered) + 1e-12))
        return error, snr

    output = []
    layers = {"Early": "block1_output", "Middle": "block2_output", "Late": "block4_output"}
    for scale in analysis_scales:
        scale_estimate = system_variation.sensitivity_estimates[scale]
        system_mask = system_variation.valid_pair_mask & np.isfinite(system_variation.energies[scale])
        try:
            if system_variation.split_matrices is not None and scale in system_variation.split_matrices:
                first_centered, second_centered = system_variation.split_matrices[scale]
                system_error = float(np.linalg.norm(first_centered - second_centered) / (0.5 * (np.linalg.norm(first_centered) + np.linalg.norm(second_centered)) + 1e-12))
                system_snr = float(np.linalg.norm(scale_estimate.centered_matrix) / (0.5 * np.linalg.norm(first_centered - second_centered) + 1e-12))
            else:
                system_error, system_snr = split_metrics(system_variation.energies[scale], system_mask, scale_estimate.centered_matrix)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            system_error, system_snr = float("inf"), 0.0
        system_reliable = system_variation.invalid_rate <= protocol.invalid_pair_threshold and system_error <= protocol.reliability_relative_error and system_snr >= protocol.reliability_snr
        for key in sorted(available):
            name, seed_text = key.split(":")
            seed = int(seed_text)
            record = records[key]
            checkpoint_entries = [("best", record["model"].state_dict())]
            training_result = record.get("training_result")
            checkpoint_path = training_result.checkpoint_path if training_result is not None else None
            if checkpoint_path is not None:
                epoch_directory = Path(checkpoint_path).with_suffix("")
                best_epoch = int(training_result.best_epoch)
                initial_path = epoch_directory / "initial.pt"
                mid_path = epoch_directory / f"epoch_{best_epoch // 2:04d}.pt"
                if not mid_path.exists():
                    mid_path = epoch_directory / f"epoch_{best_epoch // 2 + 1:04d}.pt"
                if initial_path.exists():
                    initial_payload = torch.load(initial_path, map_location="cpu", weights_only=False)
                    checkpoint_entries.insert(0, ("initial", initial_payload["model_state"]))
                if mid_path.exists():
                    mid_payload = torch.load(mid_path, map_location="cpu", weights_only=False)
                    checkpoint_entries.insert(1 if checkpoint_entries and checkpoint_entries[0][0] == "initial" else 0, ("mid", mid_payload["model_state"]))
            checkpoint_names = {checkpoint_name for checkpoint_name, _ in checkpoint_entries}
            missing_checkpoints = [checkpoint_name for checkpoint_name in ("initial", "mid", "best") if checkpoint_name not in checkpoint_names]
            for checkpoint_name in missing_checkpoints:
                for layer_label in layers:
                    output.append({"benchmark": context.benchmark_name, "model": name, "seed": seed, "layer": layer_label, "checkpoint": checkpoint_name, "scale": scale, "alignment": np.nan, "D_align": np.nan, "split_half_relative_error": np.nan, "split_half_snr": np.nan, "system_split_half_relative_error": system_error, "system_split_half_snr": system_snr, "status": "NOT_APPLICABLE", "reason": "checkpoint unavailable"})
            for checkpoint_name, state_dict in checkpoint_entries:
                model = copy.deepcopy(record["model"])
                model.load_state_dict(state_dict)
                model = model.double()
                reference_x = context.dataset.prediction.x_std[: min(1024, len(context.dataset.prediction))]
                with torch.no_grad():
                    model_device = next(model.parameters()).device
                    _, activation_dict = model(torch.as_tensor(reference_x, dtype=torch.float64, device=model_device), return_activations=True)
                for layer_label, layer_name in layers.items():
                    if not system_reliable:
                        output.append({"benchmark": context.benchmark_name, "model": name, "seed": seed, "layer": layer_label, "checkpoint": checkpoint_name, "scale": scale, "alignment": np.nan, "D_align": np.nan, "split_half_relative_error": np.nan, "split_half_snr": np.nan, "system_split_half_relative_error": system_error, "system_split_half_snr": system_snr, "status": "NOT_APPLICABLE", "reason": "system probe reliability failed"})
                        continue
                    reason = None
                    split_error = float("nan")
                    snr = float("nan")
                    alignment = float("nan")
                    try:
                        activation_reference = activation_dict[layer_name].cpu().numpy()
                        whitening = fit_ridge_whitening(activation_reference)
                        representation = estimate_representation_sensitivity(
                            model,
                            probe_x,
                            probe_dirs,
                            probes,
                            layer_name,
                            whitening,
                            selected_scale=scale,
                            valid_pair_mask=system_mask,
                            estimator=protocol.representation_estimator,
                        )
                        split_error, snr = split_metrics(representation.energies, representation.valid_pair_mask, representation.centered_matrix)
                        network_reliable = representation.invalid_rate <= protocol.invalid_pair_threshold and split_error <= protocol.reliability_relative_error and snr >= protocol.reliability_snr
                        if system_reliable and network_reliable:
                            alignment = centered_sensitivity_cosine_distance(scale_estimate.centered_matrix, representation.centered_matrix)
                        elif not system_reliable:
                            reason = "system probe reliability failed"
                        else:
                            reason = "network probe reliability failed"
                    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                        reason = f"representation sensitivity unavailable: {exc}"
                    output.append({"benchmark": context.benchmark_name, "model": name, "seed": seed, "layer": layer_label, "checkpoint": checkpoint_name, "scale": scale, "alignment": alignment, "D_align": alignment, "split_half_relative_error": split_error, "split_half_snr": snr, "system_split_half_relative_error": system_error, "system_split_half_snr": system_snr, "status": "RESOLVED" if np.isfinite(alignment) else "NOT_APPLICABLE", "reason": reason or ""})
    return output


def run_cpf(
    context: BenchmarkContext,
    records: dict[str, dict] | None = None,
    *,
    mode: str = "smoke",
    artifact_session: str | None = None,
    output_root: str | Path = "artifacts",
) -> list[dict]:
    if output_root == "artifacts":
        output_root = _artifact_root()
    if context.benchmark_name != "ieee118" or context.dataset is None:
        return [{"benchmark": context.benchmark_name, "status": "NOT_APPLICABLE"}]
    ray_count = 8 if mode == "smoke" else 128
    manager = RandomManager(8100)
    raw = np.abs(manager.normal((ray_count, context.system.parameter_dimension)))
    directions = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    if artifact_session is not None:
        store = ArtifactStore(output_root, mode=mode)
        metadata = store.metadata(
            benchmark_name=context.benchmark_name,
            pipeline_stage="cpf_direction_freeze",
            random_seed=8100,
            configuration={"protocol": context.protocol.identifier, "ray_count": ray_count, "direction_seed": 8100, "mode": mode},
            status="FROZEN",
        )
        store.write_npz(f"{artifact_session}/{context.benchmark_name}_cpf_directions.npz", {"loading_directions": directions}, metadata)
    if mode == "smoke":
        solver_kwargs = {"step_size": 0.05, "max_steps": 300, "max_loading_parameter": 20.0}
        parallel_workers = 1
    else:
        solver_kwargs = {
            "step_size": context.protocol.cpf_step_size,
            "max_steps": context.protocol.cpf_max_steps,
            "max_loading_parameter": context.protocol.cpf_max_loading_parameter,
        }
        parallel_workers = context.protocol.cpf_parallel_workers
    rows = []
    successes = []
    def evaluate_ray(index_direction: tuple[int, np.ndarray]) -> tuple[int, object | None, str | None]:
        index, direction = index_direction
        try:
            result = ContinuationPowerFlowSolver(context.system, **solver_kwargs).identify_fold(direction)
            return index, result, None
        except (BranchContinuationError, np.linalg.LinAlgError, FloatingPointError, ValueError) as exc:
            return index, None, str(exc)

    indexed_results = []
    if parallel_workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=int(parallel_workers)) as executor:
            indexed_results = list(executor.map(evaluate_ray, enumerate(directions)))
    else:
        indexed_results = [evaluate_ray(item) for item in enumerate(directions)]
    for index, result, error in sorted(indexed_results, key=lambda item: item[0]):
        if result is None:
            rows.append({"benchmark": context.benchmark_name, "ray": index, "critical_loading_parameter": None, "success": False, "steps": 0, "message": error})
            continue
        rows.append({"benchmark": context.benchmark_name, "ray": index, "critical_loading_parameter": result.critical_loading_parameter, "success": result.success, "steps": result.steps, "message": result.message})
        if result.success:
            successes.append(result)
    success_rate = len(successes) / ray_count
    benchmark_status = "RESOLVED" if success_rate >= 0.95 else "UNRESOLVED"
    rows.append({"benchmark": context.benchmark_name, "status": benchmark_status, "cpf_success_rate": success_rate, "ray_count": ray_count})
    if benchmark_status != "RESOLVED" or not records:
        return rows

    # Build all three stress populations with the nominal train-only scaler.
    for loading_fraction in (0.50, 0.75, 0.90):
        parameters = []
        states = []
        try:
            for fold in successes:
                parameter = context.system.base_parameter + float(loading_fraction) * float(fold.critical_loading_parameter) * fold.loading_direction
                state = context.system.continue_to_parameter(parameter)
                parameters.append(parameter)
                states.append(state)
        except (BranchContinuationError, RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            rows.append({"benchmark": context.benchmark_name, "loading_fraction": loading_fraction, "status": "UNRESOLVED", "message": f"stress label continuation failed: {exc}"})
            return rows
        stress_split = Standardizer(context.dataset.standardization).split(
            np.asarray(parameters, dtype=np.float64),
            np.asarray(states, dtype=np.float64),
            np.arange(len(parameters), dtype=np.int64),
            {"split": "cpf_stress", "loading_fraction": loading_fraction},
        )
        for key in sorted(records):
            record = records[key]
            model = record["model"]
            name, seed_text = key.split(":")
            metrics = evaluate_predictions(model, stress_split, context.system, context.dataset.standardization)
            rows.append({
                "benchmark": context.benchmark_name,
                "model": name,
                "seed": int(seed_text),
                "loading_fraction": loading_fraction,
                "mse": metrics["mse"],
                "physical_residual": metrics["physical_residual"],
                "status": "RESOLVED",
            })
    return rows


def write_results(all_results: list[dict], representation_rows: list[dict], cpf_rows: list[dict], contexts: list[BenchmarkContext], *, output_root: str | Path | None = None) -> None:
    root = Path(output_root) if output_root is not None else _result_root()
    root.mkdir(exist_ok=True)
    write_csv(root / "nominal_prediction.csv", all_results)
    sensitivity_rows = []
    local_rows = []
    recovery_rows = []
    status_rows = []
    for context in contexts:
        sensitivity_rows.extend([{"benchmark": context.benchmark_name, "num_pairs": run["num_pairs"], "invalid_pair_rate": run["invalid_pair_rate"], "selected_scale": run["selection"].selected_scale, "scale_status": run["selection"].status, "system_status": run["status"], "reason": run.get("reason", "")} for run in context.geometry_runs])
        if not sensitivity_rows or not any(row["benchmark"] == context.benchmark_name for row in sensitivity_rows):
            sensitivity_rows.append({"benchmark": context.benchmark_name, "num_pairs": 0, "invalid_pair_rate": np.nan, "selected_scale": None, "scale_status": "NOT_APPLICABLE", "system_status": context.status.get("system_sensitivity", "NOT_APPLICABLE"), "reason": context.status.get("system_sensitivity_reason", "")})
        local_rows.append({"benchmark": context.benchmark_name, "q_act": getattr(context.local_nonlinearity, "q_act", np.nan), "mean_score": getattr(context.local_nonlinearity, "mean_score", np.nan), "status": getattr(context.local_nonlinearity, "status", context.status.get("local_nonlinearity", "NOT_APPLICABLE")), "reason": context.status.get("local_nonlinearity_reason", "")})
        recovery_rows.append({"benchmark": context.benchmark_name, "synthetic_subspace_recovery": context.synthetic_subspace_recovery, "status": context.status.get("system_sensitivity", "NOT_APPLICABLE")})
        status_rows.append({"benchmark": context.benchmark_name, **context.status, "selected_scale": context.selected_scale, "subspace_rank": getattr(context.subspace, "rank_used", None), "q_u": getattr(context.subspace, "q_u", None)})
    write_csv(root / "system_sensitivity.csv", sensitivity_rows)
    write_csv(root / "local_nonlinearity.csv", local_rows)
    allocation_rows = []
    for context in contexts:
        target = getattr(context, "ga_nrl_allocation", None)
        diagnostics = getattr(context, "ga_nrl_diagnostics", {}) or {}
        allocation_rows.append({
            "benchmark": context.benchmark_name,
            "rank": getattr(target, "rank", None),
            "num_centers": getattr(target, "num_centers", None),
            "valid_centers": diagnostics.get("valid_centers"),
            "mean_capacity": float(np.mean(target.total_capacity[target.valid_centers])) if target is not None and np.any(target.valid_centers) else np.nan,
            "conservation_max_error": diagnostics.get("conservation_max_error", np.nan),
            "conservation_pass": diagnostics.get("conservation_pass", False),
            "status": context.status.get("ga_nrl_allocation", "NOT_APPLICABLE"),
            "reason": context.status.get("ga_nrl_allocation_reason", ""),
        })
    write_csv(root / "ga_nrl_allocation.csv", allocation_rows)
    write_csv(root / "synthetic_subspace_recovery.csv", recovery_rows)
    write_csv(root / "experiment_status.csv", status_rows)
    write_csv(root / "representation_alignment.csv", representation_rows)
    write_csv(root / "stress_prediction.csv", cpf_rows)
    write_csv(root / "offline_preprocessing_cost.csv", [{"benchmark": context.benchmark_name, "stage": "system_sensitivity", "wall_clock_seconds": context.status.get("system_sensitivity_elapsed_seconds", np.nan), "status": context.status.get("system_sensitivity", "NOT_APPLICABLE")} for context in contexts])
    paired_rows = []
    for benchmark in sorted({row["benchmark"] for row in all_results}):
        rows = [row for row in all_results if row["benchmark"] == benchmark]
        for control in ("parameter_matched_swiglu", "random_subspace_sensitivity_model", "subspace_only_sensitivity_model"):
            full = [row for row in rows if row["model"] == "full_sensitivity_informed_model"]
            ctrl = [row for row in rows if row["model"] == control]
            if len(full) == len(ctrl) and len(full) > 0:
                full_map = {row["seed"]: row["test_mse"] for row in full}
                ctrl_map = {row["seed"]: row["test_mse"] for row in ctrl}
                common = sorted(set(full_map) & set(ctrl_map))
                if common:
                    summary = paired_summary([full_map[s] for s in common], [ctrl_map[s] for s in common])
                    paired_rows.append({"benchmark": benchmark, "full_model": "full_sensitivity_informed_model", "control_model": control, **summary})
    write_csv(root / "paired_comparisons.csv", paired_rows)
    write_csv(root / "efficiency.csv", [{key: row.get(key) for key in ("benchmark", "model", "seed", "parameters", "macs", "latency_us")} for row in all_results])
    reliability_rows = []
    for context in contexts:
        context_rows = []
        for run in context.geometry_runs:
            diagnostics = {item.scale: item for item in run["selection"].diagnostics}
            for scale, item in diagnostics.items():
                row = {
                    "benchmark": context.benchmark_name,
                    "num_pairs": run["num_pairs"],
                    "scale": scale,
                    "invalid_pair_rate": run["invalid_pair_rate"],
                    "split_half_relative_error": item.split_half_relative_error,
                    "split_half_snr": item.split_half_snr,
                    "adjacent_cosine_similarity": item.adjacent_cosine_similarity,
                    "adjacent_relative_error": item.adjacent_relative_error,
                    "reliable": item.reliable,
                    "qualifies_as_parent": item.qualifies_as_parent,
                    "selected_scale": run["selection"].selected_scale,
                    "scale_status": run["selection"].status,
                    "status": run["status"],
                }
                context_rows.append(row)
                reliability_rows.append(row)
        if not context_rows:
            row = {"benchmark": context.benchmark_name, "num_pairs": 0, "scale": None, "invalid_pair_rate": np.nan, "split_half_relative_error": np.nan, "split_half_snr": np.nan, "adjacent_cosine_similarity": None, "adjacent_relative_error": None, "reliable": False, "qualifies_as_parent": False, "selected_scale": None, "scale_status": "NOT_APPLICABLE", "status": context.status.get("system_sensitivity", "NOT_APPLICABLE"), "reason": context.status.get("system_sensitivity_reason", "")}
            context_rows.append(row)
            reliability_rows.append(row)
        write_csv(root / f"sensitivity_reliability_{context.benchmark_name}.csv", context_rows)
        write_csv(root / f"experiment_status_{context.benchmark_name}.csv", [{"benchmark": context.benchmark_name, **context.status, "selected_scale": context.selected_scale, "subspace_rank": getattr(context.subspace, "rank_used", None), "q_u": getattr(context.subspace, "q_u", None), "synthetic_subspace_recovery": context.synthetic_subspace_recovery}])
    write_csv(root / "sensitivity_reliability.csv", reliability_rows)


def _execute_pipeline(mode: str, target: str) -> int:
    """Execute one named pipeline stage with all prerequisite gates.

    The CLI is intentionally stage-oriented, but every stage receives a fresh
    context and therefore rebuilds only the frozen prerequisites it needs.
    This keeps commands useful in isolation while preserving the same gate
    transitions as ``run-all``.
    """
    contexts = []
    all_results = []
    representation_rows = []
    cpf_rows = []
    session = f"run_{int(time.time() * 1e6)}"
    frozen_artifacts = {}
    for benchmark in ("synthetic", "ieee118"):
        started = time.perf_counter()
        context = build_context(benchmark, mode=mode)
        frozen_artifacts[benchmark] = persist_context_artifacts(context, mode=mode, session=session)
        if target == "preflight":
            if context.dataset is not None:
                run_jvp_preflight(context)
            contexts.append(context)
            print(f"{benchmark}: {context.status}")
            continue
        context = run_system_sensitivity(context)
        contexts.append(context)
        records = {}
        needs_training = target in {"train", "analyze-representations", "run-cpf", "evaluate", "all"}
        if needs_training:
            rows, records = train_surrogates(context, mode=mode)
            all_results.extend(rows)
        if target in {"analyze-representations", "evaluate", "all"}:
            representation_rows.extend(run_representation_analysis(context, records, mode=mode, artifact_session=session))
        if target in {"run-cpf", "evaluate", "all"}:
            cpf_rows.extend(run_cpf(context, records, mode=mode, artifact_session=session))
        print(f"{benchmark}: {context.status} elapsed={time.perf_counter()-started:.2f}s")
    write_results(all_results, representation_rows, cpf_rows, contexts, output_root=_result_root())
    write_verification_reports(contexts, output_root=_verification_root())
    if target in {"analyze-representations", "run-cpf", "evaluate", "all"}:
        write_paper_outputs(contexts, all_results, output_root=_paper_root(), assets_root=_paper_assets_root(), representation_rows=representation_rows, cpf_rows=cpf_rows)
        # The allocation-only report is intentionally separate from the
        # historical surrogate/nonlinearity report.  It is emitted whenever a
        # context was evaluated so the paper artifact cannot hide gate status.
        allocation_report = _paper_root() / "ga_nrl_allocation_report.md"
        if not allocation_report.exists():
            allocation_report.write_text((Path("paper_outputs") / "ga_nrl_allocation_report.md").read_text() if (Path("paper_outputs") / "ga_nrl_allocation_report.md").exists() else "GA-NRL allocation-only report\n")
    audit = run_audit(".", artifact_root=_artifact_root(), results_root=_result_root(), paper_root=_paper_root(), verification_root=_verification_root(), paper_assets_root=_paper_assets_root())
    print(json.dumps({"software_version": __version__, "study_protocol_id": active_protocol_id(), "mode": mode, "target": target, "session": session, "frozen_artifacts": frozen_artifacts, "benchmarks": [context.status for context in contexts], "audit": audit}, indent=2, default=str))
    return 0


def prepare_data(mode: str = "smoke") -> int:
    """Freeze benchmark data and random artifacts without running downstream stages."""
    session = f"prepare_{int(time.time() * 1e6)}"
    frozen_artifacts = {}
    for benchmark in ("synthetic", "ieee118"):
        context = build_context(benchmark, mode=mode)
        frozen_artifacts[benchmark] = persist_context_artifacts(context, mode=mode, session=session)
        print(f"{benchmark}: {context.status if context.dataset is None else {'train_size': len(context.dataset.train), **context.dataset.metadata}}")
    print(json.dumps({"mode": mode, "target": "prepare-data", "session": session, "frozen_artifacts": frozen_artifacts}, indent=2, default=str))
    return 0


def run_all(mode: str) -> int:
    return _execute_pipeline(mode, "all")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="implicit-surrogate")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("environment-check")
    for command in ("prepare-data", "preflight", "estimate-sensitivity", "train", "analyze-representations", "run-cpf", "evaluate"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
        command_parser.add_argument("--protocol", choices=("17.0", "17.1"), default=None)
    run_all_parser = subparsers.add_parser("run-all")
    run_all_parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    run_all_parser.add_argument("--protocol", choices=("17.0", "17.1"), default=None)
    args = parser.parse_args(argv)
    if getattr(args, "protocol", None) == "17.1":
        os.environ["IMPLICIT_SURROGATE_PROTOCOL_ID"] = "GA-NRL-17.1-RE-FROZEN"
    elif getattr(args, "protocol", None) == "17.0":
        os.environ["IMPLICIT_SURROGATE_PROTOCOL_ID"] = "GA-NRL-17.0-FINAL-FROZEN"
    if args.command == "environment-check":
        environment_check(); return 0
    if args.command == "run-all":
        return run_all(args.mode)
    if args.command == "prepare-data":
        return prepare_data(args.mode)
    return _execute_pipeline(args.mode, args.command)


if __name__ == "__main__":
    raise SystemExit(main())

"""Rebuild the V17.1 result database from immutable Synthetic checkpoints.

The IEEE benchmark is retrained after the V17.1 matrix-estimator and activity
direction re-freeze. Synthetic checkpoints are reused only because its model
protocol and resolved geometry result are unchanged; every downstream report
is regenerated from fresh V17.1 contexts.
"""

from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from implicit_surrogate.core.protocol import active_protocol_id
from implicit_surrogate.evaluation.computational_cost import batch_one_latency, multiply_accumulate_count, parameter_count
from implicit_surrogate.evaluation.prediction_metrics import evaluate_predictions
from implicit_surrogate.models.parameter_matching import find_parameter_matched_width
from implicit_surrogate.models.registry import MODEL_SPECS
from implicit_surrogate.pipeline.audit import run_audit
from implicit_surrogate.pipeline.reports import write_paper_outputs, write_verification_reports
from implicit_surrogate.pipeline.runner import (
    _build_model_for_context,
    _paper_assets_root,
    _paper_root,
    _result_root,
    _verification_root,
    persist_context_artifacts,
    run_cpf,
    run_representation_analysis,
    train_surrogates,
    write_results,
)
from implicit_surrogate.pipeline.stages import build_context, run_system_sensitivity


def _load_synthetic_records(context, checkpoint_root: Path):
    rows = []
    records = {}
    names = [spec.registry_name for spec in MODEL_SPECS]
    template = _build_model_for_context(context, "full_sensitivity_informed_model", seed=999)
    matched_width = find_parameter_matched_width(
        context.dataset.train.x_std.shape[1],
        context.dataset.train.y_std.shape[1],
        parameter_count(template),
    )
    for seed in (0, 1, 2):
        for name in names:
            path = checkpoint_root / f"synthetic_{name}_seed{seed}.pt"
            if not path.exists():
                raise FileNotFoundError(path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            model = _build_model_for_context(context, name, seed=seed, matched_width=matched_width)
            model.load_state_dict(payload["model_state"])
            metrics = evaluate_predictions(model, context.dataset.test, context.system, context.dataset.standardization)
            display_name = next(spec.display_name for spec in MODEL_SPECS if spec.registry_name == name)
            row = {
                "benchmark": "synthetic", "model": name, "seed": seed,
                "display_name": display_name, "best_epoch": int(payload["epoch"]),
                "lambda": float(payload.get("lambda", 0.0)),
                "test_mse": metrics["mse"], "test_physical_residual": metrics["physical_residual"],
                "validation_mse": float(payload["validation_mse"]),
                "parameters": parameter_count(model),
                "macs": multiply_accumulate_count(model, context.dataset.train.x_std.shape[1]),
                "latency_us": batch_one_latency(model, context.dataset.train.x_std.shape[1]),
                "status": "RESOLVED",
            }
            rows.append(row)
            records[f"{name}:{seed}"] = {
                "model": model,
                "row": row,
                "training_result": SimpleNamespace(best_epoch=int(payload["epoch"]), checkpoint_path=str(path)),
            }
    return rows, records


def _load_baseline_records(context, checkpoint_root: Path):
    rows = []
    records = {}
    for seed in (0, 1, 2):
        for name in ("relu_mlp", "swiglu_mlp"):
            path = checkpoint_root / f"ieee118_{name}_seed{seed}.pt"
            payload = torch.load(path, map_location="cpu", weights_only=False)
            model = _build_model_for_context(context, name, seed=seed)
            model.load_state_dict(payload["model_state"])
            metrics = evaluate_predictions(model, context.dataset.test, context.system, context.dataset.standardization)
            display_name = next(spec.display_name for spec in MODEL_SPECS if spec.registry_name == name)
            row = {
                "benchmark": "ieee118", "model": name, "seed": seed,
                "display_name": display_name, "best_epoch": int(payload["epoch"]), "lambda": 0.0,
                "test_mse": metrics["mse"], "test_physical_residual": metrics["physical_residual"],
                "validation_mse": float(payload["validation_mse"]),
                "parameters": parameter_count(model), "macs": multiply_accumulate_count(model, context.dataset.train.x_std.shape[1]),
                "latency_us": batch_one_latency(model, context.dataset.train.x_std.shape[1]), "status": "RESOLVED",
            }
            rows.append(row)
            records[f"{name}:{seed}"] = {"model": model, "row": row, "training_result": SimpleNamespace(best_epoch=int(payload["epoch"]), checkpoint_path=str(path))}
    return rows, records


def main() -> int:
    # This entry point is specifically for the V17.1 namespace.  Keep the
    # default self-contained while allowing callers to override every root
    # through the normal IMPLICIT_SURROGATE_* environment variables.
    os.environ.setdefault("IMPLICIT_SURROGATE_PROTOCOL_ID", "GA-NRL-17.1-RE-FROZEN")
    os.environ.setdefault("IMPLICIT_SURROGATE_ARTIFACT_ROOT", "artifacts/v17_1")
    os.environ.setdefault("IMPLICIT_SURROGATE_RESULTS_ROOT", "results/v17_1")
    os.environ.setdefault("IMPLICIT_SURROGATE_PAPER_ROOT", "paper_outputs/v17_1")
    os.environ.setdefault("IMPLICIT_SURROGATE_VERIFICATION_ROOT", "verification/v17_1")
    os.environ.setdefault("IMPLICIT_SURROGATE_PAPER_ASSETS_ROOT", "paper_assets/v17_1")
    if active_protocol_id() != "GA-NRL-17.1-RE-FROZEN":
        raise RuntimeError("V17.1 protocol must be selected before recovery")
    session = f"v17_1_recovery_{int(time.time() * 1e6)}"
    synthetic = run_system_sensitivity(build_context("synthetic", mode="formal"))
    persist_context_artifacts(synthetic, mode="formal", session=session)
    synthetic_rows, synthetic_records = _load_synthetic_records(
        synthetic,
        Path("artifacts/v17_1/formal_runs/checkpoints/1789724504970943"),
    )
    ieee = build_context("ieee118", mode="formal")
    persist_context_artifacts(ieee, mode="formal", session=session)
    ieee = run_system_sensitivity(ieee)
    baseline_rows, baseline_records = _load_baseline_records(
        ieee,
        Path("artifacts/v17_1/formal_runs/checkpoints/1789728134581355"),
    )
    new_rows, new_records = train_surrogates(
        ieee,
        mode="formal",
        output_root="artifacts/v17_1",
        model_names=("parameter_matched_swiglu", "random_subspace_sensitivity_model", "subspace_only_sensitivity_model", "full_sensitivity_informed_model"),
    )
    ieee_rows = baseline_rows + new_rows
    ieee_records = {**baseline_records, **new_records}
    representation_rows = run_representation_analysis(synthetic, synthetic_records, mode="formal", artifact_session=session, output_root="artifacts/v17_1")
    representation_rows.extend(run_representation_analysis(ieee, ieee_records, mode="formal", artifact_session=session, output_root="artifacts/v17_1"))
    cpf_rows = run_cpf( synthetic, synthetic_records, mode="formal", artifact_session=session, output_root="artifacts/v17_1")
    cpf_rows.extend(run_cpf(ieee, ieee_records, mode="formal", artifact_session=session, output_root="artifacts/v17_1"))
    contexts = [synthetic, ieee]
    rows = synthetic_rows + ieee_rows
    write_results(rows, representation_rows, cpf_rows, contexts, output_root=_result_root())
    write_verification_reports(contexts, output_root=_verification_root())
    write_paper_outputs(contexts, rows, output_root=_paper_root(), assets_root=_paper_assets_root(), representation_rows=representation_rows, cpf_rows=cpf_rows)
    print(run_audit(".", artifact_root="artifacts/v17_1", results_root=_result_root(), paper_root=_paper_root(), verification_root=_verification_root(), paper_assets_root=_paper_assets_root()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

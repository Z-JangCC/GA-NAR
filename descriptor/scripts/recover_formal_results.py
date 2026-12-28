"""Recreate formal result tables from an immutable formal checkpoint session.

This does not retrain models or alter protocol choices. It is useful after a
smoke run, because smoke output is intentionally allowed to replace the
working `results/` report directory while formal checkpoints remain immutable.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from implicit_surrogate.evaluation.computational_cost import batch_one_latency, multiply_accumulate_count, parameter_count
from implicit_surrogate.evaluation.prediction_metrics import evaluate_predictions
from implicit_surrogate.pipeline.audit import run_audit
from implicit_surrogate.pipeline.reports import write_paper_outputs, write_verification_reports
from implicit_surrogate.pipeline.runner import _build_model_for_context, persist_context_artifacts, run_cpf, run_representation_analysis, write_results
from implicit_surrogate.pipeline.stages import build_context, run_system_sensitivity
from implicit_surrogate import STUDY_PROTOCOL_ID
from implicit_surrogate.core.hashing import sha256_file


def _validate_formal_checkpoint(path: Path, *, model_name: str, seed: int) -> dict:
    """Reject smoke, stale, or tampered checkpoints before recovery."""
    sidecar = path.with_suffix(path.suffix + ".metadata.json")
    if not sidecar.exists():
        raise RuntimeError(f"formal checkpoint metadata is missing: {sidecar}")
    metadata = json.loads(sidecar.read_text())
    required = {"software_version", "study_protocol_id", "git_commit", "configuration_hash", "environment_hash", "benchmark_name", "pipeline_stage", "random_seed", "formal_flag", "input_artifact_hashes", "created_at", "status", "artifact_sha256"}
    missing = required - set(metadata)
    if missing:
        raise RuntimeError(f"formal checkpoint metadata is incomplete: {path} missing {sorted(missing)}")
    if metadata["formal_flag"] is not True or metadata["study_protocol_id"] != STUDY_PROTOCOL_ID:
        raise RuntimeError(f"non-formal or incompatible checkpoint rejected: {path}")
    if metadata["benchmark_name"] != "synthetic" or metadata["random_seed"] != seed:
        raise RuntimeError(f"checkpoint provenance does not match requested run: {path}")
    if metadata.get("configuration", {}).get("model") not in (None, model_name) and metadata.get("model") not in (None, model_name):
        raise RuntimeError(f"checkpoint model provenance does not match requested model: {path}")
    payload_hash = sha256_file(path)
    if metadata["artifact_sha256"] != payload_hash:
        raise RuntimeError(f"checkpoint payload hash mismatch: {path}")
    return metadata


def recover(checkpoint_root: Path, session: str) -> None:
    synthetic = build_context("synthetic", mode="formal")
    persist_context_artifacts(synthetic, mode="formal", session=session)
    synthetic = run_system_sensitivity(synthetic)
    rows = []
    records = {}
    for model_name in ("relu_mlp", "swiglu_mlp"):
        for seed in (0, 1, 2):
            checkpoint = checkpoint_root / f"synthetic_{model_name}_seed{seed}.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            _validate_formal_checkpoint(checkpoint, model_name=model_name, seed=seed)
            model = _build_model_for_context(synthetic, model_name, seed=seed)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(payload["model_state"])
            metrics = evaluate_predictions(model, synthetic.dataset.test, synthetic.system, synthetic.dataset.standardization)
            row = {
                "benchmark": "synthetic",
                "model": model_name,
                "seed": seed,
                "display_name": "ReLU-MLP" if model_name == "relu_mlp" else "SwiGLU-MLP",
                "best_epoch": payload["epoch"],
                "lambda": 0.0,
                "test_mse": metrics["mse"],
                "test_physical_residual": metrics["physical_residual"],
                "validation_mse": payload["validation_mse"],
                "parameters": parameter_count(model),
                "macs": multiply_accumulate_count(model, synthetic.dataset.train.x_std.shape[1]),
                "latency_us": batch_one_latency(model, synthetic.dataset.train.x_std.shape[1], warmup=100, measurements=1000),
                "status": "RESOLVED",
            }
            rows.append(row)
            records[f"{model_name}:{seed}"] = {
                "model": model,
                "row": row,
                # Preserve the immutable training trajectory so Q1 can load
                # initial/mid/best without retraining.
                "training_result": SimpleNamespace(best_epoch=int(payload["epoch"]), checkpoint_path=str(checkpoint)),
            }
    representation_rows = run_representation_analysis(synthetic, records, mode="formal", artifact_session=session)
    cpf_rows = run_cpf(synthetic, mode="formal", artifact_session=session)
    ieee = build_context("ieee118", mode="formal")
    persist_context_artifacts(ieee, mode="formal", session=session)
    # Reapply the same precondition and status transitions as ``run_all`` so
    # recovered reports contain complete benchmark-level N/A evidence.
    ieee = run_system_sensitivity(ieee)
    representation_rows.extend(run_representation_analysis(ieee, {}, mode="formal", artifact_session=session))
    cpf_rows.extend(run_cpf(ieee, mode="formal", artifact_session=session))
    write_results(rows, representation_rows, cpf_rows, [synthetic, ieee])
    write_paper_outputs([synthetic, ieee], rows, representation_rows=representation_rows, cpf_rows=cpf_rows)
    write_verification_reports([synthetic, ieee])
    print(run_audit("."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-root", type=Path, default=Path("artifacts/formal_runs/checkpoints/1789679409945367"))
    parser.add_argument("--session", default="formal_recovery_1789679409945367")
    args = parser.parse_args()
    recover(args.checkpoint_root, args.session)

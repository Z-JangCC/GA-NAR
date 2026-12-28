"""Build a machine-readable audit manifest for the frozen study outputs."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from implicit_surrogate import __version__
from implicit_surrogate.core.protocol import active_protocol_id
from implicit_surrogate.core.artifacts import ArtifactStore
from implicit_surrogate.core.hashing import sha256_file, stable_json_hash
from implicit_surrogate.core.exceptions import ArtifactMismatchError


CHECKPOINT_PATTERN = re.compile(r"(?P<benchmark>[a-z0-9]+)_(?P<model>[a-z0-9_]+)_seed(?P<seed>[0-9]+)\.pt$")


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _file_hashes(root: Path, patterns: tuple[str, ...]) -> dict[str, str]:
    files = []
    for pattern in patterns:
        files.extend(root.glob(pattern))
    return {str(path): sha256_file(path) for path in sorted(set(files)) if path.is_file()}


def _register_formal_checkpoints(root: Path) -> list[dict]:
    artifact_root = Path(os.environ.get("IMPLICIT_SURROGATE_ARTIFACT_ROOT", root / "artifacts"))
    checkpoint_root = artifact_root / "formal_runs" / "checkpoints"
    store = ArtifactStore(artifact_root, mode="formal")
    dataset_sidecars = sorted((artifact_root / "formal_runs").glob("*/synthetic_dataset.npz.metadata.json"))
    input_hashes = []
    if dataset_sidecars:
        payload = json.loads(dataset_sidecars[-1].read_text())
        input_hashes = list(payload.get("array_sha256", {}).values())
    rows = []
    for checkpoint in sorted(checkpoint_root.rglob("*.pt")):
        kind = "epoch" if checkpoint.name.startswith("epoch_") else "best"
        identity = checkpoint.parent.name if kind == "epoch" else checkpoint.name
        match = CHECKPOINT_PATTERN.match(identity if kind == "best" else f"{identity}.pt")
        if match is None:
            continue
        session = checkpoint.parents[1].name if kind == "epoch" else checkpoint.parent.name
        seed = int(match.group("seed"))
        configuration = {
            "protocol": active_protocol_id(),
            "benchmark": match.group("benchmark"),
            "model": match.group("model"),
            "seed": seed,
            "session": session,
            "checkpoint_kind": kind,
        }
        metadata = store.metadata(
            benchmark_name=match.group("benchmark"),
            pipeline_stage="formal_training_checkpoint",
            random_seed=seed,
            configuration=configuration,
            input_artifact_hashes=input_hashes,
            status="CHECKPOINT_BEST" if kind == "best" else "CHECKPOINT_EPOCH",
        )
        metadata["checkpoint_session"] = session
        metadata["checkpoint_kind"] = kind
        if kind == "epoch":
            try:
                metadata["checkpoint_epoch"] = int(checkpoint.stem.split("_")[-1])
            except ValueError:
                pass
        sidecar = checkpoint.with_suffix(checkpoint.suffix + ".metadata.json")
        if not sidecar.exists():
            store.write_metadata_sidecar(checkpoint, metadata)
        else:
            metadata = json.loads(sidecar.read_text())
        rows.append({
            "path": str(checkpoint),
            "sha256": sha256_file(checkpoint),
            "metadata_path": str(sidecar),
            "metadata": metadata,
        })
    return rows


def _register_formal_artifacts(root: Path) -> list[dict]:
    """Index every non-checkpoint formal payload and its immutable sidecar."""
    artifact_root = Path(os.environ.get("IMPLICIT_SURROGATE_ARTIFACT_ROOT", root / "artifacts"))
    formal_root = artifact_root / "formal_runs"
    rows = []
    for path in sorted(formal_root.rglob("*")):
        if not path.is_file() or path.name.endswith(".metadata.json") or path.suffix == ".pt":
            continue
        sidecar = path.with_suffix(path.suffix + ".metadata.json")
        rows.append({
            "path": str(path),
            "sha256": sha256_file(path),
            "metadata_path": str(sidecar),
            "metadata": json.loads(sidecar.read_text()) if sidecar.exists() else None,
        })
    return rows


def build_manifest(root: Path, *, refresh: bool = False) -> dict:
    artifact_root = Path(os.environ.get("IMPLICIT_SURROGATE_ARTIFACT_ROOT", root / "artifacts"))
    results_root = Path(os.environ.get("IMPLICIT_SURROGATE_RESULTS_ROOT", root / "results"))
    paper_root = Path(os.environ.get("IMPLICIT_SURROGATE_PAPER_ROOT", root / "paper_outputs"))
    verification_root = Path(os.environ.get("IMPLICIT_SURROGATE_VERIFICATION_ROOT", root / "verification"))
    assets_root = Path(os.environ.get("IMPLICIT_SURROGATE_PAPER_ASSETS_ROOT", root / "paper_assets"))
    checkpoints = _register_formal_checkpoints(root)
    formal_artifacts = _register_formal_artifacts(root)
    case_path = artifact_root / "frozen_inputs" / "case118.npz"
    case_metadata_path = case_path.with_suffix(case_path.suffix + ".metadata.json")
    case_metadata = json.loads(case_metadata_path.read_text()) if case_metadata_path.exists() else None
    result_files = _file_hashes(root, (str(results_root / "*.csv"), str(results_root / "*.json"), str(paper_root / "*.md"), str(paper_root / "tables" / "*.csv")))
    figure_files = _file_hashes(root, (str(paper_root / "figures" / "*.png"),))
    config_files = _file_hashes(root, ("configs/**/*.yaml",))
    source_files = _file_hashes(root, ("src/implicit_surrogate/**/*.py",))
    script_files = _file_hashes(root, ("scripts/*.py", "scripts/*.sh", "scripts/*.ps1"))
    test_files = _file_hashes(root, ("tests/**/*.py",))
    project_documents = _file_hashes(root, ("README.md", "FINAL_PROJECT_STATUS.md", "FINAL_PROJECT_REPORT.md", "GA-NRL_V17.0_FINAL-FROZEN.md", "Implicit_System_Surrogate_Learning_PLAN.md"))
    validation_path = results_root / "protocol_outcome_validation.json"
    audit_path = results_root / "final_audit.json"
    manifest = {
        "software_version": __version__,
        "study_protocol_id": active_protocol_id(),
        "git_commit": _git_commit(),
        "project_root": str(root.resolve()),
        "configuration_hash": stable_json_hash(config_files),
        "configuration_files": config_files,
        "source_files": source_files,
        "script_files": script_files,
        "test_files": test_files,
        "project_documents": project_documents,
        "environment": {
            "freeze_file": str(artifact_root / "environment" / "pip-freeze.txt"),
            "freeze_sha256": sha256_file(artifact_root / "environment" / "pip-freeze.txt") if (artifact_root / "environment" / "pip-freeze.txt").exists() else None,
            "resource_file": str(artifact_root / "environment" / "resources.json"),
            "resource_sha256": sha256_file(artifact_root / "environment" / "resources.json") if (artifact_root / "environment" / "resources.json").exists() else None,
        },
        "case_data": {
            "path": str(case_path),
            "sha256": sha256_file(case_path) if case_path.exists() else None,
            "metadata": case_metadata,
        },
        "formal_checkpoints": checkpoints,
        "formal_artifacts": formal_artifacts,
        "figure_files": figure_files,
        "paper_asset_files": _file_hashes(root, (str(assets_root / "**/*.tex"), str(assets_root / "**/*.pdf"), str(assets_root / "**/*.png"), str(assets_root / "*.md"))),
        "verification_files": _file_hashes(root, (str(verification_root / "*.md"), str(verification_root / "*.json"))),
        "dataset_files": _file_hashes(root, (str(artifact_root / "datasets" / "**/*"),)),
        "result_files": result_files,
        "protocol_validation": json.loads(validation_path.read_text()) if validation_path.exists() else None,
        "software_audit": json.loads(audit_path.read_text()) if audit_path.exists() else None,
        "implemented_modules": sorted(str(path.relative_to(root / "src")) for path in (root / "src" / "implicit_surrogate").rglob("*.py")),
        "verification": {
            "tests_command": "./.venv/bin/pytest -q",
            "formal_command": "./.venv/bin/python -m implicit_surrogate.pipeline.runner run-all --mode formal",
            "recovery_command": "./.venv/bin/python scripts/recover_formal_results.py --session <new-formal-recovery-session>",
            "smoke_command": "./.venv/bin/python -m implicit_surrogate.pipeline.runner run-all --mode smoke",
        },
    }
    output = results_root / "project_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(manifest, indent=2, sort_keys=True, default=str)
    if output.exists() and output.read_text() != serialized and not refresh:
        raise ArtifactMismatchError(f"project manifest already exists with different content: {output}")
    if not output.exists() or refresh:
        output.write_text(serialized)
    store = ArtifactStore(artifact_root, mode="formal")
    metadata = store.metadata(
        benchmark_name="study",
        pipeline_stage="project_manifest",
        random_seed=None,
        configuration={"protocol": active_protocol_id(), "result_files": sorted(result_files), "checkpoint_count": len(checkpoints)},
        input_artifact_hashes=[sha256_file(path) for path in (validation_path, audit_path) if path.exists()],
        status="AUDITED",
    )
    sidecar = output.with_suffix(output.suffix + ".metadata.json")
    if refresh and sidecar.exists():
        sidecar.unlink()
    store.write_metadata_sidecar(output, metadata, resume=sidecar.exists())
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="refresh the generated manifest after a new formal evidence session")
    args = parser.parse_args()
    print(json.dumps(build_manifest(Path("."), refresh=args.refresh), indent=2, sort_keys=True, default=str))

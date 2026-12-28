from pathlib import Path
import argparse
import os

from implicit_surrogate import __version__
from implicit_surrogate.core.artifacts import ArtifactStore
from implicit_surrogate.core.protocol import active_protocol_id
from implicit_surrogate.systems.power_flow.case_data import freeze_case118


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    artifact_root = Path(os.environ.get("IMPLICIT_SURROGATE_ARTIFACT_ROOT", "artifacts"))
    artifact = artifact_root / "frozen_inputs/case118.npz"
    case = freeze_case118(artifact)
    store = ArtifactStore(artifact_root, mode="formal")
    metadata = store.metadata(
        benchmark_name="ieee118",
        pipeline_stage="case_data_freeze",
        random_seed=None,
        configuration={"protocol": active_protocol_id(), "case": "case118", "source": case.source, "source_version": case.source_version},
        input_artifact_hashes=[case.original_file_sha256],
        status="FROZEN",
    )
    metadata.update({"original_file_sha256": case.original_file_sha256, "internal_case_sha256": case.internal_case_sha256})
    store.write_metadata_sidecar(artifact, metadata, resume=args.resume)
    print({"artifact": str(artifact), "source": case.source, "source_version": case.source_version, "original_file_sha256": case.original_file_sha256, "internal_case_sha256": case.internal_case_sha256})

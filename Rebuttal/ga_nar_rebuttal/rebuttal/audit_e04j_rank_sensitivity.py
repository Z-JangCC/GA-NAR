"""Describe post hoc subspace-rank sensitivity on the fixed IEEE V3 bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    source_path = root / "audits/e04j_direction_v3_verification.json"
    bank_path = root / "rebuttal_runs/E04J_IEEE_DIRECTION_BUDGET_PILOT_V3/response_bank.npz"
    source = json.loads(source_path.read_text())
    if (source["status"] != "PASS_E04J_IEEE_V3_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED" or
            source["source_hashes"]["response_bank"] != sha(bank_path) or
            source["test_data_used"] or source["full_appendix_j_certified"]):
        raise ValueError("V3 direction bank is not verified")
    with np.load(bank_path, allow_pickle=False) as bank:
        scores, directions = bank["scores"], bank["directions"]
    if scores.shape != (1024, 256) or directions.shape != (1024, 256, 99):
        raise ValueError("V3 response shape changed")
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / 1024
    projected, eigenvalues, _ = project_response_operator(moment)
    _, original_rank, _ = extract_dominant_response_subspace(projected, mass=.90)
    _, proposed_rank, _ = extract_dominant_response_subspace(projected, mass=.80)
    half_vectors = []
    for part in (slice(0, 512), slice(512, 1024)):
        half_moment = np.einsum("nk,nki,nkj->ij", scores[part],
                                directions[part], directions[part]) / 512
        _, _, vectors = project_response_operator(half_moment)
        half_vectors.append(vectors)
    rows = []
    cross = half_vectors[0].T @ half_vectors[1]
    for rank in range(1, 21):
        overlap = float(np.sum(cross[:rank, :rank] ** 2) / rank)
        rows.append({"rank": rank,
                     "projected_mass": float(eigenvalues[:rank].sum()),
                     "half_projector_overlap": overlap,
                     "Q_sub_threshold": 0.90,
                     "Q_sub_numeric_pass": overlap >= 0.90,
                     "selected_by_original_90_percent": rank == original_rank,
                     "selected_by_post_hoc_80_percent": rank == proposed_rank})
    if original_rank != 9 or proposed_rank != 4:
        raise ValueError("V3 rank hypothesis differs from frozen source")
    report = {"status": "E04J_IEEE_POST_HOC_RANK_SENSITIVITY_NOT_GATE",
              "original_mass_rule": .90, "original_rank": original_rank,
              "independent_validation_hypothesis_mass_rule": .80,
              "hypothesis_rank_on_v3": proposed_rank,
              "hypothesis_selected_after_v3_observation": True,
              "rows": rows,
              "test_data_used": False, "full_appendix_j_certified": False,
              "source_hashes": {"v3_verification": sha(source_path),
                                "v3_response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "Post hoc V3 rank sensitivity. The 80%-mass hypothesis is fixed only for a later independent center-bank diagnostic; its V3 overlap cannot be used as an original Appendix J gate pass."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.out)
    print(json.dumps({"status": report["status"],
                      "original_rank": report["original_rank"],
                      "hypothesis_rank_on_v3": report["hypothesis_rank_on_v3"]}, indent=2))


if __name__ == "__main__":
    main()

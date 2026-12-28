"""Replay V62 synthesis and check the concise LrKz response against it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.build_lrkz_evidence_synthesis_v62 import render_markdown, sha, summarize


REQUIRED_RESPONSE_TOKENS = (
    "W1/Q1", "W2/Q2", "Q3", "W2/Q4",
    "4.15380e-5", "7.19614e-5", "1.16855e-4",
    "18/18 setting means", "54/54 paired seeds", "17/18 means", "49/54 seeds",
    "29.38%", "11.31%", "20.36%", "9.97%",
    "16/18 seeds", "5/18 seeds", "1/6 means versus random",
    "11/18", "9/18", "pure rotation at equal optimization quality",
    "Their Appendix J gates are", "different protocol versions",
)


def verify(root: Path) -> dict:
    table_path = root / "outputs/result_tables/lrkz_evidence_synthesis_v62.json"
    markdown_path = table_path.with_suffix(".md")
    response_path = root / "outputs/LRKZ_ICLR2027_RESPONSE_5000_V62.md"
    stored = json.loads(table_path.read_text())
    replay = summarize(root)
    if stored.pop("markdown_sha256") != sha(markdown_path) or stored != replay:
        raise ValueError("V62 structured synthesis does not replay")
    if markdown_path.read_text() != render_markdown(replay):
        raise ValueError("V62 rendered table does not replay")
    text = response_path.read_text()
    missing = [token for token in REQUIRED_RESPONSE_TOKENS if token not in text]
    if missing:
        raise ValueError(f"V62 response missing required evidence: {missing}")
    if (len(text.encode("utf-8")) > 5000 or
            "/data2/" in text or "/home/" in text or
            "original Appendix J gate passes" in text):
        raise ValueError("V62 response exceeds size or provenance boundary")
    by_name = {row["system"]: row for row in replay["systems"]}
    heat = by_name["Heat FEM V52"]["comparisons"]
    kuramoto = by_name["Kuramoto V60 (fixed epoch)"]["comparisons"]
    ieee = by_name["IEEE-118 V58"]["comparisons"]
    if (round(heat["projector_random"]["relative_residual_reduction_pct_equal_activation_weight"], 2) != 20.36 or
            round(heat["allocation_uniform"]["relative_residual_reduction_pct_equal_activation_weight"], 2) != 9.97 or
            kuramoto["projector_random"]["physical_residual_seed_wins"] != 16 or
            kuramoto["projector_random"]["physical_mse_seed_wins"] != 18 or
            kuramoto["allocation_uniform"]["physical_residual_seed_wins"] != 5 or
            ieee["projector_random"]["physical_residual_mean_cell_wins"] != 1):
        raise ValueError("V62 response-bound values differ from verified sources")
    return {
        "status": "PASS_LRKZ_V62_EVIDENCE_FIRST_COMPLETE_REPLAY",
        "systems": 3,
        "models_per_system": 54,
        "response_bytes": len(text.encode("utf-8")),
        "all_cells_retained": True,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "synthesis": sha(table_path),
            "synthesis_markdown": sha(markdown_path),
            "response": sha(response_path),
            "verification_code": sha(Path(__file__)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

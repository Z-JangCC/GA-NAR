"""Verify the optional V64 Q4 response against all seven five-arm rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    response_path = root / "outputs/LRKZ_Q4_NONPHYSICAL_ADDENDUM_V64.md"
    table_path = root / "outputs/result_tables/lrkz_nonphysical_v64.json"
    verification_path = root / "audits/lrkz_nonphysical_v64_holdout_verification.json"
    text = response_path.read_text()
    table, verification = (json.loads(path.read_text()) for path in
                           (table_path, verification_path))
    if (table["status"] != "LRKZ_V64_COMPLETE_FIVE_ARM_NONPHYSICAL_CONTROL_TABLE" or
            verification["status"] != "PASS_LRKZ_V64_FIVE_ARM_105_CHECKPOINT_VECTOR_REPLAY" or
            table["source_hashes"]["verification"] != sha(verification_path) or
            len(table["summaries"]) != 35):
        raise ValueError("V64 complete table or independent verification changed")
    if (not text.startswith("Thank you") or
            not text.strip().endswith("generic conditioning.") or
            re.search(r"\bthe reviewer\b", text, re.IGNORECASE) or
            any(token in text for token in ("/home/", "/data2/", "file://"))):
        raise ValueError("V64 response tone or anonymity invalid")
    names = {"ieee118_acpf": "IEEE", "kuramoto64": "Kuramoto",
             "nonlinear_heat_fem": "Heat"}
    activations = {"relu": "ReLU", "gelu": "GELU", "swiglu": "SwiGLU",
                   "softplus": "Softplus"}
    variants = ("physics_true", "projector_random", "allocation_uniform",
                "random_input_conditioning", "random_uniform_no_physics")
    lookup = {(row["system"], row["activation"], row["variant"]): row
              for row in table["summaries"]}
    settings = {(row["system"], row["activation"]) for row in table["summaries"]}
    if len(lookup) != 35 or len(settings) != 7:
        raise ValueError("V64 summary coverage incomplete")
    for system, activation in settings:
        label = f"{names[system]} {activations[activation]}"
        lines = [line for line in text.splitlines() if line.startswith(f"| {label} |")]
        if len(lines) != 1:
            raise ValueError(f"Missing or duplicate {label} addendum row")
        cells = [cell.strip() for cell in lines[0].strip("|").split("|")]
        if len(cells) != 6:
            raise ValueError(f"Malformed {label} addendum row")
        for variant, observed in zip(variants, cells[1:]):
            expected = lookup[(system, activation, variant)]["residual_mean"]
            if not math.isclose(float(observed), expected, rel_tol=5e-4):
                raise ValueError(f"Incorrect {label}/{variant} residual")
    for variant, token in (("random_input_conditioning", "5/7"),
                           ("random_uniform_no_physics", "4/7")):
        if (verification["comparisons"][variant]["physical_residual_mean_setting_wins"] !=
                int(token[0]) or token not in text):
            raise ValueError(f"V64 {variant} summary does not match response")
    if "R/U continue to isolate the specific projector/allocation contrasts" not in text:
        raise ValueError("V64 addendum must distinguish additional and requested controls")
    return {
        "status": "PASS_LRKZ_V64_NONPHYSICAL_ADDENDUM_SEVEN_ROW_REPLAY",
        "settings": 7, "arms": 5, "numeric_values_checked": 35,
        "reviewer_controls_not_replaced": True,
        "author_review_only": True,
        "source_hashes": {"response": sha(response_path),
                          "table": sha(table_path),
                          "holdout_verification": sha(verification_path),
                          "verification_code": sha(Path(__file__))},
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

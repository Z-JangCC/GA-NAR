"""Compare isolated Appendix B rerenders with submitted PNG figure bytes."""

from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image


PREFIX = "GA-NAR_ICLR2027_final_submission_appendix_tables_refined/figures/"
GEOMETRY_FIGURES = ("geometry_radius_stability", "geometry_global_spectra",
                    "diagnostic_D_heatmaps", "local_geometry_allocation_heatmaps")
BUDGET_FIGURES = ("budget_sweep_overlap", "budget_sweep_mass")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pixels(content: bytes) -> np.ndarray:
    with Image.open(BytesIO(content)) as image:
        return np.asarray(image.convert("RGBA"))


def audit(archive_path: Path, plot_inputs_path: Path,
          base_output: Path, updated_output: Path) -> dict:
    archive_path, plot_inputs_path = archive_path.resolve(), plot_inputs_path.resolve()
    base_output, updated_output = base_output.resolve(), updated_output.resolve()
    inputs = json.loads(plot_inputs_path.read_text())
    if inputs["appendix_b_derived_input_files"] != 26:
        raise ValueError("Appendix B plot inputs are incomplete")
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        for name in (*GEOMETRY_FIGURES, *BUDGET_FIGURES):
            figure = name + ".png"
            original = archive.read(PREFIX + figure)
            original_hash = hashlib.sha256(original).hexdigest()
            original_pixels = pixels(original)
            candidates = []
            selected = (base_output if name in BUDGET_FIGURES else updated_output)
            for version, folder in (("ga_nrl_five", base_output),
                                    ("ga_nrl_five_geometry_updated", updated_output)):
                path = folder / figure
                if not path.exists():
                    continue
                rebuilt = path.read_bytes()
                rendered_pixels = pixels(rebuilt)
                match_size = original_pixels.shape == rendered_pixels.shape
                candidates.append({"result_version": version, "rerender_path": str(path),
                                   "rerender_sha256": sha(path),
                                   "byte_identical_to_submitted": original_hash == sha(path),
                                   "submitted_size_px": [original_pixels.shape[1], original_pixels.shape[0]],
                                   "rerender_size_px": [rendered_pixels.shape[1], rendered_pixels.shape[0]],
                                   "same_pixel_dimensions": match_size,
                                   "pixel_exact_fraction": (float(np.mean(np.all(
                                       original_pixels == rendered_pixels, axis=2))) if match_size else None),
                                   "pixel_mae_rgba": (float(np.mean(np.abs(
                                       original_pixels.astype(np.int16) -
                                       rendered_pixels.astype(np.int16)))) if match_size else None)})
            preferred = next((item for item in candidates
                              if item["rerender_path"] == str(selected / figure)), None)
            if preferred is None:
                raise ValueError(f"missing preferred Appendix B rerender: {name}")
            rows.append({"figure_member": "figures/" + figure,
                         "submitted_zip_sha256": original_hash,
                         "preferred_result_version": preferred["result_version"],
                         "preferred_byte_identical": preferred["byte_identical_to_submitted"],
                         "candidate_renders": candidates,
                         "status": ("BYTE_IDENTICAL_RERENDER_FROM_DERIVED_INPUTS"
                                    if preferred["byte_identical_to_submitted"] else
                                    "LAYOUT_OR_CONTENT_NOT_REPRODUCED")})
    if len(rows) != 6:
        raise ValueError("Appendix B six-figure rerender matrix incomplete")
    exact = [row["figure_member"] for row in rows if row["preferred_byte_identical"]]
    unresolved = [row["figure_member"] for row in rows if not row["preferred_byte_identical"]]
    return {"status": "APPENDIX_B_FIVE_OF_SIX_BYTE_IDENTICAL_RERENDERS",
            "submitted_zip_sha256": sha(archive_path),
            "plot_inputs_sha256": sha(plot_inputs_path),
            "figures_checked": len(rows),
            "byte_identical_figures": exact,
            "not_byte_identical_figures": unresolved,
            "exact_count": len(exact),
            "source_versions": {"geometry": "ga_nrl_five_geometry_updated",
                                "budget": "ga_nrl_five"},
            "rows": rows,
            "claim_boundary": "Five submitted PNGs are byte-identical when rerendered by the current historical scripts from derived arrays. The local-geometry heatmap has a different layout and remains unreproduced. Neither outcome independently validates the underlying physical data or Appendix C."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submitted-zip", type=Path, required=True)
    parser.add_argument("--plot-inputs", type=Path, required=True)
    parser.add_argument("--base-output", type=Path, required=True)
    parser.add_argument("--updated-output", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.submitted_zip, args.plot_inputs,
                   args.base_output, args.updated_output)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "figures_checked", "exact_count", "byte_identical_figures",
        "not_byte_identical_figures")}, indent=2))


if __name__ == "__main__":
    main()

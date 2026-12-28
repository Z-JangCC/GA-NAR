"""Map Appendix B/C figure files to available derived plotting inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


BENCHMARKS = ("synthetic", "ieee118_rich", "coupled_duffing",
              "allen_cahn_2d", "shallow_water_2d")
FIGURE_INPUTS = {
    "figures/geometry_radius_stability.png": ("radius_stability.csv",),
    "figures/geometry_global_spectra.png": ("global_geometry_all_scales.npz",),
    "figures/local_geometry_allocation_heatmaps.png": (
        "local_geometry_all_scales.npz", "allocation_all_scales.npz"),
    "figures/diagnostic_D_heatmaps.png": ("diagnostic_D_subset.npz",),
    "figures/budget_sweep_overlap.png": ("budget_sweep_summary.csv",),
    "figures/budget_sweep_mass.png": ("budget_sweep_summary.csv",),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(implicit_root: Path, figure_lineage: Path,
          appendix_b_zip: Path, appendix_c_zip: Path) -> dict:
    implicit_root = implicit_root.resolve()
    figure_lineage, appendix_b_zip, appendix_c_zip = (
        figure_lineage.resolve(), appendix_b_zip.resolve(), appendix_c_zip.resolve())
    lineage = json.loads(figure_lineage.read_text())
    if (lineage["zip_figure_assets"] != 9 or
            lineage["referenced_with_any_exact_source"] != 8):
        raise ValueError("submitted figure-file source mapping is incomplete")
    base_root = implicit_root / "results/ga_nrl_five"
    updated_root = implicit_root / "results/ga_nrl_five_geometry_updated"
    scripts = implicit_root / "scripts"
    script_hashes = {name: sha(scripts / name) for name in (
        "plot_geometry_diagnostics.py", "run_geometry_diagnostics.py",
        "plot_budget_sweeps.py", "run_budget_sweeps.py",
        "summarize_budget_sweeps_from_artifacts.py")}
    rows = []
    for figure, inputs in FIGURE_INPUTS.items():
        result_root = base_root if "budget_sweep" in figure else updated_root
        files = []
        for filename in inputs:
            paths = ([result_root / "budget_sweep_summary.csv"] if filename == "budget_sweep_summary.csv"
                     else [result_root / "geometry_artifacts" / benchmark / filename
                           for benchmark in BENCHMARKS])
            files.extend({"path": str(path), "sha256": sha(path),
                          "role": "DERIVED_PLOTTING_INPUT_NOT_RAW_DATASET"}
                         for path in paths)
        plot_script = ("plot_budget_sweeps.py" if "budget_sweep" in figure else
                       "plot_geometry_diagnostics.py")
        rows.append({"figure_member": figure,
                     "source_status": "DERIVED_PLOTTING_INPUTS_LOCATED",
                     "result_root": str(result_root),
                     "plot_script": str(scripts / plot_script),
                     "plot_script_sha256": script_hashes[plot_script],
                     "inputs": files,
                     "underlying_raw_dataset_verified": False})
    rows.append({"figure_member": "figures/response_quintiles_verified.pdf",
                 "source_status": "FROZEN_APPENDIX_C_FIGURE_NO_INPUT_ARRAYS_IN_ARCHIVE",
                 "archive": str(appendix_c_zip),
                 "archive_sha256": sha(appendix_c_zip),
                 "inputs": [], "underlying_raw_dataset_verified": False})
    rows.append({"figure_member": "figures/fig2.pdf",
                 "source_status": "SCHEMATIC_ASSET_NO_NUMERIC_PLOTTING_INPUT",
                 "inputs": [], "underlying_raw_dataset_verified": False})
    if {row["figure_member"] for row in rows} != {
            row["figure_member"] for row in lineage["rows"] if row["used_in_submitted_tex"]}:
        raise ValueError("Appendix plot-input map does not cover submitted referenced figures")
    unique_inputs = {item["path"]: item["sha256"] for row in rows for item in row["inputs"]}
    return {"status": "PLOT_INPUTS_LOCATED_PARTIAL_NUMERIC_PROVENANCE",
            "referenced_figures": len(rows),
            "appendix_b_derived_input_files": len(unique_inputs),
            "appendix_b_benchmark_count": len(BENCHMARKS),
            "appendix_c_frozen_figure_without_arrays": True,
            "figure_lineage_sha256": sha(figure_lineage),
            "appendix_b_zip_sha256": sha(appendix_b_zip),
            "appendix_c_zip_sha256": sha(appendix_c_zip),
            "script_hashes": script_hashes,
            "rows": rows,
            "claim_boundary": "Figure file identity is proven. Appendix B derived plotting arrays and scripts are located; separate rerender verification is required to establish image reproduction. Appendix C frozen figure lacks its underlying arrays in the supplied archive."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--implicit-root", type=Path, required=True)
    parser.add_argument("--figure-lineage", type=Path, required=True)
    parser.add_argument("--appendix-b-zip", type=Path, required=True)
    parser.add_argument("--appendix-c-zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.implicit_root, args.figure_lineage,
                   args.appendix_b_zip, args.appendix_c_zip)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "referenced_figures", "appendix_b_derived_input_files",
        "appendix_b_benchmark_count", "appendix_c_frozen_figure_without_arrays")},
                     indent=2))


if __name__ == "__main__":
    main()

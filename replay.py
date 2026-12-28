"""Restore and replay selected experiments in separate Python processes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASE = Path("Rebuttal/ga_nar_rebuttal")
RUNS = BASE / "rebuttal_runs"
OUT = Path("runs")
GROUPS = {
    "descriptors": "descriptor",
    "factorial": "weights factorial diagnostics",
    "modular": "modular",
    "oracle": "descriptor",
    "paired": "weights paired-models predictions",
    "ablation": "weights",
    "controls": "activation geometry-controls",
    "guidance": "activation local-response supervision",
    "supervision": "activation supervision",
    "resolution": "activation resolution reference-banks",
    "operators": "operators activation",
    "geometry": "spectra activation",
    "activations": "activation",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["all", *GROUPS])
    parser.add_argument("--device", default="cuda:0", help="CUDA device for the factorial study")
    parser.add_argument("--offline", action="store_true", help="Use already extracted data")
    args = parser.parse_args()
    os.chdir(ROOT)
    OUT.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(str(ROOT / p) for p in (".", BASE, "descriptor/src", "representation/src")))

    def run(*parts):
        subprocess.run([sys.executable, *map(str, parts)], env=env, check=True)

    def module(name, *parts):
        run("-m", "rebuttal." + name, *parts)

    selected = list(GROUPS) if args.study == "all" else [args.study]
    if not args.offline:
        run("fetch.py", *sorted({item for study in selected for item in GROUPS[study].split()}))
    for study in selected:
        print("Running", study, flush=True)
        dest = OUT / study
        if dest.exists() and any(dest.iterdir()):
            from tempfile import mkdtemp
            dest = Path(mkdtemp(prefix=study + "-", dir=OUT))
        print(f"Results directory: {dest}", flush=True)
        dest.mkdir(exist_ok=True)
        if study == "descriptors":
            module("replay_table1", "--systems", "all", "--out", dest)
        elif study == "factorial":
            module("replay_table2", "--source-root", "representation", "--lineage",
                   BASE / "audits/table2_lineage.csv", "--device", args.device, "--out", dest)
        elif study == "modular":
            run("check_modular.py", args.device)
        elif study == "oracle":
            run("descriptor/scripts/run_geometry_oracle_diagnostic.py", "--root", "descriptor/results/ga_nrl_five", "--output", dest)
        elif study == "paired":
            run("check_predictions.py")
            module("replay_main_table", "--source-root", "GA_NAR_LW_LATEST_REPRO_RELEASE", "--out", dest)
        elif study == "ablation":
            module("replay_h7_table", "--source-root", "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE", "--out", dest)
        elif study == "controls":
            module("verify_lrkz_four_activation_v114", "--workspace", ".", "--root", BASE,
                   "--evaluation", RUNS / "LRKZ_FOUR_ACTIVATION_EVAL_V114", "--out", dest / "controls.json")
        elif study == "guidance":
            module("verify_original_three_system_v2", "--root", BASE, "--out", dest / "verification.json")
            module("build_original_three_system_report_v2", "--root", BASE, "--out", dest)
        elif study == "supervision":
            module("build_lrkz_four_system_v3", "--root", ".", "--out", dest / "banks")
            module("build_lrkz_best_available_v4", "--root", ".", "--out", dest)
        elif study == "resolution":
            module("verify_abok_v21_ieee_independent_gate", "--root", BASE, "--config",
                   BASE / "configs/abok_v21_ieee_independent_high_direction_gate.json",
                   "--runs", RUNS / "ABOK_V21_IEEE_INDEPENDENT_GATE", "--out", dest / "ieee.json")
            module("verify_lrkz_other_systems_gate_v50", "--workspace", ".", "--root", BASE,
                   "--out", dest / "other.json")
        elif study == "operators":
            run("check_evidence.py")
            module("build_gypj_revision_stats_v73", "--json", dest / "summary.json",
                   "--csv", dest / "seeds.csv", "--markdown", dest / "results.md")
        elif study == "geometry":
            run("descriptor/scripts/plot_geometry_diagnostics.py", "--root",
                "descriptor/results/ga_nrl_five_geometry_updated", "--output", dest)
            run("descriptor/scripts/plot_budget_sweeps.py", "--root", "descriptor/results/ga_nrl_five", "--output", dest)
            cases = BASE / "outputs/paper_case_systems_v7_genuine"
            for case in ("synthetic", "ieee118", "duffing", "shallow_water", "kuramoto", "allen_cahn", "heat"):
                run(cases / "render_side_view.py", "--data", cases / case / "computed.npz", "--output", dest / case)
        elif study == "activations":
            run(BASE / "outputs/latex_packages/ganr_activation_appendix/build_figures.py")


if __name__ == "__main__":
    main()

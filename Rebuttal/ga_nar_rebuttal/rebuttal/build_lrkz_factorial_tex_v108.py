"""Render exploratory four-arm conditional effects for the LrKz appendix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def build(root: Path, output: Path, audit_path: Path) -> dict:
    source_path = root / "audits/lrkz_factorial_v107_table.json"
    source = json.loads(source_path.read_text())
    verification_path = root / "audits/lrkz_factorial_v107_verification.json"
    if (source["status"] != "PASS_LRKZ_V107_FOUR_ARM_FACTORIAL_TABLE" or
            source["settings"] != 7 or source["paired_seeds"] != 21 or
            source["source_hashes"]["verification"] != sha(verification_path)):
        raise ValueError("verified complete V107 factorial matrix required")
    system_label = {"ieee118_acpf": "IEEE-118", "kuramoto64": "Kuramoto-64",
                    "nonlinear_heat_fem": "Heat FEM"}
    activation_label = {"relu": "ReLU", "gelu": "GELU",
                        "swiglu": "SwiGLU", "softplus": "Softplus"}
    columns = (("residual_mean", "orientation_given_uniform_gain_pct"),
               ("residual_mean", "allocation_given_physical_gain_pct"),
               ("mse_std", "orientation_given_uniform_gain_pct"),
               ("mse_std", "allocation_given_physical_gain_pct"))
    lines = [
        r"\begin{table}[!htb]",
        r"\centering\scriptsize\setlength{\tabcolsep}{3pt}",
        r"\caption{Exploratory four-arm projector-by-allocation factorial contrast on a new V107 physical holdout. P-P is physical projector/physical allocation, P-U physical projector/exact-uniform allocation, R-R rank-matched random projector with response allocation recomputed for it, and R-U random projector/exact uniform. The orientation effect under uniform allocation compares P-U with R-U; the allocation effect at fixed physical projector compares P-P with P-U. Entries are mean $\pm$ sample SD (percentage points) of seed-paired gain $100(E_{\mathrm{control}}-E_{\mathrm{physical}})/E_{\mathrm{control}}$ across three seeds; positive favors physical information. V106 added R-U after V100 results were known, but V107 test inputs were generated only after all four arms froze. The interaction and all raw per-seed contrasts are archived; no formal significance claim is made.}",
        r"\label{tab:lrkz-factorial-ru}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"System & Activation & Residual orient.$\mid U$ & Residual alloc.$\mid P$ & MSE orient.$\mid U$ & MSE alloc.$\mid P$ \\",
        r"\midrule",
    ]
    for row in source["groups"]:
        cells = []
        for metric, effect in columns:
            item = row["metrics"][metric][effect]
            cells.append(f"${item['mean']:+.2f}\\pm{item['sample_sd']:.2f}$")
        lines.append(system_label[row["system"]] + " & " +
                     activation_label[row["activation"]] + " & " +
                     " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    result = {"status": "PASS_LRKZ_V108_FACTORIAL_MANUSCRIPT_TABLE",
              "settings": 7, "paired_seeds": 21,
              "source_hashes": {"factorial_table": sha(source_path),
                                "verification": sha(verification_path),
                                "tex": sha(output),
                                "builder": sha(Path(__file__))}}
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "out", "audit"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.out.resolve(), args.audit.resolve())
    print(json.dumps({"status": result["status"],
                      "settings": result["settings"]}, indent=2))


if __name__ == "__main__":
    main()

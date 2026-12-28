"""Render the source-verified exact-U H7 paired matrix for manuscript review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def build(root: Path, output: Path, audit_path: Path) -> dict:
    source_path = root / "audits/lrkz_paired_q4_v103.json"
    source = json.loads(source_path.read_text())
    evaluation_path = root / "rebuttal_runs/LRKZ_EXACT_TRACE_EVAL_V100/summary.json"
    if (source["status"] != "PASS_LRKZ_V103_H7_PAIRED_Q4_DESCRIPTIVE_TABLE" or
            source["settings"] != 7 or source["paired_seeds"] != 42 or
            source["source_hashes"]["evaluation"] != sha(evaluation_path)):
        raise ValueError("complete source-bound exact-U paired matrix required")
    columns = (("projector_random", "mse_gain_pct"),
               ("allocation_uniform_exact", "mse_gain_pct"),
               ("projector_random", "residual_gain_pct"),
               ("allocation_uniform_exact", "residual_gain_pct"))
    label_system = {"ieee118_acpf": "IEEE-118", "kuramoto64": "Kuramoto-64",
                    "nonlinear_heat_fem": "Heat FEM"}
    label_activation = {"relu": "ReLU", "gelu": "GELU",
                        "swiglu": "SwiGLU", "softplus": "Softplus"}
    lines = [
        r"\begin{table}[!htb]",
        r"\centering\scriptsize\setlength{\tabcolsep}{4pt}",
        r"\caption{Matched physical-origin controls in the seven Appendix H settings under the revised exact-trace protocol (V99/V100). Each entry is the mean $\pm$ sample SD (percentage points) of three paired-seed gains $100(E_{\mathrm{control}}-E_P)/E_{\mathrm{control}}$ on the same fresh 1,000-input-per-system physical holdout; positive favors the physical arm. $R$ uses an equal-rank random projector with response allocation recomputed for that projector; exact $U$ keeps the physical projector and intensity but enforces uniform allocation at inference. Residual is the mean raw-equation norm divided by the square root of state dimension. These results are separate from submitted Appendix H and the older soft-uniform ten-system cohort; no formal significance claim is made.}",
        r"\label{tab:lrkz-paired-exact-u}",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"System & Activation & MSE $P$ vs $R$ & MSE $P$ vs exact $U$ & Residual $P$ vs $R$ & Residual $P$ vs exact $U$ \\",
        r"\midrule",
    ]
    for row in source["group_rows"]:
        values = []
        for comparator, metric in columns:
            item = row["by_comparator"][comparator][metric]
            values.append(f"${item['mean']:+.2f}\\pm{item['sample_sd']:.2f}$")
        lines.append(label_system[row["system"]] + " & " +
                     label_activation[row["activation"]] + " & " +
                     " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    result = {"status": "PASS_LRKZ_V105_PAIRED_EXACT_U_MANUSCRIPT_TABLE",
              "settings": 7, "paired_seeds": 42,
              "source_hashes": {"paired_audit": sha(source_path),
                                "evaluation": sha(evaluation_path),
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

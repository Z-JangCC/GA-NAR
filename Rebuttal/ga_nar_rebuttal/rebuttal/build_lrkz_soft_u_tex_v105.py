"""Render the separate ten-system soft-U matrix for the LrKz appendix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


VARIANTS = ("physics_true", "projector_random", "allocation_uniform")


def formatted(values: list[float]) -> list[str]:
    precision = 3
    cells = [format(value, f".{precision}e") for value in values]
    while len(set(cells)) < len(values) and precision < 9:
        precision += 1
        cells = [format(value, f".{precision}e") for value in values]
    order = sorted(range(3), key=lambda index: values[index])
    cells[order[0]] = r"\textbf{$" + cells[order[0]] + "$}"
    cells[order[1]] = r"\underline{$" + cells[order[1]] + "$}"
    cells[order[2]] = "$" + cells[order[2]] + "$"
    return cells


def build(root: Path, output: Path, audit_path: Path) -> dict:
    source_path = root / "audits/lrkz_soft_u_ten_system_v103.json"
    source = json.loads(source_path.read_text())
    if (source["status"] != "PASS_LRKZ_V103_TEN_SYSTEM_SOFT_U_SUPPLEMENT" or
            source["systems"] != 10 or source["models"] != 360 or
            len(source["rows"]) != 10):
        raise ValueError("verified ten-system soft-U supplement required")
    lines = [
        r"\begin{table}[!htb]",
        r"\centering\footnotesize\setlength{\tabcolsep}{2pt}",
        r"\caption{Separate ten-system, four-activation soft-uniform supervision study (V89). Each arm is averaged over ReLU, GELU, Softplus, and SwiGLU with three seeds each, giving 12 frozen model results per system and arm on the same 512-input-per-system holdout. Residual is the mean raw-equation norm divided by the square root of state dimension; MSE uses standardized states. The uniform arm retains a trainable allocation head and is not the exact-U intervention of Table~\ref{tab:lrkz-paired-exact-u}. Lower is better; bold and underline mark the lowest and second-lowest unrounded arm means. Original systems trained for 400 epochs and extensions for 250, with equal arm budgets within each setting.}",
        r"\label{tab:lrkz-ten-system-soft-u}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"System & Residual $P$ & Residual $R$ & Residual soft $U$ & MSE $P$ & MSE $R$ & MSE soft $U$ \\",
        r"\midrule",
    ]
    for row in source["rows"]:
        residual = [row["residual_means"][variant] for variant in VARIANTS]
        mse = [row["mse_means"][variant] for variant in VARIANTS]
        lines.append(row["label"] + " & " +
                     " & ".join(formatted(residual) + formatted(mse)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    result = {"status": "PASS_LRKZ_V105_SOFT_U_MANUSCRIPT_SUPPLEMENT",
              "systems": 10, "models": 360,
              "source_hashes": {"soft_u_audit": sha(source_path),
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
                      "systems": result["systems"]}, indent=2))


if __name__ == "__main__":
    main()

"""Preserve the complete older ten-system soft-U grid outside the short reply."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


VARIANTS = ("physics_true", "projector_random", "allocation_uniform")


def format_group(values: list[float]) -> list[str]:
    precision = 3
    formatted = [format(value, f".{precision}e") for value in values]
    while len(set(formatted)) < len(values) and precision < 9:
        precision += 1
        formatted = [format(value, f".{precision}e") for value in values]
    order = sorted(range(len(values)), key=lambda index: values[index])
    formatted[order[0]] = "**" + formatted[order[0]] + "**"
    formatted[order[1]] = "<u>" + formatted[order[1]] + "</u>"
    return formatted


def build(root: Path, output: Path, audit_path: Path) -> dict:
    v89_path = root / "rebuttal_runs/LRKZ_DRS_STRESS_EVAL_V89/summary.json"
    v90_path = root / "audits/lrkz_four_activation_drs_stress_v90.json"
    verified_path = root / "audits/lrkz_drs_stress_v89_verification.json"
    v89, v90, verified = (json.loads(path.read_text()) for path in
                          (v89_path, v90_path, verified_path))
    if (v89["status"] != "LRKZ_V89_NEW_HOLDOUT_DRS_STRESS_COMPLETE" or
            v90["status"] != "LRKZ_V90_ONE_TEN_SYSTEM_DRS_STRESS_TABLE" or
            verified["status"] != "PASS_LRKZ_V89_360_DRS_STRESS_EQUATION_REPLAYS" or
            verified["source_hashes"]["evaluation"] != sha(v89_path) or
            len(v90["rows"]) != 10 or len(v89["rows"]) != 360):
        raise ValueError("complete verified ten-system V89 soft-U source required")
    lines = ["# LrKz: ten-system four-activation soft-U supplement", "",
             "All P/R/U means use the same V89 held-out inputs, four activations "
             "(ReLU, GELU, Softplus, SwiGLU) and three paired seeds per system. "
             "Residual is mean raw-equation norm divided by square root of state "
             "dimension; MSE uses standardized states. Lower is better. "
             "U has a uniform training target but a trainable allocation head, "
             "so it is soft U, not the reviewer-specified exact-uniform inference "
             "control. Bold marks the lowest value; underline marks the next lowest. "
             "Ranking uses unrounded values.", "",
             "| System | P residual | R residual | U soft residual | P MSE | R MSE | U soft MSE |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    rows = []
    for item in v90["rows"]:
        residual = [item["raw_metrics"]["center_residual_mean"][variant]
                    for variant in VARIANTS]
        mse = []
        for variant in VARIANTS:
            cells = [row["mse_std"] for row in v89["rows"]
                     if row["system"] == item["system"] and row["variant"] == variant]
            if len(cells) != 12:
                raise ValueError(f"incomplete soft-U system/arm: {item['system']}/{variant}")
            mse.append(statistics.mean(cells))
        lines.append("| " + item["label"] + " | " +
                     " | ".join(format_group(residual) + format_group(mse)) + " |")
        rows.append({"system": item["system"], "label": item["label"],
                     "residual_means": dict(zip(VARIANTS, residual)),
                     "mse_means": dict(zip(VARIANTS, mse))})
    lines += ["", "This cross-domain soft-U study has a different allocation "
              "intervention from the seven-setting exact-U V100 matrix; the two "
              "are reported separately.", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    result = {"status": "PASS_LRKZ_V103_TEN_SYSTEM_SOFT_U_SUPPLEMENT",
              "systems": 10, "models": 360, "rows": rows,
              "source_hashes": {"v89_evaluation": sha(v89_path),
                                "v89_verification": sha(verified_path),
                                "v90_summary": sha(v90_path),
                                "table": sha(output),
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

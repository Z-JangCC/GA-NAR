"""Render the complete V52 Heat attribution matrix after independent replay."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.evaluate_lrkz_heat_revised_v52 import sha
from rebuttal.run_lrkz_heat_revised_v51 import ACTIVATIONS, VARIANTS


def build(root: Path, output: Path) -> dict:
    evaluation_path = root / "rebuttal_runs/LRKZ_HEAT_REVISED_EVAL_V52/summary.json"
    audit_path = root / "audits/lrkz_heat_revised_v52_holdout_verification.json"
    evaluation, audit = (json.loads(path.read_text()) for path in (evaluation_path, audit_path))
    if (audit["status"] != "PASS_LRKZ_V52_HEAT_RANK3_54_CHECKPOINT_VECTOR_REPLAY" or
            audit["source_hashes"]["evaluation"] != sha(evaluation_path) or
            evaluation["models"] != 54 or len(evaluation["summaries"]) != 18 or
            evaluation["settings"] != 6):
        raise ValueError("V52 complete independently verified matrix required")
    lookup = {(row["activation"], row["variant"]): row for row in evaluation["summaries"]}
    lines = [
        "# LrKz V52: Heat FEM revised rank-3 gate, new real-solver holdout",
        "",
        "Primary endpoint: mean raw governing-equation residual; secondary endpoint: standardized MSE. "
        "All six activations, three seeds, three equal-capacity active GANR arms, and all adverse cells are reported.",
        "",
        "| Activation | Physical residual | Random residual | Uniform residual | "
        "Physical MSE | Random MSE | Uniform MSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for activation in ACTIVATIONS:
        rows = [lookup[(activation, variant)] for variant in VARIANTS]
        lines.append("| " + activation + " | " + " | ".join(
            [f"{row['residual_mean']:.8g}" for row in rows] +
            [f"{row['mse_mean']:.8g}" for row in rows]) + " |")
    lines.extend(["", "## Paired comparisons", ""])
    comparisons = audit["comparisons"]
    for comparator in VARIANTS[1:]:
        c = comparisons[comparator]
        lines.append(
            f"- Physical versus {comparator}: lower residual in "
            f"{c['physical_residual_mean_cell_wins']}/6 activation means and "
            f"{c['physical_residual_seed_wins']}/18 seeds; lower MSE in "
            f"{c['physical_mse_mean_cell_wins']}/6 activation means and "
            f"{c['physical_mse_seed_wins']}/18 seeds.")
    lines.extend([
        "", "The source is a newly revised, independently passed Heat numeric gate at rank 3. "
        "This does not retroactively certify the submitted Appendix J rank-5 gate or the original checkpoints.",
        "", "Sources: V51 frozen checkpoints, V52 real-solver labels and 54 complete prediction vectors; "
        "independent verification in audits/lrkz_heat_revised_v52_holdout_verification.json.", "",
    ])
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown_path = output.with_suffix(".md")
    json_path = output.with_suffix(".json")
    csv_path = output.with_name(output.name + "_seeds.csv")
    markdown_path.write_text("\n".join(lines))
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["activation", "variant", "seed",
                                                  "mse_std", "nrmse_std", "residual_mean"])
        writer.writeheader()
        for row in evaluation["rows"]:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    result = {"status": "LRKZ_V52_COMPLETE_HEAT_RANK3_TABLE",
              "source_hashes": {"evaluation": sha(evaluation_path), "audit": sha(audit_path)},
              "comparisons": comparisons, "summaries": evaluation["summaries"],
              "rows": evaluation["rows"],
              "table_sha256": sha(markdown_path), "seed_csv_sha256": sha(csv_path),
              "original_appendix_j_certified": False}
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()

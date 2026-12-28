"""Render all V54 Kuramoto settings and seeds after independent replay."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.build_lrkz_kuramoto_revised_targets_v53 import sha
from rebuttal.run_lrkz_kuramoto_revised_v53 import ACTIVATIONS, VARIANTS


def build(root: Path, output: Path) -> dict:
    evaluation_path = root / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_EVAL_V54/summary.json"
    audit_path = root / "audits/lrkz_kuramoto_revised_v54_holdout_verification.json"
    evaluation, audit = (json.loads(path.read_text()) for path in (evaluation_path, audit_path))
    if (audit["status"] != "PASS_LRKZ_V54_KURAMOTO_RANK1_54_CHECKPOINT_VECTOR_REPLAY" or
            audit["source_hashes"]["evaluation"] != sha(evaluation_path) or
            evaluation["models"] != 54 or len(evaluation["summaries"]) != 18 or
            evaluation["settings"] != 6):
        raise ValueError("V54 complete independently verified matrix required")
    lookup = {(row["activation"], row["variant"]): row for row in evaluation["summaries"]}
    lines = [
        "# LrKz V54: Kuramoto revised rank-1 gate, new real-solver holdout",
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
    for comparator in VARIANTS[1:]:
        c = audit["comparisons"][comparator]
        lines.append(f"- Physical versus {comparator}: lower residual in "
                     f"{c['physical_residual_mean_cell_wins']}/6 activation means and "
                     f"{c['physical_residual_seed_wins']}/18 seeds; lower MSE in "
                     f"{c['physical_mse_mean_cell_wins']}/6 activation means and "
                     f"{c['physical_mse_seed_wins']}/18 seeds.")
    lines.extend(["", "The source is a newly revised, independently passed Kuramoto "
                  "numeric gate at rank 1. This does not retroactively certify the submitted "
                  "Appendix J rank-3 gate or original checkpoints.",
                  "", "Sources: V53 frozen checkpoints, V54 solver labels, all 54 prediction vectors, "
                  "and audits/lrkz_kuramoto_revised_v54_holdout_verification.json.", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown_path, json_path = output.with_suffix(".md"), output.with_suffix(".json")
    csv_path = output.with_name(output.name + "_seeds.csv")
    markdown_path.write_text("\n".join(lines))
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["activation", "variant", "seed",
                                                  "mse_std", "nrmse_std", "residual_mean"])
        writer.writeheader()
        for row in evaluation["rows"]:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    result = {"status": "LRKZ_V54_COMPLETE_KURAMOTO_RANK1_TABLE",
              "source_hashes": {"evaluation": sha(evaluation_path), "audit": sha(audit_path)},
              "comparisons": audit["comparisons"], "summaries": evaluation["summaries"],
              "rows": evaluation["rows"], "table_sha256": sha(markdown_path),
              "seed_csv_sha256": sha(csv_path), "original_appendix_j_certified": False}
    json_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "comparisons": result["comparisons"]},
                     indent=2))


if __name__ == "__main__":
    main()

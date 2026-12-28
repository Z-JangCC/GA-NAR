"""Render the complete V66 equal-search five-arm physical holdout matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(root: Path, output: Path) -> dict:
    evaluation_path = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_EVAL_V66/summary.json"
    verification_path = root / "audits/lrkz_equal_search_v66_holdout_verification.json"
    selection_path = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_TRAIN_V65/selection_summary.json"
    evaluation, verification, selection = (
        json.loads(path.read_text()) for path in
        (evaluation_path, verification_path, selection_path))
    if (verification["status"] != "PASS_LRKZ_V66_105_SELECTED_CHECKPOINT_VECTOR_REPLAY" or
            verification["source_hashes"]["evaluation"] != sha(evaluation_path) or
            verification["source_hashes"]["selection"] != sha(selection_path) or
            evaluation["models"] != 105 or evaluation["settings"] != 7 or
            len(evaluation["summaries"]) != 35 or
            selection["arms"] != 35):
        raise ValueError("V66 full verified matrix or selection required")
    names = {"ieee118_acpf": "IEEE-118", "kuramoto64": "Kuramoto-64",
             "nonlinear_heat_fem": "Heat FEM"}
    activations = {"relu": "ReLU", "gelu": "GELU", "swiglu": "SwiGLU",
                   "softplus": "Softplus"}
    label = {"physics_true": "P", "projector_random": "R",
             "allocation_uniform": "U", "random_input_conditioning": "C",
             "random_uniform_no_physics": "N"}
    lookup = {(row["system"], row["activation"], row["variant"]): row
              for row in evaluation["summaries"]}
    settings = sorted({(row["system"], row["activation"])
                       for row in evaluation["summaries"]})
    if len(lookup) != 35 or len(settings) != 7:
        raise ValueError("V66 selected arm summary incomplete")
    lines = [
        "# LrKz V66: equal validation search, five active GANR arms",
        "",
        "Each of P (physical), R (reviewer random/recomputed), U (reviewer fixed-DRS/uniform), "
        "C (input-only pseudo-descriptors), and N (constant targets) received the same "
        "two-candidate grid and 400 epochs per candidate on seed 0. Candidate A/B was "
        "selected independently per arm by supervised validation MSE, then fixed for "
        "seeds 1/2. The physical holdout was generated only after all 105 selected "
        "checkpoints froze. No holdout outcome selected a candidate or checkpoint.",
        "", "Primary endpoint: mean raw governing-equation residual divided by "
        "sqrt(residual dimension); lower is better. Three paired seeds, 1,000 fresh "
        "physical inputs per system.", "",
        "| Setting | P residual | R residual | U residual | C residual | N residual |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for system, activation in settings:
        part = [lookup[(system, activation, variant)] for variant in evaluation["variants"]]
        lines.append("| " + names[system] + " / " + activations[activation] + " | " +
                     " | ".join(f"{row['residual_mean']:.8g}" for row in part) + " |")
    lines += ["", "Secondary endpoint: standardized prediction MSE, same frozen models and inputs.",
              "", "| Setting | P MSE | R MSE | U MSE | C MSE | N MSE |",
              "|---|---:|---:|---:|---:|---:|"]
    for system, activation in settings:
        part = [lookup[(system, activation, variant)] for variant in evaluation["variants"]]
        lines.append("| " + names[system] + " / " + activations[activation] + " | " +
                     " | ".join(f"{row['mse_mean']:.8g}" for row in part) + " |")
    lines += ["", "## Validation-selected candidate per setting and arm", "",
              "| Setting | P | R | U | C | N |",
              "|---|---:|---:|---:|---:|---:|"]
    for system, activation in settings:
        part = [lookup[(system, activation, variant)] for variant in evaluation["variants"]]
        lines.append("| " + names[system] + " / " + activations[activation] + " | " +
                     " | ".join(row["selected_candidate"] for row in part) + " |")
    lines += ["", "## Complete paired directions", ""]
    for variant in evaluation["variants"][1:]:
        comparison = verification["comparisons"][variant]
        lines.append(
            f"- P versus {label[variant]} ({variant}): lower residual in "
            f"{comparison['physical_residual_setting_wins']}/7 setting means and "
            f"{comparison['physical_residual_seed_wins']}/21 seeds; lower MSE in "
            f"{comparison['physical_mse_setting_wins']}/7 setting means and "
            f"{comparison['physical_mse_seed_wins']}/21 seeds.")
    lines += ["", "All adverse cells and per-seed vectors are retained. R/U remain the "
              "reviewer-specified contrasts; C/N are additional no-local-physics "
              "controls. This revised numeric-gate protocol is separate from the "
              "submitted Appendix J bank.", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown_path = output.with_suffix(".md")
    json_path = output.with_suffix(".json")
    csv_path = output.with_name(output.name + "_seeds.csv")
    markdown_path.write_text("\n".join(lines))
    with csv_path.open("w", newline="") as stream:
        columns = ("system", "activation", "variant", "seed", "candidate",
                   "mse_std", "residual_mean", "trainable_parameters",
                   "checkpoint_sha256", "labels_sha256", "prediction_vectors_sha256")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in evaluation["rows"]:
            writer.writerow({key: row[key] for key in columns})
    result = {
        "status": "LRKZ_V66_COMPLETE_EQUAL_SEARCH_FIVE_ARM_TABLE",
        "settings": 7, "models": 105,
        "variants": evaluation["variants"],
        "comparisons": verification["comparisons"],
        "summaries": evaluation["summaries"],
        "source_hashes": {"evaluation": sha(evaluation_path),
                          "verification": sha(verification_path),
                          "selection": sha(selection_path),
                          "markdown": sha(markdown_path),
                          "seed_csv": sha(csv_path),
                          "builder": sha(Path(__file__))},
    }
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

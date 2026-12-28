"""Render every V64 setting across reviewer and additional nonphysical arms."""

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
    evaluation_path = root / "rebuttal_runs/LRKZ_H7_NONPHYSICAL_EVAL_V64/summary.json"
    verification_path = root / "audits/lrkz_nonphysical_v64_holdout_verification.json"
    evaluation, verified = (json.loads(path.read_text()) for path in
                            (evaluation_path, verification_path))
    if (verified["status"] != "PASS_LRKZ_V64_FIVE_ARM_105_CHECKPOINT_VECTOR_REPLAY" or
            verified["source_hashes"]["evaluation"] != sha(evaluation_path) or
            evaluation["models"] != 105 or evaluation["settings"] != 7 or
            len(evaluation["summaries"]) != 35):
        raise ValueError("V64 complete verified five-arm matrix required")
    systems = {"ieee118_acpf": "IEEE-118", "kuramoto64": "Kuramoto-64",
               "nonlinear_heat_fem": "Heat FEM"}
    activations = {"relu": "ReLU", "gelu": "GELU", "swiglu": "SwiGLU",
                   "softplus": "Softplus"}
    labels = {"physics_true": "P", "projector_random": "R", "allocation_uniform": "U",
              "random_input_conditioning": "C", "random_uniform_no_physics": "N"}
    summaries = {(row["system"], row["activation"], row["variant"]): row
                 for row in evaluation["summaries"]}
    settings = sorted({(row["system"], row["activation"])
                       for row in evaluation["summaries"]})
    if len(summaries) != 35 or len(settings) != 7:
        raise ValueError("V64 missing or duplicated summaries")
    lines = [
        "# LrKz V64: five-arm active GANR comparison on a new common holdout",
        "",
        "P: physical projector and response targets. R: reviewer-specified rank-matched "
        "random projector with allocation recomputed from physical responses. "
        "U: reviewer-specified physical projector with uniform allocation. "
        "C: additional random projector with input-only pseudo-descriptors. "
        "N: additional random projector with constant intensity and uniform allocation. "
        "All arms retain the same active graph, capacity, paired seeds, budget, and metric code.",
        "", "Primary endpoint: mean raw governing-equation residual divided by "
        "sqrt(residual dimension); lower is better. Each value is the mean of three seeds "
        "on 1,000 fresh physical inputs per system.",
        "", "| Setting | P residual | R residual | U residual | C residual | N residual |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for system, activation in settings:
        part = [summaries[(system, activation, variant)] for variant in evaluation["variants"]]
        lines.append("| " + systems[system] + " / " + activations[activation] + " | " +
                     " | ".join(f"{row['residual_mean']:.8g}" for row in part) + " |")
    lines += ["", "Secondary endpoint: standardized state-prediction MSE, same checkpoints and holdout.",
              "", "| Setting | P MSE | R MSE | U MSE | C MSE | N MSE |",
              "|---|---:|---:|---:|---:|---:|"]
    for system, activation in settings:
        part = [summaries[(system, activation, variant)] for variant in evaluation["variants"]]
        lines.append("| " + systems[system] + " / " + activations[activation] + " | " +
                     " | ".join(f"{row['mse_mean']:.8g}" for row in part) + " |")
    lines += ["", "## Complete paired directions", ""]
    for variant in evaluation["variants"][1:]:
        row = verified["comparisons"][variant]
        lines.append(
            f"- P versus {labels[variant]} ({variant}): lower residual in "
            f"{row['physical_residual_mean_setting_wins']}/7 setting means and "
            f"{row['physical_residual_seed_wins']}/21 seeds; lower MSE in "
            f"{row['physical_mse_mean_setting_wins']}/7 setting means and "
            f"{row['physical_mse_seed_wins']}/21 seeds.")
    lines += ["", "R and U answer the reviewer-specified orientation/allocation "
              "controls. C and N test a different additional contrast: whether the "
              "same active structure works without physics-derived orientation or "
              "local targets. They do not replace R or U.",
              "", "Full per-seed results, source hashes, and vector replay are in "
              "the companion JSON/CSV and V64 independent verification.", ""]
    output.parent.mkdir(parents=True, exist_ok=True)
    markdown_path = output.with_suffix(".md")
    json_path = output.with_suffix(".json")
    csv_path = output.with_name(output.name + "_seeds.csv")
    markdown_path.write_text("\n".join(lines))
    with csv_path.open("w", newline="") as stream:
        columns = ("system", "activation", "variant", "seed", "residual_mean", "mse_std",
                   "trainable_parameters", "checkpoint_sha256", "labels_sha256",
                   "prediction_vectors_sha256")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in evaluation["rows"]:
            writer.writerow({key: row[key] for key in columns})
    result = {
        "status": "LRKZ_V64_COMPLETE_FIVE_ARM_NONPHYSICAL_CONTROL_TABLE",
        "settings": len(settings), "models": evaluation["models"],
        "variants": evaluation["variants"], "comparisons": verified["comparisons"],
        "summaries": evaluation["summaries"],
        "source_hashes": {"evaluation": sha(evaluation_path),
                          "verification": sha(verification_path),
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

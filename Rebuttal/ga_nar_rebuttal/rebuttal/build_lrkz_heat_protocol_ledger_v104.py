"""Summarize source-bound Heat training and selection differences by activation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def build(workspace: Path, root: Path, output: Path,
          markdown: Path) -> dict:
    audit_path = root / "audits/abok_q1_checkpoint_configuration.json"
    audit = json.loads(audit_path.read_text())
    main_script = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/reproduce_all.sh"
    h7_script = (workspace /
                 "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE/reproduce_controlled_ablation.sh")
    main_text, h7_text = main_script.read_text(), h7_script.read_text()
    if (audit["status"] != "PASS_HEAT_CHECKPOINT_SELECTION_TERMS" or
            len(audit["rows"]) != 12 or
            "--lambda-rho 0.5 --lambda-pi 0.5" not in main_text or
            "--lambda-rho 0 --lambda-pi 0" not in h7_text or
            audit["source_hashes"]["table3"]["dataset_sha256"] !=
            audit["source_hashes"]["table9"]["dataset_sha256"]):
        raise ValueError("Heat protocol source or checkpoint audit invalid")
    groups = []
    for protocol, activation in (("table3", "relu"), ("table3", "softplus"),
                                 ("table9", "relu"), ("table9", "softplus")):
        rows = sorted((row for row in audit["rows"]
                       if row["protocol"] == protocol and
                       row["activation"] == activation),
                      key=lambda row: row["seed"])
        if [row["seed"] for row in rows] != [0, 1, 2]:
            raise ValueError(f"Heat protocol group missing seed: {protocol}/{activation}")
        selection_weights = [row["inferred_validation_residual_weight"]
                             for row in rows]
        if all(abs(weight) < 1e-6 for weight in selection_weights):
            selection = "validation MSE"
        elif all(abs(weight - 10) < 1e-5 for weight in selection_weights):
            selection = "validation MSE + 10 x squared equation residual"
        else:
            raise ValueError(f"Heat selection weights differ by seed: {protocol}/{activation}")
        head_status = "trained" if all(
            row["head_weight_norms"]["rho_head.weight"] > 0 and
            row["head_weight_norms"]["pi_head.weight"] > 0
            for row in rows) else "zero"
        if head_status == "zero" and any(
                row["head_weight_norms"]["rho_head.weight"] != 0 or
                row["head_weight_norms"]["pi_head.weight"] != 0
                for row in rows):
            raise ValueError(f"mixed descriptor-head status: {protocol}/{activation}")
        groups.append({"protocol": protocol, "activation": activation,
                       "reproduction_script_descriptor_weights":
                           {"rho": .5 if protocol == "table3" else 0,
                            "pi": .5 if protocol == "table3" else 0},
                       "checkpoint_epochs": [row["best_epoch"] for row in rows],
                       "epochs_completed": [row["epochs_completed"] for row in rows],
                       "selection_objective_reconstructed": selection,
                       "descriptor_heads_at_selected_checkpoint": head_status,
                       "checkpoint_hashes": [row["checkpoint_sha256"] for row in rows]})
    result = {
        "status": "PASS_LRKZ_V104_HEAT_ACTIVATION_PROTOCOL_LEDGER",
        "groups": groups,
        "exact_historical_invocation_recovered": False,
        "selection_inferred_from_checkpoint_validation_scores": True,
        "same_dataset_hash_across_protocols": True,
        "source_hashes": {"checkpoint_audit": sha(audit_path),
                          "main_reproduction_script": sha(main_script),
                          "h7_reproduction_script": sha(h7_script),
                          "builder": sha(Path(__file__))},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# LrKz Heat FEM: checkpoint and validation protocol ledger", "",
             "Reproduction-script descriptor weights are documented script settings, "
             "not recovered historical command lines. The validation objective is "
             "reconstructed from each saved checkpoint's best score and the same "
             "validation inputs. Epoch -1 denotes the ridge-initialized checkpoint.", "",
             "| Cohort | Activation | Script rho/pi weights | Selected epochs (seeds 0/1/2) | Selection score | Selected rho/pi heads |",
             "|---|---|---:|---|---|---|"]
    for group in groups:
        weights = group["reproduction_script_descriptor_weights"]
        lines.append("| " + group["protocol"] + " | " + group["activation"] +
                     f" | {weights['rho']:.1f}/{weights['pi']:.1f} | " +
                     "/".join(str(epoch) for epoch in group["checkpoint_epochs"]) +
                     " | " + group["selection_objective_reconstructed"] +
                     " | " + group["descriptor_heads_at_selected_checkpoint"] + " |")
    lines += ["", "The main and H7 datasets match, while the Full checkpoint hashes "
              "do not. The submitted main Heat/Softplus residual also used a "
              "different evaluator configuration; strict replay and the corrected "
              "per-seed values are reported separately.", ""]
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "out", "markdown"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.workspace.resolve(), args.root.resolve(),
                   args.out.resolve(), args.markdown.resolve())
    print(json.dumps({"status": result["status"],
                      "groups": len(result["groups"])}, indent=2))


if __name__ == "__main__":
    main()

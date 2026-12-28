"""Join original-budget physical counts, measured stages, and model outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path, output: Path, table: Path) -> dict:
    root, output, table = root.resolve(), output.resolve(), table.resolve()
    budget_path = root / "audits/abok_q3_three_system_budget.json"
    components_path = root / "audits/abok_q3_physical_components.json"
    inference_path = root / "audits/abok_q3_paired_inference.json"
    ieee_path = (root / "rebuttal_runs/ABOK_Q3_IEEE_FULL_GEOMETRY_V1/"
                 "data_store/geometry/ieee118_acpf_v2/cost_summary.json")
    heat_path = root / "rebuttal_runs/E05_HEAT_FRESH_GEOMETRY_V2/cost_summary.json"
    kuramoto_path = root / "audits/abok_q3_kuramoto_cost_pilot.json"
    sources = {"budget": budget_path, "components": components_path,
               "inference": inference_path, "ieee_geometry": ieee_path,
               "heat_geometry": heat_path, "kuramoto_geometry": kuramoto_path}
    saved = {key: json.loads(path.read_text()) for key, path in sources.items()}
    budget, components, inference = (saved[key] for key in
                                     ("budget", "components", "inference"))
    if (budget["status"] != "PASS_THREE_SYSTEM_ORIGINAL_BUDGET_COST_AND_OUTCOMES" or
            components["status"] != "PASS_Q3_ORIGINAL_BUDGET_COMPONENT_SAMPLE_TIMING" or
            inference["status"] != "PASS_Q3_THREE_SYSTEM_PAIRED_MODEL_ONLY_CPU_INFERENCE" or
            len(budget["rows"]) != 3 or len(components["rows"]) != 3 or
            len(inference["by_system"]) != 3):
        raise ValueError("Q3 component sources incomplete")
    component = {row["system"]: row for row in components["rows"]}
    latency = {row["system"]: row for row in inference["by_system"]}
    rows = []
    for item in budget["rows"]:
        system = item["system"]
        micro, timing = component[system], latency[system]
        responses = item["geometry_centers"] * (4 * 8 + 8)
        operation_counts = {"response_evaluations": responses,
                            "nominal_continuation_solver_calls": responses * 8,
                            "jvp_factorizations": responses * 2,
                            "linear_rhs_actions": responses * 2 * 8}
        if system == "ieee118_acpf":
            archived = saved["ieee_geometry"]
            if (archived["nominal_continuation_calls"] !=
                    operation_counts["nominal_continuation_solver_calls"] or
                    any(archived[key] != operation_counts[key] for key in
                        ("jvp_factorizations", "linear_rhs_actions"))):
                raise ValueError("IEEE physical operation counts differ")
        elif system == "nonlinear_heat_fem":
            archived = saved["heat_geometry"]
            if any(archived[key] != operation_counts[key] for key in
                   ("nominal_continuation_solver_calls", "jvp_factorizations",
                    "linear_rhs_actions")):
                raise ValueError("Heat physical operation counts differ")
        else:
            archived = saved["kuramoto_geometry"]
            if (archived["geometry_construction_wall_sec"] !=
                    item["geometry_construction_sec"] or
                    not archived["center_match_archived"]):
                raise ValueError("Kuramoto fresh build differs")
        rows.append({**item, **operation_counts,
                     "center_selection_direction_bank_sec": micro["center_selection_and_direction_bank_sec"],
                     "sampled_continuation_sec_per_endpoint": micro["continuation_mean_sec_per_endpoint"],
                     "sampled_jvp_sec_per_endpoint": micro["jvp_mean_sec_per_endpoint"],
                     "sampled_response_count": micro["sampled_responses"],
                     "geometry_incremental_training_sec": item["geometry_stage_sec"] -
                          item["geometry_construction_sec"],
                     "labels_incremental_training_sec": item["labels_stage_sec"] -
                          item["extra_label_generation_sec"],
                     "geometry_inference_us_per_sample": timing["geometry_seconds_per_sample_mean"] * 1e6,
                     "labels_inference_us_per_sample": timing["extra_label_seconds_per_sample_mean"] * 1e6,
                     "matched_budget_unit": "measured_generation_wall_sec",
                     "strict_equal_nominal_solver_calls": False,
                     "strict_equal_jvp_or_rhs_actions": False})
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_Q3_THREE_SYSTEM_PHYSICAL_OPERATION_AND_TIME_LEDGER",
              "rows": rows,
              "budget_axis": "measured same-host generation/construction wall time",
              "component_timing_basis": "Independent serial sample of 32 response calls per system; center setup measured once. Full geometry wall comes from parallel fresh build and is not the sum of microtimings.",
              "inference_timing_basis": "CPU one thread, FP64, batch 256, same test set, three warmups, ten rounds, model-only; no solver or JVP.",
              "source_sha256": {**{key: sha(path) for key, path in sources.items()},
                                "table": sha(table), "code": sha(Path(__file__))},
              "claim_boundary": "Original-budget wall-clock comparisons do not equalize nominal solver calls, JVP factorizations or linear RHS actions. Kuramoto labels are exact inverse constructions and the large-label arm uses one full pass versus a 200-epoch geometry cap. IEEE geometry uses a compatible 180-output response proxy for historical 181-output prediction."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root, args.out, args.table)
    print(json.dumps({"status": report["status"], "systems": len(report["rows"])}))


if __name__ == "__main__":
    main()

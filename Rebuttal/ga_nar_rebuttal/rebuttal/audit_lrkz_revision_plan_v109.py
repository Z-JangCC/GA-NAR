"""Requirement-by-requirement audit of the LrKz revision plan."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.verify_lrkz_submission_5000 import table_row


def checked(requirement: str, condition: bool, evidence: list[Path],
            root: Path, note: str = "") -> dict:
    if not condition or any(not path.is_file() for path in evidence):
        raise ValueError(f"LrKz revision plan requirement failed: {requirement}")
    return {"requirement": requirement, "status": "VERIFIED",
            "evidence": [{"path": str(path.relative_to(root)),
                          "sha256": sha(path)} for path in evidence],
            "note": note}


def audit(root: Path, plan_path: Path, output: Path,
          markdown: Path) -> dict:
    plan = plan_path.read_text()
    if "P0 — 不解决不得发布" not in plan or "提交验收标准" not in plan:
        raise ValueError("wrong LrKz revision plan")
    p = lambda value: root / value
    response_path = p("outputs/LRKZ_ICLR2027_SUBMISSION_RESPONSE_5000.md")
    response = response_path.read_text()
    response_audit_path = p("audits/lrkz_submission_5000_verification.json")
    response_audit = json.loads(response_audit_path.read_text())
    heat_path = p("audits/lrkz_heat_protocol_ledger_v104.json")
    heat = json.loads(heat_path.read_text())
    gate_path = p("audits/lrkz_archived_gate_checkpoint_chain_v102.json")
    gate = json.loads(gate_path.read_text())
    strict_path = p("audits/lrkz_strict_main_matrix_v102.json")
    strict = json.loads(strict_path.read_text())
    access_path = p("audits/lrkz_eq96_test_access.json")
    access = json.loads(access_path.read_text())
    selection_path = p("audits/lrkz_q3_selection_exact.json")
    selection = json.loads(selection_path.read_text())
    paired_path = p("audits/lrkz_paired_q4_v103.json")
    paired = json.loads(paired_path.read_text())
    soft_path = p("audits/lrkz_soft_u_ten_system_v103.json")
    soft = json.loads(soft_path.read_text())
    factorial_path = p("audits/lrkz_factorial_v107_table.json")
    factorial = json.loads(factorial_path.read_text())
    factorial_verification_path = p("audits/lrkz_factorial_v107_verification.json")
    factorial_verification = json.loads(factorial_verification_path.read_text())
    manuscript_root = p("outputs/manuscript_draft_v13_lrkz")
    manuscript_tex_path = manuscript_root / "ganar_iclr2027_submission.tex"
    manuscript = manuscript_tex_path.read_text()
    manuscript_qa_path = manuscript_root / "DRAFT_QA_V13.json"
    manuscript_qa = json.loads(manuscript_qa_path.read_text())
    original_gate = json.loads(p("audits/lrkz_q2_archived_gate_table.json").read_text())
    entries = []
    entries.append(checked(
        "P0: archived 90%-rank gate belongs to Table 3 training assets",
        gate["status"] == "PASS_LRKZ_ARCHIVED_GATE_TO_TABLE3_54_CHECKPOINT_CHAIN"
        and gate["full_checkpoints"] == 54
        and gate["same_archived_geometry_assets_as_table3"]
        and not gate["all_archived_gates_passed"]
        and len(original_gate["rows"]) == 3
        and all(row["geometry_resolution_gate"] == "UNRESOLVED"
                for row in original_gate["rows"])
        and "ranks 10/3/5 (IEEE/Kuramoto/Heat); all three joint gates failed" in response,
        [gate_path, p("audits/lrkz_q2_archived_gate_table.json"), response_path], root,
        "Original 90%-rule failure remains explicit; revised 80%-rule pass is separate."))
    entries.append(checked(
        "P0: strict main-table residual and checkpoint replay",
        strict["status"] ==
        "PASS_LRKZ_V102_108_STRICT_CHECKPOINT_SPOT_AND_VECTOR_REPLAY"
        and strict["models"] == 108 and strict["settings"] == 18
        and strict["mse_mean_wins"] == 18
        and strict["residual_mean_wins"] == 17
        and strict["residual_seed_wins"] == 49,
        [strict_path, p("rebuttal_runs/E01/replayed_main_table.csv"),
         p("audits/table3_replayed_all.csv")], root,
        "Checks all vector hashes and strict model prediction spots; both Heat trends are versioned."))
    entries.append(checked(
        "P0: Heat training, selection and evaluator distinctions",
        heat["status"] == "PASS_LRKZ_V104_HEAT_ACTIVATION_PROTOCOL_LEDGER"
        and len(heat["groups"]) == 4
        and {row["selection_objective_reconstructed"]
             for row in heat["groups"] if row["protocol"] == "table9"}
        == {"validation MSE", "validation MSE + 10 x squared equation residual"}
        and "H7 Softplus instead selected by MSE" in response,
        [heat_path, p("audits/lrkz_q1_heat_lineage.json"), response_path], root,
        "Launcher weights are documented script settings, not recovered executed commands."))
    entries.append(checked(
        "P0: Full and Generic Control held-out information paths",
        access["status"] == "LRKZ_EQ96_21_CHECKPOINT_TRAIN_BANK_INTERPOLATION_REPLAY"
        and len(access["rows"]) == 21 and access["geometry_centers_train_only"]
        and not access["test_targets_directly_evaluated"]
        and not access["test_time_physics_solver_or_jvp"]
        and "H7 mixes estimators and modulation" in response,
        [access_path, response_path, manuscript_tex_path], root,
        "Different descriptor estimators are disclosed; H7 is not called a pure modulation test."))
    entries.append(checked(
        "P1: H7 selection enrichment and all-18 scope",
        selection["status"] == "EXACT_DESCRIPTIVE_SELECTION_AUDIT_LEGACY_PROTOCOLS"
        and "No prespecified selection rule is recorded" in response
        and "29.38% vs 11.31%" in response
        and "17.66% vs 4.66%" in response,
        [selection_path, response_path, p("audits/lrkz_full18_v33_holdout_verification.json")],
        root, "H7 is not described as a representative random subset."))
    entries.append(checked(
        "P1: exact U primary matched P/R/U with paired seed SD",
        paired["status"] == "PASS_LRKZ_V103_H7_PAIRED_Q4_DESCRIPTIVE_TABLE"
        and paired["settings"] == 7 and paired["paired_seeds"] == 42
        and response_audit["status"] ==
        "PASS_LRKZ_ICLR2027_RESPONSE_UNDER_5000_V114"
        and response_audit["q4_exact_u_paired_rows"] == 7
        and "rank-matched random projector" in response
        and "exact U keeps DRS/rho" in response,
        [paired_path, p("audits/lrkz_four_activation_v114_verification.json"),
         p("outputs/result_tables/lrkz_four_activation_exact_u_v114_seeds.csv"),
         response_audit_path, response_path], root,
        "Seven original Appendix H rows, three seeds, both endpoints and all unfavorable cells; the twelve-setting expansion remains separately archived."))
    entries.append(checked(
        "P1: ten-system soft U remains a separate protocol",
        soft["status"] == "PASS_LRKZ_V103_TEN_SYSTEM_SOFT_U_SUPPLEMENT"
        and soft["systems"] == 10 and soft["models"] == 360
        and "not pooled with exact U" in manuscript,
        [soft_path, p("outputs/result_tables/lrkz_soft_u_ten_system_v103.md"),
         manuscript_tex_path], root,
        "The soft-U cohort is not used as evidence for exact-uniform allocation."))
    entries.append(checked(
        "P2: optional random-projector exact-uniform fourth arm",
        factorial["status"] == "PASS_LRKZ_V107_FOUR_ARM_FACTORIAL_TABLE"
        and factorial["settings"] == 7 and factorial["paired_seeds"] == 21
        and factorial_verification["status"] ==
        "PASS_LRKZ_V107_84_FACTORIAL_VECTOR_AND_UNIFORM_REPLAY"
        and factorial_verification["models"] == 84
        and "sequential exploratory follow-up" in manuscript,
        [factorial_path, factorial_verification_path,
         p("outputs/result_tables/lrkz_factorial_v107_seeds.csv"),
         manuscript_tex_path], root,
        "Tests physical orientation with uniform allocation held fixed on a new holdout."))
    entries.append(checked(
        "manuscript consistency and PDF visual QA",
        manuscript_qa["status"] == "PASS_LRKZ_V13_AUTHOR_REVIEW_PDF_QA"
        and manuscript_qa["pages"] == 48
        and manuscript_qa["table_pages_visual_reviewed"] == [47, 48]
        and manuscript_qa["factorial_models"] == 84
        and not manuscript_qa["submitted_or_published"]
        and re.search(r"Table~\\ref\{tab:main_results\} is the authoritative corrected", manuscript)
        is not None,
        [manuscript_tex_path, manuscript_root / "ganar_iclr2027_submission.pdf",
         manuscript_qa_path, manuscript_root / "LRKZ_V13_MANIFEST.json"], root,
        "The manuscript is an author-review draft; the submitted PDF is untouched."))
    entries.append(checked(
        "submission reply length, tone and source binding",
        response_audit["characters"] == len(response)
        and len(response) <= 5000 and response_audit["result_tables"] == 3
        and response_audit["source_hashes"]["response"] == sha(response_path)
        and response.startswith("Thank you")
        and response.strip().splitlines()[-1].startswith("Thank you again"),
        [response_path, response_audit_path], root,
        "The 5,000-character response includes no invented 90%-rule pass."))
    abok_path = p("outputs/ABOK_ICLR2027_SUBMISSION_RESPONSE_5000.md")
    abok = abok_path.read_text()
    lrkz_q1 = response.split("**W1/Q1 - Heat FEM.**", 1)[1].split(
        "**W2/Q2 - Eq. (96), access, and gate.**", 1)[0]
    abok_q1 = abok.split("**Q1.", 1)[1].split(
        "**Q2.", 1)[0]
    matching = True
    for activation in ("ReLU", "Softplus"):
        row = table_row(lrkz_q1, activation)
        for source_label, mse, residual in (
            ("Table 3", row[1], row[3].split("->")[1].strip()),
            ("Tables 9/10", row[2], row[4]),
        ):
            source_lines = [line for line in abok_q1.splitlines()
                            if line.startswith(f"| {source_label} | {activation} |")]
            if len(source_lines) != 1:
                matching = False
                break
            source_row = [cell.strip() for cell in
                          source_lines[0].strip("|").split("|")]
            abok_mse = float(source_row[3].split("±")[0])
            abok_residual = float(source_row[4].split("±")[0])
            if (abs(float(mse) - abok_mse) > .0005 * abok_mse or
                    abs(float(residual) - abok_residual) > .0005 * abok_residual):
                matching = False
                break
    entries.append(checked(
        "cross-reviewer Heat numeric consistency",
        matching, [response_path, abok_path,
                   p("audits/reconciliation.md")], root,
        "LrKz and ABOK share the same strict Table 3 and H7 Heat means; "
        "the ABOK response itself was not edited."))
    alternative = {
        "item": "P2 shared-predictor Generic Control",
        "status": "ALTERNATIVE_CLAIM_BOUNDARY_USED",
        "reason": ("The plan explicitly allows narrowing H7 causal attribution if a "
                   "shared-predictor control is not added. The reply and manuscript "
                   "identify the estimator difference and rely on matched active "
                   "P/R/exact-U plus four-arm factorial controls for physical origin."),
        "evidence": [str(response_path.relative_to(root)),
                     str(manuscript_tex_path.relative_to(root))],
    }
    result = {"status": "PASS_LRKZ_V109_REVISION_PLAN_REQUIRED_ITEMS",
              "plan_sha256": sha(plan_path),
              "verified_required_items": len(entries),
              "requirements": entries,
              "optional_alternative": alternative,
              "submitted_or_published": False,
              "source_hashes": {"auditor": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# LrKz revision plan completion audit", "",
             "The required plan items below were checked against current source "
             "artifacts and verified model/data outcomes. This is an internal "
             "author-review package; nothing was submitted or published.", "",
             "| Plan requirement | Outcome | Evidence |",
             "|---|---|---|"]
    for row in entries:
        paths = ", ".join("`" + item["path"] + "`" for item in row["evidence"])
        lines.append(f"| {row['requirement']} | {row['status']} | {paths} |")
    lines += ["", "## Claim boundary", "",
              "The archived 90%-rule gate banks used by Table 3 Full checkpoints "
              "did not pass their joint geometry gate. The later 80%-rule "
              "numeric pass and exact-trace target reliability do not "
              "retroactively certify the submitted protocol. Table 3's "
              "anchor-only gains establish legacy prediction performance, "
              "while the revised exact-U and factorial results give "
              "system-dependent physical-origin evidence with negative "
              "cells retained.", "",
              "The optional shared-predictor Generic Control was not added. "
              "The plan's permitted alternative is used: H7 is described as "
              "mixing estimator and model-use differences, and mechanism "
              "attribution rests on the matched active P/R/U study.", ""]
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "plan", "out", "markdown"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve(), args.plan.resolve(),
                   args.out.resolve(), args.markdown.resolve())
    print(json.dumps({"status": result["status"],
                      "verified_required_items": result["verified_required_items"]},
                     indent=2))


if __name__ == "__main__":
    main()

"""Validation-only FNO modulation change from V39 to V42."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rebuttal.run_e06_joint_operator import ROOT, sha
from rebuttal.audit_gypj_v39_v40_mechanism import audit_system
from rebuttal import run_gypj_heat_rank3_fno_v42 as heat

PRIOR = ROOT / "audits/gypj_v39_v40_mechanism.json"


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    old = json.loads(PRIOR.read_text())
    if old["status"] != "PASS_GYPJ_V39_V40_VALIDATION_MECHANISM_AUDIT":
        raise ValueError("V39 mechanism audit differs")
    new = audit_system("nonlinear_heat_fem", heat, heat.VARIANTS)
    paired = []
    old_rows = {(r["variant"], r["seed"]): r for r in old["systems"]["heat_fno"]["rows"]}
    for row in new["rows"]:
        prior = old_rows[(row["variant"], row["seed"])]
        paired.append({"variant": row["variant"], "seed": row["seed"],
                       "v39_relative_output_modulation_rms": prior["relative_output_modulation_rms"],
                       "v42_relative_output_modulation_rms": row["relative_output_modulation_rms"],
                       "v42_over_v39_modulation_ratio": row["relative_output_modulation_rms"] /
                           prior["relative_output_modulation_rms"]})
    physical = [r for r in paired if r["variant"] == "physical"]
    result = {"status": "PASS_GYPJ_HEAT_V42_VALIDATION_MODULATION_AUDIT",
              "rows": new["rows"], "summary": new["summary"],
              "paired_modulation_change": paired,
              "physical_v42_over_v39_modulation_ratio_mean": statistics.mean(
                  r["v42_over_v39_modulation_ratio"] for r in physical),
              "source_hashes": {"prior_mechanism": sha(PRIOR),
                                "v42_config": sha(heat.CONFIG), "v42_lock": sha(heat.LOCK),
                                "audit_code": sha(Path(__file__))},
              "test_or_holdout_used": False,
              "submitted_appendix_j_certified": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"], "physical": result["summary"]["physical"],
                      "physical_v42_over_v39_modulation_ratio_mean": result["physical_v42_over_v39_modulation_ratio_mean"]}, indent=2))


if __name__ == "__main__": main()

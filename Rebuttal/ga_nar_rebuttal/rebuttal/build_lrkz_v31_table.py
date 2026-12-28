"""Render the four-arm V31 holdout summary for W2 review."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--out", type=Path, required=True); args = parser.parse_args()
    root=args.root.resolve(); source=root/"rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_EVAL_V31/summary.json"; data=json.loads(source.read_text())
    if data["status"]!="LRKZ_V31_FOUR_VARIANT_NEW_HOLDOUT_EVALUATED" or len(data["summaries"])!=7: raise ValueError("V31 summary incomplete")
    labels={"ieee118_acpf":"IEEE-118","kuramoto64":"Kuramoto-64","nonlinear_heat_fem":"Heat FEM"}
    lines=["# LrKz W2: physical correspondence versus random, uniform and shuffled targets","","Frozen V23 models evaluated on a new V31 physical holdout. Values are three-seed means; lower is better.","","| Setting | Physical MSE | Random MSE | Uniform MSE | Shuffled MSE | Physical residual | Random residual | Uniform residual | Shuffled residual |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in data["summaries"]:
        name=f"{labels[row['system']]} / {row['activation']}"
        lines.append(f"| {name} | {row['physics_true_mse_mean']:.6g} | {row['projector_random_mse_mean']:.6g} | {row['allocation_uniform_mse_mean']:.6g} | {row['targets_shuffled_mse_mean']:.6g} | {row['physics_true_residual_mean']:.6g} | {row['projector_random_residual_mean']:.6g} | {row['allocation_uniform_residual_mean']:.6g} | {row['targets_shuffled_residual_mean']:.6g} |")
    lines += ["","The shuffled arm preserves the active GANR structure but permutes train-center rho/pi correspondence. Across seven settings, shuffling raises mean MSE in 4/7 and raw-equation residual in 5/7 relative to physical targets. This supports correspondence as a physical-consistency factor, while the remaining cells prevent a universal MSE claim.","","V31 is exploratory: it does not certify the submitted Appendix J gate or replace the submitted legacy Table 3/Appendix H protocol.",""]
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text("\n".join(lines)); report={"status":"LRKZ_V31_TABLE_AUTHOR_REVIEW_ONLY","summary_sha256":sha(source),"table_sha256":sha(args.out),"settings":7,"appendix_j_certified":False}; args.out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))


if __name__=="__main__": main()

"""Render complete V58 IEEE results."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
from rebuttal.build_lrkz_kuramoto_revised_targets_v53 import sha
from rebuttal.run_lrkz_kuramoto_stronger_v55 import ACTIVATIONS,VARIANTS

def build(root,out):
 er=root/"rebuttal_runs/LRKZ_IEEE_STRONGER_EVAL_V58"; report=json.loads((er/"summary.json").read_text()); audit=json.loads((root/"audits/lrkz_ieee_stronger_v58_holdout_verification.json").read_text())
 if audit["status"]!="PASS_LRKZ_V58_IEEE_STRONGER_54_CHECKPOINT_VECTOR_REPLAY" or len(report["rows"])!=54: raise ValueError("V58 matrix incomplete")
 lookup={(r["activation"],r["variant"]):r for r in report["summaries"]}; lines=["# LrKz V58: IEEE stronger rank-4 active controls","","| Activation | Physical residual | Random residual | Uniform residual | Physical MSE | Random MSE | Uniform MSE |","|---|---:|---:|---:|---:|---:|---:|"]
 for a in ACTIVATIONS:
  rs=[lookup[(a,v)] for v in VARIANTS]; lines.append("| "+a+" | "+" | ".join([f"{r['residual_mean']:.8g}" for r in rs]+[f"{r['mse_mean']:.8g}" for r in rs])+" |")
 lines += ["","## Paired comparisons"]
 for v in VARIANTS[1:]:
  c=audit["comparisons"][v]; lines.append(f"- Physical versus {v}: lower residual in {c['physical_residual_mean_cell_wins']}/6 activation means and lower MSE in {c['physical_mse_mean_cell_wins']}/6.")
 lines += ["","All three arms use the stronger V57 budget and all checkpoint selections occur after epoch 300; the mixed IEEE outcome is not an early-stopping artifact. The revised rank-4 numeric gate passes, but the submitted Appendix J gate remains uncertified.","","Sources: V57 frozen checkpoints, V58 fresh real-solver labels, and independent vector replay.",""]
 out.parent.mkdir(parents=True,exist_ok=True); md=out.with_suffix(".md"); js=out.with_suffix(".json"); csvp=out.with_name(out.name+"_seeds.csv"); md.write_text("\n".join(lines))
 with csvp.open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=["activation","variant","seed","mse_std","nrmse_std","residual_mean"]); w.writeheader(); [w.writerow({k:r[k] for k in w.fieldnames}) for r in report["rows"]]
 result={"status":"LRKZ_V58_COMPLETE_IEEE_STRONGER_TABLE","comparisons":audit["comparisons"],"rows":report["rows"],"summaries":report["summaries"],"source_hashes":{"evaluation":sha(er/"summary.json"),"audit":sha(root/"audits/lrkz_ieee_stronger_v58_holdout_verification.json")},"original_appendix_j_certified":False}; js.write_text(json.dumps(result,indent=2)+"\n"); return result

def main():
 p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--out",type=Path,required=True); a=p.parse_args(); r=build(a.root.resolve(),a.out.resolve()); print(json.dumps({"status":r["status"],"comparisons":r["comparisons"]},indent=2))
if __name__=="__main__": main()

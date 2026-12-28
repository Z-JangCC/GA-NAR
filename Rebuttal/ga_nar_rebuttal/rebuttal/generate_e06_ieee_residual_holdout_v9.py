"""Generate the independent V9 residual-control holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.run_e06_joint_operator import ROOT, sha


CONFIG=ROOT/"configs/gypj_e06_ieee_residual_holdout_v9.json"; TRAIN_LOCK=ROOT/"configs/gypj_e06_ieee_residual_control_locked_v9.json"
PRIOR=list(generator.PRIOR)+[ROOT/"rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_HOLDOUT_V1/labels.npz",ROOT/"rebuttal_runs/E06_GYPJ_IEEE_CAPACITY_HOLDOUT_V4/labels.npz",ROOT/"rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_HOLDOUT_V5/labels.npz",ROOT/"rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_GRID_HOLDOUT_V7/labels.npz",ROOT/"rebuttal_runs/E06_GYPJ_IEEE_FILM_HOLDOUT_V8/labels.npz"]
STATUS="LOCKED_IEEE_RESIDUAL_CONTROL_HOLDOUT_UNEVALUATED"

def configure(): generator.CONFIG=CONFIG; generator.TRAIN_LOCK=TRAIN_LOCK; generator.PRIOR=PRIOR
def prepare(path:Path):
    configure(); lock=json.loads(TRAIN_LOCK.read_text())
    if lock["status"]!="LOCKED_E06_IEEE_SOFTPLUS_RESIDUAL_CONTROL_V9": raise ValueError("residual lock missing")
    report=generator.prepare(path); report["status"]=STATUS; report["v9_wrapper_sha256"]=sha(Path(__file__)); path.write_text(json.dumps(report,indent=2)+"\n"); return report
def generate(path:Path,output:Path):
    configure(); lock=json.loads(path.read_text())
    if lock["status"]!=STATUS or lock["v9_wrapper_sha256"]!=sha(Path(__file__)) or lock["source_hashes"]["training_lock"]!=sha(TRAIN_LOCK): raise ValueError("residual holdout changed")
    return generator.generate(path,output)
def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--prepare",action="store_true"); parser.add_argument("--manifest",type=Path,required=True); parser.add_argument("--out",type=Path); args=parser.parse_args(); result=prepare(args.manifest.resolve()) if args.prepare else generate(args.manifest.resolve(),args.out.resolve()); print(json.dumps({k:result[k] for k in ("status","count","max_physical_label_residual") if k in result},indent=2))
if __name__=="__main__": main()

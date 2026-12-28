"""Generate the capacity-control PINN holdout."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.run_e06_joint_operator import ROOT,sha
CONFIG=ROOT/"configs/gypj_e06_independent_pinn_generic_holdout_v12.json"
TRAIN_LOCK=ROOT/"configs/gypj_e06_independent_pinn_generic_locked_v12.json"
PRIOR=list(generator.PRIOR)+[ROOT/"rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_GANAR_HOLDOUT_V11/labels.npz"]
STATUS="LOCKED_INDEPENDENT_PINN_GENERIC_HOLDOUT_UNEVALUATED"
def configure():
    generator.CONFIG=CONFIG; generator.TRAIN_LOCK=TRAIN_LOCK; generator.PRIOR=PRIOR
def prepare(path):
    configure(); r=generator.prepare(path); r['status']=STATUS; r['v12_wrapper_sha256']=sha(Path(__file__)); path.write_text(json.dumps(r,indent=2)+'\n'); return r
def generate(path,out):
    configure(); m=json.loads(path.read_text())
    if m['status']!=STATUS or m['v12_wrapper_sha256']!=sha(Path(__file__)) or m['source_hashes']['training_lock']!=sha(TRAIN_LOCK): raise ValueError('generic holdout changed')
    return generator.generate(path,out)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--prepare',action=True if False else 'store_true'); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--out',type=Path); a=p.parse_args(); r=prepare(a.manifest.resolve()) if a.prepare else generate(a.manifest.resolve(),a.out.resolve()); print(json.dumps({k:r[k] for k in ('status','count','max_physical_label_residual') if k in r},indent=2))
if __name__=='__main__': main()

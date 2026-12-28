"""Generate independent holdout for the projector-target factorial."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.generate_e06_ieee_rho_only_holdout_v15 import PRIOR as OLD_PRIOR
from rebuttal.run_e06_joint_operator import ROOT, sha

CONFIG = ROOT / "configs/gypj_e06_ieee_projector_target_holdout_v16.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_ieee_projector_target_factorial_locked_v16.json"
PRIOR = list(OLD_PRIOR) + [ROOT / "rebuttal_runs/E06_GYPJ_IEEE_RHO_ONLY_HOLDOUT_V15/labels.npz"]
STATUS = "LOCKED_E06_IEEE_PROJECTOR_TARGET_HOLDOUT_UNEVALUATED"

def configure():
    generator.CONFIG, generator.TRAIN_LOCK, generator.PRIOR = CONFIG, TRAIN_LOCK, PRIOR

def prepare(path):
    if json.loads(TRAIN_LOCK.read_text())["status"] != "LOCKED_E06_IEEE_PROJECTOR_TARGET_FACTORIAL_V16":
        raise ValueError("factorial training lock missing")
    configure()
    result = generator.prepare(path)
    result["status"] = STATUS
    result["wrapper_sha256"] = sha(Path(__file__))
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result

def generate(path, output):
    configure()
    lock = json.loads(path.read_text())
    if (lock["status"] != STATUS or lock["wrapper_sha256"] != sha(Path(__file__)) or
            lock["source_hashes"]["training_lock"] != sha(TRAIN_LOCK)):
        raise ValueError("factorial holdout lock differs")
    return generator.generate(path, output)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = prepare(args.manifest.resolve()) if args.prepare else generate(args.manifest.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "count", "max_physical_label_residual") if key in result}, indent=2))

if __name__ == "__main__":
    main()

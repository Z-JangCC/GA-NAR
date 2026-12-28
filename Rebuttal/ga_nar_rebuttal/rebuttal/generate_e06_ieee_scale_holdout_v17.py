"""Generate a fresh solver holdout before the validation-only scale scan."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.generate_e06_ieee_projector_target_holdout_v16 import PRIOR as OLD_PRIOR
from rebuttal.run_e06_joint_operator import ROOT, sha

CONFIG = ROOT / "configs/gypj_e06_ieee_scale_scan_holdout_v17.json"
SCAN_LOCK = ROOT / "configs/gypj_e06_ieee_scale_scan_locked_v17.json"
PRIOR = list(OLD_PRIOR) + [ROOT / "rebuttal_runs/E06_GYPJ_IEEE_PROJECTOR_TARGET_HOLDOUT_V16/labels.npz"]
STATUS = "LOCKED_E06_IEEE_SCALE_V17_HOLDOUT_UNEVALUATED"

def configure():
    generator.CONFIG, generator.TRAIN_LOCK, generator.PRIOR = CONFIG, SCAN_LOCK, PRIOR

def prepare(path):
    if json.loads(SCAN_LOCK.read_text())["status"] != "LOCKED_E06_IEEE_SCALE_SCAN_V17_BEFORE_VALIDATION":
        raise ValueError("scale scan not locked")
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
            lock["source_hashes"]["training_lock"] != sha(SCAN_LOCK)):
        raise ValueError("scale holdout lock differs")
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

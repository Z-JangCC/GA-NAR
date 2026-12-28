"""Generate the paired independent-PINN holdout."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.run_e06_joint_operator import ROOT, sha

CONFIG = ROOT / "configs/gypj_e06_independent_pinn_ganar_holdout_v11.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_independent_pinn_ganar_locked_v11.json"
PRIOR = list(generator.PRIOR) + [ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_HOLDOUT_V10/labels.npz"]
STATUS = "LOCKED_INDEPENDENT_PINN_GANAR_HOLDOUT_UNEVALUATED"

def configure():
    generator.CONFIG = CONFIG
    generator.TRAIN_LOCK = TRAIN_LOCK
    generator.PRIOR = PRIOR

def prepare(path):
    configure()
    report = generator.prepare(path)
    report["status"] = STATUS
    report["v11_wrapper_sha256"] = sha(Path(__file__))
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report

def generate(path, output):
    configure()
    manifest = json.loads(path.read_text())
    if (manifest["status"] != STATUS or
            manifest["v11_wrapper_sha256"] != sha(Path(__file__)) or
            manifest["source_hashes"]["training_lock"] != sha(TRAIN_LOCK)):
        raise ValueError("PINN GA-NAR holdout changed")
    return generator.generate(path, output)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = (prepare(args.manifest.resolve()) if args.prepare else
              generate(args.manifest.resolve(), args.out.resolve()))
    print(json.dumps({key: result[key] for key in
                      ("status", "count", "max_physical_label_residual") if key in result}, indent=2))

if __name__ == "__main__":
    main()

"""Generate a fresh locked physical holdout for the paired PINN study."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.run_e06_joint_operator import ROOT, sha

CONFIG = ROOT / "configs/gypj_e06_independent_pinn_paired_holdout_v13.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_independent_pinn_paired_locked_v13.json"
PRIOR = list(generator.PRIOR) + [
    ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_HOLDOUT_V10/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_GANAR_HOLDOUT_V11/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_GENERIC_HOLDOUT_V12/labels.npz"]
STATUS = "LOCKED_INDEPENDENT_PINN_PAIRED_HOLDOUT_UNEVALUATED"

def configure():
    generator.CONFIG, generator.TRAIN_LOCK, generator.PRIOR = CONFIG, TRAIN_LOCK, PRIOR

def prepare(path):
    if json.loads(TRAIN_LOCK.read_text())["status"] != "LOCKED_E06_INDEPENDENT_PINN_THREE_WAY_V13":
        raise ValueError("PINN training protocol not locked")
    configure()
    report = generator.prepare(path)
    report["status"] = STATUS
    report["wrapper_sha256"] = sha(Path(__file__))
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report

def generate(path, out):
    configure()
    manifest = json.loads(path.read_text())
    if (manifest["status"] != STATUS or manifest["wrapper_sha256"] != sha(Path(__file__)) or
            manifest["source_hashes"]["training_lock"] != sha(TRAIN_LOCK)):
        raise ValueError("PINN holdout changed")
    return generator.generate(path, out)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = prepare(args.manifest.resolve()) if args.prepare else generate(args.manifest.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in ("status", "count", "max_physical_label_residual") if key in result}, indent=2))

if __name__ == "__main__":
    main()

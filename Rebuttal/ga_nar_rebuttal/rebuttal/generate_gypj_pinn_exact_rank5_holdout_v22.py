"""Lock a disjoint real-solver holdout for the revised-rank5 PINN cohort."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.generate_e06_ieee_exact_rank10_holdout_v21 import PRIOR as OLD_PRIOR
from rebuttal.run_e06_joint_operator import ROOT, sha

CONFIG = ROOT / "configs/gypj_e06_pinn_exact_rank5_holdout_v22.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_pinn_exact_rank5_training_locked_v22.json"
PRIOR = list(OLD_PRIOR) + [
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_EXACT_RANK10_HOLDOUT_V21/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_HOLDOUT_V13/labels.npz",
]
STATUS = "LOCKED_GYPJ_PINN_EXACT_RANK5_HOLDOUT_UNEVALUATED"


def configure():
    generator.CONFIG, generator.TRAIN_LOCK, generator.PRIOR = CONFIG, TRAIN_LOCK, PRIOR


def prepare(path):
    if json.loads(TRAIN_LOCK.read_text())["status"] != "LOCKED_GYPJ_PINN_EXACT_RANK5_V22":
        raise ValueError("PINN rank-5 training lock missing")
    configure()
    result = generator.prepare(path)
    result["status"] = STATUS
    result["wrapper_sha256"] = sha(Path(__file__))
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def generate(path, output):
    configure()
    manifest = json.loads(path.read_text())
    if (manifest["status"] != STATUS or manifest["wrapper_sha256"] != sha(Path(__file__)) or
            manifest["source_hashes"]["training_lock"] != sha(TRAIN_LOCK)):
        raise ValueError("PINN rank-5 holdout lock differs")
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

"""Lock and generate fresh IEEE holdout for aligned random-geometry control."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.run_e06_joint_operator import ROOT, sha

CONFIG = ROOT / "configs/gypj_e06_ieee_aligned_random_holdout_v14.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_ieee_aligned_random_training_locked_v14.json"
PRIOR = list(generator.PRIOR) + [
    ROOT / f"rebuttal_runs/{name}/labels.npz" for name in (
        "E06_GYPJ_IEEE_LOWLABEL_HOLDOUT_V1",
        "E06_GYPJ_IEEE_CAPACITY_HOLDOUT_V4",
        "E06_GYPJ_IEEE_ACTIVATION_HOLDOUT_V5",
        "E06_GYPJ_IEEE_SOFTPLUS_HOLDOUT_V6",
        "E06_GYPJ_IEEE_SOFTPLUS_GRID_HOLDOUT_V7",
        "E06_GYPJ_IEEE_FILM_HOLDOUT_V8",
        "E06_GYPJ_IEEE_RESIDUAL_HOLDOUT_V9",
        "E06_GYPJ_INDEPENDENT_PINN_HOLDOUT_V10",
        "E06_GYPJ_INDEPENDENT_PINN_GANAR_HOLDOUT_V11",
        "E06_GYPJ_INDEPENDENT_PINN_GENERIC_HOLDOUT_V12",
        "E06_GYPJ_INDEPENDENT_PINN_PAIRED_HOLDOUT_V13")]
STATUS = "LOCKED_E06_IEEE_ALIGNED_RANDOM_HOLDOUT_UNEVALUATED"

def configure():
    generator.CONFIG, generator.TRAIN_LOCK, generator.PRIOR = CONFIG, TRAIN_LOCK, PRIOR

def prepare(path):
    if json.loads(TRAIN_LOCK.read_text())["status"] != "LOCKED_E06_IEEE_ALIGNED_RANDOM_TRAINING_V14":
        raise ValueError("training matrix not locked")
    configure()
    manifest = generator.prepare(path)
    manifest["status"] = STATUS
    manifest["wrapper_sha256"] = sha(Path(__file__))
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

def generate(path, output):
    configure()
    lock = json.loads(path.read_text())
    if (lock["status"] != STATUS or lock["wrapper_sha256"] != sha(Path(__file__)) or
            lock["source_hashes"]["training_lock"] != sha(TRAIN_LOCK)):
        raise ValueError("holdout lock differs")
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

"""Generate the independent physical holdout for the FiLM control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.run_e06_joint_operator import ROOT, sha


CONFIG = ROOT / "configs/gypj_e06_ieee_film_holdout_v8.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_ieee_film_control_locked_v8.json"
PRIOR = list(generator.PRIOR) + [
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_HOLDOUT_V1/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_CAPACITY_HOLDOUT_V4/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_HOLDOUT_V5/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_HOLDOUT_V6/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_GRID_HOLDOUT_V7/labels.npz"]
STATUS = "LOCKED_IEEE_FILM_CONTROL_HOLDOUT_UNEVALUATED"


def configure():
    generator.CONFIG = CONFIG
    generator.TRAIN_LOCK = TRAIN_LOCK
    generator.PRIOR = PRIOR


def prepare(path: Path):
    lock = json.loads(TRAIN_LOCK.read_text())
    if lock["status"] != "LOCKED_E06_IEEE_SOFTPLUS_FILM_CONTROL_V8":
        raise ValueError("FiLM training lock is missing")
    configure()
    manifest = generator.prepare(path)
    manifest["status"] = STATUS
    manifest["v8_wrapper_sha256"] = sha(Path(__file__))
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(path: Path, output: Path):
    configure()
    manifest = json.loads(path.read_text())
    if (manifest["status"] != STATUS or manifest["v8_wrapper_sha256"] != sha(Path(__file__)) or
            manifest["source_hashes"]["training_lock"] != sha(TRAIN_LOCK)):
        raise ValueError("FiLM holdout source changed")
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

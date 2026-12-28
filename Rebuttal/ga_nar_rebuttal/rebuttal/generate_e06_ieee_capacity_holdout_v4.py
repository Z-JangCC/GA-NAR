"""Fresh IEEE holdout for V3 physics versus V4 unlabeled capacity controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.run_e06_joint_operator import ROOT, sha


CONFIG = ROOT / "configs/gypj_e06_ieee_capacity_holdout_v4.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_ieee_capacity_controls_locked_v4.json"
PRIOR = list(generator.PRIOR) + [
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_HOLDOUT_V1/labels.npz"]


def configure():
    generator.CONFIG = CONFIG
    generator.TRAIN_LOCK = TRAIN_LOCK
    generator.PRIOR = PRIOR


def prepare(path: Path):
    configure()
    manifest = generator.prepare(path)
    manifest["status"] = "LOCKED_IEEE_NO_AUX_CAPACITY_HOLDOUT_UNEVALUATED"
    manifest["v4_wrapper_sha256"] = sha(Path(__file__))
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(path: Path, output: Path):
    configure()
    manifest = json.loads(path.read_text())
    if (manifest["status"] != "LOCKED_IEEE_NO_AUX_CAPACITY_HOLDOUT_UNEVALUATED" or
            manifest["v4_wrapper_sha256"] != sha(Path(__file__)) or
            manifest["source_hashes"]["training_lock"] != sha(TRAIN_LOCK)):
        raise ValueError("V4 holdout source changed")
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

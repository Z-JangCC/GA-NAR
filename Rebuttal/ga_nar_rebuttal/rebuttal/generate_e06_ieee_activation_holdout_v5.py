"""Prelock a new physical IEEE holdout for the activation sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.run_e06_joint_operator import ROOT, sha


CONFIG = ROOT / "configs/gypj_e06_ieee_activation_holdout_v5.json"
SUITE = ROOT / "configs/gypj_e06_ieee_activation_sweep_locked_v5.json"
PRIOR = list(generator.PRIOR) + [
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_HOLDOUT_V1/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_CAPACITY_HOLDOUT_V4/labels.npz"]
STATUS = "LOCKED_IEEE_ACTIVATION_SWEEP_HOLDOUT_UNEVALUATED"


def configure():
    generator.CONFIG = CONFIG
    generator.TRAIN_LOCK = SUITE
    generator.PRIOR = PRIOR


def prepare(path: Path):
    suite = json.loads(SUITE.read_text())
    if (suite["status"] != "LOCKED_E06_IEEE_ACTIVATION_SWEEP_V5_BEFORE_TRAINING" or
            suite["test_or_holdout_used_for_selection"] or
            len(suite["entries"]) != 9 or
            any(sha(ROOT / row["path"]) != row["sha256"] for row in suite["entries"])):
        raise ValueError("activation suite not prelocked")
    configure()
    manifest = generator.prepare(path)
    manifest["status"] = STATUS
    manifest["v5_wrapper_sha256"] = sha(Path(__file__))
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(path: Path, output: Path):
    configure()
    manifest = json.loads(path.read_text())
    if (manifest["status"] != STATUS or
            manifest["v5_wrapper_sha256"] != sha(Path(__file__)) or
            manifest["source_hashes"]["training_lock"] != sha(SUITE)):
        raise ValueError("V5 holdout source changed")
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

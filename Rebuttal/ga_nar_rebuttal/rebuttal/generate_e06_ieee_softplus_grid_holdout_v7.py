"""Generate the independent V7 Softplus scale-grid holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.run_e06_joint_operator import ROOT, sha


CONFIG = ROOT / "configs/gypj_e06_ieee_softplus_grid_holdout_v7.json"
SUITE = ROOT / "configs/gypj_e06_ieee_softplus_scale_grid_locked_v7.json"
PRIOR = list(generator.PRIOR) + [
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_HOLDOUT_V1/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_CAPACITY_HOLDOUT_V4/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_HOLDOUT_V5/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_HOLDOUT_V6/labels.npz"]
STATUS = "LOCKED_IEEE_SOFTPLUS_SCALE_GRID_HOLDOUT_UNEVALUATED"


def configure():
    generator.CONFIG = CONFIG
    generator.TRAIN_LOCK = SUITE
    generator.PRIOR = PRIOR


def prepare(path: Path):
    suite = json.loads(SUITE.read_text())
    if (suite["status"] != "LOCKED_E06_IEEE_SOFTPLUS_SCALE_GRID_V7_BEFORE_TRAINING" or
            suite["test_or_holdout_used_for_selection"] or len(suite["entries"]) != 12 or
            any(sha(ROOT / row["path"]) != row["sha256"] for row in suite["entries"])):
        raise ValueError("V7 suite not prelocked")
    configure()
    manifest = generator.prepare(path)
    manifest["status"] = STATUS
    manifest["v7_wrapper_sha256"] = sha(Path(__file__))
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(path: Path, output: Path):
    configure()
    manifest = json.loads(path.read_text())
    if (manifest["status"] != STATUS or manifest["v7_wrapper_sha256"] != sha(Path(__file__)) or
            manifest["source_hashes"]["training_lock"] != sha(SUITE)):
        raise ValueError("V7 holdout source changed")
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

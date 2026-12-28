"""Lock a low-label optimization-step-matched follow-up before holdout use."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from rebuttal.run_e06_joint_operator import ROOT, sha


def prepare(output: Path):
    if output.exists():
        raise FileExistsError(output)
    parent_path = ROOT / "configs/gypj_e06_ieee_lowlabel_locked_v1.json"
    config_path = ROOT / "configs/gypj_e06_ieee_lowlabel_steps_v2.json"
    parent = json.loads(parent_path.read_text())
    config = json.loads(config_path.read_text())
    if (parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_SAME_BACKBONE_MATRIX" or
            parent["config"]["supervised_train_count"] != 2000 or
            config["epochs"] != 2000 or config["patience"] != 200 or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("step-matched follow-up is not a valid prelock")
    manifest = copy.deepcopy(parent)
    manifest["status"] = "LOCKED_E06_IEEE_LOWLABEL_STEP_MATCHED_V2"
    manifest["config"]["epochs"] = config["epochs"]
    manifest["config"]["patience"] = config["patience"]
    manifest["config"]["scope"] = ("Prospectively fixed 2000-label, approximately "
                                      "15800-update same-DeepONet matrix. All three variants "
                                      "and seeds retained; geometry gate remains exploratory.")
    manifest["parent_manifest_sha256"] = sha(parent_path)
    manifest["update_budget_config_sha256"] = sha(config_path)
    manifest["lock_script_sha256"] = sha(Path(__file__))
    manifest["test_or_holdout_used_for_selection"] = False
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.out.resolve())
    print(json.dumps({"status": result["status"], "epochs": result["config"]["epochs"],
                      "jobs": len(result["jobs"])}, indent=2))


if __name__ == "__main__":
    main()

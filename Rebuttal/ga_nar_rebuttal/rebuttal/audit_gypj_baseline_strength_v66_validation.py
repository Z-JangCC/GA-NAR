"""Compare stronger original backbones using train/validation evidence only."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rebuttal.run_e06_joint_operator import ROOT, sha
from rebuttal.train_gypj_baseline_strength_v66 import CONFIG, LOCK, RUN, checked


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    cfg, lock = checked()
    groups = []
    hashes = {"config": sha(CONFIG), "lock": sha(LOCK), "auditor": sha(Path(__file__))}
    for system, family in cfg["cells"]:
        rows = []
        for seed in cfg["seeds"]:
            job, = (row for row in lock["jobs"] if row["system"] == system and
                    row["kind"] == family and row["seed"] == seed)
            folder = RUN / system / family / "original" / str(seed)
            file = folder / "metrics.json"
            checkpoint = folder / "checkpoint.pt"
            result = json.loads(file.read_text())
            if (result["status"] != "GYPJ_V66_VALIDATION_SELECTED_CHECKPOINT" or
                    result["source_hashes"]["lock"] != sha(LOCK) or
                    result["source_hashes"]["checkpoint"] != sha(checkpoint) or
                    result["test_or_holdout_used_for_selection"] or
                    result["epochs_completed"] != cfg["epochs"]):
                raise ValueError(f"V66 original checkpoint differs: {system}/{family}/{seed}")
            hashes[f"{system}:{family}:{seed}"] = sha(file)
            rows.append({"seed": seed, "old_validation_mse": job["old_original_validation_mse"],
                         "new_validation_mse": result["best_validation_mse"],
                         "new_best_epoch": result["best_epoch"]})
        old = statistics.mean(row["old_validation_mse"] for row in rows)
        new = statistics.mean(row["new_validation_mse"] for row in rows)
        groups.append({"system": system, "family": family, "rows": rows,
                       "old_mean_validation_mse": old,
                       "new_mean_validation_mse": new,
                       "new_lower_than_old_mean": new < old,
                       "new_per_seed_validation_wins": sum(
                           row["new_validation_mse"] < row["old_validation_mse"]
                           for row in rows)})
    result = {"status": "GYPJ_V66_VALIDATION_ONLY_BASELINE_STRENGTH_AUDIT",
              "groups": groups,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": hashes}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"],
                      "groups": [{key: group[key] for key in
                                  ("system", "family", "old_mean_validation_mse",
                                   "new_mean_validation_mse", "new_per_seed_validation_wins")}
                                 for group in result["groups"]]}, indent=2))


if __name__ == "__main__":
    main()

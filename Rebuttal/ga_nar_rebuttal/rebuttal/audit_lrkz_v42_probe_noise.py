"""Compare V42 allocation split noise with frozen controller target error."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rebuttal.run_abok_v19_ieee_independent_gate import signal_ratio


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dominant_share(raw: np.ndarray, dimension: int, rank: int) -> np.ndarray:
    dominant = rank * raw[:, :4].mean(axis=(1, 2))
    complement = (dimension - rank) * raw[:, 4:].mean(axis=(1, 2))
    return dominant / (dominant + complement)


def audit(root: Path) -> dict:
    probe_path = root / "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_PROBE_V42/targets.npz"
    probe_verification_path = root / "audits/lrkz_ieee_descriptor_probe_v42_verification.json"
    evaluation_path = root / "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_PROBE_EVAL_V42/summary.json"
    evaluation_verification_path = root / "audits/lrkz_ieee_descriptor_probe_eval_v42_verification.json"
    probe_verified, evaluated, eval_verified = (json.loads(path.read_text()) for path in
        (probe_verification_path, evaluation_path, evaluation_verification_path))
    if (probe_verified["status"] != "PASS_LRKZ_V42_DISJOINT_TRAIN_GEOMETRY_PROBE" or
            probe_verified["source_hashes"]["targets"] != sha(probe_path) or
            evaluated["status"] != "LRKZ_V42_FROZEN_CONTROLLER_DISJOINT_GEOMETRY_TARGETS_EVALUATED" or
            eval_verified["status"] != "PASS_LRKZ_V42_54_DISJOINT_GEOMETRY_CONTROLLER_REPLAY" or
            eval_verified["source_hashes"]["evaluation_summary"] != sha(evaluation_path)):
        raise ValueError("V42 targets or controllers not independently verified")
    with np.load(probe_path, allow_pickle=False) as bank:
        raw, centers = bank["raw_scores"], bank["centers"]
    dimension = centers.shape[1]
    rows = []
    for index, label in enumerate(("physics_true", "random_0", "random_1", "random_2")):
        first = dominant_share(raw[index, :, :, :512], dimension, 4)
        second = dominant_share(raw[index, :, :, 512:], dimension, 4)
        split_rmse = float(np.sqrt(np.mean((first - second) ** 2)))
        target_sd = float(np.std((first + second) / 2, ddof=1))
        rows.append({"projector": label, "split_pi_rmse": split_rmse,
                     "target_pi_sd": target_sd, "S_pi": signal_ratio(first, second)})
    physical_model_errors = [row["pi_rmse"] for row in evaluated["rows"]
                             if row["variant"] == "physics_true"]
    physical_error_mean = float(np.mean(physical_model_errors))
    result = {
        "status": "LRKZ_V42_PROBE_NOISE_VERSUS_CONTROLLER_ERROR_AUDIT",
        "centers": len(centers), "projectors": len(rows),
        "rows": rows,
        "physical_model_pi_rmse_mean": physical_error_mean,
        "physical_model_error_over_split_noise": physical_error_mean / rows[0]["split_pi_rmse"],
        "probe_targets_used_for_training_or_selection": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"probe_targets": sha(probe_path),
                          "probe_verification": sha(probe_verification_path),
                          "controller_evaluation": sha(evaluation_path),
                          "controller_verification": sha(evaluation_verification_path),
                          "code": sha(Path(__file__))},
        "interpretation": "V42 pi probe estimates are repeatable under independent Hutchinson halves, but the physical controller's new-center error is much larger. This diagnoses target-head generalization within supervised train inputs, not end-to-end prediction on new inputs."
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"],
                      "physical_model_error_over_split_noise": result["physical_model_error_over_split_noise"],
                      "physical_S_pi": result["rows"][0]["S_pi"]}, indent=2))


if __name__ == "__main__":
    main()

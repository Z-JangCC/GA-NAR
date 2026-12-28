"""Independent saved-vector check for the frozen pi intervention."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, bank: Path) -> dict:
    report_path = bank / "summary.json"
    report = json.loads(report_path.read_text())
    if (report["status"] != "LRKZ_Q4_FROZEN_PI_INTERVENTION_EXPLORATORY_NOT_TRAINED_CONTROL" or
            report["jobs"] != 9 or report["trained_uniform_pi_comparator"] or
            report["appendix_j_certified"] or report["paper_faithful_result"]):
        raise ValueError("intervention scope or job count changed")
    checks = []
    for row in report["rows"]:
        system, activation, seed = row["system"], row["activation"], row["seed"]
        dataset = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
                   if system == "ieee118_acpf" else
                   root.parents[1] / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" /
                   system / "dataset.npz")
        path = bank / system / activation / str(seed) / "intervention_test.npz"
        if row["intervention_vectors_sha256"] != sha(path):
            raise ValueError("intervention vectors changed")
        with np.load(dataset, allow_pickle=False) as data, np.load(path, allow_pickle=False) as saved:
            test = data["test"].astype(int)
            if not np.array_equal(saved["test_index"], test):
                raise ValueError("test sample IDs differ")
            natural = saved["natural_prediction_std"]
            uniform = saved["uniform_pi_prediction_std"]
            learned_pi = saved["learned_pi"]
            if (natural.shape != uniform.shape or learned_pi.shape != (len(test), 2) or
                    not np.allclose(learned_pi.sum(axis=1), 1, rtol=0, atol=1e-12)):
                raise ValueError("prediction or learned-pi arrays invalid")
            target = ((data["z"][test] - data["z_mean"]) / data["z_scale"]).astype(np.float32)
            physics = make_system(system)
            measured = {}
            for label, prediction in (("natural", natural), ("uniform_pi", uniform)):
                measured[label + "_mse"] = float(np.mean((prediction - target) ** 2))
                physical = prediction * data["z_scale"] + data["z_mean"]
                if system == "ieee118_acpf":
                    full = np.empty((len(test), int(data["original_output_dimension"])))
                    full[:, data["retained_output_indices"].astype(int)] = physical
                    full[:, data["removed_output_indices"].astype(int)] = data["fixed_output_values"]
                    physical = full
                residual = np.asarray([
                    np.linalg.norm(physics.residual(state, q)) / math.sqrt(physics.state_dimension)
                    for state, q in zip(physical, data["q"][test])])
                if not np.allclose(residual, saved[label + "_residual"], rtol=0, atol=1e-11):
                    raise ValueError(f"saved physical residual changed: {system}/{seed}/{label}")
                measured[label + "_residual"] = float(residual.mean())
            for field, value in measured.items():
                if not np.isclose(value, row[field], rtol=0, atol=1e-11):
                    raise ValueError(f"summary value changed: {system}/{seed}/{field}")
            checks.append({"system": system, "activation": activation, "seed": seed,
                           "test_count": len(test), "vectors_sha256": sha(path),
                           "dataset_sha256": sha(dataset)})
    if len({(r["system"], r["seed"]) for r in checks}) != 9:
        raise ValueError("nine unique jobs were not verified")
    return {"status": "PASS_INDEPENDENT_NINE_JOB_PI_INTERVENTION_VECTORS_AND_PHYSICS",
            "jobs": len(checks), "rows": checks,
            "summary_sha256": sha(report_path), "code_sha256": sha(Path(__file__)),
            "appendix_j_certified": False, "trained_uniform_pi_comparator": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve(), args.bank.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "jobs": result["jobs"]}, indent=2))


if __name__ == "__main__":
    main()

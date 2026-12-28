"""Independent source and physical spot checks for V21 P2/P3 target banks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.build_lrkz_h7_revised_targets_v21 import random_seed


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_h7_revised_target_protocol_v21.json"
    config = json.loads(config_path.read_text())
    rows = []
    for system_name in ("kuramoto64", "nonlinear_heat_fem"):
        folder = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system_name
        bank_path, summary_path = folder / "targets.npz", folder / "summary.json"
        summary = json.loads(summary_path.read_text())
        release = workspace / config["source_release"] / "data_store"
        dataset_path = release / "processed" / system_name / "dataset.npz"
        geometry_path = release / "geometry" / system_name / "geometry.npz"
        if (summary["source_hashes"]["config"] != sha(config_path) or
                summary["source_hashes"]["dataset"] != sha(dataset_path) or
                summary["source_hashes"]["geometry"] != sha(geometry_path) or
                summary["source_hashes"]["targets"] != sha(bank_path) or
                summary["test_data_used"] or summary["appendix_j_certified"]):
            raise ValueError(f"V21 {system_name} bank lost source binding")
        with np.load(dataset_path, allow_pickle=False) as dataset:
            q, z = dataset["q"], dataset["z"]
            train, val, test = (dataset[key].astype(int) for key in ("train", "val", "test"))
            q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        with np.load(geometry_path, allow_pickle=False) as geometry:
            frozen_centers, states = geometry["centers"], geometry["states"]
        with np.load(bank_path, allow_pickle=False) as bank:
            centers, rho, pi = bank["centers"], bank["rho"], bank["pi"]
            projectors, scores, residuals = (bank[key] for key in
                                            ("projectors", "scores", "center_residuals"))
        if (not np.array_equal(centers, frozen_centers) or
                scores.shape != (4, len(centers), q.shape[1]) or
                pi.shape != (4, len(centers), 2) or
                not np.allclose(pi.sum(axis=-1), 1, atol=1e-12)):
            raise ValueError(f"V21 {system_name} target arrays malformed")
        row_to_id = {row.tobytes(): int(i) for i, row in zip(train, np.ascontiguousarray(q[train]))}
        ids = np.asarray([row_to_id.get(row.tobytes(), -1) for row in np.ascontiguousarray(centers)])
        if (np.any(ids < 0) or len(set(ids)) != len(ids) or
                np.intersect1d(ids, val).size or np.intersect1d(ids, test).size or
                not np.array_equal(z[ids], states)):
            raise ValueError(f"V21 {system_name} centers are not train-only solved states")
        rank = int(summary["rank"])
        total = scores.sum(axis=-1)
        normalizer = float(total[0].mean())
        expected_rho = total[0] / (total[0] + normalizer)
        expected_pi = np.stack((scores[:, :, :rank].sum(axis=-1) / total,
                                scores[:, :, rank:].sum(axis=-1) / total), axis=-1)
        if not np.allclose(rho, expected_rho, atol=1e-12) or not np.allclose(pi, expected_pi, atol=1e-12):
            raise ValueError(f"V21 {system_name} target arithmetic differs")
        bases = []
        eigvals, eigvecs = np.linalg.eigh(projectors[0])
        bases.append(np.concatenate((eigvecs[:, eigvals > .5].T,
                                     eigvecs[:, eigvals <= .5].T)))
        for seed in (0, 1, 2):
            basis, _ = np.linalg.qr(np.random.default_rng(random_seed(
                config["protocol_id"], system_name, seed)).normal(size=(q.shape[1], q.shape[1])))
            if not np.allclose(projectors[seed + 1], basis[:, :rank] @ basis[:, :rank].T, atol=1e-10):
                raise ValueError("random projector does not match prespecified seed")
            bases.append(basis.T)
        physical = make_system(system_name)
        probes = math.sqrt(q.shape[1]) * np.eye(q.shape[1])
        checked = 0
        for slot in (0, 1, 3):
            for center_id in (0, len(centers) // 2, len(centers) - 1):
                residual = (np.linalg.norm(physical.residual(states[center_id], centers[center_id])) /
                            math.sqrt(physical.state_dimension))
                if abs(float(residual) - residuals[center_id]) > 1e-10:
                    raise ValueError("center residual spot check differs")
                for direction_id in (0, rank - 1, rank, q.shape[1] - 1):
                    values, okay = estimate_standardized_response_scores(
                        physical, states[center_id], centers[center_id], q_scale, z_scale,
                        bases[slot][direction_id], config["scale"], probes)
                    if not okay or abs(float(np.mean(values)) - scores[slot, center_id, direction_id]) > 1e-10:
                        raise ValueError("physical response spot check differs")
                    checked += 1
        rows.append({"system": system_name, "centers": len(ids), "rank": rank,
                     "physical_spot_checks": checked, "target_sha256": sha(bank_path),
                     "summary_sha256": sha(summary_path)})
    return {"status": "PASS_LRKZ_H7_V21_REAL_TARGETS", "rows": rows,
            "test_data_used": False, "appendix_j_certified": False,
            "physical_code_sha256": {
                "kuramoto": sha(workspace / "ganar/systems/kuramoto.py"),
                "nonlinear_heat": sha(workspace / "ganar/systems/nonlinear_heat.py"),
                "finite_scale": sha(workspace / "ganar/nrgd/finite_scale.py"),
                "implicit_jvp": sha(workspace / "ganar/sensitivity/implicit_jvp.py"),
                "continuation": sha(workspace / "ganar/solvers/continuation.py"),
            },
            "code_sha256": sha(Path(__file__))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()

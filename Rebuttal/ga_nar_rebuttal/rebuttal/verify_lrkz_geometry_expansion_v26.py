"""Verify V26 train-only center selection, exact-target arithmetic and physics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_geometry_expansion_v26.json"
    config = json.loads(config_path.read_text())
    reports = []
    for system in config["systems"]:
        folder = root / "rebuttal_runs/LRKZ_GEOMETRY_EXPANSION_V26" / system
        bank_path, summary_path = folder / "targets.npz", folder / "summary.json"
        summary = json.loads(summary_path.read_text())
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        old_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
        if (summary["status"] != "LRKZ_V26_EXPANDED_TRAIN_ONLY_EXACT_TRACE_TARGETS" or
                summary["source_hashes"]["config"] != sha(config_path) or
                summary["source_hashes"]["dataset"] != sha(dataset_path) or
                summary["source_hashes"]["old_target"] != sha(old_path) or
                summary["source_hashes"]["new_target"] != sha(bank_path) or
                summary["test_data_used"] or summary["appendix_j_certified"]):
            raise ValueError(f"V26 source binding fails: {system}")
        with np.load(dataset_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
            train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
            q_scale, z_scale = data["q_scale"], data["z_scale"]
        with np.load(old_path, allow_pickle=False) as old:
            old_centers = old["centers"]
            old_projector = old["projectors"][0]
            old_normalizer = float(old["scores"][0].sum(axis=1).mean())
        with np.load(bank_path, allow_pickle=False) as bank:
            ids, centers, scores = bank["center_indices"].astype(int), bank["centers"], bank["scores"]
            rho, pi, projector = bank["rho"], bank["pi"], bank["projector"]
            residuals = bank["center_residuals"]
            normalizer = float(bank["rho_normalizer"])
        if (len(ids) != 2048 or not np.isin(ids, train).all() or
                np.intersect1d(ids, val).size or np.intersect1d(ids, test).size or
                len(np.unique(ids)) != len(ids) or not np.array_equal(centers, q[ids]) or
                not np.array_equal(projector, old_projector) or normalizer != old_normalizer):
            raise ValueError(f"V26 target bank changes frozen data contract: {system}")
        old_rows = {row.tobytes() for row in np.ascontiguousarray(old_centers)}
        if any(row.tobytes() in old_rows for row in np.ascontiguousarray(centers)):
            raise ValueError(f"V26 centers overlap original geometry bank: {system}")
        seed = int.from_bytes(hashlib.sha256(
            f'{config["selection_namespace"]}|{system}'.encode()).digest()[:8], "little")
        eligible = np.asarray([i for i in train if q[i].tobytes() not in old_rows], dtype=int)
        expected_ids = np.random.default_rng(seed).permutation(np.sort(eligible))[:2048]
        if not np.array_equal(ids, expected_ids):
            raise ValueError(f"V26 center selection differs from locked RNG: {system}")
        rank = int(round(np.trace(projector)))
        total = scores.sum(axis=1)
        if (not np.allclose(rho, total / (total + normalizer), atol=1e-12) or
                not np.allclose(pi[:, 0], scores[:, :rank].sum(axis=1) / total, atol=1e-12) or
                not np.allclose(pi.sum(axis=1), 1, atol=1e-12)):
            raise ValueError(f"V26 exact target arithmetic changed: {system}")
        eigenvalues, eigenvectors = np.linalg.eigh(projector)
        basis = np.concatenate((eigenvectors[:, eigenvalues > .5].T,
                                eigenvectors[:, eigenvalues <= .5].T))
        physical = make_system(system)
        probes = math.sqrt(q.shape[1]) * np.eye(q.shape[1])
        spots = 0
        for center_id in (0, len(ids) // 2, len(ids) - 1):
            residual = float(np.linalg.norm(physical.residual(z[ids[center_id]], centers[center_id])) /
                             math.sqrt(physical.state_dimension))
            if abs(residual - residuals[center_id]) > 1e-10:
                raise ValueError("V26 center residual differs")
            for direction_id in (0, rank - 1, rank, q.shape[1] - 1):
                values, okay = estimate_standardized_response_scores(
                    physical, z[ids[center_id]], centers[center_id], q_scale, z_scale,
                    basis[direction_id], config["scale"], probes)
                if not okay or abs(float(np.mean(values)) - scores[center_id, direction_id]) > 1e-10:
                    raise ValueError(f"V26 direct physical score differs: {system}/{center_id}/{direction_id}")
                spots += 1
        reports.append({"system": system, "centers": len(ids), "rank": rank,
                        "physical_spot_checks": spots, "targets_sha256": sha(bank_path),
                        "summary_sha256": sha(summary_path)})
    return {"status": "PASS_LRKZ_V26_EXPANDED_TRAIN_ONLY_TARGETS",
            "systems": reports, "test_data_used": False,
            "appendix_j_certified": False,
            "verification_code_sha256": sha(Path(__file__))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

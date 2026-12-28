"""Independently verify the disjoint-center IEEE rank-hypothesis pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.data.geometry import build_geometry_banks
from ganar.nrgd.dominant_subspace import project_response_operator
from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_rank_holdout_v4 import sha


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/e04j_rank_holdout_v4.json"
    config = json.loads(config_path.read_text())
    folder = root / "rebuttal_runs/E04J_IEEE_RANK_HOLDOUT_V4"
    summary_path, bank_path = folder / "summary.json", folder / "response_bank.npz"
    summary = json.loads(summary_path.read_text())
    discovery_path = root / config["discovery_response_bank"]
    hypothesis_path = root / config["discovery_rank_audit"]
    dataset_path = root / config["source_dataset"]
    if (summary["status"] != "E04J_IEEE_V4_INDEPENDENT_RANK_HYPOTHESIS_DIAGNOSTIC" or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["discovery_bank"] != sha(discovery_path) or
            summary["source_hashes"]["hypothesis_audit"] != sha(hypothesis_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path) or
            summary["source_hashes"]["response_bank"] != sha(bank_path) or
            summary["source_hashes"]["code"] != sha(root / "rebuttal/run_e04j_rank_holdout_v4.py") or
            summary["discovery_center_overlap"] != 0 or
            summary["test_data_used"] or summary["full_appendix_j_certified"]):
        raise ValueError("V4 independent bank is incomplete or stale")
    with np.load(bank_path, allow_pickle=False) as bank:
        indices, centers, states, directions, hutch = (bank[key] for key in
                                                       ("center_indices", "centers", "states",
                                                        "directions", "hutchinson"))
        scores, raw, valid = bank["scores"], bank["raw_scores"], bank["valid"]
    with np.load(discovery_path, allow_pickle=False) as discovery:
        excluded = discovery["center_indices"].astype(int)
    with np.load(dataset_path, allow_pickle=False) as dataset:
        train, val, test = (dataset[key].astype(int) for key in ("train", "val", "test"))
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        eligible = np.asarray(sorted(set(train.tolist()) - set(excluded.tolist())), dtype=int)
        expected_indices = np.sort(np.random.default_rng(config["center_seed"]).choice(
            eligible, 1024, replace=False))
        if (not np.array_equal(indices, expected_indices) or
                not np.array_equal(centers, dataset["q"][indices]) or
                np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
                np.intersect1d(indices, excluded).size):
            raise ValueError("V4 center selection differs from disjoint train protocol")
    expected_directions = scientific_rng("sphere_direction", config["direction_namespace"]).normal(
        size=(1024, 256, 99))
    expected_directions /= np.linalg.norm(expected_directions, axis=-1, keepdims=True)
    expected_hutch = build_geometry_banks(1024, 99,
                                          namespace=config["hutchinson_namespace"]).hutchinson
    if (directions.shape != (1024, 256, 99) or raw.shape != (1024, 256, 8) or
            valid.shape != (1024, 256) or not valid.all() or
            not np.isfinite(raw).all() or
            not np.array_equal(directions, expected_directions) or
            not np.array_equal(hutch, expected_hutch) or
            not np.allclose(scores, raw.mean(axis=-1), rtol=0, atol=1e-12)):
        raise ValueError("V4 responses differ from frozen directions or Hutchinson probes")
    with threadpool_limits(limits=1):
        physical, ok = response_scores_v2(
            make_system("ieee118_acpf"), states[0], centers[0],
            q_scale, z_scale, retained, directions[0, 0], 0.02, hutch[0])
    spot_error = float(np.max(np.abs(physical - raw[0, 0]))) if ok else float("inf")
    if spot_error > 1e-10:
        raise ValueError("V4 physical response spot check failed")
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / 1024
    projected, eigenvalues, _ = project_response_operator(moment)
    raw_operator = (101 * moment / np.trace(moment) - np.eye(99)) / 2
    e_proj = float(np.linalg.norm(projected - raw_operator) /
                   (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps))
    halves = []
    for part in (slice(0, 512), slice(512, 1024)):
        half_moment = np.einsum("nk,nki,nkj->ij", scores[part],
                                directions[part], directions[part]) / 512
        halves.append(project_response_operator(half_moment)[2])
    rows = []
    for key, mass in (("original_90_percent", .90),
                      ("post_hoc_80_percent_holdout", .80)):
        rank = int(np.searchsorted(np.cumsum(eigenvalues), mass * eigenvalues.sum()) + 1)
        overlap = float(np.linalg.norm(halves[0][:, :rank].T @ halves[1][:, :rank]) ** 2 / rank)
        saved = summary[key]
        if (rank != saved["rank"] or
                not np.isclose(e_proj, saved["E_proj"], rtol=0, atol=1e-10) or
                not np.isclose(overlap, saved["Q_sub"], rtol=0, atol=1e-10) or
                saved["E_proj_pass"] != (e_proj <= .25) or
                saved["Q_sub_pass"] != (overlap >= .90)):
            raise ValueError("V4 rank-rule diagnostics differ from saved responses")
        rows.append({"rule": key, "mass": mass, "rank": rank,
                     "E_proj": e_proj, "Q_sub": overlap,
                     "E_proj_pass": e_proj <= .25,
                     "Q_sub_pass": overlap >= .90})
    first = 99 * raw[:, :, :4].mean(axis=(1, 2))
    second = 99 * raw[:, :, 4:].mean(axis=(1, 2))
    normalizer = float(np.mean(np.r_[first, second]))
    rho_a, rho_b = first / (first + normalizer), second / (second + normalizer)
    disagreement = float(np.mean((rho_a - rho_b) ** 2))
    signal = max(float(np.var((rho_a + rho_b) / 2)) - disagreement / 2, 0.0)
    s_rho = float(np.sqrt(signal / (disagreement / 2 + 100 * np.finfo(float).eps)))
    if not np.isclose(s_rho, summary["S_rho_independent_hutch"], rtol=0, atol=1e-10):
        raise ValueError("V4 independent Hutchinson signal differs")
    report = {"status": "PASS_E04J_IEEE_V4_INDEPENDENT_RANK_HYPOTHESIS_NOT_GATE",
              "centers": 1024, "directions_per_center": 256,
              "discovery_center_overlap": 0,
              "physical_spot_max_abs_error": spot_error,
              "rows": rows, "S_rho_independent_hutch": s_rho,
              "test_data_used": False, "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "summary": sha(summary_path),
                                "response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "Independent center, direction, split, physical-response and rank-rule verification. The 80%-mass rule was selected after V3 and is assessed only as a new hypothesis; no original Appendix J gate or S_pi is certified."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()

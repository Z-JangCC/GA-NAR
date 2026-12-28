"""Verify V5 allocation responses and both rank-rule signal calculations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.data.geometry import build_geometry_banks
from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)
from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_allocation_rank_v5 import sha


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/e04j_allocation_rank_v5.json"
    config = json.loads(config_path.read_text())
    folder = root / "rebuttal_runs/E04J_IEEE_ALLOCATION_RANK_V5"
    summary_path, bank_path = folder / "summary.json", folder / "response_bank.npz"
    summary = json.loads(summary_path.read_text())
    v4_path = root / config["source_bank"]
    verification_path = root / config["source_verification"]
    dataset_path = root / config["dataset"]
    if (summary["status"] != "E04J_IEEE_V5_ALLOCATION_RANK_COMPARISON_NOT_CERTIFIED" or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["v4_verification"] != sha(verification_path) or
            summary["source_hashes"]["v4_response_bank"] != sha(v4_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path) or
            summary["source_hashes"]["response_bank"] != sha(bank_path) or
            summary["source_hashes"]["code"] != sha(root / "rebuttal/run_e04j_allocation_rank_v5.py") or
            summary["test_data_used"] or summary["full_appendix_j_certified"]):
        raise ValueError("V5 allocation comparison is not hash-bound")
    with np.load(bank_path, allow_pickle=False) as bank:
        raw, indices, centers, hutch = (bank[key] for key in
                                        ("raw_allocation", "center_indices", "centers", "hutchinson"))
        latent_r, latent_c, ranks = (bank[key] for key in
                                     ("dominant_latent", "complement_latent", "ranks"))
    with np.load(v4_path, allow_pickle=False) as source:
        if (not np.array_equal(indices, source["center_indices"][:256]) or
                not np.array_equal(centers, source["centers"][:256])):
            raise ValueError("V5 allocation centers differ from independent V4 bank")
        states, scores, directions = (source[key] for key in
                                      ("states", "scores", "directions"))
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if (not np.isin(indices, dataset["train"]).all() or
                np.intersect1d(indices, dataset["val"]).size or
                np.intersect1d(indices, dataset["test"]).size):
            raise ValueError("V5 allocation centers are not train-only")
    expected_latent = build_geometry_banks(256, 99,
                                            namespace=config["latent_namespace"])
    expected_hutch = scientific_rng("hutchinson", config["hutchinson_namespace"]).choice(
        [-1., 1.], size=(256, 64, 99))
    if (raw.shape != (2, 256, 8, 64) or not np.isfinite(raw).all() or
            not np.array_equal(hutch, expected_hutch) or
            not np.array_equal(latent_r, expected_latent.dominant_latent) or
            not np.array_equal(latent_c, expected_latent.complement_latent)):
        raise ValueError("V5 random latent or Hutchinson bank differs")
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / 1024
    projected, _, _ = project_response_operator(moment)
    rows = []
    for k, mass in enumerate((.90, .80)):
        projector, rank, _ = extract_dominant_response_subspace(projected, mass=mass)
        if rank != ranks[k] or rank != summary["rows"][k]["rank"]:
            raise ValueError("V5 projector rank changed")
        direction = latent_r[0, 0] @ projector.T
        direction /= np.linalg.norm(direction)
        with threadpool_limits(limits=1):
            physical, ok = response_scores_v2(
                make_system("ieee118_acpf"), states[0], centers[0],
                q_scale, z_scale, retained, direction, 0.02, hutch[0])
        spot_error = float(np.max(np.abs(physical - raw[k, 0, 0]))) if ok else float("inf")
        if spot_error > 1e-10:
            raise ValueError("V5 physical allocation response spot check failed")
        values = raw[k]
        tr_a = rank * values[:, :2, :32].mean(axis=(1, 2))
        tc_a = (99 - rank) * values[:, 4:6, :32].mean(axis=(1, 2))
        tr_b = rank * values[:, 2:4, 32:].mean(axis=(1, 2))
        tc_b = (99 - rank) * values[:, 6:8, 32:].mean(axis=(1, 2))
        first = np.stack((tr_a, tc_a), axis=1)
        second = np.stack((tr_b, tc_b), axis=1)
        first /= first.sum(axis=1, keepdims=True)
        second /= second.sum(axis=1, keepdims=True)
        q_alloc = float(np.sqrt(first * second).sum(axis=1).mean())
        disagreement = float(np.mean((first[:, 0] - second[:, 0]) ** 2))
        signal = max(float(np.var((first[:, 0] + second[:, 0]) / 2)) -
                     disagreement / 2, 0.0)
        s_pi = float(np.sqrt(signal / (disagreement / 2 + 100 * np.finfo(float).eps)))
        if (not np.isclose(q_alloc, summary["rows"][k]["Q_alloc"], rtol=0, atol=1e-10) or
                not np.isclose(s_pi, summary["rows"][k]["S_pi"], rtol=0, atol=1e-10)):
            raise ValueError("V5 allocation signal differs from saved responses")
        rows.append({"mass_rule": mass, "rank": rank, "Q_alloc": q_alloc,
                     "S_pi": s_pi, "physical_spot_max_abs_error": spot_error,
                     "Q_alloc_pass": q_alloc >= .90, "S_pi_pass": s_pi >= 2})
    report = {"status": "PASS_E04J_IEEE_V5_ALLOCATION_RANK_COMPARISON_NOT_GATE",
              "centers": 256, "hutchinson_probes": 64,
              "rows": rows, "test_data_used": False,
              "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "summary": sha(summary_path),
                                "response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "Train-split, random-source, physical response and independent allocation-split arithmetic verified for both frozen rank rules. No full Appendix J certification."}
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

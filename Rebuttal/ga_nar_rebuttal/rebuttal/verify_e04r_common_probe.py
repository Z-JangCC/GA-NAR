"""Independently verify shared E04-R train probes and saved rho/pi statistics."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.data.geometry import build_geometry_banks
from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)
from ganar.systems import make_system
from rebuttal.run_e04r_common_probe import (PROBE_COUNT, PROBE_SEED, SCALE,
                                             SEEDS, SYSTEMS, score, sha)


def verify(workspace: Path, root: Path, run_root: Path, output: Path) -> dict:
    workspace, root, run_root, output = (path.resolve() for path in
                                         (workspace, root, run_root, output))
    summary_path = run_root / "summary.json"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "E04_R_COMMON_PROBE_DESCRIPTORS_EXPLORATORY" or
            summary["probe_count_per_system"] != PROBE_COUNT or
            summary["probe_seed"] != PROBE_SEED or summary["scale"] != SCALE or
            summary["test_used"] or summary["paper_faithful_result"] or
            [row["system"] for row in summary["records"]] != list(SYSTEMS) or
            summary["source_hashes"]["model_mse_residual_audit"] != sha(
                root / "audits/e04r_exploratory_verification.json") or
            summary["source_hashes"]["code"] != sha(root / "rebuttal/run_e04r_common_probe.py")):
        raise ValueError("E04-R common-probe summary is incomplete or stale")
    records = []
    for record in summary["records"]:
        system = record["system"]
        dataset = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
                   if system == "ieee118_acpf" else
                   workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz")
        artifact = run_root / f"{system}.npz"
        if record["artifact_sha256"] != sha(artifact) or record["dataset_sha256"] != sha(dataset):
            raise ValueError("E04-R common-probe source hash mismatch")
        with np.load(dataset, allow_pickle=False) as data:
            train, val, test = (data[name].astype(int) for name in ("train", "val", "test"))
            q, z = data["q"], data["z"]
            q_scale, z_scale = data["q_scale"], data["z_scale"]
            retained = (data["retained_output_indices"].astype(int)
                        if "retained_output_indices" in data else np.arange(z.shape[1]))
            if system == "ieee118_acpf":
                full = np.empty((len(z), int(data["original_output_dimension"])))
                full[:, retained] = z
                full[:, data["removed_output_indices"].astype(int)] = data["fixed_output_values"]
                z = full
        with np.load(artifact, allow_pickle=False) as saved:
            indices, sphere, rho, pi = (saved[key] for key in
                                        ("probe_indices", "sphere_scores", "rho", "allocation"))
            ranks, normalizers = saved["ranks"], saved["normalizers"]
        bank_centers = set()
        for seed in SEEDS:
            bank = root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" / system / str(seed) / "response_bank.npz"
            if record["response_bank_sha256"][str(seed)] != sha(bank):
                raise ValueError("E04-R response bank hash mismatch")
            with np.load(bank, allow_pickle=False) as arrays:
                bank_centers.update(arrays["center_indices"].astype(int).tolist())
                expected_bar = q.shape[1] * arrays["scores"][:, 0].mean()
            if not np.isclose(normalizers[SEEDS.index(seed)], expected_bar, rtol=0, atol=1e-12):
                raise ValueError("E04-R rho normalizer mismatch")
        available = np.asarray(sorted(set(train.tolist()) - bank_centers), dtype=int)
        expected_indices = np.sort(np.random.default_rng(PROBE_SEED).choice(
            available, PROBE_COUNT, replace=False))
        if (indices.shape != (PROBE_COUNT,) or not np.array_equal(indices, expected_indices) or
                np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
                sphere.shape != (PROBE_COUNT, 8) or rho.shape != (3, PROBE_COUNT) or
                pi.shape != (3, PROBE_COUNT, 2) or
                not np.isfinite(sphere).all() or not np.isfinite(rho).all() or
                not np.isfinite(pi).all() or np.any(pi < 0) or
                not np.allclose(pi.sum(axis=-1), 1, rtol=0, atol=1e-12) or
                list(ranks) != record["ranks"]):
            raise ValueError("E04-R common-probe arrays are invalid")
        tau = q.shape[1] * sphere.mean(axis=1)
        if not np.allclose(rho, tau[None] / (tau[None] + normalizers[:, None]),
                           rtol=0, atol=1e-12):
            raise ValueError("E04-R rho does not match physical sphere scores")
        geometry = build_geometry_banks(PROBE_COUNT, q.shape[1],
                                        namespace=f"E04_R_COMMON_{system}_{PROBE_SEED}")
        with threadpool_limits(limits=1):
            physical_spot = score(system, make_system(system), z[indices[0]], q[indices[0]],
                                  q_scale, z_scale, retained, geometry.directions[0, 0],
                                  geometry.hutchinson[0])
        if not np.isclose(physical_spot, sphere[0, 0], rtol=0, atol=1e-12):
            raise ValueError("E04-R common-probe physical spot check failed")
        first_bank = root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" / system / str(SEEDS[0]) / "response_bank.npz"
        with np.load(first_bank, allow_pickle=False) as arrays:
            bank_scores, bank_directions = arrays["scores"][:, 0], arrays["directions"]
        moment = np.einsum("nk,nki,nkj->ij", bank_scores, bank_directions,
                           bank_directions) / len(bank_scores)
        projector, rank, _ = extract_dominant_response_subspace(
            project_response_operator(moment)[0])
        allocation_spot = []
        with threadpool_limits(limits=1):
            model = make_system(system)
            for latent, subspace, weight in (
                    (geometry.dominant_latent[0], projector, rank),
                    (geometry.complement_latent[0], np.eye(q.shape[1]) - projector,
                     q.shape[1] - rank)):
                projected = latent @ subspace.T
                projected /= np.linalg.norm(projected, axis=1, keepdims=True)
                allocation_spot.append(weight * np.mean([
                    score(system, model, z[indices[0]], q[indices[0]],
                          q_scale, z_scale, retained, direction, geometry.hutchinson[0])
                    for direction in projected]))
        pi_spot = allocation_spot[0] / sum(allocation_spot)
        if not np.isclose(pi_spot, pi[0, 0, 0], rtol=0, atol=1e-10):
            raise ValueError(f"E04-R common-probe allocation physical spot check failed: {system} {pi_spot} {pi[0, 0, 0]} error={abs(pi_spot - pi[0, 0, 0])}")
        pair_rows = []
        for i, j in itertools.combinations(range(3), 2):
            saved_pair = next(row for row in record["pairs"]
                              if row["seed_a"] == SEEDS[i] and row["seed_b"] == SEEDS[j])
            fidelity = np.sqrt(pi[i] * pi[j]).sum(axis=1)
            expected = {"mean_abs_rho_difference": np.abs(rho[i] - rho[j]).mean(),
                        "mean_abs_pi_dominant_difference": np.abs(pi[i, :, 0] - pi[j, :, 0]).mean(),
                        "mean_pi_fidelity": fidelity.mean(),
                        "min_pi_fidelity": fidelity.min()}
            if any(not np.isclose(saved_pair[key], value, rtol=0, atol=1e-12)
                   for key, value in expected.items()):
                raise ValueError("E04-R common-probe pair statistics mismatch")
            pair_rows.append({"seed_a": SEEDS[i], "seed_b": SEEDS[j],
                              **{key: float(value) for key, value in expected.items()}})
        records.append({"system": system, "probe_count": PROBE_COUNT,
                        "ranks": record["ranks"], "physical_spot_abs_error":
                        float(abs(physical_spot - sphere[0, 0])),
                        "allocation_spot_abs_error": float(abs(pi_spot - pi[0, 0, 0])),
                        "pairs": pair_rows, "artifact_sha256": sha(artifact)})
    report = {"status": "PASS_3_SYSTEM_E04_R_COMMON_PROBES_EXPLORATORY",
              "systems": len(records), "probes_per_system": PROBE_COUNT,
              "pair_rows": sum(len(row["pairs"]) for row in records),
              "test_used": False, "paper_faithful_result": False,
              "records": records,
              "source_hashes": {"run_summary": sha(summary_path),
                                "generation_code": sha(run_root.parents[1] / "rebuttal/run_e04r_common_probe.py"),
                                "verification_code": sha(Path(__file__))},
              "scope": "Independent split, bank hash, rho/pi arithmetic and physical sphere spot checks for shared train probes. Descriptive; no Appendix J or model supervision certification."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace, args.root, args.run_root, args.out)
    print(json.dumps({"status": report["status"], "systems": report["systems"],
                      "pair_rows": report["pair_rows"]}, indent=2))


if __name__ == "__main__":
    main()

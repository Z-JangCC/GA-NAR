"""Measure bank-specific rho/pi descriptors on shared train-only physical probes."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.data.geometry import build_geometry_banks
from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)
from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
SEEDS = (101, 202, 303)
SCALE = 0.02
PROBE_SEED = 404
PROBE_COUNT = 32


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score(system, model, z, q, q_scale, z_scale, retained, direction, hutch):
    if system == "ieee118_acpf":
        values, valid = response_scores_v2(model, z, q, q_scale, z_scale,
                                           retained, direction, SCALE, hutch)
    else:
        values, valid = estimate_standardized_response_scores(
            model, z, q, q_scale, z_scale, direction, SCALE, hutch)
    if not valid or not np.isfinite(values).all():
        raise ValueError(f"invalid common-probe physical response: {system}")
    return float(np.mean(values))


def chunk(task):
    (system, start, q, z, q_scale, z_scale, retained, directions, hutch,
     dominant, complement, projectors) = task
    model = make_system(system)
    sphere = np.empty((len(q), 8), dtype=float)
    allocation = np.empty((len(projectors), len(q), 2), dtype=float)
    dimension = q.shape[-1]
    for i, (center, state) in enumerate(zip(q, z)):
        for j, direction in enumerate(directions[i]):
            sphere[i, j] = score(system, model, state, center, q_scale,
                                 z_scale, retained, direction, hutch[i])
        for k, projector in enumerate(projectors):
            subspaces = (projector, np.eye(dimension) - projector)
            values = []
            for latent, subspace in zip((dominant[i], complement[i]), subspaces):
                projected = latent @ subspace.T
                norms = np.linalg.norm(projected, axis=1)
                if np.any(norms <= 1e-12):
                    raise ValueError("degenerate projected common-probe direction")
                values.append([score(system, model, state, center, q_scale,
                                     z_scale, retained, direction, hutch[i])
                               for direction in projected / norms[:, None]])
            rank = int(round(np.trace(projector)))
            taus = np.asarray((rank * np.mean(values[0]),
                               (dimension - rank) * np.mean(values[1])))
            if not np.isfinite(taus).all() or np.sum(taus) <= 0:
                raise ValueError("invalid common-probe allocation")
            allocation[k, i] = taus / np.sum(taus)
    return start, sphere, allocation


def run(workspace: Path, root: Path, output: Path, workers: int = 16) -> dict:
    workspace, root, output = workspace.resolve(), root.resolve(), output.resolve()
    if workers < 1:
        raise ValueError("workers must be positive")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("common-probe output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    models = json.loads((root / "audits/e04r_exploratory_verification.json").read_text())
    if models["jobs"] != 27 or not models["physical_residual_result"] or models["paper_faithful_result"]:
        raise ValueError("E04-R MSE/residual matrix is not verified")
    records = []
    for system in SYSTEMS:
        if system == "ieee118_acpf":
            dataset = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
        else:
            dataset = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        with np.load(dataset, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
            train, val, test = (data[name].astype(int) for name in ("train", "val", "test"))
            q_scale, z_scale = data["q_scale"], data["z_scale"]
            retained = (data["retained_output_indices"].astype(int)
                        if "retained_output_indices" in data else np.arange(z.shape[1]))
            if system == "ieee118_acpf":
                full = np.empty((len(z), int(data["original_output_dimension"])))
                full[:, retained] = z
                full[:, data["removed_output_indices"].astype(int)] = data["fixed_output_values"]
                z = full
        projectors, ranks, normalizers, bank_hashes, excluded = [], [], [], {}, set()
        for seed in SEEDS:
            bank_path = root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" / system / str(seed) / "response_bank.npz"
            meta = json.loads(bank_path.with_name("response_manifest.json").read_text())
            if sha(bank_path) != meta["response_bank_sha256"]:
                raise ValueError("E04-R response bank changed")
            with np.load(bank_path, allow_pickle=False) as bank:
                scores, dirs = bank["scores"][:, 0], bank["directions"]
                excluded.update(bank["center_indices"].astype(int).tolist())
            moment = np.einsum("nk,nki,nkj->ij", scores, dirs, dirs) / len(scores)
            projected, _, _ = project_response_operator(moment)
            projector, rank, _ = extract_dominant_response_subspace(projected)
            if rank != next(row["rank"] for row in models["by_bank"]
                            if row["system"] == system and row["bank_seed"] == seed):
                raise ValueError("E04-R common-probe projector rank changed")
            projectors.append(projector)
            ranks.append(rank)
            normalizers.append(float(q.shape[1] * scores.mean()))
            bank_hashes[str(seed)] = sha(bank_path)
        available = np.asarray(sorted(set(train.tolist()) - excluded), dtype=int)
        if len(available) < PROBE_COUNT:
            raise ValueError("insufficient train-only non-bank common probes")
        indices = np.sort(np.random.default_rng(PROBE_SEED).choice(
            available, PROBE_COUNT, replace=False))
        if np.intersect1d(indices, val).size or np.intersect1d(indices, test).size:
            raise ValueError("common-probe split leakage")
        geometry = build_geometry_banks(PROBE_COUNT, q.shape[1],
                                        namespace=f"E04_R_COMMON_{system}_{PROBE_SEED}")
        tasks = []
        for start in range(0, PROBE_COUNT, 2):
            stop = min(start + 2, PROBE_COUNT)
            tasks.append((system, start, q[indices[start:stop]], z[indices[start:stop]],
                          q_scale, z_scale, retained, geometry.directions[start:stop],
                          geometry.hutchinson[start:stop], geometry.dominant_latent[start:stop],
                          geometry.complement_latent[start:stop], projectors))
        sphere = np.empty((PROBE_COUNT, 8))
        allocation = np.empty((3, PROBE_COUNT, 2))
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
            futures = [pool.submit(chunk, task) for task in tasks]
            for future in as_completed(futures):
                start, values, pi = future.result()
                sphere[start:start + len(values)] = values
                allocation[:, start:start + len(values)] = pi
        if not np.isfinite(sphere).all() or not np.isfinite(allocation).all():
            raise ValueError("nonfinite common-probe descriptors")
        tau = q.shape[1] * sphere.mean(axis=1)
        rho = np.stack([tau / (tau + normalizer) for normalizer in normalizers])
        pairs = []
        for i, j in itertools.combinations(range(3), 2):
            fidelity = np.sqrt(allocation[i] * allocation[j]).sum(axis=1)
            pairs.append({"seed_a": SEEDS[i], "seed_b": SEEDS[j],
                          "mean_abs_rho_difference": float(np.mean(np.abs(rho[i] - rho[j]))),
                          "mean_abs_pi_dominant_difference": float(np.mean(np.abs(allocation[i, :, 0] - allocation[j, :, 0]))),
                          "mean_pi_fidelity": float(fidelity.mean()),
                          "min_pi_fidelity": float(fidelity.min())})
        artifact = output / f"{system}.npz"
        np.savez_compressed(artifact, probe_indices=indices, sphere_scores=sphere,
                            rho=rho, allocation=allocation, ranks=np.asarray(ranks),
                            normalizers=np.asarray(normalizers))
        records.append({"system": system, "probe_count": PROBE_COUNT,
                        "bank_seeds": list(SEEDS), "ranks": ranks,
                        "train_only": True, "outside_all_bank_centers": True,
                        "pairs": pairs, "artifact_sha256": sha(artifact),
                        "dataset_sha256": sha(dataset),
                        "response_bank_sha256": bank_hashes})
        print(f"common physical probes complete: {system}", flush=True)
    report = {"status": "E04_R_COMMON_PROBE_DESCRIPTORS_EXPLORATORY",
              "probe_seed": PROBE_SEED, "probe_count_per_system": PROBE_COUNT,
              "scale": SCALE, "sphere_directions": 8,
              "allocation_directions_per_bank": 8, "hutchinson_probes": 8,
              "test_used": False, "paper_faithful_result": False,
              "records": records,
              "source_hashes": {"model_mse_residual_audit": sha(root / "audits/e04r_exploratory_verification.json"),
                                "code": sha(Path(__file__))},
              "scope": "Shared train-only physical probe responses under three bank-specific projectors. Rho uses each bank's train-only normalizer; pi uses shared latent directions projected per bank. Descriptive only; no preregistered stability threshold or Appendix J certification."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    report = run(args.workspace, args.root, args.out, args.workers)
    print(json.dumps({"status": report["status"], "systems": len(report["records"]),
                      "probe_count_per_system": report["probe_count_per_system"]}, indent=2))


if __name__ == "__main__":
    main()

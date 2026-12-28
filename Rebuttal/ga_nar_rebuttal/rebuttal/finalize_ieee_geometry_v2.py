"""Build IEEE v2 projector and allocation from its complete response bank."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)
from ganar.nrgd.local_descriptors import estimate_local_response_intensity
from ganar.systems import make_system
from rebuttal.build_ieee_geometry_v2 import SCALES, array_sha, sha
from rebuttal.recompute_archived_gate import rows_for
from rebuttal.response_v2 import response_scores_v2


def pair_rows(scores: np.ndarray, valid: np.ndarray) -> list[dict]:
    midpoint = len(scores) // 2
    rows = []
    for index in range(len(SCALES) - 1):
        row = {"pair": index, "h_large": SCALES[index],
               "h_small": SCALES[index + 1]}
        for label, part in (("A", slice(0, midpoint)),
                            ("B", slice(midpoint, len(scores)))):
            paired = valid[part, index].all(axis=1) & valid[part, index + 1].all(axis=1)
            first = float(np.nanmean(scores[part, index]))
            second = float(np.nanmean(scores[part, index + 1]))
            row[f"coverage_{label}"] = float(paired.mean())
            row[f"scale_error_{label}"] = 2 * abs(first - second) / (first + second + 1e-300)
            row[f"signal_{label}"] = first
        rows.append(row)
    return rows


def allocation_chunk(task: tuple) -> tuple[int, np.ndarray, np.ndarray]:
    start, centers, states, q_scale, z_scale, retained, projector, rank, h, latent_r, latent_c, hutch = task
    system = make_system("ieee118_acpf")
    d = projector.shape[0]
    complement = np.eye(d) - projector
    raw = np.full((len(centers), 8, 8), np.nan)
    for i, (q, z) in enumerate(zip(centers, states)):
        directions = np.concatenate((latent_r[i] @ projector.T,
                                     latent_c[i] @ complement.T), axis=0)
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        for j, direction in enumerate(directions):
            values, ok = response_scores_v2(system, z, q, q_scale, z_scale,
                                            retained, direction, h, hutch[i])
            if ok:
                raw[i, j] = values
    dominant = rank * np.mean(raw[:, :4], axis=(1, 2))
    other = (d - rank) * np.mean(raw[:, 4:], axis=(1, 2))
    return start, np.stack((dominant, other), axis=1), raw


def worker_fingerprint() -> dict[str, str]:
    workspace = Path(__file__).resolve().parents[3]
    return {
        "allocation_worker_sha256": hashlib.sha256(
            inspect.getsource(allocation_chunk).encode()).hexdigest(),
        "response_code_sha256": sha(Path(__file__).with_name("response_v2.py")),
        "jvp_code_sha256": sha(workspace / "ganar/sensitivity/implicit_jvp.py"),
        "continuation_code_sha256": sha(workspace / "ganar/solvers/continuation.py"),
        "newton_code_sha256": sha(workspace / "ganar/solvers/newton.py"),
        "system_code_sha256": sha(workspace / "ganar/systems/ac_power_flow.py"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--score-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_size < 1:
        raise ValueError("workers and chunk-size must be positive")
    root = args.score_root.resolve()
    dataset = args.dataset.resolve()
    report = json.loads((root / "score_report.json").read_text())
    bank_path = root / "score_bank.npz"
    if (report["status"] != "RESPONSES_COMPLETE_GATE_NOT_CERTIFIED" or
            report["centers"] != 1024 or report["score_bank_sha256"] != sha(bank_path) or
            report["dataset_sha256"] != sha(dataset)):
        raise ValueError("complete, hash-bound IEEE v2 response bank is required")
    with np.load(bank_path, allow_pickle=False) as bank:
        scores, valid, raw_scores = bank["scores"], bank["valid"], bank["raw_scores"]
        directions, centers, states = bank["directions"], bank["centers"], bank["states"]
        latent_r, latent_c, hutch = (bank["dominant_latent"],
                                     bank["complement_latent"], bank["hutchinson"])
        center_indices = bank["center_indices"]
    with np.load(dataset, allow_pickle=False) as data:
        q_scale, z_scale, retained, train = (data["q_scale"], data["z_scale"],
                                              data["retained_output_indices"], data["train"])
        if not (np.isin(center_indices, train).all() and
                np.array_equal(centers, data["q"][center_indices])):
            raise ValueError("center selection is not bound to the train partition")
    if scores.shape != (1024, 4, 8) or not np.isfinite(scores).all() or not valid.all():
        raise ValueError("response bank has invalid or incomplete scores")
    pairs = pair_rows(scores, valid)
    selected = next((row for row in pairs if all(
        row[f"coverage_{half}"] >= 0.95 and row[f"scale_error_{half}"] <= 0.25 and
        row[f"signal_{half}"] >= 1e-8 for half in ("A", "B"))), None)
    if selected is None:
        raise ValueError("no candidate scale pair meets the frozen selection rule")
    scale_index = selected["pair"]
    h = SCALES[scale_index]
    d = directions.shape[-1]
    moment = np.einsum("nk,nki,nkj->ij", scores[:, scale_index],
                       directions, directions) / len(scores)
    moment = (moment + moment.T) / 2
    projected, eigenvalues, _ = project_response_operator(moment)
    projector, rank, _ = extract_dominant_response_subspace(projected)
    rho, rho_normalizer = estimate_local_response_intensity(scores[:, scale_index], d)
    half = len(scores) // 2
    half_projectors = []
    for part in (slice(0, half), slice(half, len(scores))):
        half_moment = np.einsum("nk,nki,nkj->ij", scores[part, scale_index],
                                directions[part], directions[part]) / half
        _, _, eigenvectors = project_response_operator(half_moment)
        half_projectors.append(eigenvectors[:, :rank] @ eigenvectors[:, :rank].T)
    q_sub = float(np.trace(half_projectors[0] @ half_projectors[1]) / rank)
    raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
    e_proj = float(np.linalg.norm(projected - raw_operator) /
                   (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps))
    raw_at_scale = raw_scores[:, scale_index]
    tau_a = d * raw_at_scale[:, :, :4].mean(axis=(1, 2))
    tau_b = d * raw_at_scale[:, :, 4:].mean(axis=(1, 2))
    normalizer = float(np.mean(np.r_[tau_a, tau_b]))
    q_int = float(1 - np.mean(np.abs(tau_a / (tau_a + normalizer) -
                                     tau_b / (tau_b + normalizer))))
    allocation_root = root / "allocation_chunks"
    allocation_root.mkdir(exist_ok=True)
    tasks = []
    chunks = []
    for start in range(0, len(scores), args.chunk_size):
        stop = min(start + args.chunk_size, len(scores))
        path = allocation_root / f"{start:04d}_{stop:04d}.npz"
        chunks.append((start, stop, path))
        if not path.exists():
            tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                          z_scale, retained, projector, rank, h, latent_r[start:stop],
                          latent_c[start:stop], hutch[start:stop]))
    allocation_config = {"dataset_sha256": sha(dataset),
                         "score_bank_sha256": sha(bank_path),
                         "code_sha256": sha(Path(__file__)),
                         "projector_sha256": array_sha(projector),
                         "selected_scale": h, "rank": rank,
                         "chunk_size": args.chunk_size,
                         **worker_fingerprint()}
    config_path = root / "allocation_config.json"
    if config_path.exists():
        existing_config = json.loads(config_path.read_text())
        legacy_keys = {"dataset_sha256", "score_bank_sha256", "projector_sha256",
                       "selected_scale", "rank", "chunk_size"}
        if any(existing_config.get(key) != allocation_config[key] for key in legacy_keys):
            raise ValueError("existing allocation chunks have a different configuration")
        fingerprint = worker_fingerprint()
        if "allocation_worker_sha256" not in existing_config:
            # The original config pinned the whole finalizer. Recompute every
            # legacy chunk once before migrating to function-level hashes.
            for start, stop, path in chunks:
                task = (start, centers[start:stop], states[start:stop], q_scale,
                        z_scale, retained, projector, rank, h,
                        latent_r[start:stop], latent_c[start:stop], hutch[start:stop])
                _, expected_allocation, expected_raw = allocation_chunk(task)
                with np.load(path, allow_pickle=False) as saved:
                    if (not np.allclose(saved["allocation"], expected_allocation,
                                        rtol=1e-12, atol=1e-15) or
                            not np.allclose(saved["raw_allocation"], expected_raw,
                                            rtol=1e-12, atol=1e-15)):
                        raise ValueError(f"legacy allocation chunk cannot be validated: {path}")
            existing_config.update(fingerprint)
            config_path.write_text(json.dumps(existing_config, indent=2) + "\n")
        elif any(existing_config.get(key) != value for key, value in fingerprint.items()):
            raise ValueError("allocation worker or physical dependency changed")
    else:
        config_path.write_text(json.dumps(allocation_config, indent=2) + "\n")
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(allocation_chunk, task) for task in tasks]
            for finished in as_completed(futures):
                start, allocation, raw = finished.result()
                stop = start + len(allocation)
                path = allocation_root / f"{start:04d}_{stop:04d}.npz"
                temporary = path.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, start=start, stop=stop,
                                    allocation=allocation, raw_allocation=raw)
                temporary.replace(path)
                print(f"IEEE v2 allocation centers {start}:{stop} complete", flush=True)
    allocation = np.empty((len(scores), 2), dtype=np.float64)
    raw_allocation = np.empty((len(scores), 8, 8), dtype=np.float64)
    chunk_hashes = {}
    for start, stop, path in chunks:
        with np.load(path, allow_pickle=False) as part:
            if (int(part["start"]) != start or int(part["stop"]) != stop or
                    part["allocation"].shape != (stop - start, 2) or
                    part["raw_allocation"].shape != (stop - start, 8, 8)):
                raise ValueError(f"invalid allocation chunk: {path}")
            allocation[start:stop] = part["allocation"]
            raw_allocation[start:stop] = part["raw_allocation"]
        chunk_hashes[path.name] = sha(path)
    floor = 1e-8 * d * np.trace(moment)
    allocation_valid = np.isfinite(allocation.sum(axis=1)) & (allocation.sum(axis=1) > floor)
    pi = np.divide(allocation, allocation.sum(axis=1, keepdims=True),
                   out=np.zeros_like(allocation),
                   where=allocation.sum(axis=1, keepdims=True) > floor)
    meta = {"system": "ieee118_acpf_v2", "protocol_id": report["protocol"],
            "status": "NEW_GEOMETRY_DIAGNOSTIC_GATE_PENDING", "n_geo": len(scores),
            "dataset_sha256": sha(dataset), "score_bank_sha256": sha(bank_path),
            "h_rho": h, "h_pi": h, "pair_rows": pairs,
            "coverage": float(valid[:, scale_index].all(axis=1).mean()),
            "rank": rank, "rank_fraction": rank / d,
            "projector": projector.tolist(), "eigenvalues": eigenvalues.tolist(),
            "moment": moment.tolist(), "rho": rho.tolist(),
            "rho_normalizer": rho_normalizer,
            "allocation": pi.tolist(), "allocation_valid": allocation_valid.tolist(),
            "allocation_chunk_sha256": chunk_hashes,
            "GRG_metrics": {"projection_error": e_proj, "Q_sub": q_sub,
                             "Q_int": q_int},
            "geometry_gate_certified": False,
            "scientific_performance_result": False}
    array_path = root / "geometry.npz"
    np.savez_compressed(array_path, scores=scores, valid=valid, raw_scores=raw_scores,
                        raw_allocation=raw_allocation, directions=directions,
                        hutchinson=hutch, centers=centers, states=states,
                        center_indices=center_indices)
    meta_path = root / "geometry.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    workspace = root.parents[2]
    gate_rows = rows_for("ieee118_acpf_v2", workspace)
    gate_path = root / "gate_recomputed.csv"
    with gate_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(gate_rows[0]))
        writer.writeheader(); writer.writerows(gate_rows)
    necessary_failed = [row["metric"] for row in gate_rows if not row["pass"] and
                        row["metric"] in {"E_proj", "Q_sub", "Q_int", "Q_alloc",
                                          "S_rho", "S_pi", "f_moment", "f_alloc",
                                          "f_alloc_AB", "scale_int", "scale_alloc",
                                          "g_R", "E_sym", "E_idem", "E_trace"}]
    summary = {"status": "FAIL_NECESSARY_CRITERIA" if necessary_failed else
                         "PARTIAL_GATE_DERIVATIVE_CERTIFICATE_PENDING",
               "protocol_id": report["protocol"], "dataset_sha256": sha(dataset),
               "score_bank_sha256": sha(bank_path),
               "geometry_npz_sha256": sha(array_path), "geometry_json_sha256": sha(meta_path),
               "gate_csv_sha256": sha(gate_path), "n_geo": len(scores),
               "selected_scale": h, "rank": rank,
               "necessary_failed_metrics": necessary_failed,
               "full_appendix_j_certified": False,
               "rho_pi_supervision_certified": False,
               "scientific_performance_result": False}
    derivative_summary_path = root / "derivative_diagnostic.json"
    if derivative_summary_path.exists():
        derivative_summary = json.loads(derivative_summary_path.read_text())
        if (derivative_summary["dataset_sha256"] != sha(dataset) or
                derivative_summary["geometry_sha256"] != sha(array_path)):
            raise ValueError("IEEE v2 derivative diagnostic is not bound to current assets")
        summary["derivative_diagnostic"] = {
            "status": derivative_summary["status"],
            "rows": derivative_summary["rows"],
            "all_numeric_checks_pass": derivative_summary["all_numeric_checks_pass"],
            "max_residual_derivative_rel": derivative_summary["max_residual_derivative_rel"],
            "max_solution_jvp_rel": derivative_summary["max_solution_jvp_rel"],
            "max_adjacent_stability_rel": derivative_summary["max_adjacent_stability_rel"],
            "appendix_j_certificate": derivative_summary["appendix_j_certificate"],
            "sha256": sha(derivative_summary_path),
        }
    (root / "gate_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

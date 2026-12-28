"""Recompute available Appendix J diagnostics from immutable geometry arrays."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import project_response_operator


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
SCALES = (0.02, 0.01, 0.005, 0.0025)
EPSILON = np.finfo(np.float64).eps


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def signal_to_disagreement(first: np.ndarray, second: np.ndarray) -> float:
    mean = (first + second) / 2
    disagreement = float(np.mean((first - second) ** 2))
    signal = max(float(np.var(mean)) - disagreement / 2, 0)
    return float(np.sqrt(signal / (disagreement / 2 + 100 * EPSILON)))


def rows_for(system: str, root: Path) -> list[dict]:
    folder = root / "data_store/geometry" / system
    meta_path, array_path = folder / "geometry.json", folder / "geometry.npz"
    meta = json.loads(meta_path.read_text())
    with np.load(array_path) as arrays:
        scores = arrays["scores"]
        directions = arrays["directions"]
        raw_scores = arrays["raw_scores"]
        raw_allocation = arrays["raw_allocation"]
        valid = arrays["valid"]
    n, d = len(scores), directions.shape[-1]
    rank = int(meta["rank"])
    index = SCALES.index(float(meta["h_pi"]))
    selected = scores[:, index]
    midpoint = n // 2
    moment_a = np.einsum("nk,nki,nkj->ij", selected[:midpoint],
                         directions[:midpoint], directions[:midpoint]) / midpoint
    moment_b = np.einsum("nk,nki,nkj->ij", selected[midpoint:],
                         directions[midpoint:], directions[midpoint:]) / (n - midpoint)
    _, _, va = project_response_operator(moment_a)
    _, _, vb = project_response_operator(moment_b)
    projector_a = va[:, :rank] @ va[:, :rank].T
    projector_b = vb[:, :rank] @ vb[:, :rank].T
    moment = (moment_a + moment_b) / 2
    projected, eigenvalues, _ = project_response_operator(moment)
    raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
    e_proj = float(np.linalg.norm(projected - raw_operator) /
                   (np.linalg.norm(raw_operator) + 100 * EPSILON))
    q_sub = float(np.trace(projector_a @ projector_b) / rank)
    raw_at_scale = raw_scores[:, index]
    tau_a = d * raw_at_scale[:, :, :4].mean(axis=(1, 2))
    tau_b = d * raw_at_scale[:, :, 4:].mean(axis=(1, 2))
    normalizer = float(np.mean(np.r_[tau_a, tau_b]))
    rho_a = tau_a / (tau_a + normalizer)
    rho_b = tau_b / (tau_b + normalizer)
    q_int = float(1 - np.mean(np.abs(rho_a - rho_b)))
    s_rho = signal_to_disagreement(rho_a, rho_b)
    tr_a = rank / 2 * raw_allocation[:, 0:2, :4].mean(axis=(1, 2))
    tc_a = (d - rank) / 2 * raw_allocation[:, 4:6, :4].mean(axis=(1, 2))
    tr_b = rank / 2 * raw_allocation[:, 2:4, 4:].mean(axis=(1, 2))
    tc_b = (d - rank) / 2 * raw_allocation[:, 6:8, 4:].mean(axis=(1, 2))
    allocation_floor = 1e-8 * d * np.trace(moment)
    valid_a = np.isfinite(tr_a + tc_a) & ((tr_a + tc_a) > allocation_floor)
    valid_b = np.isfinite(tr_b + tc_b) & ((tr_b + tc_b) > allocation_floor)
    valid_ab = valid_a & valid_b
    full_dominant = rank * raw_allocation[:, :4].mean(axis=(1, 2))
    full_complement = (d - rank) * raw_allocation[:, 4:].mean(axis=(1, 2))
    valid_allocation = (np.isfinite(full_dominant + full_complement) &
                        ((full_dominant + full_complement) > allocation_floor))
    archived_valid = np.asarray(meta["allocation_valid"], dtype=bool)
    if not np.array_equal(valid_allocation, archived_valid):
        raise ValueError(f"archived allocation-valid mask disagrees with raw signal: {system}")
    pi_a = np.stack((tr_a[valid_ab], tc_a[valid_ab]), axis=1)
    pi_b = np.stack((tr_b[valid_ab], tc_b[valid_ab]), axis=1)
    pi_a /= pi_a.sum(axis=1, keepdims=True)
    pi_b /= pi_b.sum(axis=1, keepdims=True)
    q_alloc = float(np.mean(np.sqrt(pi_a * pi_b).sum(axis=1))) if len(pi_a) else float("nan")
    s_pi = signal_to_disagreement(pi_a[:, 0], pi_b[:, 0]) if len(pi_a) else float("nan")
    projector = np.asarray(meta["projector"], dtype=float)
    selected_pair = SCALES.index(float(meta["h_pi"]))
    scale_metrics = {}
    for pair in meta.get("pair_rows", []):
        pair_id = int(pair["pair"])
        half_shapes = []
        for label, half in (("A", slice(0, midpoint)), ("B", slice(midpoint, n))):
            pair_valid = valid[half, pair_id].all(axis=1) & valid[half, pair_id + 1].all(axis=1)
            first_direction = directions[half, 0][pair_valid]
            moments = []
            for scale_id in (pair_id, pair_id + 1):
                first_score = scores[half, scale_id, 0][pair_valid]
                moments.append(np.einsum("n,ni,nj->ij", first_score, first_direction,
                                         first_direction) / len(first_score))
            intensity = [float(np.trace(value)) for value in moments]
            first_shape = moments[0] / intensity[0] - np.eye(d) / d
            second_shape = moments[1] / intensity[1] - np.eye(d) / d
            first_norm = np.linalg.norm(first_shape)
            second_norm = np.linalg.norm(second_shape)
            shape_denominator = first_norm + second_norm
            intensity_error = (2 * abs(intensity[0] - intensity[1]) /
                               (intensity[0] + intensity[1] + 100 * EPSILON))
            all_direction_means = [float(np.mean(scores[half, scale_id][pair_valid]))
                                   for scale_id in (pair_id, pair_id + 1)]
            legacy_error = (2 * abs(all_direction_means[0] - all_direction_means[1]) /
                            (all_direction_means[0] + all_direction_means[1] + 1e-300))
            shape_error = (2 * np.linalg.norm(first_shape - second_shape) /
                           (shape_denominator + 100 * EPSILON))
            scale_metrics[f"pair_{pair_id}_coverage_{label}"] = float(pair_valid.mean())
            scale_metrics[f"pair_{pair_id}_intensity_{label}"] = float(intensity_error)
            scale_metrics[f"pair_{pair_id}_legacy_error_{label}"] = float(legacy_error)
            scale_metrics[f"pair_{pair_id}_shape_{label}"] = float(shape_error)
            scale_metrics[f"pair_{pair_id}_shape_signal_{label}"] = float(shape_denominator)
            half_shapes.append(shape_error)
        if pair_id == selected_pair:
            selected_intensity = max(scale_metrics[f"pair_{pair_id}_intensity_A"],
                                     scale_metrics[f"pair_{pair_id}_intensity_B"])
            selected_shape = max(half_shapes)
    values = {
        "E_proj": (e_proj, "<=", 0.25, meta["GRG_metrics"]["projection_error"]),
        "Q_sub": (q_sub, ">=", 0.90, meta["GRG_metrics"]["Q_sub"]),
        "Q_int": (q_int, ">=", 0.90, meta["GRG_metrics"]["Q_int"]),
        "Q_alloc": (q_alloc, ">=", 0.90, None),
        "S_rho": (s_rho, ">=", 2.0, None),
        "S_pi": (s_pi, ">=", 2.0, None),
        "f_moment": (float(np.mean(valid[:, index].all(axis=1))), ">=", 0.95, None),
        "f_alloc_AB": (float(np.mean(valid_ab)), ">=", 0.95, None),
        "f_alloc": (float(np.mean(valid_allocation)),
                    ">=", 0.95, None),
        "scale_int": (selected_intensity, "<=", 0.25, None),
        "scale_alloc": (selected_shape, "<=", 0.25, None),
        "g_R": (float((eigenvalues[rank - 1] - eigenvalues[rank]) /
                      (eigenvalues[0] + 100 * EPSILON)), ">=", 1e-8, None),
        "E_sym": (float(np.linalg.norm(projector - projector.T)), "<=", 1e-10, None),
        "E_idem": (float(np.linalg.norm(projector @ projector - projector)), "<=", 1e-10, None),
        "E_trace": (float(abs(np.trace(projector) - rank)), "<=", 1e-10, None),
    }
    for pair in meta.get("pair_rows", []):
        pair_id = int(pair["pair"])
        for label in ("A", "B"):
            values[f"scale_pair_{pair_id}_coverage_{label}"] = (
                scale_metrics[f"pair_{pair_id}_coverage_{label}"], ">=", 0.95,
                pair[f"coverage_{label}"])
            # The archived builder's scale error averages all eight response
            # directions; Appendix J's first-direction moment is separate.
            values[f"scale_pair_{pair_id}_legacy_error_{label}"] = (
                scale_metrics[f"pair_{pair_id}_legacy_error_{label}"], "<=", 0.25,
                pair[f"scale_error_{label}"])
            values[f"scale_pair_{pair_id}_first_direction_intensity_{label}"] = (
                scale_metrics[f"pair_{pair_id}_intensity_{label}"], "<=", 0.25, None)
            values[f"scale_pair_{pair_id}_first_direction_shape_{label}"] = (
                scale_metrics[f"pair_{pair_id}_shape_{label}"], "<=", 0.25, None)
            values[f"scale_pair_{pair_id}_shape_signal_{label}"] = (
                scale_metrics[f"pair_{pair_id}_shape_signal_{label}"], ">=", 100 * EPSILON, None)
    rows = []
    archive_sha = sha(array_path)
    for metric, (value, operator, threshold, previous) in values.items():
        passed = bool(np.isfinite(value) and (value <= threshold if operator == "<=" else value >= threshold))
        rows.append({"system": system, "metric": metric, "value": value,
                     "threshold": f"{operator}{threshold:g}", "pass": passed,
                     "source": str(array_path), "source_sha256": archive_sha,
                     "scale": SCALES[index], "sample_count": n,
                     "previous_meta_value": previous if previous is not None else "",
                     "previous_abs_difference": abs(value - previous) if previous is not None else "",
                     "protocol": "ARCHIVED_BANK_RECOMPUTED_NOT_FINAL_J"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for system in SYSTEMS for row in rows_for(system, args.source_root.resolve())]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    comparisons = [r for r in rows if r["previous_meta_value"] != ""]
    worst = max(float(r["previous_abs_difference"]) for r in comparisons)
    print(json.dumps({"rows": len(rows), "worst_meta_difference": worst,
                      "failed_by_system": {system: [r["metric"] for r in rows
                                           if r["system"] == system and not r["pass"]]
                                           for system in SYSTEMS}}, indent=2))
    if worst > 1e-10:
        raise SystemExit("archived metadata does not match raw geometry arrays")


if __name__ == "__main__":
    main()

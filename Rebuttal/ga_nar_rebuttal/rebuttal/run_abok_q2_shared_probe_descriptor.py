"""Evaluate P/rho/pi across independent center banks on common train probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ganar.data.geometry import build_geometry_banks
from ganar.nrgd.build_geometry import _allocation_chunk, _score_chunk
from rebuttal.build_abok_q2_ieee_mainstyle_targets import allocation_chunk as ieee_allocation_chunk
from rebuttal.response_v2 import response_scores_v2
from ganar.systems import make_system


TARGETS = {
    "ieee118_acpf": "ABOK_Q2_IEEE_MAINSTYLE_TARGETS_V1/ieee118_acpf",
    "kuramoto64": "ABOK_Q2_KURAMOTO_MAINSTYLE_TARGETS_V1/kuramoto64",
    "nonlinear_heat_fem": "ABOK_Q2_HEAT_MAINSTYLE_TARGETS_V1/nonlinear_heat_fem",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def one_system(workspace: Path, root: Path, config: dict, system: str,
               output: Path) -> dict:
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    original_path = release / "data_store/processed" / system / "dataset.npz"
    geometry_path = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
                     if system == "ieee118_acpf" else original_path)
    with np.load(original_path, allow_pickle=False) as ds:
        q_original, z_original = ds["q"], ds["z"]
        train, val, test = [ds[key].astype(int) for key in ("train", "val", "test")]
    with np.load(geometry_path, allow_pickle=False) as ds:
        q, z = ds["q"], ds["z"]
        q_scale, z_scale = ds["q_scale"], ds["z_scale"]
        retained = ds["retained_output_indices"].astype(int) if system == "ieee118_acpf" else None
        if not np.array_equal(q, q_original):
            raise ValueError(f"Q2 geometry/supervised inputs differ: {system}")
    target_sources = {}
    banks = {}
    all_centers = []
    for seed in config["bank_seeds"]:
        path = root / "rebuttal_runs" / TARGETS[system] / str(seed) / "targets.npz"
        with np.load(path, allow_pickle=False) as target:
            banks[seed] = {key: target[key].copy() for key in
                           ("center_indices", "projector", "rho_normalizer")}
        all_centers.append(banks[seed]["center_indices"].astype(int))
        target_sources[str(seed)] = sha(path)
    available = np.setdiff1d(train, np.unique(np.concatenate(all_centers)))
    indices = np.sort(np.random.default_rng(config["probe_seed"]).choice(
        available, size=config["probe_count"], replace=False))
    if (np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            any(np.intersect1d(indices, center).size for center in all_centers)):
        raise ValueError(f"Shared probes leak train/validation/test or centers: {system}")
    probes = build_geometry_banks(len(indices), q.shape[1],
                                  namespace=f"ABOK_Q2_SHARED_PROBES_{system}_{config['probe_seed']}")
    if (probes.directions.shape[1] != config["response_directions"] or
            probes.hutchinson.shape[1] != config["hutchinson_probes"] or
            probes.dominant_latent.shape[1] + probes.complement_latent.shape[1] !=
            config["allocation_directions"]):
        raise ValueError("Shared probe construction budget differs")
    started = time.perf_counter()
    if system == "ieee118_acpf":
        physics = make_system(system)
        scores = np.empty((len(indices), 8))
        for i, index in enumerate(indices):
            for direction_index in range(8):
                values, valid = response_scores_v2(
                    physics, z_original[index], q[index], q_scale, z_scale, retained,
                    probes.directions[i, direction_index], config["probe_scale"],
                    probes.hutchinson[i])
                if not valid:
                    raise ValueError(f"IEEE shared probe response fails: {i}/{direction_index}")
                scores[i, direction_index] = float(np.mean(values))
    else:
        scores, valid, _ = _score_chunk((system, q[indices], z[indices], q_scale,
                                         z_scale, probes, (config["probe_scale"],)))
        if not valid.all():
            raise ValueError(f"Shared probe responses fail: {system}")
        scores = scores[:, 0]
    score_wall = time.perf_counter() - started
    tau = q.shape[1] * scores.mean(axis=1)
    descriptors = {}
    allocation_wall = {}
    for seed, bank in banks.items():
        rho = tau / (tau + float(bank["rho_normalizer"]))
        started = time.perf_counter()
        if system == "ieee118_acpf":
            _, allocation, valid = ieee_allocation_chunk(
                (0, q[indices], z_original[indices], q_scale, z_scale, retained,
                 bank["projector"], config["probe_scale"], probes))
        else:
            allocation, valid, _ = _allocation_chunk(
                (system, q[indices], z[indices], q_scale, z_scale,
                 bank["projector"], config["probe_scale"], probes))
        allocation_wall[str(seed)] = time.perf_counter() - started
        if (not valid.all() or not np.isfinite(allocation).all() or
                np.any(allocation <= 0)):
            raise ValueError(f"Shared allocation probe fails: {system}/{seed}")
        descriptors[seed] = {"rho": rho,
                             "pi": allocation / allocation.sum(axis=1, keepdims=True)}
    pair_rows = []
    for left, right in ((101, 202), (101, 303), (202, 303)):
        p, p_other = banks[left]["projector"], banks[right]["projector"]
        rank_a, rank_b = int(round(float(np.trace(p)))), int(round(float(np.trace(p_other))))
        rank = min(rank_a, rank_b)
        pair_rows.append({"bank_a": left, "bank_b": right,
                          "rank_a": rank_a, "rank_b": rank_b,
                          "projector_overlap_min_rank": float(np.trace(p @ p_other) / rank),
                          "rho_rmse_common_probe": float(np.sqrt(np.mean(
                              (descriptors[left]["rho"] - descriptors[right]["rho"]) ** 2))),
                          "pi_rmse_common_probe": float(np.sqrt(np.mean(
                              (descriptors[left]["pi"] - descriptors[right]["pi"]) ** 2)))})
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, indices=indices, scores=scores,
                        **{f"rho_{seed}": descriptors[seed]["rho"] for seed in banks},
                        **{f"pi_{seed}": descriptors[seed]["pi"] for seed in banks})
    return {"system": system, "probe_count": len(indices),
            "probe_index_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
            "train_only_and_disjoint_from_all_centers": True,
            "response_score_wall_sec": score_wall,
            "allocation_wall_sec_by_bank": allocation_wall,
            "pairs": pair_rows,
            "source_sha256": {"original_dataset": sha(original_path),
                              "geometry_dataset": sha(geometry_path),
                              "targets": target_sources, "common_probe_arrays": sha(output)}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--system", choices=tuple(TARGETS), required=True)
    args = parser.parse_args()
    workspace, root, config_path = (path.resolve() for path in
                                    (args.workspace, args.root, args.config))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] not in
            ("ABOK_Q2_SHARED_PROBE_DESCRIPTOR_V1",
             "ABOK_Q2_SHARED_PROBE_DESCRIPTOR_64_V2") or
            config["systems"] != list(TARGETS) or
            config["bank_seeds"] != [101, 202, 303] or
            config["probe_count"] not in (16, 64) or
            config["test_used_for_selection"]):
        raise ValueError("ABok shared-probe lock differs")
    out = root / "rebuttal_runs" / config["protocol_id"] / args.system
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    report = one_system(workspace, root, config, args.system, out / "probes.npz")
    report["config_sha256"] = sha(config_path)
    report["code_sha256"] = sha(Path(__file__))
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"system": args.system, "pairs": report["pairs"],
                      "response_score_wall_sec": report["response_score_wall_sec"]}, indent=2))


if __name__ == "__main__":
    main()

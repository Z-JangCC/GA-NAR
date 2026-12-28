"""Train-side exact-trace holdout for revised IEEE rho/pi targets and heads."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.response_v2 import response_scores_v2


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_center(task: tuple) -> tuple[int, np.ndarray, float]:
    index, center, full_state, q_scale, z_scale, retained, directions = task
    system = make_system("ieee118_acpf")
    center_residual = float(np.linalg.norm(system.residual(full_state, center)) /
                            math.sqrt(system.state_dimension))
    if center_residual > 1e-8:
        raise ValueError(f"holdout center {index} is not a solved physical state")
    probes = np.sqrt(len(center)) * np.eye(len(center))
    values = np.empty(len(center), dtype=np.float64)
    for j, direction in enumerate(directions):
        scores, okay = response_scores_v2(system, full_state, center, q_scale,
                                          z_scale, retained, direction, .02, probes)
        if not okay:
            raise ValueError(f"holdout physical response failed at center {index}, direction {j}")
        values[j] = float(np.mean(scores))
    return index, values, center_residual


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def run(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_Q2_IEEE_EXACT_TRACE_TRAIN_HOLDOUT_V11" or
            config["status"] != "LOCKED_BEFORE_HOLDOUT_TARGETS" or
            config["center_count"] != 512 or config["rank"] != 5 or
            config["scale"] != .02 or config["directions_per_center"] != 99 or
            config["parameter_trace_probes"] != 99 or config["workers"] != 32 or
            not config["exclude_train_target_centers"] or
            not config["exclude_archived_geometry_centers"] or
            config["model_variants"] != ["revised_no_aux", "revised_rho_pi_aux"] or
            config["model_seeds"] != [0, 1, 2] or
            config["test_data_used_for_centers_or_selection"] or
            config["appendix_j_certificate"]):
        raise ValueError("holdout protocol differs from locked config")
    paths = {key: root / config[key] for key in
             ("dataset", "archived_geometry", "train_targets",
              "train_response_bank", "train_target_verification")}
    verification = json.loads(paths["train_target_verification"].read_text())
    if (verification["status"] != "PASS_E04J_IEEE_V8_EXACT_TRACE_TRAIN_TARGETS_NOT_CERTIFIED" or
            verification["source_hashes"]["geometry_targets"] != sha(paths["train_targets"]) or
            verification["source_hashes"]["response_bank"] != sha(paths["train_response_bank"]) or
            verification["test_data_used"] or verification["full_appendix_j_certified"]):
        raise ValueError("V8 target source has not been verified")
    with np.load(paths["dataset"], allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_scale = data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        full_output_dim = int(data["original_output_dimension"])
    with np.load(paths["archived_geometry"], allow_pickle=False) as archived:
        archived_ids = archived["center_indices"].astype(int)
    with np.load(paths["train_targets"], allow_pickle=False) as targets:
        target_ids = targets["center_indices"].astype(int)
        projector = targets["projector"]
        rho_normalizer = float(targets["rho_normalizer"])
        constant_rho = float(targets["rho"].mean())
        constant_pi = float(targets["pi"][:, 0].mean())
    with np.load(paths["train_response_bank"], allow_pickle=False) as bank:
        basis_r, basis_c = bank["basis_dominant"], bank["basis_complement"]
        if not np.allclose(bank["projector"], projector, rtol=0, atol=1e-12):
            raise ValueError("V8 response basis and target projector differ")
    if basis_r.shape != (99, 5) or basis_c.shape != (99, 94):
        raise ValueError("holdout basis has unexpected dimensions")
    eligible = np.setdiff1d(train, np.union1d(target_ids, archived_ids), assume_unique=False)
    indices = np.random.default_rng(int.from_bytes(hashlib.sha256(
        config["center_namespace"].encode()).digest()[:8], "little")).permutation(eligible)[:512]
    if (len(np.unique(indices)) != 512 or not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            np.intersect1d(indices, target_ids).size or
            np.intersect1d(indices, archived_ids).size):
        raise ValueError("holdout IDs are not disjoint train-side probes")
    centers = q[indices]
    states = np.empty((512, full_output_dim), dtype=np.float64)
    states[:, retained] = z[indices]
    states[:, removed] = fixed
    directions = np.concatenate((basis_r.T, basis_c.T))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("holdout run exists; inspect before restarting")
    output.mkdir(parents=True, exist_ok=True)
    tasks = [(i, centers[i], states[i], q_scale, z_scale, retained, directions)
             for i in range(512)]
    raw = np.full((512, 99), np.nan)
    center_residuals = np.full(512, np.nan)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(score_center, task) for task in tasks]
        for future in as_completed(futures):
            index, values, residual = future.result()
            raw[index], center_residuals[index] = values, residual
            if (index + 1) % 64 == 0:
                print(f"holdout exact trace center {index + 1}/512", flush=True)
    elapsed = time.perf_counter() - started
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("holdout response bank is incomplete")
    tau_r = raw[:, :5].sum(axis=1)
    tau_c = raw[:, 5:].sum(axis=1)
    total = tau_r + tau_c
    rho_target = total / (total + rho_normalizer)
    pi_target = np.stack((tau_r / total, tau_c / total), axis=1)
    target_file = output / "holdout_targets.npz"
    np.savez_compressed(target_file, center_indices=indices, centers=centers,
                        directional_frobenius_scores=raw,
                        center_residuals=center_residuals,
                        rho=rho_target, pi=pi_target, projector=projector,
                        rho_normalizer=np.asarray(rho_normalizer))
    x = ((centers - q_mean) / q_scale).astype(np.float32)
    predictions = {}
    model_rows = []
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    for variant in config["model_variants"]:
        for seed in config["model_seeds"]:
            checkpoint = root / "rebuttal_runs" / config["model_protocol"] / variant / str(seed) / "checkpoint.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if payload["variant"] != variant or payload["seed"] != seed:
                raise ValueError("frozen V9 checkpoint identity differs")
            model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                _, aux = model(torch.from_numpy(x).double(), return_aux=True)
            rho_hat = aux["rho"].numpy()
            pi_hat = aux["pi"].numpy()
            predictions[f"{variant}_{seed}_rho"] = rho_hat
            predictions[f"{variant}_{seed}_pi"] = pi_hat
            model_rows.append({"variant": variant, "seed": seed,
                               "rho_mse": float(np.mean((rho_hat - rho_target) ** 2)),
                               "rho_mae": float(np.mean(np.abs(rho_hat - rho_target))),
                               "rho_pearson": pearson(rho_hat, rho_target),
                               "pi_hellinger": float(.5 * np.mean(np.sum(
                                   (np.sqrt(pi_hat) - np.sqrt(pi_target)) ** 2, axis=1))),
                               "pi_dominant_mae": float(np.mean(np.abs(pi_hat[:, 0] - pi_target[:, 0]))),
                               "pi_dominant_pearson": pearson(pi_hat[:, 0], pi_target[:, 0]),
                               "checkpoint_sha256": sha(checkpoint)})
    prediction_file = output / "frozen_head_predictions.npz"
    np.savez_compressed(prediction_file, center_indices=indices, **predictions)
    report = {"status": "LRKZ_Q2_V11_TRAIN_SIDE_EXACT_TRACE_HOLDOUT_EXPLORATORY",
              "centers": 512, "eligible_pool": len(eligible),
              "excluded_v8_target_centers": len(target_ids),
              "excluded_archived_geometry_centers": len(archived_ids),
              "test_or_val_overlap": 0,
              "max_center_physical_residual": float(center_residuals.max()),
              "rho_target_sample_sd": float(np.std(rho_target, ddof=1)),
              "pi_dominant_target_sample_sd": float(np.std(pi_target[:, 0], ddof=1)),
              "rho_constant_train_mean_mse": float(np.mean((constant_rho - rho_target) ** 2)),
              "pi_constant_train_mean_hellinger": float(.5 * np.mean(np.sum(
                  (np.sqrt(np.asarray([constant_pi, 1 - constant_pi])) -
                   np.sqrt(pi_target)) ** 2, axis=1))),
              "model_rows": model_rows,
              "physical_response_wall_sec": elapsed,
              "test_data_used_for_centers_or_selection": False,
              "appendix_j_certified": False,
              "paper_faithful_claim": False,
              "source_hashes": {**{key: sha(path) for key, path in paths.items()},
                                "config": sha(config_path),
                                "holdout_targets": sha(target_file),
                                "frozen_head_predictions": sha(prediction_file),
                                "code": sha(Path(__file__))},
              "scope": "512 disjoint train-side centers, exact parameter traces under the revised rank-5 projector, frozen train-target normalization and six frozen V9 heads. This is a post-submission revised diagnostic and does not certify Appendix J."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "centers", "rho_target_sample_sd",
                       "pi_dominant_target_sample_sd", "rho_constant_train_mean_mse",
                       "pi_constant_train_mean_hellinger", "model_rows")}, indent=2))


if __name__ == "__main__":
    main()

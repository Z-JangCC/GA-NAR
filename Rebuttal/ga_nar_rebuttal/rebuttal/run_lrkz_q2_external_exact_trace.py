"""Exact-trace geometry targets on real solver inputs unseen in model training."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_q2_exact_trace_holdout import pearson, score_center, sha


def run(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_Q2_IEEE_EXTERNAL_EXACT_TRACE_V12" or
            config["status"] != "LOCKED_BEFORE_EXTERNAL_GEOMETRY_TARGETS" or
            config["center_count"] != 512 or config["rank"] != 5 or
            config["scale"] != .02 or config["directions_per_center"] != 99 or
            config["parameter_trace_probes"] != 99 or config["workers"] != 32 or
            config["model_variants"] != ["revised_no_aux", "revised_rho_pi_aux"] or
            config["model_seeds"] != [0, 1, 2] or
            config["model_training_or_selection_uses_these_geometry_targets"] or
            not config["external_inputs_previously_used_for_v10_model_evaluation"] or
            config["appendix_j_certificate"]):
        raise ValueError("external geometry protocol differs from locked config")
    paths = {key: root / config[key] for key in
             ("external_labels", "external_quality", "original_dataset",
              "train_targets", "train_response_bank")}
    quality = json.loads(paths["external_quality"].read_text())
    if (quality["status"] != "PASS_G1_IEEE_V10_INDEPENDENT_REAL_SOLVER_HOLDOUT_NOT_EVALUATED" or
            quality["source_hashes"]["labels"] != sha(paths["external_labels"]) or
            quality["source_hashes"]["original_dataset"] != sha(paths["original_dataset"]) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("external real-solver pool is not independent of original data")
    with np.load(paths["external_labels"], allow_pickle=False) as saved:
        all_q, all_z = saved["q"], saved["z"]
    with np.load(paths["original_dataset"], allow_pickle=False) as data:
        q_mean, q_scale, z_scale = data["q_mean"], data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
    with np.load(paths["train_targets"], allow_pickle=False) as targets:
        projector = targets["projector"]
        normalizer = float(targets["rho_normalizer"])
        constant_rho = float(targets["rho"].mean())
        constant_pi = float(targets["pi"][:, 0].mean())
    with np.load(paths["train_response_bank"], allow_pickle=False) as bank:
        basis_r, basis_c = bank["basis_dominant"], bank["basis_complement"]
        if not np.allclose(bank["projector"], projector, rtol=0, atol=1e-12):
            raise ValueError("frozen V8 basis and projector differ")
    if all_q.shape != (2000, 99) or all_z.shape != (2000, 181):
        raise ValueError("external real-solver pool has unexpected dimensions")
    seed = int.from_bytes(hashlib.sha256(config["center_namespace"].encode()).digest()[:8], "little")
    indices = np.random.default_rng(seed).permutation(len(all_q))[:512]
    q, z = all_q[indices], all_z[indices]
    directions = np.concatenate((basis_r.T, basis_c.T))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("external geometry output exists; inspect before restarting")
    output.mkdir(parents=True, exist_ok=True)
    raw = np.full((512, 99), np.nan)
    center_residuals = np.full(512, np.nan)
    tasks = [(i, q[i], z[i], q_scale, z_scale, retained, directions) for i in range(512)]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(score_center, task) for task in tasks]
        for future in as_completed(futures):
            index, values, residual = future.result()
            raw[index], center_residuals[index] = values, residual
            if (index + 1) % 64 == 0:
                print(f"external exact trace center {index + 1}/512", flush=True)
    elapsed = time.perf_counter() - started
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("external physical trace has incomplete responses")
    tau_r, tau_c = raw[:, :5].sum(axis=1), raw[:, 5:].sum(axis=1)
    total = tau_r + tau_c
    rho_target = total / (total + normalizer)
    pi_target = np.stack((tau_r / total, tau_c / total), axis=1)
    target_file = output / "external_geometry_targets.npz"
    np.savez_compressed(target_file, external_pool_indices=indices, q=q,
                        directional_frobenius_scores=raw,
                        center_residuals=center_residuals,
                        rho=rho_target, pi=pi_target,
                        projector=projector, rho_normalizer=np.asarray(normalizer))
    x = ((q - q_mean) / q_scale).astype(np.float32)
    predictions = {}
    model_rows = []
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    for variant in config["model_variants"]:
        for model_seed in config["model_seeds"]:
            checkpoint = root / "rebuttal_runs" / config["model_protocol"] / variant / str(model_seed) / "checkpoint.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if payload["variant"] != variant or payload["seed"] != model_seed:
                raise ValueError("frozen V9 model identity differs")
            model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                _, aux = model(torch.from_numpy(x).double(), return_aux=True)
            rho_hat, pi_hat = aux["rho"].numpy(), aux["pi"].numpy()
            predictions[f"{variant}_{model_seed}_rho"] = rho_hat
            predictions[f"{variant}_{model_seed}_pi"] = pi_hat
            model_rows.append({"variant": variant, "seed": model_seed,
                               "rho_mse": float(np.mean((rho_hat - rho_target) ** 2)),
                               "rho_mae": float(np.mean(np.abs(rho_hat - rho_target))),
                               "rho_pearson": pearson(rho_hat, rho_target),
                               "pi_hellinger": float(.5 * np.mean(np.sum(
                                   (np.sqrt(pi_hat) - np.sqrt(pi_target)) ** 2, axis=1))),
                               "pi_dominant_mae": float(np.mean(np.abs(pi_hat[:, 0] - pi_target[:, 0]))),
                               "pi_dominant_pearson": pearson(pi_hat[:, 0], pi_target[:, 0]),
                               "checkpoint_sha256": sha(checkpoint)})
    prediction_file = output / "frozen_head_predictions.npz"
    np.savez_compressed(prediction_file, external_pool_indices=indices, **predictions)
    report = {"status": "LRKZ_Q2_V12_EXTERNAL_EXACT_TRACE_EXPLORATORY",
              "centers": 512,
              "external_pool_exact_overlap_with_original_splits": 0,
              "external_inputs_previously_used_for_v10_model_evaluation": True,
              "max_center_physical_residual": float(center_residuals.max()),
              "rho_target_sample_sd": float(np.std(rho_target, ddof=1)),
              "pi_dominant_target_sample_sd": float(np.std(pi_target[:, 0], ddof=1)),
              "rho_constant_train_mean_mse": float(np.mean((constant_rho - rho_target) ** 2)),
              "pi_constant_train_mean_hellinger": float(.5 * np.mean(np.sum(
                  (np.sqrt(np.asarray([constant_pi, 1 - constant_pi])) -
                   np.sqrt(pi_target)) ** 2, axis=1))),
              "model_rows": model_rows,
              "physical_response_wall_sec": elapsed,
              "appendix_j_certified": False,
              "paper_faithful_claim": False,
              "source_hashes": {**{key: sha(path) for key, path in paths.items()},
                                "config": sha(config_path),
                                "external_geometry_targets": sha(target_file),
                                "frozen_head_predictions": sha(prediction_file),
                                "scoring_code": sha(Path(score_center.__code__.co_filename)),
                                "code": sha(Path(__file__))},
              "scope": "512 real solver inputs disjoint from original train/val/test, exact parameter traces and six frozen V9 heads. These inputs were previously used for a separate V10 model evaluation; no geometry targets were used in training or selection. This revised diagnostic is not an Appendix J certificate."}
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

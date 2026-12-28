"""Evaluate frozen V23 rho/pi heads against exact physical targets on V24 inputs."""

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

from ganar.nrgd.finite_scale import estimate_standardized_response_scores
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
    system_name, index, q, z, q_scale, z_scale, retained, basis, scale = task
    system = make_system(system_name)
    probes = math.sqrt(len(q)) * np.eye(len(q))
    scores = np.empty(len(q), dtype=np.float64)
    for direction_id, direction in enumerate(basis):
        if system_name == "ieee118_acpf":
            raw, okay = response_scores_v2(system, z, q, q_scale, z_scale,
                                           retained, direction, scale, probes)
        else:
            raw, okay = estimate_standardized_response_scores(
                system, z, q, q_scale, z_scale, direction, scale, probes)
        if not okay:
            raise ValueError(f"invalid external physical trace {system_name}/{index}/{direction_id}")
        scores[direction_id] = float(np.mean(raw))
    residual = float(np.linalg.norm(system.residual(z, q)) /
                     math.sqrt(system.state_dimension))
    return index, scores, residual


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")


def run(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_V24_EXTERNAL_EXACT_TRACE_DESCRIPTOR_PROBE_V25" or
            config["status"] != "LOCKED_BEFORE_V24_LABEL_GENERATION" or
            config["systems"] != ["ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"] or
            config["center_count_per_system"] != 512 or config["scale"] != .02 or
            not config["no_model_or_hyperparameter_selection"] or
            config["test_time_targets_supplied_to_model"] or config["appendix_j_certified"]):
        raise ValueError("V25 descriptor-probe protocol changed")
    holdout_config_path = root / config["source_holdout_protocol"]
    model_config_path = root / config["source_model_protocol"]
    holdout_config, model_config = (json.loads(path.read_text()) for path in
                                    (holdout_config_path, model_config_path))
    labels_summary_path = root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24/summary.json"
    launch_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23/launch_summary.json"
    labels_summary, launch = (json.loads(path.read_text()) for path in
                              (labels_summary_path, launch_path))
    if (labels_summary["config_sha256"] != sha(holdout_config_path) or
            labels_summary["status"] != "LRKZ_H7_V24_NEW_REAL_SOLVER_HOLDOUT_GENERATED_UNEVALUATED" or
            launch["config_sha256"] != sha(model_config_path) or
            launch["passed_processes"] != 63 or model_config["training"]["epochs"] != 400):
        raise ValueError("V24 labels or V23 models are not frozen")
    if (output / "summary.json").is_file():
        raise FileExistsError("V25 descriptor probe already finalized")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    system_reports = []
    for system_name in config["systems"]:
        label_path = root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24" / system_name / "labels.npz"
        label_source = next(row for row in labels_summary["systems"] if row["system"] == system_name)
        if (label_source["labels_sha256"] != sha(label_path) or
                label_source["input_overlap_original"] or
                any(item["overlap"] for item in label_source["prior_holdout_overlaps"].values())):
            raise ValueError("V25 source labels lack independence")
        with np.load(label_path, allow_pickle=False) as labels:
            q, z = labels["q"][:512], labels["z"][:512]
        if system_name == "ieee118_acpf":
            dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
            target_path = root / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8/geometry_targets.npz"
            with np.load(target_path, allow_pickle=False) as target:
                projector = target["projector"]
                normalizer = float(target["rho_normalizer"])
                rho_mean = float(target["rho"].mean())
                pi_mean = float(target["pi"][:, 0].mean())
        else:
            dataset_path = workspace / model_config["source_release"] / "data_store/processed" / system_name / "dataset.npz"
            target_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system_name / "targets.npz"
            with np.load(target_path, allow_pickle=False) as target:
                projector = target["projectors"][0]
                normalizer = float(target["scores"][0].sum(axis=1).mean())
                rho_mean = float(target["rho"].mean())
                pi_mean = float(target["pi"][0, :, 0].mean())
        with np.load(dataset_path, allow_pickle=False) as dataset:
            q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
            z_scale = dataset["z_scale"]
            retained = (dataset["retained_output_indices"].astype(int)
                        if system_name == "ieee118_acpf" else None)
            output_dim = dataset["z"].shape[1]
        eigvals, eigvecs = np.linalg.eigh(projector)
        rank = int(round(np.trace(projector)))
        basis = np.concatenate((eigvecs[:, eigvals > .5].T,
                                eigvecs[:, eigvals <= .5].T))
        if basis.shape != (len(q[0]), len(q[0])):
            raise ValueError("V25 physical projector basis incomplete")
        raw = np.full((512, len(q[0])), np.nan)
        residuals = np.full(512, np.nan)
        tasks = [(system_name, index, parameter, state, q_scale, z_scale,
                  retained, basis, config["scale"])
                 for index, (parameter, state) in enumerate(zip(q, z))]
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=32) as pool:
            futures = [pool.submit(score_center, task) for task in tasks]
            done = 0
            for future in as_completed(futures):
                index, scores, residual = future.result()
                raw[index], residuals[index] = scores, residual
                done += 1
                if done % 128 == 0:
                    print(f"V25 {system_name} {done}/512", flush=True)
        if not np.isfinite(raw).all() or residuals.max() > 1e-8:
            raise ValueError("V25 physical probe bank invalid")
        tau_r, tau_c = raw[:, :rank].sum(axis=1), raw[:, rank:].sum(axis=1)
        total = tau_r + tau_c
        rho_target = total / (total + normalizer)
        pi_target = np.stack((tau_r / total, tau_c / total), axis=1)
        folder = output / system_name
        folder.mkdir(parents=True, exist_ok=True)
        target_file = folder / "geometry_targets.npz"
        np.savez_compressed(target_file, q=q, raw_scores=raw,
                            center_residuals=residuals, rho=rho_target,
                            pi=pi_target, projector=projector,
                            rho_normalizer=np.asarray(normalizer))
        x = ((q - q_mean) / q_scale).astype(np.float32)
        rho_baseline = float(np.mean((rho_mean - rho_target) ** 2))
        pi_baseline = float(.5 * np.mean(np.sum((
            np.sqrt(np.asarray([pi_mean, 1 - pi_mean])) - np.sqrt(pi_target)) ** 2, axis=1)))
        for activation in model_config["systems"][system_name]:
            for seed in model_config["seeds"]:
                checkpoint_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23" / system_name / activation / "physics_true" / str(seed) / "checkpoint.pt"
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(len(q[0]), output_dim, projector, activation,
                                          adapter_scale=model_config["training"]["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    _, aux = model(torch.from_numpy(x).double(), return_aux=True)
                rho_hat, pi_hat = aux["rho"].numpy(), aux["pi"].numpy()
                rows.append({"system": system_name, "activation": activation,
                             "seed": seed,
                             "rho_mse": float(np.mean((rho_hat - rho_target) ** 2)),
                             "rho_constant_mean_mse": rho_baseline,
                             "rho_pearson": corr(rho_hat, rho_target),
                             "pi_hellinger": float(.5 * np.mean(np.sum((
                                 np.sqrt(pi_hat) - np.sqrt(pi_target)) ** 2, axis=1))),
                             "pi_constant_mean_hellinger": pi_baseline,
                             "pi_dominant_pearson": corr(pi_hat[:, 0], pi_target[:, 0]),
                             "checkpoint_sha256": sha(checkpoint_path)})
        system_reports.append({"system": system_name, "centers": len(q),
                               "rank": rank, "rho_target_sd": float(np.std(rho_target, ddof=1)),
                               "pi_dominant_sd": float(np.std(pi_target[:, 0], ddof=1)),
                               "max_center_residual": float(residuals.max()),
                               "physical_trace_wall_sec": time.perf_counter() - started,
                               "targets_sha256": sha(target_file),
                               "dataset_sha256": sha(dataset_path),
                               "holdout_labels_sha256": sha(label_path)})
    if len(rows) != 21:
        raise ValueError("V25 did not evaluate all 21 physical variants")
    report = {"status": "LRKZ_V25_EXTERNAL_PHYSICAL_DESCRIPTOR_PROBE_COMPLETE",
              "systems": system_reports, "model_rows": rows,
              "model_selection_used_probe_targets": False,
              "appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "holdout_config": sha(holdout_config_path),
                                "model_config": sha(model_config_path),
                                "holdout_summary": sha(labels_summary_path),
                                "launch": sha(launch_path),
                                "code": sha(Path(__file__))},
              "claim_boundary": "Exact physical rho/pi targets on 512 new real-solver inputs per system are used only after the frozen V23 model evaluation interface. This measures revised target recoverability; it cannot certify submitted Appendix J."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.workspace.resolve(), args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "systems": len(report["systems"]),
                      "models": len(report["model_rows"])}, indent=2))


if __name__ == "__main__":
    main()

"""Independent source, physics and neural checks for V11/V12 exact traces."""

from __future__ import annotations

import argparse
import hashlib
import json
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


def check(root: Path, version: int) -> dict:
    if version == 11:
        config_path = root / "configs/lrkz_q2_exact_trace_holdout_v11.json"
        bank = root / "rebuttal_runs/LRKZ_Q2_EXACT_TRACE_HOLDOUT_V11"
        target_name, index_name = "holdout_targets.npz", "center_indices"
        expected_status = "LRKZ_Q2_V11_TRAIN_SIDE_EXACT_TRACE_HOLDOUT_EXPLORATORY"
    else:
        config_path = root / "configs/lrkz_q2_external_exact_trace_v12.json"
        bank = root / "rebuttal_runs/LRKZ_Q2_EXTERNAL_EXACT_TRACE_V12"
        target_name, index_name = "external_geometry_targets.npz", "external_pool_indices"
        expected_status = "LRKZ_Q2_V12_EXTERNAL_EXACT_TRACE_EXPLORATORY"
    config = json.loads(config_path.read_text())
    summary_path = bank / "summary.json"
    summary = json.loads(summary_path.read_text())
    target_path = bank / target_name
    prediction_path = bank / "frozen_head_predictions.npz"
    if (summary["status"] != expected_status or summary["centers"] != 512 or
            summary["appendix_j_certified"] or summary["paper_faithful_claim"] or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["frozen_head_predictions"] != sha(prediction_path) or
            summary["source_hashes"]["holdout_targets" if version == 11 else
                                     "external_geometry_targets"] != sha(target_path)):
        raise ValueError(f"V{version} summary or source hashes changed")
    dataset_path = root / (config["dataset"] if version == 11 else config["original_dataset"])
    target_train_path = root / config["train_targets"]
    response_train_path = root / config["train_response_bank"]
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q_mean, q_scale, z_scale = data["q_mean"], data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        original_q, original_z = data["q"], data["z"]
    with np.load(target_train_path, allow_pickle=False) as train_targets:
        train_target_ids = train_targets["center_indices"].astype(int)
        projector = train_targets["projector"]
        normalizer = float(train_targets["rho_normalizer"])
        constant_rho = float(train_targets["rho"].mean())
        constant_pi = float(train_targets["pi"][:, 0].mean())
    with np.load(response_train_path, allow_pickle=False) as train_bank:
        directions = np.concatenate((train_bank["basis_dominant"].T,
                                     train_bank["basis_complement"].T))
        if not np.allclose(train_bank["projector"], projector, rtol=0, atol=1e-12):
            raise ValueError("train exact-trace projector changed")
    with np.load(target_path, allow_pickle=False) as saved:
        indices, q, raw = saved[index_name], saved["centers" if version == 11 else "q"], saved["directional_frobenius_scores"]
        rho, pi = saved["rho"], saved["pi"]
        center_residuals = saved["center_residuals"]
        if not np.isclose(float(saved["rho_normalizer"]), normalizer, rtol=0, atol=0):
            raise ValueError("rho normalization was changed on probe data")
    if len(np.unique(indices)) != 512 or q.shape != (512, 99) or raw.shape != (512, 99):
        raise ValueError("probe bank contains duplicate or malformed centers")
    fixed_seed = int.from_bytes(hashlib.sha256(
        config["center_namespace"].encode()).digest()[:8], "little")
    for source_key, path in (("dataset" if version == 11 else "original_dataset", dataset_path),
                             ("train_targets", target_train_path),
                             ("train_response_bank", response_train_path)):
        if summary["source_hashes"][source_key] != sha(path):
            raise ValueError(f"V{version} source {source_key} changed")
    if version == 11:
        if (not np.isin(indices, train).all() or np.intersect1d(indices, val).size or
                np.intersect1d(indices, test).size or
                np.intersect1d(indices, train_target_ids).size or
                not np.array_equal(q, original_q[indices])):
            raise ValueError("V11 geometry-target holdout overlaps forbidden IDs")
        with np.load(root / config["archived_geometry"], allow_pickle=False) as archived:
            archived_ids = archived["center_indices"].astype(int)
            if np.intersect1d(indices, archived_ids).size:
                raise ValueError("V11 centers overlap archived geometry")
        eligible = np.setdiff1d(train, np.union1d(train_target_ids, archived_ids))
        expected_indices = np.random.default_rng(fixed_seed).permutation(eligible)[:512]
        if not np.array_equal(indices, expected_indices):
            raise ValueError("V11 probe IDs differ from locked deterministic selection")
        states = np.empty((512, 181))
        states[:, retained] = original_z[indices]
        states[:, removed] = fixed
    else:
        quality = json.loads((root / config["external_quality"]).read_text())
        external_path = root / config["external_labels"]
        if (quality["source_hashes"]["labels"] != sha(external_path) or
                quality["source_hashes"]["original_dataset"] != sha(dataset_path) or
                any(quality["exact_input_overlaps"].values())):
            raise ValueError("external real-solver source lost independence")
        with np.load(external_path, allow_pickle=False) as external:
            if (not np.array_equal(q, external["q"][indices]) or
                    np.any(indices < 0) or np.any(indices >= len(external["q"]))):
                raise ValueError("external center sample changed")
            expected_indices = np.random.default_rng(fixed_seed).permutation(len(external["q"]))[:512]
            if not np.array_equal(indices, expected_indices):
                raise ValueError("V12 probe IDs differ from locked deterministic selection")
            states = external["z"][indices]
        original_rows = np.ascontiguousarray(original_q).view(
            np.dtype((np.void, original_q.dtype.itemsize * original_q.shape[1]))).ravel()
        probe_rows = np.ascontiguousarray(q).view(
            np.dtype((np.void, q.dtype.itemsize * q.shape[1]))).ravel()
        if np.intersect1d(original_rows, probe_rows).size:
            raise ValueError("external geometry probes overlap original supervised inputs")
    tau_r, tau_c = raw[:, :5].sum(axis=1), raw[:, 5:].sum(axis=1)
    total = tau_r + tau_c
    expected_rho = total / (total + normalizer)
    expected_pi = np.stack((tau_r / total, tau_c / total), axis=1)
    if (not np.allclose(rho, expected_rho, rtol=0, atol=1e-12) or
            not np.allclose(pi, expected_pi, rtol=0, atol=1e-12)):
        raise ValueError("saved rho/pi targets do not follow exact response sums")
    constant_rho_mse = float(np.mean((constant_rho - rho) ** 2))
    constant_pi_hellinger = float(.5 * np.mean(np.sum((
        np.sqrt(np.asarray([constant_pi, 1 - constant_pi])) - np.sqrt(pi)) ** 2, axis=1)))
    if (not np.isclose(constant_rho_mse, summary["rho_constant_train_mean_mse"], atol=1e-12, rtol=0) or
            not np.isclose(constant_pi_hellinger, summary["pi_constant_train_mean_hellinger"], atol=1e-12, rtol=0)):
        raise ValueError("constant train-mean baseline changed")
    system = make_system("ieee118_acpf")
    probes = np.sqrt(99) * np.eye(99)
    physical_spots = []
    for index in (0, 255, 511):
        residual = float(np.linalg.norm(system.residual(states[index], q[index])) /
                         np.sqrt(system.state_dimension))
        if abs(residual - center_residuals[index]) > 1e-11:
            raise ValueError("saved center solution residual changed")
        for direction_id in (0, 4, 5, 98):
            scores, okay = response_scores_v2(system, states[index], q[index],
                                              q_scale, z_scale, retained,
                                              directions[direction_id], .02, probes)
            if not okay or abs(float(np.mean(scores)) - raw[index, direction_id]) > 1e-10:
                raise ValueError("saved exact physical trace spot differs")
            physical_spots.append((index, direction_id))
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    x = ((q - q_mean) / q_scale).astype(np.float32)
    with np.load(prediction_path, allow_pickle=False) as saved_predictions:
        if not np.array_equal(saved_predictions[index_name], indices):
            raise ValueError("head predictions lost probe sample order")
        predictions = {key: saved_predictions[key] for key in saved_predictions.files}
    for row in summary["model_rows"]:
        variant, seed = row["variant"], row["seed"]
        checkpoint = root / "rebuttal_runs" / config["model_protocol"] / variant / str(seed) / "checkpoint.pt"
        if row["checkpoint_sha256"] != sha(checkpoint):
            raise ValueError("frozen checkpoint changed")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
        model.load_state_dict(payload["state_dict"], strict=True)
        model = model.double().eval()
        with torch.no_grad():
            _, aux = model(torch.from_numpy(x).double(), return_aux=True)
        rho_hat, pi_hat = aux["rho"].numpy(), aux["pi"].numpy()
        if (not np.allclose(rho_hat, predictions[f"{variant}_{seed}_rho"], atol=1e-12, rtol=0) or
                not np.allclose(pi_hat, predictions[f"{variant}_{seed}_pi"], atol=1e-12, rtol=0) or
                abs(float(np.mean((rho_hat - rho) ** 2)) - row["rho_mse"]) > 1e-12 or
                abs(float(.5 * np.mean(np.sum((np.sqrt(pi_hat) - np.sqrt(pi)) ** 2, axis=1))) - row["pi_hellinger"]) > 1e-12):
            raise ValueError("frozen controller predictions or metrics changed")
    auxiliary = [row for row in summary["model_rows"] if row["variant"] == "revised_rho_pi_aux"]
    return {"version": version, "status": "PASS_EXACT_TRACE_AND_FROZEN_HEAD_REPLAY_EXPLORATORY",
            "centers": 512, "physical_spot_checks": len(physical_spots),
            "model_replays": len(summary["model_rows"]),
            "all_aux_rho_better_than_constant": all(row["rho_mse"] < constant_rho_mse for row in auxiliary),
            "all_aux_pi_better_than_constant": all(row["pi_hellinger"] < constant_pi_hellinger for row in auxiliary),
            "appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                              "targets": sha(target_path), "predictions": sha(prediction_path)}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    reports = [check(root, version) for version in (11, 12)]
    result = {"status": "PASS_LRKZ_Q2_V11_V12_EXACT_TRACE_PROBES",
              "reports": reports, "verification_code_sha256": sha(Path(__file__))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

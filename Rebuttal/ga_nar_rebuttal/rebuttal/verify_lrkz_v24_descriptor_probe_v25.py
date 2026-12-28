"""Verify exact physical targets and frozen V23 heads on V24 geometry probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_v24_descriptor_probe_v25.json"
    model_config_path = root / "configs/lrkz_h7_revised_400e_v23.json"
    summary_path = root / "rebuttal_runs/LRKZ_V24_DESCRIPTOR_PROBES_V25/summary.json"
    config, model_config, summary = (json.loads(path.read_text()) for path in
                                      (config_path, model_config_path, summary_path))
    if (summary["status"] != "LRKZ_V25_EXTERNAL_PHYSICAL_DESCRIPTOR_PROBE_COMPLETE" or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["model_config"] != sha(model_config_path) or
            summary["model_selection_used_probe_targets"] or summary["appendix_j_certified"] or
            len(summary["systems"]) != 3 or len(summary["model_rows"]) != 21):
        raise ValueError("V25 probe summary lacks source binding")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    spot_checks = 0
    model_checks = 0
    for system_name in config["systems"]:
        source = next(row for row in summary["systems"] if row["system"] == system_name)
        target_path = root / "rebuttal_runs/LRKZ_V24_DESCRIPTOR_PROBES_V25" / system_name / "geometry_targets.npz"
        label_path = root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24" / system_name / "labels.npz"
        if source["targets_sha256"] != sha(target_path) or source["holdout_labels_sha256"] != sha(label_path):
            raise ValueError("V25 target or source labels changed")
        with np.load(target_path, allow_pickle=False) as targets, np.load(label_path, allow_pickle=False) as labels:
            q, raw, rho, pi = (targets[key] for key in ("q", "raw_scores", "rho", "pi"))
            projector, normalizer = targets["projector"], float(targets["rho_normalizer"])
            z = labels["z"][:512]
            if not np.array_equal(q, labels["q"][:512]):
                raise ValueError("V25 probe inputs differ from locked V24 prefix")
        if system_name == "ieee118_acpf":
            dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
        else:
            dataset_path = workspace / model_config["source_release"] / "data_store/processed" / system_name / "dataset.npz"
        if source["dataset_sha256"] != sha(dataset_path):
            raise ValueError("V25 original train standardization source changed")
        with np.load(dataset_path, allow_pickle=False) as original:
            q_mean, q_scale, z_scale = original["q_mean"], original["q_scale"], original["z_scale"]
            output_dim = original["z"].shape[1]
            retained = (original["retained_output_indices"].astype(int)
                        if system_name == "ieee118_acpf" else None)
        eigenvalues, eigenvectors = np.linalg.eigh(projector)
        rank = int(round(np.trace(projector)))
        basis = np.concatenate((eigenvectors[:, eigenvalues > .5].T,
                                eigenvectors[:, eigenvalues <= .5].T))
        total = raw.sum(axis=1)
        expected_rho = total / (total + normalizer)
        expected_pi = np.stack((raw[:, :rank].sum(axis=1) / total,
                                raw[:, rank:].sum(axis=1) / total), axis=1)
        if not np.allclose(rho, expected_rho, rtol=0, atol=1e-12) or not np.allclose(pi, expected_pi, rtol=0, atol=1e-12):
            raise ValueError("V25 target arithmetic differs from physical response scores")
        physical = make_system(system_name)
        probes = math.sqrt(q.shape[1]) * np.eye(q.shape[1])
        for index in (0, 511):
            for direction_id in (0, rank, q.shape[1] - 1):
                if system_name == "ieee118_acpf":
                    scores, okay = response_scores_v2(
                        physical, z[index], q[index], q_scale, z_scale,
                        retained, basis[direction_id], config["scale"], probes)
                else:
                    scores, okay = estimate_standardized_response_scores(
                        physical, z[index], q[index], q_scale, z_scale,
                        basis[direction_id], config["scale"], probes)
                if not okay or abs(float(np.mean(scores)) - raw[index, direction_id]) > 1e-10:
                    raise ValueError("V25 direct physical response spot differs")
                spot_checks += 1
        x = ((q - q_mean) / q_scale).astype(np.float32)
        for row in (r for r in summary["model_rows"] if r["system"] == system_name):
            checkpoint_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23" / system_name / row["activation"] / "physics_true" / str(row["seed"]) / "checkpoint.pt"
            if row["checkpoint_sha256"] != sha(checkpoint_path):
                raise ValueError("V25 frozen checkpoint hash differs")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = PaperFaithfulGANR(q.shape[1], output_dim, projector,
                                      row["activation"], adapter_scale=model_config["training"]["adapter_scale"])
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                _, aux = model(torch.from_numpy(x).double(), return_aux=True)
            rho_hat, pi_hat = aux["rho"].numpy(), aux["pi"].numpy()
            mse = float(np.mean((rho_hat - rho) ** 2))
            hellinger = float(.5 * np.mean(np.sum((np.sqrt(pi_hat) - np.sqrt(pi)) ** 2, axis=1)))
            if abs(mse - row["rho_mse"]) > 1e-12 or abs(hellinger - row["pi_hellinger"]) > 1e-12:
                raise ValueError("V25 control-head metric differs from frozen checkpoint")
            model_checks += 1
    if spot_checks != 18 or model_checks != 21:
        raise ValueError("V25 verifier did not cover all systems and models")
    return {"status": "PASS_LRKZ_V25_EXTERNAL_DESCRIPTOR_PROBES",
            "systems": 3, "physical_spot_checks": spot_checks,
            "frozen_controller_replays": model_checks,
            "model_selection_used_probe_targets": False,
            "appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "systems", "physical_spot_checks", "frozen_controller_replays")}, indent=2))


if __name__ == "__main__":
    main()

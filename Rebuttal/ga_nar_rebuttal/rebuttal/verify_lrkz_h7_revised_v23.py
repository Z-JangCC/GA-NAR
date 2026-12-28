"""Independently replay all 63 revised H7 active-GANR runs and pair outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(workspace: Path, root: Path, output: Path) -> dict:
    config_path = root / "configs/lrkz_h7_revised_400e_v23.json"
    config = json.loads(config_path.read_text())
    source = root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23"
    launcher_path = source / "launch_summary.json"
    launcher = json.loads(launcher_path.read_text())
    target_check_path = root / "audits/lrkz_h7_v21_target_verification.json"
    target_check = json.loads(target_check_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_REVISED_EXACT_TRACE_V23_400E" or
            launcher["expected_jobs"] != 63 or launcher["passed_processes"] != 63 or
            launcher["config_sha256"] != sha(config_path) or
            launcher["training_code_sha256"] != sha(root / "rebuttal/run_lrkz_h7_revised_v23.py") or
            target_check["status"] != "PASS_LRKZ_H7_V21_REAL_TARGETS" or
            target_check["test_data_used"] or target_check["appendix_j_certified"]):
        raise ValueError("V21 target bank or V23 run matrix incomplete")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for system, activations in config["systems"].items():
        for activation in activations:
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = source / system / activation / variant / str(seed)
                    metric_path, checkpoint_path, vectors_path = (folder / name for name in
                        ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
                    metrics = json.loads(metric_path.read_text())
                    arrays, dataset_path, centers, center_ids, rho, pi, projector, sources = load_assets(
                        workspace, root, config, system, variant, seed)
                    if (metrics["status"] != "V23_REVISED_ACTIVE_GANR_400E_EXPLORATORY_GATE_UNCERTIFIED" or
                            metrics["system"] != system or metrics["activation"] != activation or
                            metrics["variant"] != variant or metrics["seed"] != seed or
                            metrics["source_hashes"]["protocol"] != sha(config_path) or
                            metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                            metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metrics["source_hashes"]["vectors"] != sha(vectors_path) or
                            metrics["source_hashes"]["training_code"] != sha(root / "rebuttal/run_lrkz_h7_revised_v23.py") or
                            metrics["test_used_for_selection"] or metrics["appendix_j_certified"] or
                            metrics["paper_faithful_submitted_claim"] or
                            not all(math.isfinite(g) and g > 0 for g in metrics["first_gradient_norms"].values())):
                        raise ValueError(f"V23 run not bound to protocol: {folder}")
                    for key, expected in sources.items():
                        if metrics["source_hashes"].get(key) != expected:
                            raise ValueError(f"V23 geometry source {key} differs: {folder}")
                    test = arrays["test"].astype(int)
                    target = ((arrays["z"][test] - arrays["z_mean"]) /
                              arrays["z_scale"]).astype(np.float32)
                    with np.load(vectors_path, allow_pickle=False) as saved:
                        if not np.array_equal(saved["test_index"], test):
                            raise ValueError(f"V23 test indices changed: {folder}")
                        pred, physical, saved_residual = (saved[key] for key in
                                                         ("prediction_std", "physical_prediction", "physical_residuals"))
                    mse = float(np.mean((pred - target) ** 2))
                    expected_physical = pred * arrays["z_scale"] + arrays["z_mean"]
                    if system == "ieee118_acpf":
                        reconstructed = np.empty_like(physical)
                        reconstructed[:, arrays["retained_output_indices"].astype(int)] = expected_physical
                        reconstructed[:, arrays["removed_output_indices"].astype(int)] = arrays["fixed_output_values"]
                        expected_physical = reconstructed
                    if not np.allclose(physical, expected_physical, rtol=0, atol=1e-10):
                        raise ValueError(f"V23 physical prediction scale differs: {folder}")
                    physical_system = make_system(system)
                    residuals = np.asarray([
                        np.linalg.norm(physical_system.residual(state, q)) /
                        math.sqrt(physical_system.state_dimension)
                        for state, q in zip(physical, arrays["q"][test])])
                    residual_mean = float(residuals.mean())
                    if (not np.allclose(residuals, saved_residual, rtol=0, atol=1e-10) or
                            abs(mse - metrics["mse_std"]) > 1e-10 or
                            abs(residual_mean - metrics["residual_mean"]) > 1e-10):
                        raise ValueError(f"V23 test metrics differ from vectors: {folder}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    if any(payload[key] != expected for key, expected in
                           (("seed", seed), ("system", system), ("activation", activation),
                            ("variant", variant), ("protocol_id", config["protocol_id"]))):
                        raise ValueError("checkpoint identity differs")
                    model = PaperFaithfulGANR(arrays["q"].shape[1], target.shape[1],
                                              projector, activation,
                                              adapter_scale=config["training"]["adapter_scale"])
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    x = ((arrays["q"][test[:32]] - arrays["q_mean"]) /
                         arrays["q_scale"]).astype(np.float32)
                    with torch.no_grad():
                        replay = model(torch.from_numpy(x).double()).numpy()
                    if not np.allclose(replay, pred[:32], rtol=0, atol=1e-10):
                        raise ValueError(f"checkpoint replay differs: {folder}")
                    if metrics["total_parameters"] != sum(p.numel() for p in model.parameters()):
                        raise ValueError(f"model parameter count differs: {folder}")
                    rows.append({"system": system, "activation": activation, "variant": variant,
                                 "seed": seed, "mse_std": mse, "residual_mean": residual_mean,
                                 "best_val": metrics["best_val"],
                                 "total_parameters": metrics["total_parameters"],
                                 "trainable_parameters": metrics["trainable_parameters"],
                                 "metrics_sha256": sha(metric_path),
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "vectors_sha256": sha(vectors_path)})
    if len(rows) != 63:
        raise ValueError("V23 verifier did not cover all 63 jobs")
    comparisons = []
    by_key = {(r["system"], r["activation"], r["variant"], r["seed"]): r for r in rows}
    for system, activations in config["systems"].items():
        for activation in activations:
            for seed in config["seeds"]:
                reference = by_key[(system, activation, "physics_true", seed)]
                for variant in ("projector_random", "allocation_uniform"):
                    other = by_key[(system, activation, variant, seed)]
                    if (reference["total_parameters"] != other["total_parameters"] or
                            reference["trainable_parameters"] != other["trainable_parameters"]):
                        raise ValueError("paired variants differ in capacity")
                    comparisons.append({"system": system, "activation": activation,
                                        "seed": seed, "comparator": variant,
                                        "comparator_minus_physical_mse": other["mse_std"] - reference["mse_std"],
                                        "comparator_minus_physical_residual": other["residual_mean"] - reference["residual_mean"]})
    summaries = []
    for system, activations in config["systems"].items():
        for activation in activations:
            for variant in config["variants"]:
                part = [row for row in rows if (row["system"], row["activation"], row["variant"]) ==
                        (system, activation, variant)]
                summaries.append({"system": system, "activation": activation,
                                  "variant": variant, "seeds": 3,
                                  "mse_mean": statistics.mean(row["mse_std"] for row in part),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part),
                                  "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                                  "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part)})
    out = {"status": "LRKZ_H7_V23_63_RUNS_400E_INDEPENDENTLY_VERIFIED_EXPLORATORY",
           "jobs": len(rows), "settings": 7, "seeds": config["seeds"],
           "variants": config["variants"], "rows": rows, "paired": comparisons,
           "summaries": summaries,
           "paper_faithful_submitted_claim": False, "appendix_j_certified": False,
           "test_used_for_selection": False,
           "source_hashes": {"protocol": sha(config_path),
                             "target_verification": sha(target_check_path),
                             "launcher": sha(launcher_path), "code": sha(Path(__file__))},
           "claim_boundary": "Same active GANR path and model capacity across physical, rank-matched random and uniform-pi supervision on all seven Appendix H settings. The 400-epoch maximum matches the submitted budget but target estimator and architecture are revised; failed Appendix J prevents original paper-faithful claims."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=2) + "\n")
    table = output.with_suffix(".csv")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "jobs": result["jobs"],
                      "settings": result["settings"]}, indent=2))


if __name__ == "__main__":
    main()

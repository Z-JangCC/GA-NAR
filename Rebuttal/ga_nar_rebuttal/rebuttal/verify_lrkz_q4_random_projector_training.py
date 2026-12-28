"""Independent three-seed random-projector versus physical-projector audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_q4_random_projector_training_v15.json"
    reference_config_path = root / "configs/g1_revised_exact_trace_supervision_v9.json"
    config, reference = (json.loads(path.read_text()) for path in
                         (config_path, reference_config_path))
    for field in ("dataset", "system", "activation", "seeds", "epochs",
                  "early_stop_patience", "train_batch_size", "auxiliary_center_batch_size",
                  "learning_rate", "weight_decay", "gradient_clip_norm", "adapter_scale",
                  "rho_loss_weight", "pi_loss_weight", "validation_selection_metric"):
        if config[field] != reference[field]:
            raise ValueError(f"random versus physical training budget differs: {field}")
    target_path = root / config["random_targets"]
    target_verification_path = root / config["random_target_verification"]
    target_verification = json.loads(target_verification_path.read_text())
    if (target_verification["status"] != "PASS_LRKZ_Q4_V14_RANDOM_PROJECTOR_TARGETS" or
            target_verification["source_hashes"]["bank"] != sha(target_path) or
            target_verification["test_data_used"] or target_verification["appendix_j_certified"]):
        raise ValueError("random-projector training targets are not verified")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z, test = data["q"], data["z"], data["test"].astype(int)
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(target_path, allow_pickle=False) as bank:
        projectors, pi_targets = bank["projectors"], bank["pi"]
    target_std = ((z[test] - z_mean) / z_scale).astype(np.float32)
    x_test = ((q[test[:128]] - q_mean) / q_scale).astype(np.float32)
    system = make_system("ieee118_acpf")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for seed in config["seeds"]:
        folder = root / "rebuttal_runs/LRKZ_Q4_RANDOM_PROJECTOR_TRAINING_V15" / str(seed)
        metrics_path, checkpoint_path, vectors_path = (folder / name for name in
            ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
        metrics = json.loads(metrics_path.read_text())
        reference_folder = root / "rebuttal_runs/G1_REVISED_EXACT_TRACE_V9/revised_rho_pi_aux" / str(seed)
        reference_metrics_path = reference_folder / "metrics.json"
        reference_metrics = json.loads(reference_metrics_path.read_text())
        if (metrics["status"] != "LRKZ_Q4_RANDOM_PROJECTOR_RECOMPUTED_PI_EXPLORATORY_GATE_FAILED" or
                metrics["seed"] != seed or metrics["variant"] != config["new_variant"] or
                metrics["source_hashes"]["config"] != sha(config_path) or
                metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                metrics["source_hashes"]["random_targets"] != sha(target_path) or
                metrics["source_hashes"]["random_target_verification"] != sha(target_verification_path) or
                metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                metrics["source_hashes"]["prediction_vectors"] != sha(vectors_path) or
                metrics["source_hashes"]["code"] != sha(root / "rebuttal/run_lrkz_q4_random_projector_training.py") or
                metrics["source_hashes"]["reference_training_code"] != sha(root / "rebuttal/run_g1_revised_supervision_v9.py") or
                metrics["test_used_for_selection"] or metrics["rho_pi_targets_certified"] or
                metrics["paper_faithful_result"] or
                not math.isfinite(metrics["first_pi_gradient_norm"]) or
                metrics["first_pi_gradient_norm"] <= 0 or
                metrics["total_parameters"] != reference_metrics["total_parameters"] or
                metrics["trainable_parameters"] != reference_metrics["trainable_parameters"] or
                reference_metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                reference_metrics["variant"] != config["reference_variant"]):
            raise ValueError(f"random-projector run or reference lost pairing: seed {seed}")
        with np.load(vectors_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["test_index"], test):
                raise ValueError("random-projector test IDs changed")
            prediction, full, saved_residual = (saved[key] for key in
                                                ("prediction_std", "physical_prediction", "physical_residuals"))
        if (not np.allclose(full[:, retained], prediction * z_scale + z_mean,
                            atol=1e-10, rtol=0) or
                not np.allclose(full[:, removed], fixed, atol=1e-12, rtol=0)):
            raise ValueError("random-projector physical output reconstruction differs")
        mse = float(np.mean((prediction - target_std) ** 2))
        residual = np.asarray([
            np.linalg.norm(system.residual(state, parameter)) / math.sqrt(system.state_dimension)
            for state, parameter in zip(full, q[test])])
        if (not np.allclose(residual, saved_residual, atol=1e-10, rtol=0) or
                abs(mse - metrics["standardized_test_mse"]) > 1e-10 or
                abs(float(residual.mean()) - metrics["physical_residual_mean"]) > 1e-10):
            raise ValueError("random-projector MSE or physical residual differs")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = PaperFaithfulGANR(99, 180, projectors[seed], "relu", adapter_scale=.01)
        model.load_state_dict(payload["state_dict"], strict=True)
        model = model.double().eval()
        with torch.no_grad():
            replay = model(torch.from_numpy(x_test).double()).numpy()
        if not np.allclose(replay, prediction[:128], atol=1e-10, rtol=0):
            raise ValueError("random-projector checkpoint fails test replay")
        rows.append({"seed": seed,
                     "physical_projector_mse": reference_metrics["standardized_test_mse"],
                     "random_projector_mse": mse,
                     "random_minus_physical_mse": mse - reference_metrics["standardized_test_mse"],
                     "physical_projector_residual": reference_metrics["physical_residual_mean"],
                     "random_projector_residual": float(residual.mean()),
                     "random_minus_physical_residual": float(residual.mean() - reference_metrics["physical_residual_mean"]),
                     "random_train_pi_mean": float(pi_targets[seed, :, 0].mean()),
                     "first_pi_gradient_norm": metrics["first_pi_gradient_norm"],
                     "metrics_sha256": sha(metrics_path),
                     "checkpoint_sha256": sha(checkpoint_path),
                     "vectors_sha256": sha(vectors_path),
                     "reference_metrics_sha256": sha(reference_metrics_path)})
    return {"status": "LRKZ_Q4_RANDOM_PROJECTOR_THREE_SEEDS_VERIFIED_EXPLORATORY",
            "seeds": config["seeds"], "rows": rows,
            "mean_random_minus_physical_mse": statistics.mean(row["random_minus_physical_mse"] for row in rows),
            "sample_sd_random_minus_physical_mse": statistics.stdev(row["random_minus_physical_mse"] for row in rows),
            "mean_random_minus_physical_residual": statistics.mean(row["random_minus_physical_residual"] for row in rows),
            "sample_sd_random_minus_physical_residual": statistics.stdev(row["random_minus_physical_residual"] for row in rows),
            "physical_mse_wins": sum(row["random_minus_physical_mse"] > 0 for row in rows),
            "physical_residual_wins": sum(row["random_minus_physical_residual"] > 0 for row in rows),
            "same_total_and_trainable_parameters": True,
            "all_pi_heads_active": True,
            "appendix_j_certified": False, "paper_faithful_result": False,
            "source_hashes": {"config": sha(config_path),
                              "random_targets": sha(target_path),
                              "random_target_verification": sha(target_verification_path),
                              "dataset": sha(dataset_path),
                              "verification_code": sha(Path(__file__))},
            "scope": "Three prespecified rank-matched random projectors with physically recomputed pi, paired against true projector and pi under the same active GANR and rho supervision. Test metrics independently replayed. Failed Appendix J prevents certified attribution."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "mean_random_minus_physical_mse",
                       "mean_random_minus_physical_residual",
                       "physical_mse_wins", "physical_residual_wins")}, indent=2))


if __name__ == "__main__":
    main()

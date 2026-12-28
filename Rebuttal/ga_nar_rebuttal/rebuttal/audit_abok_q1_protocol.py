"""Audit released Heat launch flags and the model-before-seed ordering."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.run_one import _ridge_adapter_init, build_model
from ganar_lw_independent.training.trainer import _geometry_loss, seed_everything


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def run(workspace: Path, config_path: Path, out: Path) -> dict:
    workspace, config_path, out = (path.resolve() for path in
                                   (workspace, config_path, out))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q1_HEAT_LEGACY_PROTOCOL_DIAGNOSTIC_V1" or
            config["training_seed"] != 0 or
            config["initialization_seeds"] != [11, 29] or
            config["test_used_for_selection"] or config["historical_command_proven"]):
        raise ValueError("Q1 diagnostic protocol changed")
    sources = {}
    for role, spec in config["protocols"].items():
        release = workspace / spec["release"]
        script = release / ("reproduce_all.sh" if role == "main_script" else
                            "reproduce_controlled_ablation.sh")
        launcher = release / "ganar_lw_independent/run_matrix.py"
        run_one = release / "ganar_lw_independent/run_one.py"
        trainer = release / "ganar_lw_independent/training/trainer.py"
        yaml = release / "ganar_lw_independent/protocol/final_protocol.yaml"
        script_text = " ".join(script.read_text().split())
        flags = (f"--lambda-rho {spec['lambda_rho']:g} "
                 f"--lambda-pi {spec['lambda_pi']:g}")
        if flags not in script_text:
            raise ValueError(f"Q1 script lacks locked loss flags: {role}")
        run_source = run_one.read_text()
        train_source = trainer.read_text()
        if (run_source.index("model = build_model(") >
                run_source.index("result = train_model(") or
                train_source.index("seed_everything(seed)",
                                   train_source.index("def train_model(")) < 0):
            raise ValueError("Q1 model construction and training order changed")
        sources[role] = {"release": spec["release"],
                         "launcher_flags": flags,
                         "script_sha256": sha(script),
                         "launcher_sha256": sha(launcher),
                         "run_one_sha256": sha(run_one),
                         "trainer_sha256": sha(trainer),
                         "yaml_sha256": sha(yaml)}
    if sources["main_script"]["yaml_sha256"] != sources["h7_script"]["yaml_sha256"]:
        raise ValueError("Q1 protocols have unexpectedly different YAML hashes")
    if sources["main_script"]["trainer_sha256"] != sources["h7_script"]["trainer_sha256"]:
        raise ValueError("Q1 protocols have unexpectedly different trainer hashes")
    release = workspace / config["protocols"]["h7_script"]["release"]
    data = load_independent_dataset("nonlinear_heat_fem", release)
    warm_path = release / "ganar_lw_independent/results/nonlinear_heat_fem/pm_softplus/0/checkpoint.pt"
    warm_state = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
    init_rows = []
    for init_seed in config["initialization_seeds"]:
        torch.manual_seed(init_seed)
        model = build_model("ganar_softplus", data, anchor_features=False)
        model.anchor_only = True
        model.anchor.load_state_dict(warm_state, strict=False)
        ridge_lambda, _ = _ridge_adapter_init(
            model, data.x[data.train], data.y[data.train],
            data.x[data.validation_outer], data.y[data.validation_outer])
        seed_everything(config["training_seed"])
        x = torch.as_tensor(data.x[data.validation_outer[:32]], dtype=torch.float32)
        with torch.no_grad():
            prediction = model(x)
        init_rows.append({"initialization_seed": init_seed,
                          "training_seed_applied_after_build": config["training_seed"],
                          "anchor_weight_sha256": tensor_sha(model.anchor.stem.weight),
                          "ridge_weight_sha256": tensor_sha(model.input_skip.weight),
                          "delta_weight_sha256": tensor_sha(model.delta_output[0].weight),
                          "geometry_weight_sha256": tensor_sha(model.geometry.dominant[0].weight),
                          "validation_prediction_sha256": tensor_sha(prediction),
                          "ridge_lambda": ridge_lambda})
    if (init_rows[0]["anchor_weight_sha256"] != init_rows[1]["anchor_weight_sha256"] or
            init_rows[0]["ridge_weight_sha256"] != init_rows[1]["ridge_weight_sha256"] or
            init_rows[0]["delta_weight_sha256"] == init_rows[1]["delta_weight_sha256"] or
            init_rows[0]["geometry_weight_sha256"] == init_rows[1]["geometry_weight_sha256"] or
            init_rows[0]["validation_prediction_sha256"] == init_rows[1]["validation_prediction_sha256"]):
        raise ValueError("Q1 initialization-state effect did not reproduce")
    torch.manual_seed(11)
    model = build_model("ganar_softplus", data, anchor_features=False)
    model.anchor_only = True
    geometry_x = torch.as_tensor(data.geometry_x[:32], dtype=torch.float32)
    rho = torch.as_tensor(data.rho[:32], dtype=torch.float32)
    pi = torch.as_tensor(data.pi[:32], dtype=torch.float32)
    output = model(geometry_x, return_aux=True)
    auxiliary = _geometry_loss(output, rho, pi, 0.5, 0.5)
    rho_grad, pi_grad = torch.autograd.grad(
        auxiliary, (model.rho_head.bias, model.pi_head.bias), allow_unused=True)
    if (rho_grad is None or pi_grad is None or
            not torch.isfinite(rho_grad).all() or
            not torch.isfinite(pi_grad).all() or
            rho_grad.abs().sum().item() == 0 or
            pi_grad.abs().sum().item() == 0):
        raise ValueError("released auxiliary-loss weights do not reach both heads")
    report = {
        "status": "PASS_Q1_LAUNCHER_FLAGS_AND_INIT_ORDER_DIAGNOSTIC",
        "released_script_loss_weights_differ": True,
        "yaml_protocol_hash_same": True,
        "model_built_before_training_seed": True,
        "historical_command_proven": False,
        "test_labels_used": False,
        "auxiliary_gradient_rho_bias_l1": float(rho_grad.abs().sum()),
        "auxiliary_gradient_pi_bias_l1": float(pi_grad.abs().sum()),
        "initialization_rows": init_rows,
        "sources": sources,
        "source_sha256": {"config": sha(config_path),
                          "dataset": data.manifest["dataset_sha256"],
                          "geometry": data.manifest["geometry_sha256"],
                          "warm_checkpoint": sha(warm_path),
                          "code": sha(Path(__file__))},
        "claim_boundary": "The released launch scripts differ in auxiliary-loss weights and the direct model construction precedes seed_everything. This establishes reproducibility hazards and functional changes, not the exact flags or RNG state of the historical checkpoints."
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.workspace, args.config, args.out)
    print(json.dumps({key: report[key] for key in
                      ("status", "released_script_loss_weights_differ",
                       "model_built_before_training_seed",
                       "auxiliary_gradient_rho_bias_l1",
                       "auxiliary_gradient_pi_bias_l1")}, indent=2))


if __name__ == "__main__":
    main()

"""Three-step real-train structural smoke for the uncertified GANR candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR, supervised_loss


SETTINGS = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
            ("nonlinear_heat_fem", "softplus"))
SEED = 20261107
BATCH_SIZE = 16
STEPS = 3


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def run(system: str, activation: str, source: Path, ieee_v2: Path,
        output: Path, model_code: Path) -> dict:
    dataset = (ieee_v2 / "dataset.npz" if system == "ieee118_acpf"
               else source / "data_store/processed" / system / "dataset.npz")
    geometry = source / "data_store/geometry" / system / "geometry.json"
    with np.load(dataset, allow_pickle=False) as data:
        train = data["train"].astype(int)
        chosen = train[:BATCH_SIZE * STEPS]
        x_train = ((data["q"][chosen] - data["q_mean"]) / data["q_scale"]).astype(np.float32)
        y_train = ((data["z"][chosen] - data["z_mean"]) / data["z_scale"]).astype(np.float32)
    projector = np.asarray(json.loads(geometry.read_text())["projector"], dtype=np.float64)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    model = PaperFaithfulGANR(x_train.shape[1], y_train.shape[1],
                              projector, activation).float().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    names = ("rho_head.weight", "pi_head.weight", "beta_head.weight",
             "layer_geometry.0.dominant.down.weight",
             "layer_geometry.0.complement.down.weight")
    params = dict(model.named_parameters())
    history = []
    started = time.perf_counter()
    for step in range(STEPS):
        x = torch.from_numpy(x_train[step * BATCH_SIZE:(step + 1) * BATCH_SIZE])
        y = torch.from_numpy(y_train[step * BATCH_SIZE:(step + 1) * BATCH_SIZE])
        optimizer.zero_grad(set_to_none=True)
        prediction, aux = model(x, return_aux=True, return_diagnostics=True)
        loss, parts = supervised_loss(prediction, y, aux)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite structural smoke loss: {system} step {step}")
        loss.backward()
        active_parameters = sum(parameter.numel() for parameter in model.parameters()
                                if parameter.grad is not None and
                                bool(torch.count_nonzero(parameter.grad)))
        gradients = {name: (None if params[name].grad is None else
                            float(params[name].grad.norm())) for name in names}
        layer_rms = [float(item["modulation"].square().mean().sqrt().detach())
                     for item in model.last_diagnostics]
        if (len(layer_rms) != 4 or any(not np.isfinite(value) or value <= 0 for value in layer_rms)
                or any(value is None or not np.isfinite(value) or value <= 0
                       for value in gradients.values())):
            raise ValueError(f"inactive geometry path: {system} step {step}")
        optimizer.step()
        history.append({"step": step, "prediction_loss": float(parts["prediction"].detach()),
                        "rho_auxiliary_loss": None, "pi_auxiliary_loss": None,
                        "geometry_supervision_status": "NOT_CERTIFIED_NO_AUXILIARY_LOSS",
                        "gradient_norms": gradients, "layer_modulation_rms": layer_rms,
                        "active_parameter_count": active_parameters})
    elapsed = time.perf_counter() - started
    zero = PaperFaithfulGANR(x_train.shape[1], y_train.shape[1],
                             projector, activation, adapter_scale=0).float().eval()
    zero.load_state_dict(model.state_dict(), strict=True)
    x_check = torch.from_numpy(x_train[:BATCH_SIZE])
    with torch.no_grad():
        identity_error = float((zero(x_check) - zero.backbone(x_check)).abs().max())
        reference, aux = model(x_check, return_aux=True)
        altered = {
            "rho_zero": model(x_check, controls={"rho": torch.zeros_like(aux["rho"])}),
            "pi_swapped": model(x_check, controls={"pi": aux["pi"].flip(-1)}),
            "beta_rotated": model(x_check, controls={"beta": aux["beta"].roll(1, -1)}),
            "projector_complement": model(x_check, projector_override=(
                torch.eye(model.input_dim) - model.projector)),
        }
        intervention_max_abs_change = {
            name: float((prediction - reference).abs().max())
            for name, prediction in altered.items()}
    if identity_error > 1e-7:
        raise ValueError(f"alpha-zero identity failed after updates: {system}")
    if any(not np.isfinite(value) or value <= 1e-9
           for value in intervention_max_abs_change.values()):
        raise ValueError(f"inactive trained intervention: {system} {intervention_max_abs_change}")
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    run_dir = output / "E02_STRUCTURAL_SMOKE" / system / activation / "prediction_only" / str(SEED)
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "checkpoint.pt"
    torch.save({"state_dict": model.state_dict(), "system": system,
                "activation": activation, "seed": SEED,
                "status": "TRAIN_ONLY_STRUCTURAL_SMOKE_NOT_SCIENTIFIC_RESULT"}, checkpoint)
    result = {
        "experiment_id": "E02_STRUCTURAL_SMOKE", "protocol_id": "REBUTTAL_PAPER_FAITHFUL_CANDIDATE",
        "implementation_id": "rebuttal_eq9_14_structural_candidate_v1",
        "system": system, "activation": activation, "seed": SEED,
        "steps": STEPS, "batch_size": BATCH_SIZE, "optimizer": "AdamW",
        "learning_rate": 1e-3, "weight_decay": 1e-5,
        "partition": "train_only_first_48_indices", "val_used": False, "test_used": False,
        "dataset_sha256": sha(dataset), "geometry_meta_sha256": sha(geometry),
        "model_code_sha256": sha(model_code),
        "smoke_code_sha256": sha(Path(__file__)),
        "output_dimension": y_train.shape[1],
        "total_parameters": total, "trainable_parameters": trainable,
        "active_parameters_per_step": [step["active_parameter_count"] for step in history],
        "intervention_max_abs_prediction_change": intervention_max_abs_change,
        "training_wall_sec": elapsed, "alpha_zero_identity_max_abs_error": identity_error,
        "geometry_supervision_certified": False,
        "implementation_verified": False,
        "scientific_performance_result": False,
        "status": "TRAIN_ONLY_STRUCTURAL_SMOKE_NOT_SCIENTIFIC_RESULT",
        "checkpoint_sha256": sha(checkpoint),
        "history": history,
    }
    write_json(run_dir / "metrics.json", result)
    write_json(run_dir / "artifact_manifest.json", {
        "dataset_sha256": result["dataset_sha256"],
        "geometry_meta_sha256": result["geometry_meta_sha256"],
        "model_code_sha256": result["model_code_sha256"],
        "smoke_code_sha256": result["smoke_code_sha256"],
        "checkpoint_sha256": result["checkpoint_sha256"],
        "metrics_sha256": sha(run_dir / "metrics.json"),
    })
    print(f"{system}/{activation}: {STEPS} train-only steps, "
          f"loss {history[0]['prediction_loss']:.5g} -> {history[-1]['prediction_loss']:.5g}, "
          f"active layer modulation, alpha-zero error {identity_error:.2g}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--ieee-v2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model_code = Path(__file__).with_name("model.py")
    output = args.out.resolve()
    results = [run(system, activation, args.source_root.resolve(),
                   args.ieee_v2.resolve(), output, model_code)
               for system, activation in SETTINGS]
    summary = {"status": "STRUCTURAL_TRAIN_SMOKE_ONLY", "runs": len(results),
               "steps_per_run": STEPS,
               "all_head_and_layer_gradients_active": all(
                   all(all(value is not None and value > 0 for value in step["gradient_norms"].values())
                       for step in result["history"]) for result in results),
               "all_alpha_zero_identity_pass": all(
                   result["alpha_zero_identity_max_abs_error"] <= 1e-7 for result in results),
               "geometry_supervision_certified": False,
               "scientific_performance_result": False,
               "source_results": [str(output / "E02_STRUCTURAL_SMOKE" / result["system"] /
                                      result["activation"] / "prediction_only" / str(SEED) / "metrics.json")
                                  for result in results]}
    audit = output.parent / "audits/e02_structural_train_smoke.json"
    audit.parent.mkdir(parents=True, exist_ok=True)
    write_json(audit, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

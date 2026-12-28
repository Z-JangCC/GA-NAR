"""Smoke-test Eq. (9)-(14) prediction paths on archived train inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.data import load_independent_dataset
from rebuttal.model import PaperFaithfulGANR, supervised_loss


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect(system: str, root: Path, activation: str) -> dict:
    dataset = load_independent_dataset(system, root)
    geometry = root / "data_store/geometry" / system / "geometry.json"
    gate = json.loads(geometry.read_text()).get("GRG_status", "UNKNOWN")
    torch.manual_seed(20261107)
    model = PaperFaithfulGANR(dataset.x.shape[1], dataset.y.shape[1],
                              dataset.projector, activation).double()
    x = torch.as_tensor(dataset.x[dataset.train[:8]], dtype=torch.float64)
    y = torch.as_tensor(dataset.y[dataset.train[:8]], dtype=torch.float64)
    prediction, aux = model(x, return_aux=True, return_diagnostics=True)
    loss, _ = supervised_loss(prediction, y, aux)
    loss.backward()
    gradients = {name: (None if p.grad is None else float(p.grad.norm()))
                 for name, p in model.named_parameters()
                 if name.startswith(("rho_head", "pi_head", "beta_head", "layer_geometry"))}
    zero = PaperFaithfulGANR(dataset.x.shape[1], dataset.y.shape[1],
                             dataset.projector, activation, adapter_scale=0).double()
    zero.load_state_dict(model.state_dict())
    with torch.no_grad():
        identity_error = float((zero(x) - zero.backbone(x)).abs().max())
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    active = sum(p.numel() for p in model.parameters()
                 if p.grad is not None and p.grad.abs().sum() > 0)
    return {"system": system, "activation": activation, "dataset_sha256": sha(
                root / "data_store/processed" / system / "dataset.npz"),
            "geometry_sha256": sha(geometry), "source_gate_status": gate,
            "input_partition": "train_first_8", "identity_max_abs_error": identity_error,
            "layer_count": len(model.last_diagnostics),
            "modulation_rms": [float(d["modulation"].square().mean().sqrt().detach())
                               for d in model.last_diagnostics],
            "gradient_norms": gradients, "total_parameters": total,
            "trainable_parameters": trainable, "active_parameters_on_batch": active,
            "prediction_loss": float(loss.detach()),
            "supervision_certified": False, "implementation_verified": False}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    settings = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
                ("nonlinear_heat_fem", "softplus"))
    rows = [inspect(system, root, activation) for system, activation in settings]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps([{"system": row["system"], "identity_error": row["identity_max_abs_error"],
                       "active_parameters": row["active_parameters_on_batch"],
                       "gate": row["source_gate_status"]} for row in rows], indent=2))
    assert all(row["identity_max_abs_error"] < 1e-12 for row in rows)
    assert all(row["active_parameters_on_batch"] > 0 for row in rows)
    assert all(len(row["modulation_rms"]) == 4 and min(row["modulation_rms"]) > 0 for row in rows)
    assert all(all(norm is not None and norm > 0 for norm in row["gradient_norms"].values()) for row in rows)


if __name__ == "__main__":
    main()

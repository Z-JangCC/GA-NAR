from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..data import load_dataset
from ..models import GeometryAdaptiveNonlinearRepresentation


def _model(system):
    b = load_dataset(system)
    meta = json.loads((Path("data_store/geometry") / system / "geometry.json").read_text())
    model = GeometryAdaptiveNonlinearRepresentation(b.x.shape[1], b.y.shape[1],
                                                    np.asarray(meta["projector"]))
    ckpt = torch.load(Path("outputs") / system / "ganar" / "0" / "checkpoint.pt",
                      map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state)
    return b, model.double().eval()


def run(system):
    b, model = _model(system)
    _, _, test_q, _ = b.split_arrays("test")
    x = torch.as_tensor(b.x[b.split["test"]], dtype=torch.float64)
    with torch.no_grad():
        _, _, _, beta = model(x, return_layerwise_aux=True)
        uniform = torch.full_like(beta, 0.25)
        rng = np.random.default_rng(20260922)
        shuffled = beta[torch.as_tensor(rng.permutation(len(beta)), dtype=torch.long)]
        rows = {}
        for name, override in (("learned", None), ("uniform", uniform), ("sample_shuffled", shuffled)):
            pred = model(x, beta_override=override)
            y = torch.as_tensor(b.y[b.split["test"]], dtype=torch.float64)
            rows[name] = {"mse_std": float(torch.mean((pred-y).square()))}
    return rows


def main():
    out = {s: run(s) for s in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")}
    Path("outputs/layerwise_interventions.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

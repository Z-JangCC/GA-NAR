"""Train-center-only check of variance-normalized P/R/U descriptor heads."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.model_v69 import CalibratedGANR
from rebuttal.train_lrkz_fair_controls_v91 import descriptor_heads
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def run(workspace: Path, root: Path, targets: Path, output: Path,
        system: str, activation: str, epochs: int) -> dict:
    protocol = json.loads((root / "configs/lrkz_fair_controls_v91.json").read_text())
    source = json.loads((root / protocol["source_training_data_protocol"]).read_text())
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z, q_mean, q_scale = (data[key] for key in
                                 ("q", "z", "q_mean", "q_scale"))
        train_ids = data["train"].astype(int)
        val_ids = data["val"].astype(int)
        test_ids = data["test"].astype(int)
    with np.load(targets / system / "targets.npz", allow_pickle=False) as bank:
        indices, centers, projectors, rho, pi = (bank[key] for key in
            ("center_indices", "centers", "projectors", "rho", "pi"))
    if (not np.array_equal(q[indices], centers) or
            not np.isin(indices, train_ids).all() or
            np.intersect1d(indices, val_ids).size or
            np.intersect1d(indices, test_ids).size):
        raise ValueError("descriptor pilot uses only train-side centers")
    x = torch.as_tensor(((centers - q_mean) / q_scale).astype(np.float32))
    rows = []
    torch.set_num_threads(4)
    for variant in protocol["variants"]:
        for seed in protocol["seeds"]:
            projector_index = seed + 1 if variant == "projector_random" else 0
            pi_target = (np.full((len(indices), 2), .5)
                         if variant == "allocation_uniform_exact" else pi[projector_index])
            target_pi = torch.as_tensor(pi_target, dtype=torch.float32)
            target_rho = torch.as_tensor(rho, dtype=torch.float32)
            order = np.random.default_rng(
                protocol["geometry_split_seed"] + seed).permutation(len(indices))
            split = int(protocol["geometry_center_train_fraction"] * len(indices))
            train, validation = order[:split], order[split:]
            pi_mean = pi_target[train].mean(axis=0)
            torch.manual_seed(seed)
            model = CalibratedGANR(q.shape[1], z.shape[1],
                                   projectors[projector_index], activation,
                                   adapter_scale=.1, allocation_temperature=1.0)
            with torch.no_grad():
                model.pi_head.weight.zero_()
                model.pi_head.bias.copy_(torch.as_tensor(np.log(pi_mean),
                                                         dtype=torch.float32))
            parameters = [parameter for module in
                          (model.dominant_encoder, model.complement_encoder,
                           model.controller, model.rho_head, model.pi_head)
                          for parameter in module.parameters()]
            optimizer = torch.optim.AdamW(parameters, lr=.001,
                                          weight_decay=1e-5)
            pi_var = float(np.var(pi_target[train, 0]))
            rho_var = float(np.var(rho[train]))
            best_score, best_epoch, best_pi, best_rho = float("inf"), -1, None, None
            for epoch in range(epochs):
                shuffled = np.random.default_rng(seed * 1000003 + epoch).permutation(train)
                model.train()
                for start in range(0, len(shuffled), 64):
                    batch = shuffled[start:start + 64]
                    optimizer.zero_grad(set_to_none=True)
                    rho_hat, pi_hat = descriptor_heads(model, x[batch])
                    rho_loss = ((rho_hat - target_rho[batch]).square().mean() /
                                max(rho_var, 1e-8))
                    pi_loss = ((pi_hat - target_pi[batch]).square().mean() /
                               max(pi_var, 1e-8))
                    (rho_loss + pi_loss).backward()
                    torch.nn.utils.clip_grad_norm_(parameters, 1.)
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    rho_hat, pi_hat = descriptor_heads(model, x[validation])
                    rho_error = float((rho_hat - target_rho[validation]).square().mean())
                    pi_error = float((pi_hat - target_pi[validation]).square().mean())
                    score = (rho_error / max(rho_var, 1e-8) +
                             pi_error / max(pi_var, 1e-8))
                if score < best_score:
                    best_score, best_epoch = score, epoch
                    best_pi, best_rho = pi_error ** .5, rho_error ** .5
            constant_pi = float(np.mean((pi_target[validation, 0] -
                                         pi_target[train, 0].mean()) ** 2) ** .5)
            rows.append({"system": system, "activation": activation,
                         "variant": variant, "seed": seed,
                         "best_epoch": best_epoch,
                         "pi_rmse": best_pi,
                         "pi_constant_rmse": constant_pi,
                         "pi_fit_ratio": best_pi / max(constant_pi, 1e-12),
                         "rho_rmse": best_rho,
                         "pi_train_sd": pi_var ** .5,
                         "rho_train_sd": rho_var ** .5})
    result = {"status": "LRKZ_V98_TRAIN_CENTER_NORMALIZED_DESCRIPTOR_PILOT",
              "system": system, "activation": activation,
              "rows": rows, "epochs": epochs,
              "test_or_supervised_validation_targets_used": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "targets", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--activation", required=True)
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(),
                 args.targets.resolve(), args.out.resolve(),
                 args.system, args.activation, args.epochs)
    print(json.dumps({"status": result["status"],
                      "system": result["system"],
                      "rows": len(result["rows"])}, indent=2))


if __name__ == "__main__":
    main()

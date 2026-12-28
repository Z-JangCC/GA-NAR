"""Train/validation-only learning-rate diagnosis of the Heat DeepONet readout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_heat_readout_v60 import network

RATES = (1e-6, 1e-5, 1e-4, 5e-4)
EPOCHS = 20


def diagnose(output: Path):
    if output.exists():
        raise FileExistsError(output)
    raw, *_ = system_arrays("nonlinear_heat_fem")
    x = torch.as_tensor((raw["q"] - raw["q_mean"]) / raw["q_scale"], dtype=torch.float32)
    y = torch.as_tensor((raw["z"] - raw["z_mean"]) / raw["z_scale"], dtype=torch.float32)
    train_ids, val_ids = raw["train"].astype(int), raw["val"].astype(int)
    torch.set_num_threads(2)
    rows = []
    for seed in (0, 1, 2):
        for rate in RATES:
            net = network("original", seed)
            params = [p for p in net.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=rate, weight_decay=1e-5)

            def score(ids):
                net.eval()
                with torch.no_grad():
                    return float(np.mean([((net(x[part]) - y[part]).square().mean().item())
                                          for part in np.array_split(ids, 4)]))

            baseline_train, baseline_val = score(train_ids), score(val_ids)
            best_val, best_epoch = baseline_val, -1
            final_train = baseline_train
            for epoch in range(EPOCHS):
                order = np.random.default_rng(seed * 1000003 + epoch).permutation(train_ids)
                net.train()
                for start in range(0, len(order), 256):
                    ids = order[start:start + 256]
                    optimizer.zero_grad(set_to_none=True)
                    loss = (net(x[ids]) - y[ids]).square().mean()
                    loss.backward()
                    optimizer.step()
                val = score(val_ids)
                if val < best_val:
                    best_val, best_epoch = val, epoch
                final_train = score(train_ids)
            rows.append({"seed": seed, "learning_rate": rate,
                         "baseline_train_mse": baseline_train,
                         "baseline_val_mse": baseline_val,
                         "final_train_mse": final_train,
                         "best_val_mse": best_val,
                         "best_epoch": best_epoch,
                         "train_improved": final_train < baseline_train,
                         "validation_improved": best_val < baseline_val})
    result = {"status": "GYPJ_V63_HEAT_READOUT_TRAIN_VALIDATION_DIAGNOSTIC",
              "rows": rows, "seeds": 3, "learning_rates": list(RATES),
              "epochs_per_candidate": EPOCHS,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"dataset": sha(system_arrays("nonlinear_heat_fem")[5]),
                                "runner": sha(Path(__file__)),
                                "v60_model": sha(ROOT / "rebuttal/run_gypj_heat_readout_v60.py")}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.out.resolve())
    print(json.dumps({"status": result["status"], "rows": result["rows"]}, indent=2))


if __name__ == "__main__": main()

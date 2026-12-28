"""Check the frozen Heat DeepONet output path and GA-NAR gradients."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.train_gypj_v59 import heat_original, model


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    raw, *_ = system_arrays("nonlinear_heat_fem")
    ids = raw["train"][:8].astype(int)
    x = torch.as_tensor((raw["q"][ids] - raw["q_mean"]) / raw["q_scale"], dtype=torch.float32)
    y = torch.as_tensor((raw["z"][ids] - raw["z_mean"]) / raw["z_scale"], dtype=torch.float32)
    torch.set_num_threads(2)
    rows = []
    for seed in (0, 1, 2):
        original, file = heat_original(seed)
        physical = model("nonlinear_heat_fem", "physical", seed)
        physical.train()
        loss = (physical(x) - y).square().mean()
        loss.backward()
        gate_grad = physical.modulator.gates.grad
        encoder_grad = physical.modulator.dominant_encoder[0].weight.grad
        row = {"seed": seed,
               "branch_last_weight_max_abs": float(original.branch[-1].weight.detach().abs().max()),
               "branch_last_bias_max_abs": float(original.branch[-1].bias.detach().abs().max()),
               "frozen_plugin_gate_grad_max_abs": float(gate_grad.detach().abs().max()),
               "frozen_plugin_encoder_grad_max_abs": float(encoder_grad.detach().abs().max()),
               "original_checkpoint_sha256": sha(file)}
        if any(row[k] != 0 for k in
               ("branch_last_weight_max_abs", "branch_last_bias_max_abs",
                "frozen_plugin_gate_grad_max_abs", "frozen_plugin_encoder_grad_max_abs")):
            raise ValueError(f"Heat zero-readout diagnosis differs: seed {seed}")
        rows.append(row)
    result = {"status": "PASS_GYPJ_HEAT_FROZEN_READOUT_DISCONNECTS_GANR",
              "rows": rows, "seeds": 3,
              "source_hashes": {"auditor": sha(Path(__file__)),
                                "dataset": sha(system_arrays("nonlinear_heat_fem")[5]),
                                "v59_runner": sha(ROOT / "rebuttal/train_gypj_v59.py")}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"], "seeds": result["seeds"]}, indent=2))


if __name__ == "__main__": main()

"""Fresh controlled-implicit confirmation for active matched descriptor heads."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_reproducibility.src.nonlinear_geometry.systems import ControlledImplicitSystem
from ganar_lw_independent.confirm_controlled_local_stress import exact_descriptors
from ganar_lw_independent.controlled_local_stress import SYSTEM_KWARGS, _sample_operating_sweep
from ganar_lw_independent.local_physics_attribution import ExactLocalAnchorAdapter
from ganar_lw_independent.models.baselines import MatchedActivation


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root: Path, out: Path, seed: int, count: int):
    data_path = root / "dataset.npz"
    data = np.load(data_path, allow_pickle=False)
    system = ControlledImplicitSystem(**SYSTEM_KWARGS)
    q = _sample_operating_sweep(system, count, seed)
    z, _ = system.solve(q)
    rho_exact, _pi_exact = exact_descriptors(system, q, data, 0.05)
    train_center_ids = np.arange(len(data["qgeo"])) % 4 != 0
    threshold = float(np.quantile(data["rho"][train_center_ids], .25))
    low_mask = rho_exact <= threshold
    y = (z-data["zmean"])/data["zscale"]
    x = torch.as_tensor(q, dtype=torch.float64)
    rows = []
    for model_seed in (0, 1, 2):
        anchor_path = root / "anchors/128" / str(model_seed) / "checkpoint.pt"
        for variant in ("physical", "prediction_only", "shuffled"):
            folder = (root / "runs/lrkz_gain_norm_v2/128/scale_0.6/aux_1" /
                      variant / str(model_seed))
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["variant"] != variant or metrics["seed"] != model_seed or
                    metrics["labels"] != 128 or metrics["epochs"] != 300 or
                    metrics["adapter"] != "full_geometry" or
                    metrics["aux_loss_mode"] != "variance_normalized" or
                    not metrics["learnable_layer_gain"] or
                    metrics["trainable_parameters"] != 70859 or
                    "test_mse" in metrics):
                raise ValueError(f"unlocked model: {folder}")
            anchor = MatchedActivation(8, 8, "relu")
            anchor.load_state_dict(torch.load(anchor_path, map_location="cpu",
                                              weights_only=True))
            model = ExactLocalAnchorAdapter(anchor, data["projector"], scale=.6,
                                            learnable_layer_gain=True).double().eval()
            model.load_state_dict(torch.load(folder / "checkpoint.pt",
                                             map_location="cpu", weights_only=True),
                                  strict=True)
            model.zero_grad(set_to_none=True)
            xval = torch.as_tensor(data["qval"][:32], dtype=torch.float64)
            yval = torch.as_tensor((data["zval"][:32]-data["zmean"])/
                                   data["zscale"], dtype=torch.float64)
            (model(xval)-yval).square().mean().backward()
            head_gradients = {
                name: float(getattr(model, name).weight.grad.norm())
                for name in ("rho_head", "pi_head")
            }
            if variant == "prediction_only" and not all(
                    np.isfinite(value) and value > 0 for value in head_gradients.values()):
                raise ValueError("prediction-only descriptor head is inactive")
            model.zero_grad(set_to_none=True)
            with torch.no_grad():
                pred = model(x).numpy()
                rho_hat = model.last["rho"].numpy()
                pi_hat = model.last["pi"].numpy()
            residual = system.residual(pred*data["zscale"]+data["zmean"],q)
            rows.append({"variant":variant,"seed":model_seed,
                         "full_mse":float(np.mean((pred-y)**2)),
                         "low_response_mse":float(np.mean((pred[low_mask]-y[low_mask])**2)),
                         "full_equation_residual_rms":float(np.mean(residual**2)**.5),
                         "rho_output_sd":float(rho_hat.std()),
                         "pi_dominant_output_sd":float(pi_hat[:,0].std()),
                         "prediction_loss_head_gradient_l2":head_gradients,
                         "checkpoint_sha256":sha(folder / "checkpoint.pt"),
                         "anchor_sha256":sha(anchor_path)})
    paired=[]
    for model_seed in (0,1,2):
        a=next(row for row in rows if row["variant"]=="physical" and row["seed"]==model_seed)
        b=next(row for row in rows if row["variant"]=="prediction_only" and row["seed"]==model_seed)
        if a["anchor_sha256"] != b["anchor_sha256"]:
            raise ValueError("paired anchor mismatch")
        paired.append(a["full_mse"]-b["full_mse"])
    shuffled_delta=[]
    for model_seed in (0,1,2):
        physical=next(row for row in rows if row["variant"]=="physical" and row["seed"]==model_seed)
        shuffled=next(row for row in rows if row["variant"]=="shuffled" and row["seed"]==model_seed)
        shuffled_delta.append(physical["full_mse"]-shuffled["full_mse"])
    result={"protocol":"LRKZ_IMPLICIT_MATCHED_SUPERVISION_V2",
            "fresh_input_seed":seed,"fresh_input_count":count,
            "low_response_threshold":threshold,
            "low_response_count":int(low_mask.sum()),
            "rows":rows,"paired_full_mse_delta":paired,
            "physical_mse_seed_wins":int(np.sum(np.asarray(paired)<0)),
            "paired_full_mse_delta_vs_shuffled":shuffled_delta,
            "physical_mse_seed_wins_vs_shuffled":int(np.sum(np.asarray(shuffled_delta)<0)),
            "sources":{"training_data":sha(data_path),
                       "evaluator":sha(Path(__file__))}}
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/"fresh_inputs.npz",q=q,z=z,rho_exact=rho_exact,
                        low_response_mask=low_mask)
    result["sources"]["fresh_inputs"]=sha(out/"fresh_inputs.npz")
    (out/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--fresh-seed",type=int,required=True)
    parser.add_argument("--count",type=int,default=1000)
    args=parser.parse_args()
    result=run(args.root.resolve(),args.out.resolve(),args.fresh_seed,args.count)
    print(json.dumps({"wins":result["physical_mse_seed_wins"],
                      "paired_delta":result["paired_full_mse_delta"]},indent=2))


if __name__=="__main__":main()

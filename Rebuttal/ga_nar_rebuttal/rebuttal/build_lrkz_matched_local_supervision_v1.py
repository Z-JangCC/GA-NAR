"""Audit matched physical-target versus prediction-only local supervision."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.local_physics_attribution import (
    ExactLocalAnchorAdapter, load_assets,
)


SYSTEMS = ("kuramoto64", "ieee118_acpf", "nonlinear_heat_fem")
VARIANTS = ("physical", "prediction_only")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    array = np.asarray(values, dtype=float)
    return {"mean": float(array.mean()), "sd": float(array.std(ddof=1)),
            "by_seed": array.tolist()}


def ieee_head_diagnostics(path: Path, seed: int):
    data, _raw, _xg, _rho, _pi, projector, _train, _val, anchor, _checkpoint, _bank = load_assets(
        "ieee118_acpf", "relu", seed)
    model = ExactLocalAnchorAdapter(anchor, projector).float().eval()
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    x = torch.as_tensor(data.x[data.validation_outer[:32]], dtype=torch.float32)
    y = torch.as_tensor(data.y[data.validation_outer[:32]], dtype=torch.float32)
    model.zero_grad(set_to_none=True)
    (model(x)-y).square().mean().backward()
    gradients = {name: float(getattr(model, name).weight.grad.norm().detach())
                 for name in ("rho_head", "pi_head")}
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model(torch.as_tensor(data.x[data.test], dtype=torch.float32))
        outputs = {"rho": float(model.last["rho"].std(unbiased=False)),
                   "pi_dominant": float(model.last["pi"][:, 0].std(unbiased=False))}
    return gradients, outputs


def build(root: Path, out: Path):
    newer = root / "Rebuttal/ga_nar_rebuttal/rebuttal_runs/LRKZ_MATCHED_LOCAL_SUPERVISION_V1"
    earlier = root / "ganar_lw_exact_local_attribution"
    result = {"status": "PASS_MATCHED_LOCAL_SUPERVISION_V1",
              "protocol": "matched-local-supervision-200-epoch-v1",
              "systems": {}, "scope": "revised active four-gate anchor adapter"}
    lines = ["# LrKz: Matched Local-Descriptor Supervision", "",
             "Both arms share identical solution-state labels, a seed-matched frozen predictor, a training-derived physical projector, the same two-subspace encoder, rho/pi/beta heads, four active modulation gates, optimization steps, and original-distribution test inputs. Only the physical arm receives training-side rho/pi descriptor targets. At inference both arms predict rho/pi from input; beta is learned only through prediction loss in both arms. These results concern the revised active adapter, not a paper-faithful replay of the originally submitted implementation.",
             "", "| System | Physical-target test MSE, mean +/- SD | Prediction-only test MSE, mean +/- SD | Paired MSE delta (physical - prediction-only) | MSE seed wins | Physical / prediction-only residual RMS |",
             "|---|---:|---:|---:|---:|---:|"]
    for system in SYSTEMS:
        seeds = tuple(range(6)) if system == "kuramoto64" else (0, 1, 2)
        folder = earlier if system == "ieee118_acpf" else newer
        source_hash = sha(root / "data_store/processed" / system / "dataset.npz")
        rows = {}
        states = {}
        for variant in VARIANTS:
            rows[variant] = []
            states[variant] = []
            for seed in seeds:
                run = folder / system / "relu" / variant / str(seed)
                row = json.loads((run / "metrics.json").read_text())
                if (row["system"] != system or row["activation"] != "relu" or
                        row["variant"] != variant or row["seed"] != seed or
                        row["epochs"] != 200 or row.get("aux_weight", 1.0) != 1.0 or
                        "test_mse" not in row or
                        row["source_sha256"]["bank"] != sha(
                            root / "Rebuttal/ga_nar_rebuttal/rebuttal_runs/LRKZ_EXACT_TRACE_TARGETS_V97" /
                            system / "targets.npz")):
                    raise ValueError(f"incomplete or mismatched run: {run}")
                checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu",
                                        weights_only=True)
                if checkpoint["row"]["test_mse"] != row["test_mse"]:
                    raise ValueError(f"checkpoint/metrics mismatch: {run}")
                rows[variant].append(row)
                states[variant].append(checkpoint["state_dict"])
        diagnostics = {}
        projector_hashes = set()
        for seed in seeds:
            a, b = rows["physical"][seed], rows["prediction_only"][seed]
            sa, sb = states["physical"][seed], states["prediction_only"][seed]
            anchor_path = root / "ganar_lw_independent/results" / system / "pm_relu" / str(seed) / "checkpoint.pt"
            if not anchor_path.exists():
                anchor_path = (root / "ganar_lw_independent/results" / system /
                               "physical_local/pm_relu" / str(seed) / "checkpoint.pt")
            anchor_checkpoint = torch.load(anchor_path, map_location="cpu", weights_only=True)
            if (anchor_checkpoint.get("model") != "pm_relu" or
                    any("rho_head" in key or "pi_head" in key
                        for key in anchor_checkpoint["state_dict"]) or
                    a["source_sha256"]["anchor"] != sha(anchor_path)):
                raise ValueError(f"anchor is not a shared prediction-only source: {system}/{seed}")
            if (a["projector_sha256"] != b["projector_sha256"] or
                    a["source_sha256"] != b["source_sha256"] or
                    a["trainable_parameters"] != b["trainable_parameters"] or
                    set(sa) != set(sb) or any(sa[key].shape != sb[key].shape for key in sa) or
                    any(not torch.equal(sa[key], sb[key]) for key in sa if key.startswith("anchor."))):
                raise ValueError(f"paired architecture/source/anchor mismatch: {system}/{seed}")
            projector_hashes.add(a["projector_sha256"])
            if system == "ieee118_acpf":
                path = earlier / system / "relu" / "prediction_only" / str(seed) / "checkpoint.pt"
                gradients, outputs = ieee_head_diagnostics(path, seed)
            else:
                gradients = b["prediction_loss_head_gradient_l2"]
                outputs = b["test_output_sd"]
            if (not all(np.isfinite(value) and value > 0 for value in gradients.values()) or
                    not all(np.isfinite(value) and value > 0 for value in outputs.values())):
                raise ValueError(f"inactive prediction-only head: {system}/{seed}")
            diagnostics[str(seed)] = {"prediction_loss_head_gradient_l2": gradients,
                                      "test_output_sd": outputs}
        if len(projector_hashes) != 1:
            raise ValueError(f"training projector varies across seeds: {system}")
        p = rows["physical"]
        c = rows["prediction_only"]
        mse_p, mse_c = stats([row["test_mse"] for row in p]), stats([row["test_mse"] for row in c])
        residual_p = stats([row["test_residual_natural"] for row in p])
        residual_c = stats([row["test_residual_natural"] for row in c])
        delta = stats([a-b for a, b in zip(mse_p["by_seed"], mse_c["by_seed"])])
        wins = sum(value < 0 for value in delta["by_seed"])
        result["systems"][system] = {
            "seeds": list(seeds),
            "solution_dataset_sha256": source_hash,
            "physical_test_mse": mse_p, "prediction_only_test_mse": mse_c,
            "paired_mse_delta": delta, "mse_seed_wins": wins,
            "physical_residual_rms": residual_p,
            "prediction_only_residual_rms": residual_c,
            "prediction_only_head_diagnostics": diagnostics,
            "checkpoint_sources": [row["source_sha256"] for row in p],
        }
        lines.append(f"| {system} | {mse_p['mean']:.6e} +/- {mse_p['sd']:.2e} | "
                     f"{mse_c['mean']:.6e} +/- {mse_c['sd']:.2e} | "
                     f"{delta['mean']:+.6e} | {wins}/{len(seeds)} | "
                     f"{residual_p['mean']:.6e} / {residual_c['mean']:.6e} |")
    validation = {}
    lines += ["", "## Kuramoto Validation-Only Weight Check", "",
              "Auxiliary weights 10 and 100 were checked on the original validation split, without test evaluation. Both improved held-out rho recovery relative to weight 1 but worsened prediction validation MSE for seeds 0-2. These candidates were not promoted to test results.",
              "", "| Auxiliary weight | Validation MSE by seed | Held-out rho RMSE by seed |",
              "|---:|---:|---:|"]
    for weight in (1, 10, 100):
        if weight == 1:
            paths = [newer / "kuramoto64/relu/physical" / str(seed) / "metrics.json"
                     for seed in (0, 1, 2)]
        else:
            paths = [root / "Rebuttal/ga_nar_rebuttal/rebuttal_runs" /
                     f"LRKZ_LOCAL_SUPERVISION_VALIDATION_AUX_{weight}" /
                     "kuramoto64/relu/physical" / str(seed) / "metrics.json"
                     for seed in (0, 1, 2)]
        rows = [json.loads(path.read_text()) for path in paths]
        if weight != 1 and any("test_mse" in row for row in rows):
            raise ValueError("validation candidate was evaluated on test split")
        validation[str(weight)] = {
            "validation_mse": [row["val_mse"] for row in rows],
            "heldout_rho_rmse": [row["rho_rmse_heldout"] for row in rows],
        }
        lines.append(f"| {weight} | " + ", ".join(f"{row['val_mse']:.6g}" for row in rows) +
                     " | " + ", ".join(f"{row['rho_rmse_heldout']:.4g}" for row in rows) + " |")
    result["kuramoto_validation_aux_weight"] = validation
    lines += ["", "Prediction-only rho and pi heads have nonzero gradients from solution prediction loss and nonconstant outputs on held-out test inputs in every seed. The six Kuramoto seeds and three seeds on each other system give descriptive paired evidence only. Residual RMS is a secondary endpoint, with system-specific equation scales.",
              "", "The prior physical-versus-physical-mean experiment asks whether sample variation improves over a constant physical controller. It is a distinct comparison and cannot substitute for the matched prediction-only test above. The implicit low-response stress test is likewise a separate synthetic regime."]
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.out.resolve())
    print(result["protocol"], list(result["systems"]))


if __name__ == "__main__":
    main()

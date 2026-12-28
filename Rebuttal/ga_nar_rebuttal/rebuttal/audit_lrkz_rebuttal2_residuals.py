"""Trace the four Rebuttal2 rows to their paired physical residuals."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
from ganar_lw_independent.physics_torch_kuramoto import KuramotoTorchResidual
from ganar_lw_independent.physics_torch_powerflow import PowerFlowTorchResidual


EXPECTED_MSE = {
    "IEEE-118": (4.68250e-06, 3.77565e-06),
    "Kuramoto-64": (2.35050e-04, 2.27533e-04),
    "Heat FEM": (2.37818e-06, 2.36088e-06),
    "Controlled implicit system": (1.81080e-03, 1.70073e-03),
}

ORIGINAL = {
    "IEEE-118": ("lrkz_ieee_low_label_fresh_v4/ieee118_acpf",
                 "lrkz_ieee_low_label_fresh_v4.json"),
    "Kuramoto-64": ("lrkz_kuramoto_smooth_fresh_v4/kuramoto64",
                     "lrkz_kuramoto_smooth_fresh_v4.json"),
    "Heat FEM": ("lrkz_matched_supervision_fresh_v3/nonlinear_heat_fem",
                 "lrkz_matched_supervision_fresh_v3.json"),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "by_seed": values.tolist()}


def verify_expected_mse(system: str, prediction_only: dict, physical: dict):
    expected = EXPECTED_MSE[system]
    actual = (prediction_only["mean"], physical["mean"])
    if not np.allclose(actual, expected, rtol=3e-6, atol=1e-12):
        raise ValueError(f"MSE row does not match Rebuttal2: {system}: {actual}")


def pair_rows(rows: list[dict], seeds: tuple[int, ...], metric: str):
    arms = {}
    for variant in ("prediction_only", "physical"):
        values = [next(row[metric] for row in rows
                       if row["seed"] == seed and row["variant"] == variant)
                  for seed in seeds]
        arms[variant] = stats(values)
    return arms


def original_systems(root: Path):
    base = root / "Rebuttal/ga_nar_rebuttal"
    output = {}
    residual_classes = {"ieee118_acpf": PowerFlowTorchResidual,
                        "kuramoto64": KuramotoTorchResidual,
                        "nonlinear_heat_fem": HeatFEMTorchResidual}
    for system, (relative, config_name) in ORIGINAL.items():
        folder = base / "outputs" / relative
        config_path = base / "configs" / config_name
        result_path = folder / "results.json"
        vector_path = folder / "vectors.npz"
        result = json.loads(result_path.read_text())
        config = json.loads(config_path.read_text())
        if (result["sources"]["config"] != sha(config_path) or
                result["sources"]["vectors"] != sha(vector_path)):
            raise ValueError(f"source hash mismatch: {system}")
        seeds = tuple(config["systems"][result["system"]]["model_seeds"])
        if seeds != (0, 1, 2) or len(result["rows"]) != 6:
            raise ValueError(f"paired seed set mismatch: {system}")
        mse = pair_rows(result["rows"], seeds, "mse")
        verify_expected_mse(system, **mse)
        with np.load(vector_path, allow_pickle=False) as vectors, np.load(
                root / "data_store/processed" / result["system"] / "dataset.npz",
                allow_pickle=False) as data:
            q = torch.as_tensor(vectors["q"], dtype=torch.float64)
            residual_fn = residual_classes[result["system"]](data["z_mean"],
                                                                data["z_scale"])
            for row in result["rows"]:
                prediction = torch.as_tensor(
                    vectors[f"prediction_{row['variant']}_{row['seed']}"],
                    dtype=torch.float64)
                sum_of_squares = 0.0
                components = 0
                with torch.no_grad():
                    for start in range(0, len(q), 16):
                        residual = residual_fn(prediction[start:start+16],
                                               q[start:start+16])
                        sum_of_squares += float(residual.square().sum())
                        components += residual.numel()
                replay = (sum_of_squares / components) ** 0.5
                if not np.isclose(replay, row["equation_residual_rms"],
                                  rtol=1e-7, atol=1e-10):
                    raise ValueError(f"raw-equation residual replay failed: "
                                     f"{system}/{row['variant']}/{row['seed']}")
        residual = pair_rows(result["rows"], seeds, "equation_residual_rms")
        output[system] = {"mse": mse, "residual": residual,
                          "residual_reduction_pct": 100 * (
                              1 - residual["physical"]["mean"] /
                              residual["prediction_only"]["mean"]),
                          "residual_seed_wins": sum(
                              p < c for p, c in zip(
                                  residual["physical"]["by_seed"],
                                  residual["prediction_only"]["by_seed"])),
                          "sources": {"config": sha(config_path),
                                      "results": sha(result_path),
                                      "vectors": sha(vector_path)}}
    return output


def controlled_implicit(root: Path):
    base = root / "Rebuttal/ga_nar_rebuttal/outputs/lrkz_implicit_matched_v2"
    records = []
    for name in ("fresh_2119_three_arm", "fresh_2120_three_arm"):
        folder = base / name
        result_path = folder / "results.json"
        vector_path = folder / "fresh_inputs.npz"
        result = json.loads(result_path.read_text())
        if result["sources"]["fresh_inputs"] != sha(vector_path):
            raise ValueError(f"implicit vector hash mismatch: {name}")
        if len(result["rows"]) != 9 or result["fresh_input_count"] != 1000:
            raise ValueError(f"implicit bank incomplete: {name}")
        records.append((name, result, result_path, vector_path))
    arms = {variant: {"mse": [], "residual": []}
            for variant in ("prediction_only", "physical")}
    for seed in (0, 1, 2):
        for variant in arms:
            matched = [next(row for row in result["rows"]
                            if row["seed"] == seed and row["variant"] == variant)
                       for _, result, _, _ in records]
            if len({row["checkpoint_sha256"] for row in matched}) != 1:
                raise ValueError(f"implicit checkpoints changed across banks: {variant}/{seed}")
            arms[variant]["mse"].append(np.mean([row["full_mse"] for row in matched]))
            # Equal-size banks: pool raw squared-equation residuals before RMS.
            arms[variant]["residual"].append(np.sqrt(np.mean([
                row["full_equation_residual_rms"] ** 2 for row in matched])))
        pair = [next(row for row in result["rows"]
                     if row["seed"] == seed and row["variant"] == variant)
                for _, result, _, _ in records
                for variant in ("prediction_only", "physical")]
        if len({row["anchor_sha256"] for row in pair}) != 1:
            raise ValueError(f"implicit paired anchor mismatch: {seed}")
    mse = {variant: stats(values["mse"]) for variant, values in arms.items()}
    verify_expected_mse("Controlled implicit system", **mse)
    residual = {variant: stats(values["residual"]) for variant, values in arms.items()}
    return {"mse": mse, "residual": residual,
            "residual_reduction_pct": 100 * (
                1 - residual["physical"]["mean"] /
                residual["prediction_only"]["mean"]),
            "residual_seed_wins": sum(
                p < c for p, c in zip(residual["physical"]["by_seed"],
                                      residual["prediction_only"]["by_seed"])),
            "aggregation": "equal-size-bank squared residuals pooled within each model seed",
            "sources": {name: {"results": sha(result_path), "vectors": sha(vector_path)}
                        for name, _, result_path, vector_path in records}}


def audit(root: Path, out: Path):
    systems = original_systems(root)
    systems["Controlled implicit system"] = controlled_implicit(root)
    report = {"protocol": "LRKZ_REBUTTAL2_PHYSICAL_RESIDUAL_AUDIT",
              "status": "PASS_MATCHED_REBUTTAL2_MSE_AND_RESIDUAL_SOURCES",
              "residual_definition": "RMS of raw governing-equation components on inverse-standardized predictions",
              "systems": systems}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve(), args.out.resolve())
    print(result["status"], list(result["systems"]))


if __name__ == "__main__":
    main()

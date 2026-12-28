"""Compare G and L after giving both the same analytic linear-response blend."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _path in (_ROOT, _ROOT / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.ablation import GenericAblation
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.audit_abok_polish_plan import sha


def run(root: Path, workspace: Path, output: Path) -> dict:
    root, workspace, output = (path.resolve() for path in (root, workspace, output))
    torch.set_num_threads(1)
    ds = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
          "kuramoto64/dataset.npz")
    gp = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
          "kuramoto64/geometry.json")
    with np.load(ds, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    projector = np.asarray(json.loads(gp.read_text())["projector"])
    system = make_system("kuramoto64")
    laplacian = np.diag(system.A.sum(1)) - system.A
    inverse = np.linalg.inv(laplacian[:63, :63])
    alpha_grid = (0.0, 0.25, 0.5, 0.75, 1.0)
    rows = []
    for seed in (0, 1, 2):
        for name, variant in (("G", "legacy_n"), ("L", "capacity_warm_nplus")):
            folder = (root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/"
                      "kuramoto64" / variant / str(seed))
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if metrics["checkpoint_sha256"] != sha(checkpoint):
                raise ValueError(f"Source model changed: {name}/{seed}")
            if name == "G":
                model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                       gamma_init=-8.0, anchor_features=False)
            else:
                model = GenericAblation(63, 63, np.eye(63), "relu",
                                        mode="capacity", correction_width=1887)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()

            def evaluate(split, alphas):
                ids = raw[split].astype(int)
                x = ((raw["q"][ids] - raw["q_mean"]) /
                     raw["q_scale"]).astype(np.float32)
                with torch.no_grad():
                    pred_std = np.concatenate([
                        model(torch.as_tensor(x[i:i + 256], dtype=torch.float64)).numpy()
                        for i in range(0, len(x), 256)])
                pred = pred_std * raw["z_scale"] + raw["z_mean"]
                linear = raw["q"][ids] @ inverse.T
                out = []
                for alpha in alphas:
                    state = (1 - alpha) * pred + alpha * linear
                    mse = float(np.mean(((state - raw["z"][ids]) /
                                         raw["z_scale"]) ** 2))
                    residual = statistics.mean(float(np.linalg.norm(
                        system.residual(s, q)) / math.sqrt(63))
                        for s, q in zip(state, raw["q"][ids]))
                    out.append({"alpha": alpha, "mse": mse, "residual": residual})
                return out

            validation = evaluate("val", alpha_grid)
            original_val_mse = validation[0]["mse"]
            eligible = [r for r in validation if r["mse"] <= 1.1 * original_val_mse]
            selected = min(eligible, key=lambda r: (r["residual"], r["mse"]))
            original, chosen = evaluate("test", (0.0, selected["alpha"]))
            if (not np.isclose(original["mse"], metrics["standardized_test_mse"],
                               rtol=1e-8, atol=1e-12) or
                    not np.isclose(original["residual"], metrics["physical_residual_mean"],
                                   rtol=1e-8, atol=1e-12)):
                raise ValueError(f"Original {name} test replay differs: {seed}")
            rows.append({"seed": seed, "arm": name,
                         "selected_alpha": selected["alpha"],
                         "val_mse": selected["mse"],
                         "val_residual": selected["residual"],
                         "test_mse": chosen["mse"],
                         "test_residual": chosen["residual"],
                         "checkpoint_sha256": sha(checkpoint)})
    paired = []
    for seed in (0, 1, 2):
        g = next(row for row in rows if row["seed"] == seed and row["arm"] == "G")
        l = next(row for row in rows if row["seed"] == seed and row["arm"] == "L")
        paired.append({"seed": seed, "g_alpha": g["selected_alpha"],
                       "l_alpha": l["selected_alpha"],
                       "g_mse": g["test_mse"], "l_mse": l["test_mse"],
                       "g_residual": g["test_residual"],
                       "l_residual": l["test_residual"],
                       "mse_gain_pct": 100 * (l["test_mse"] - g["test_mse"]) /
                                       l["test_mse"],
                       "residual_gain_pct": 100 * (l["test_residual"] -
                                                    g["test_residual"]) /
                                             l["test_residual"]})
    result = {"status": "PASS_SHARED_LINEAR_RESPONSE_BOTH_ARMS_SENSITIVITY",
              "rows": rows, "pairs": paired,
              "mse_gain_pct_mean": statistics.mean(p["mse_gain_pct"] for p in paired),
              "residual_gain_pct_mean": statistics.mean(
                  p["residual_gain_pct"] for p in paired),
              "test_used_for_selection": False,
              "eligible_for_original_q3_table": False,
              "source_sha256": {"dataset": sha(ds), "geometry": sha(gp),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = run(a.root, a.workspace, a.out)
    print(json.dumps({"status": r["status"], "pairs": r["pairs"],
                      "residual_gain_pct_mean": r["residual_gain_pct_mean"]},
                     indent=2))


if __name__ == "__main__":
    main()

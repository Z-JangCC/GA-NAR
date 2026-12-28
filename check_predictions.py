"""Check the paired predictors against the stored standardized test vectors."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "GA_NAR_LW_LATEST_REPRO_RELEASE"
sys.path.insert(0, str(SOURCE))
from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.run_one import build_model


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    runs = ROOT / "Rebuttal/ga_nar_rebuttal/rebuttal_runs/E01"
    count = 0
    for system in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"):
        data = load_independent_dataset(system, SOURCE)
        inputs = torch.as_tensor(data.x[data.test], dtype=torch.float64)
        for path in sorted((runs / system).glob("*/*/*/metrics.json")):
            row = json.loads(path.read_text())
            name = ("pm_" if row["variant"] == "legacy_baseline" else "ganar_") + row["activation"]
            folder = SOURCE / "ganar_lw_independent/results" / system / name / str(row["seed"])
            model = build_model(name, data, anchor_features=False)
            if name.startswith("ganar_"):
                model.anchor_only = True
            model.load_state_dict(torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)["state_dict"])
            pred = model.double().eval()(inputs).numpy()
            with np.load(path.with_name("predictions_test.npz")) as saved:
                np.testing.assert_array_equal(saved["test_index"], data.test)
                np.testing.assert_allclose(pred, saved["prediction_std"], atol=1e-9, rtol=1e-8)
            target = json.loads((folder / "metrics.json").read_text())["mse_std"]
            np.testing.assert_allclose(np.mean((pred - data.y[data.test])**2), target, rtol=1e-8)
            count += 1
    if count != 108:
        raise ValueError(f"Expected 108 runs, found {count}")
    print("Verified all 108 paired predictions and standardized MSE values.")


if __name__ == "__main__":
    main()

"""Replay the geometry-supervised common-backbone comparison in Table 7."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

base = Path(__file__).resolve().parent / "representation"
sys.path.insert(0, str(base / "src"))
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.data import DatasetBundle
from nonlinear_geometry.experiments import ExperimentRunner
from nonlinear_geometry.metrics import batched_predict, overall_errors
from nonlinear_geometry.models import ModelSpec, build_model
from nonlinear_geometry.training import Standardizer


def main(device):
    runner = ExperimentRunner.__new__(ExperimentRunner)
    runner.profile = get_profile("modular")
    torch.set_float32_matmul_precision("high")
    bundles = {}
    errors = []
    with (base / "results/modular/runs.csv").open() as stream:
        for row in csv.DictReader(stream):
            system = row["system"]
            if system == "ac_power" or row["variant"] != "geom":
                continue
            if system not in bundles:
                key = runner._bundle_key(system, {}, False)
                bundles[system] = DatasetBundle.load(base / "data/modular" / key)
            data = bundles[system]
            path = base / "results/modular/checkpoints" / (row["job_id"] + ".pt")
            state = torch.load(path, map_location="cpu", weights_only=False)
            spec = ModelSpec(**state["metadata"]["model_spec"])
            model = build_model(spec, data.x_test.shape[1], data.y_test.shape[1])
            model.load_state_dict(state["state_dict"])
            scaler = Standardizer.from_dict(state["target_standardizer"])
            pred = batched_predict(model.to(device), data.x_test, scaler, device=device)
            score = overall_errors(data.y_test, pred, scaler.scale).nrmse
            errors.append(abs(score - float(row["nrmse"])))
    if len(errors) != 75 or not np.all(np.array(errors) < 1e-6):
        raise ValueError(f"Check modular data and checkpoints: {len(errors)} rows, max error {max(errors, default=None)}")
    print(f"75 modular runs, maximum absolute NRMSE difference {max(errors):.3g}")


if __name__ == "__main__":
    main(sys.argv[1])

"""Compare train-center-only allocation predictors before another GANR run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from rebuttal.run_lrkz_equal_search_v65 import source_paths


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((prediction - target) ** 2) ** .5)


def candidates(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[dict, object]:
    folds = KFold(n_splits=3, shuffle=True, random_state=seed)
    distance = pairwise_distances(x, metric="sqeuclidean")
    positive = distance[distance > 0]
    base_gamma = 1 / float(np.median(positive))
    grid = [("ridge", alpha, None) for alpha in (.01, 1., 100.)]
    grid += [("rbf", alpha, base_gamma * factor)
             for alpha in (1e-4, .01, 1.) for factor in (.25, 1., 4.)]
    rows = []
    for kind, alpha, gamma in grid:
        errors = []
        for train_ids, val_ids in folds.split(x):
            model = (Ridge(alpha=alpha) if kind == "ridge" else
                     KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma))
            model.fit(x[train_ids], y[train_ids])
            errors.append(rmse(model.predict(x[val_ids]), y[val_ids]))
        rows.append({"kind": kind, "alpha": alpha, "gamma": gamma,
                     "cv_rmse": float(np.mean(errors))})
    best = min(rows, key=lambda item: item["cv_rmse"])
    model = (Ridge(alpha=best["alpha"]) if best["kind"] == "ridge" else
             KernelRidge(alpha=best["alpha"], kernel="rbf", gamma=best["gamma"]))
    model.fit(x, y)
    return best, model


def audit(workspace: Path, root: Path, output: Path,
          target_root: Path | None = None,
          systems: list[str] | None = None) -> dict:
    protocol = json.loads((root / "configs/lrkz_fair_controls_v91.json").read_text())
    source = json.loads((root / protocol["source_training_data_protocol"]).read_text())
    rows = []
    for system in (systems or protocol["systems"]):
        if system not in protocol["systems"]:
            raise ValueError(f"unknown system: {system}")
        dataset_path, target_path, _ = source_paths(workspace, root, source, system)
        if target_root is not None:
            target_path = target_root / system / "targets.npz"
        with np.load(dataset_path, allow_pickle=False) as data:
            q, q_mean, q_scale = (data[key] for key in ("q", "q_mean", "q_scale"))
        with np.load(target_path, allow_pickle=False) as bank:
            indices, centers, pi, projectors = (bank[key] for key in
                                               ("center_indices", "centers", "pi", "projectors"))
        if not np.array_equal(q[indices], centers):
            raise ValueError(f"train center source mismatch: {system}")
        x = (centers - q_mean) / q_scale
        for variant, projector_index in (("physics_true", 0),
                                         ("projector_random", 1)):
            target = pi[projector_index, :, :1]
            projector = projectors[projector_index]
            for seed in protocol["seeds"]:
                order = np.random.default_rng(
                    protocol["geometry_split_seed"] + seed).permutation(len(indices))
                split = int(protocol["geometry_center_train_fraction"] * len(indices))
                train_ids, val_ids = order[:split], order[split:]
                constant = np.full_like(target[val_ids], target[train_ids].mean())
                baseline = rmse(constant, target[val_ids])
                for features, values in (("full_input", x),
                                         ("projected_input", x @ projector.T)):
                    scaler = StandardScaler().fit(values[train_ids])
                    train = scaler.transform(values[train_ids])
                    val = scaler.transform(values[val_ids])
                    best, model = candidates(train, target[train_ids], seed)
                    rows.append({"system": system, "variant": variant,
                                 "seed": seed, "features": features,
                                 "constant_rmse": baseline,
                                 "predictor_rmse": rmse(model.predict(val), target[val_ids]),
                                 "selected_by_inner_cv": best,
                                 "center_count": len(indices),
                                 "geometry_train_count": len(train_ids),
                                 "geometry_validation_count": len(val_ids)})
    result = {"status": "LRKZ_V94_TRAIN_CENTER_ONLY_DESCRIPTOR_PREDICTABILITY_AUDIT",
              "rows": rows, "test_targets_or_inputs_used": False,
              "target_root": str(target_root) if target_root is not None else None,
              "candidate_selection": "threefold inner training-center CV",
              "evaluation": "disjoint train-center geometry validation"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--systems", nargs="+")
    args = parser.parse_args()
    result = audit(args.workspace.resolve(), args.root.resolve(), args.out.resolve(),
                   args.targets.resolve() if args.targets else None, args.systems)
    print(json.dumps({"status": result["status"], "rows": len(result["rows"])},
                     indent=2))


if __name__ == "__main__":
    main()

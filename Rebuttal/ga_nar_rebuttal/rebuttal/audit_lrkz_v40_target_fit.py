"""Post hoc train-center fit of physical and quantile-random pi targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path) -> dict:
    new_verification_path = root / "audits/lrkz_ieee_quantile_v40_training_verification.json"
    reference_verification_path = root / "audits/lrkz_ieee_modulation_v36_training_verification.json"
    target_verification_path = root / "audits/lrkz_ieee_quantile_targets_v40_verification.json"
    new_verified, reference_verified, targets_verified = (json.loads(path.read_text()) for path in
        (new_verification_path, reference_verification_path, target_verification_path))
    if (new_verified["status"] != "PASS_LRKZ_V40_18_QUANTILE_RANDOM_ACTIVE_CHECKPOINTS" or
            reference_verified["status"] != "PASS_LRKZ_V36_54_ACTIVE_IEEE_SCALE_POINT_ONE_CHECKPOINTS" or
            targets_verified["status"] != "PASS_LRKZ_V40_TRAIN_ONLY_QUANTILE_RANDOM_TARGETS" or
            new_verified["models"] != 18 or reference_verified["jobs"] != 54):
        raise ValueError("V40/V36 frozen model and target verifications required")
    source_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"
    quantile_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/targets.npz"
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, output_dim = data["q_mean"], data["q_scale"], data["z"].shape[1]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q = data["q"]
    with np.load(source_path, allow_pickle=False) as source:
        centers, indices, physical_target, physical_projector = (
            source["centers"], source["center_indices"],
            source["pi"][0], source["projectors"][0])
    with np.load(quantile_path, allow_pickle=False) as matched:
        quantile_target, random_projectors = matched["pi_matched"], matched["projectors"]
        if (not np.array_equal(indices, matched["center_indices"]) or
                not np.array_equal(centers, matched["centers"])):
            raise ValueError("V40 and V36 train centers differ")
    if (not np.isin(indices, train).all() or np.intersect1d(indices, val).size or
            np.intersect1d(indices, test).size or not np.array_equal(centers, q[indices])):
        raise ValueError("target-fit audit centers are not train-only")
    x = torch.from_numpy(((centers - q_mean) / q_scale).astype(np.float32)).double()
    torch.set_num_threads(4)
    rows = []
    for activation in ACTIVATIONS:
        for seed in (0, 1, 2):
            for label, target, projector, folder in (
                ("physical", physical_target, physical_projector,
                 root / "rebuttal_runs/LRKZ_IEEE_MODULATION_TRAIN_V36" / activation /
                 "physics_true" / str(seed)),
                ("quantile_random", quantile_target[seed], random_projectors[seed],
                 root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TRAIN_V40" / activation / str(seed)),
            ):
                checkpoint_path = folder / "checkpoint.pt"
                metrics = json.loads((folder / "metrics.json").read_text())
                if metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path):
                    raise ValueError(f"target-fit checkpoint changed: {folder}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim, projector, activation,
                                          adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    _, aux = model(x, return_aux=True)
                pred = aux["pi"].numpy()[:, 0]
                truth = target[:, 0]
                target_sd = float(truth.std(ddof=1))
                fit_ratio = math.sqrt(float(np.mean((pred - truth) ** 2))) / target_sd
                rows.append({"activation": activation, "seed": seed, "arm": label,
                             "target_pi_dominant_sd": target_sd,
                             "predicted_pi_dominant_sd": float(pred.std(ddof=1)),
                             "pi_rmse_over_constant": fit_ratio,
                             "checkpoint_sha256": sha(checkpoint_path)})
    if len(rows) != 36:
        raise ValueError("V40 target-fit model coverage incomplete")
    lookup = {(row["activation"], row["seed"], row["arm"]): row for row in rows}
    physical_fit_wins = 0
    for activation in ACTIVATIONS:
        for seed in (0, 1, 2):
            physical = lookup[(activation, seed, "physical")]
            quantile = lookup[(activation, seed, "quantile_random")]
            if abs(physical["target_pi_dominant_sd"] - quantile["target_pi_dominant_sd"]) > 1e-12:
                raise ValueError("V40 train target marginals are not variance matched")
            physical_fit_wins += physical["pi_rmse_over_constant"] < quantile["pi_rmse_over_constant"]
    summary = {}
    for arm in ("physical", "quantile_random"):
        part = [row for row in rows if row["arm"] == arm]
        summary[arm] = {"models": len(part),
                        "target_pi_sd_mean": statistics.mean(row["target_pi_dominant_sd"] for row in part),
                        "predicted_pi_sd_mean": statistics.mean(row["predicted_pi_dominant_sd"] for row in part),
                        "pi_rmse_over_constant_mean": statistics.mean(row["pi_rmse_over_constant"] for row in part)}
    return {"status": "LRKZ_V40_POSTHOC_TRAIN_CENTER_PI_FIT_AUDIT",
            "models": len(rows), "paired_models": 18,
            "physical_fit_seed_wins": physical_fit_wins,
            "summary": summary, "rows": rows,
            "train_centers_only": True, "posthoc_not_preregistered": True,
            "external_holdout_or_test_used": False,
            "source_hashes": {"new_training_verification": sha(new_verification_path),
                              "reference_training_verification": sha(reference_verification_path),
                              "target_verification": sha(target_verification_path),
                              "source_targets": sha(source_path), "quantile_targets": sha(quantile_path),
                              "dataset": sha(dataset_path), "code": sha(Path(__file__))},
            "interpretation": "Equal train-target pi marginal does not guarantee equal learned pi output variation. This train-center audit describes learnability, not external endpoint superiority or a submitted Appendix J gate pass."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "physical_fit_seed_wins": result["physical_fit_seed_wins"],
                      "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()

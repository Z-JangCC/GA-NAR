"""Generate and evaluate a fresh real IEEE holdout for V14 vs DeepONet."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_e06_deeponet_h7 import sha
from rebuttal.run_e06_v10_discrete_deeponet import DiscreteDeepONet


CONFIG = "configs/gypj_v15_v14_operator_holdout_v1.json"


def row_hashes(rows: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in rows}


def paths(root: Path, config: dict) -> dict[str, Path]:
    result = {"config": root / CONFIG, "dataset": root / config["source_dataset"],
              "v14_manifest": root / "configs/gypj_v14_revised_candidate_locked_v1.json",
              "v14_verification": root / "audits/gypj_v14_candidate_verification_v1.json",
              "v14_targets": root / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.npz",
              "v15_code": Path(__file__), "model_code": root / "rebuttal/model.py"}
    for i, rel in enumerate(config["previous_holdouts"]): result[f"previous_{i}"] = root / rel
    for i, rel in enumerate(config["extra_label_pools"]): result[f"pool_{i}"] = root / rel
    for seed in (0, 1, 2):
        result[f"v14_checkpoint_{seed}"] = root / "rebuttal_runs/E06_GYPJ_V14_REVISED_CANDIDATE_V1" / str(seed) / "checkpoint.pt"
        result[f"deeponet_checkpoint_{seed}"] = root / "rebuttal_runs/E06_V10_IEEE_DISCRETE_DEEPONET_V1" / str(seed) / "checkpoint.pt"
    return result


def validate_config(config: dict) -> None:
    if (config["protocol_id"] != "GYPJ_V15_V14_REVISED_OPERATOR_REAL_IEEE_HOLDOUT" or
            config["count"] != 2000 or config["solver_workers"] != 8 or
            config["test_used_for_training_or_selection"]):
        raise ValueError("V15 holdout protocol changed")


def prepare(root: Path, manifest_path: Path) -> dict:
    config = json.loads((root / CONFIG).read_text()); validate_config(config)
    if manifest_path.exists(): raise FileExistsError(manifest_path)
    source = paths(root, config)
    v14 = json.loads(source["v14_verification"].read_text())
    if v14["status"] != "PASS_GYPJ_V14_VALIDATION_AND_TARGET_REPLAY_HOLDOUT_UNREAD":
        raise ValueError("V14 validation verification is incomplete")
    manifest = {"status": "GYPJ_V15_PRELOCKED_V14_OPERATOR_HOLDOUT",
                "protocol_id": config["protocol_id"], "sampler_seed": config["sampler_seed"],
                "count": config["count"], "solver_workers": config["solver_workers"],
                "source_hashes": {key: sha(path) for key, path in source.items()},
                "test_used_for_training_or_selection": False,
                "holdout_used_for_training_or_selection": False,
                "geometry_gate_certified": False,
                "claim_boundary": config["claim_boundary"]}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def lock(root: Path):
    config = json.loads((root / CONFIG).read_text()); validate_config(config)
    manifest_path = root / "configs/gypj_v15_v14_operator_holdout_locked_v1.json"
    manifest = json.loads(manifest_path.read_text())
    source = paths(root, config)
    if (manifest["status"] != "GYPJ_V15_PRELOCKED_V14_OPERATOR_HOLDOUT" or
            any(manifest["source_hashes"][key] != sha(path) for key, path in source.items())):
        raise ValueError("V15 manifest/source hash changed")
    return config, manifest, source, manifest_path


def generate(root: Path) -> dict:
    config, manifest, source, manifest_path = lock(root)
    output = root / config["output"]
    if output.exists(): raise FileExistsError(output)
    system = make_system("ieee118_acpf")
    rng = np.random.default_rng(config["sampler_seed"])
    scale = rng.uniform(.85, 1.15, (config["count"], 1))
    eps = rng.uniform(-.05, .05, (config["count"], system.parameter_dimension))
    q = scale * (1 + eps)
    keys = row_hashes(q)
    if len(keys) != len(q): raise ValueError("V15 duplicate inputs")
    with np.load(source["dataset"], allow_pickle=False) as data:
        existing = data["q"]
        splits = {name: data[name].astype(int) for name in ("train", "val", "test")}
        removed, fixed = data["removed_output_indices"].astype(int), data["fixed_output_values"]
    overlaps = {name: len(keys & row_hashes(existing[idx])) for name, idx in splits.items()}
    for key in ("previous_0", "previous_1", "pool_0", "pool_1"):
        with np.load(source[key], allow_pickle=False) as data: overlaps[key] = len(keys & row_hashes(data["q"]))
    if any(overlaps.values()): raise ValueError(f"V15 input overlap: {overlaps}")
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk, [("ieee118_acpf", part) for part in np.array_split(q, config["solver_workers"])])))
    wall = time.perf_counter() - started
    physical = np.asarray([np.linalg.norm(system.residual(state, param)) / math.sqrt(system.state_dimension) for state, param in zip(z, q)])
    if z.shape != (2000, 181) or physical.max() > config["physical_label_residual_max"]:
        raise ValueError("V15 physical labels failed")
    output.mkdir(parents=True)
    labels = output / "labels.npz"; np.savez_compressed(labels, q=q, z=z)
    report = {"status": "GYPJ_V15_LABELS_FROZEN_NOT_EVALUATED", "count": len(q),
              "unique_inputs": len(keys), "overlaps": overlaps, "label_wall_sec": wall,
              "max_physical_label_residual": float(physical.max()),
              "model_evaluation_started": False, "test_used_for_training_or_selection": False,
              "source_hashes": {"manifest": sha(manifest_path), "labels": sha(labels), "code": sha(Path(__file__))}}
    (output / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate(root: Path) -> dict:
    config, manifest, source, manifest_path = lock(root)
    output = root / config["output"]
    labels_path, quality_path = output / "labels.npz", output / "label_quality.json"
    quality = json.loads(quality_path.read_text())
    if quality["status"] != "GYPJ_V15_LABELS_FROZEN_NOT_EVALUATED" or quality["model_evaluation_started"] or any(quality["overlaps"].values()):
        raise ValueError("V15 labels are not quality-verified")
    with np.load(source["dataset"], allow_pickle=False) as data:
        q_mean, q_scale, z_mean, z_scale = data["q_mean"], data["q_scale"], data["z_mean"], data["z_scale"]
        retained, removed, fixed = data["retained_output_indices"].astype(int), data["removed_output_indices"].astype(int), data["fixed_output_values"]
    with np.load(source["v14_targets"], allow_pickle=False) as targets: projector = targets["projector"]
    with np.load(labels_path, allow_pickle=False) as labels: q, z = labels["q"], labels["z"]
    target = (z[:, retained] - z_mean) / z_scale; x = (q - q_mean) / q_scale
    system = make_system("ieee118_acpf"); rows = []
    for seed in (0, 1, 2):
        v14_payload = torch.load(source[f"v14_checkpoint_{seed}"], map_location="cpu", weights_only=True)
        v14 = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01); v14.load_state_dict(v14_payload["state_dict"]); v14.double().eval()
        dn_manifest = json.loads((root / "configs/e06_v10_discrete_deeponet_locked_v1.json").read_text())
        dn = DiscreteDeepONet(dn_manifest["architecture"]["width"], dn_manifest["architecture"]["rank"])
        dn.load_state_dict(torch.load(source[f"deeponet_checkpoint_{seed}"], map_location="cpu", weights_only=True)["state_dict"]); dn.double().eval()
        for method, model in (("v14_revised_ganar", v14), ("discrete_deeponet", dn)):
            with torch.no_grad(): prediction = np.concatenate([model(torch.as_tensor(part, dtype=torch.float64)).numpy() for part in np.array_split(x, math.ceil(len(x) / 256))])
            full = np.empty((len(q), 181)); full[:, retained] = prediction * z_scale + z_mean; full[:, removed] = fixed
            residual = np.asarray([np.linalg.norm(system.residual(state, param)) / math.sqrt(system.state_dimension) for state, param in zip(full, q)])
            folder = output / method / str(seed); folder.mkdir(parents=True)
            vectors = folder / "predictions.npz"; np.savez_compressed(vectors, prediction_std=prediction, physical_prediction=full, residual_per_sample=residual)
            rows.append({"method": method, "seed": seed, "mse_std": float(np.mean((prediction - target) ** 2)), "physical_residual_mean": float(residual.mean()), "physical_residual_sample_sd": float(np.std(residual, ddof=1)), "vectors_sha256": sha(vectors)})
    summaries = {}
    for method in ("v14_revised_ganar", "discrete_deeponet"):
        group = [r for r in rows if r["method"] == method]
        summaries[method] = {"mse_mean": statistics.mean(r["mse_std"] for r in group), "mse_sample_sd": statistics.stdev(r["mse_std"] for r in group), "residual_mean": statistics.mean(r["physical_residual_mean"] for r in group), "residual_sample_sd": statistics.stdev(r["physical_residual_mean"] for r in group)}
    report = {"status": "GYPJ_V15_V14_REVISED_VS_DEEPONET_HOLDOUT_EVALUATED", "holdout_count": len(q), "rows": rows, "summaries": summaries, "test_used_for_training_or_selection": False, "geometry_gate_certified": False, "paper_faithful_result": False, "source_hashes": {"manifest": sha(manifest_path), "labels": sha(labels_path), "quality": sha(quality_path), "v14_verification": sha(source["v14_verification"]), "code": sha(Path(__file__))}, "claim_boundary": config["claim_boundary"]}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n"); return report


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, required=True); parser.add_argument("action", choices=("prepare", "generate", "evaluate")); args = parser.parse_args(); root = args.root.resolve()
    fn = {"prepare": lambda: prepare(root, root / "configs/gypj_v15_v14_operator_holdout_locked_v1.json"), "generate": lambda: generate(root), "evaluate": lambda: evaluate(root)}[args.action]
    print(json.dumps(fn(), indent=2))


if __name__ == "__main__": main()

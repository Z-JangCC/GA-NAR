"""Verify exact PM-Softplus warm mapping into the active layer-wise backbone."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.baselines import MatchedActivation
from rebuttal.model import PaperFaithfulGANR


SYSTEM = "nonlinear_heat_fem"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_backbone(model: PaperFaithfulGANR, pm: MatchedActivation) -> None:
    """Map the equal-width residual PM computation into the GANR backbone."""
    with torch.no_grad():
        model.backbone.stem.load_state_dict(pm.stem.state_dict(), strict=True)
        for block, norm, pm_block in zip(model.backbone.blocks, pm.norms, pm.blocks,
                                         strict=True):
            block.norm.load_state_dict(norm.state_dict(), strict=True)
            block.gate.load_state_dict(pm_block[0].state_dict(), strict=True)
            block.output.load_state_dict(pm_block[2].state_dict(), strict=True)
        model.backbone.output.load_state_dict(pm.output.state_dict(), strict=True)


def audit(workspace: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    workspace, output = workspace.resolve(), output.resolve()
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    dataset_path = release / "data_store/processed" / SYSTEM / "dataset.npz"
    target_path = root / "rebuttal_runs/ABOK_Q2_HEAT_MAINSTYLE_TARGETS_V1" / SYSTEM / "101/targets.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q = data["q"]
        x = ((q - data["q_mean"]) / data["q_scale"]).astype(np.float64)
        train, val = data["train"].astype(int), data["val"].astype(int)
    with np.load(target_path, allow_pickle=False) as targets:
        projector = targets["projector"]
    indices = np.r_[train[:256], val[:256]]
    xb = torch.as_tensor(x[indices], dtype=torch.float64)
    rows = []
    for seed in (0, 1, 2):
        warm_path = (release / "ganar_lw_independent/results" / SYSTEM /
                     "pm_softplus" / str(seed) / "checkpoint.pt")
        pm = MatchedActivation(x.shape[1], 529, "softplus", ff_width=256)
        state = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
        pm.load_state_dict(state, strict=True)
        torch.manual_seed(20261109 + seed)
        model = PaperFaithfulGANR(x.shape[1], 529, projector, "softplus",
                                  adapter_scale=0.0)
        copy_backbone(model, pm)
        pm.double().eval(); model.double().eval()
        with torch.no_grad():
            expected = pm(xb)
            actual = model(xb)
        absolute = float(torch.max(torch.abs(actual - expected)))
        relative = float(torch.max(torch.abs(actual - expected) /
                                   torch.clamp(torch.abs(expected), min=1e-12)))
        if absolute > 1e-12:
            raise ValueError(f"Warm backbone is not identical: seed {seed}: {absolute}")
        rows.append({"seed": seed, "train_count": 256, "validation_count": 256,
                     "max_absolute_error": absolute,
                     "max_relative_error": relative,
                     "warm_checkpoint_sha256": sha(warm_path)})
    report = {"status": "PASS_THREE_SEED_HEAT_WARM_BACKBONE_IDENTITY",
              "system": SYSTEM, "activation": "softplus",
              "adapter_scale": 0.0, "train_validation_only": True,
              "test_used": False, "rows": rows,
              "source_sha256": {"dataset": sha(dataset_path),
                                "target_bank": sha(target_path),
                                "model_code": sha(root / "rebuttal/model.py"),
                                "code": sha(Path(__file__))},
              "claim_boundary": "Structural identity check only; no prediction gain or Appendix J gate certification."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.workspace, args.out)
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()

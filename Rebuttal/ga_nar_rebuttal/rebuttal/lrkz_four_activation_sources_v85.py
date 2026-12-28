"""Resolve and verify the 360 frozen four-activation P/R/U checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

from rebuttal.generate_lrkz_common_grid_v80 import source_family
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


COHORT_ROOTS = {
    "v70": "rebuttal_runs/LRKZ_CALIBRATED_FULL_TRAIN_V70",
    "v79": "rebuttal_runs/LRKZ_COMMON_ACTIVATION_TRAIN_V79",
    "v74": "rebuttal_runs/LRKZ_CROSS_SYSTEM_TRAIN_V74",
    "v76": "rebuttal_runs/LRKZ_NEW_DOMAINS_TRAIN_V76",
    "v84": "rebuttal_runs/LRKZ_RELU_SWIGLU_TRAIN_V84",
}


def model_sources(root: Path, config: dict):
    common = json.loads((root / config["source_v80_protocol"]).read_text())
    v70 = json.loads((root / common["source_v70_protocol"]).read_text())
    v79 = json.loads((root / common["source_v79_protocol"]).read_text())
    v84 = json.loads((root / config["source_v84_protocol"]).read_text())
    missing_v84 = {**v84["missing_original_settings"],
                   **v84["missing_extension_settings"]}
    for system in config["systems"]:
        family = source_family(common, system)
        for activation in config["activations"]:
            if activation in missing_v84.get(system, ()):
                cohort = "v84"
            elif family == "original":
                if activation in v70["systems"][system]:
                    cohort = "v70"
                elif activation in v79["systems"][system]:
                    cohort = "v79"
                else:
                    raise ValueError(f"V85 original activation missing: {system}/{activation}")
            else:
                if activation not in ("gelu", "softplus"):
                    raise ValueError(f"V85 extension activation missing: {system}/{activation}")
                cohort = "v74" if family == "v74" else "v76"
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = (root / COHORT_ROOTS[cohort] / system / activation /
                              variant / str(seed))
                    yield system, activation, variant, seed, cohort, folder


def frozen_models(root: Path, config: dict) -> list[dict]:
    expected = {
        "source_v70_training_audit": ("PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS", 63),
        "source_v79_training_audit": ("PASS_LRKZ_V79_27_MATCHED_COMMON_ACTIVATION_CHECKPOINTS", 27),
        "source_v74_training_audit": ("PASS_LRKZ_V74_72_MATCHED_CROSS_SYSTEM_CHECKPOINTS", 72),
        "source_v76_training_audit": ("PASS_LRKZ_V76_54_MATCHED_NEW_DOMAIN_CHECKPOINTS", 54),
        "source_v84_training_audit": ("PASS_LRKZ_V84_144_MATCHED_RELU_SWIGLU_CHECKPOINTS", 144),
    }
    for key, (status, count) in expected.items():
        audit = json.loads((root / config[key]).read_text())
        if audit["status"] != status or audit["models"] != count:
            raise ValueError(f"V85 source audit incomplete: {key}")
    rows = []
    for system, activation, variant, seed, cohort, folder in model_sources(root, config):
        metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
        metric = json.loads(metric_path.read_text())
        if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                metric["test_or_holdout_used_for_training_or_selection"]):
            raise ValueError(f"V85 model source changed: {folder}")
        rows.append({"system": system, "activation": activation,
                     "variant": variant, "seed": seed, "cohort": cohort,
                     "parameters": metric["trainable_parameters"],
                     "epochs": metric["epochs_completed"],
                     "checkpoint_sha256": sha(checkpoint_path),
                     "metrics_sha256": sha(metric_path)})
    if (len(rows) != config["model_count"] or
            len({(r["system"], r["activation"], r["variant"], r["seed"])
                 for r in rows}) != config["model_count"]):
        raise ValueError("V85 360-model matrix incomplete")
    for system in config["systems"]:
        for activation in config["activations"]:
            part = [row for row in rows if row["system"] == system and
                    row["activation"] == activation]
            if (len(part) != 9 or
                    len({row["parameters"] for row in part}) != 1 or
                    len({row["epochs"] for row in part}) != 1):
                raise ValueError(f"V85 unequal capacity/budget: {system}/{activation}")
    return rows

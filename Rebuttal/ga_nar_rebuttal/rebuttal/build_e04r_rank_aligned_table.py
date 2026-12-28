"""Pair unequal-rank projector overlap with E04-R MSE and residual evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import statistics
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
SEEDS = (101, 202, 303)
FIELDS = ("system", "bank_seed", "rank", "train_seed_count", "mse_mean",
          "mse_sample_sd", "residual_mean", "residual_sample_sd",
          "mean_min_rank_overlap", "min_min_rank_overlap",
          "mean_chance_adjusted_overlap", "max_pair_rank_gap")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build(root: Path, csv_path: Path, audit_path: Path) -> dict:
    root, csv_path, audit_path = root.resolve(), csv_path.resolve(), audit_path.resolve()
    old_path = root / "audits/e04_response_overlap.json"
    model_path = root / "audits/e04r_exploratory_verification.json"
    old = json.loads(old_path.read_text())
    model = json.loads(model_path.read_text())
    if (old["status"] != "E04_R_RESPONSE_OVERLAP_DIAGNOSTIC_COMPLETE_NOT_MODEL_STABILITY" or
            model["status"] != "PASS_27_EXPLORATORY_E04_R_MSE_NOT_PAPER_CLAIM" or
            model["jobs"] != 27 or not model["physical_residual_result"] or
            model["paper_faithful_result"]):
        raise ValueError("E04-R source audits are incomplete")
    geometry_root = root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP"
    model_by_bank = {(row["system"], row["bank_seed"]): row for row in model["by_bank"]}
    old_pairs = {(system, row["seed_a"], row["seed_b"]): row
                 for system, values in old["systems"].items()
                 for row in values["pairwise"]}
    pair_rows, bank_rows, bank_hashes = [], [], {}
    for system in SYSTEMS:
        banks = []
        for seed in SEEDS:
            bank_dir = geometry_root / system / str(seed)
            bank_path = bank_dir / "response_bank.npz"
            manifest_path = bank_dir / "response_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            if manifest["response_bank_sha256"] != sha(bank_path):
                raise ValueError(f"E04-R bank changed: {system}/{seed}")
            with np.load(bank_path, allow_pickle=False) as saved:
                scores, valid, directions = saved["scores"], saved["valid"], saved["directions"]
            if not valid.all() or not np.isfinite(scores).all():
                raise ValueError(f"E04-R bank is invalid: {system}/{seed}")
            selected = scores[:, 0]
            moment = np.einsum("nk,nki,nkj->ij", selected, directions, directions) / len(selected)
            projected, _, _ = project_response_operator(moment)
            projector, rank, _ = extract_dominant_response_subspace(projected)
            expected_rank = model_by_bank[(system, seed)]["rank"]
            if rank != expected_rank:
                raise ValueError(f"E04-R projector rank differs from model audit: {system}/{seed}")
            banks.append({"seed": seed, "rank": rank, "projector": projector,
                          "dimension": directions.shape[-1]})
            bank_hashes[f"{system}/{seed}"] = sha(bank_path)
        for left, right in itertools.combinations(banks, 2):
            if left["dimension"] != right["dimension"]:
                raise ValueError("E04-R projectors use different input dimensions")
            rank_a, rank_b, dimension = left["rank"], right["rank"], left["dimension"]
            if not 1 <= min(rank_a, rank_b) <= max(rank_a, rank_b) < dimension:
                raise ValueError("E04-R projector rank is not a proper subspace")
            trace = float(np.trace(left["projector"] @ right["projector"]))
            old_trace = old_pairs[(system, left["seed"], right["seed"])]["projector_trace_overlap"]
            if not np.isclose(trace, old_trace, rtol=0, atol=1e-10):
                raise ValueError("E04-R raw projector trace differs from prior audit")
            aligned = trace / min(rank_a, rank_b)
            chance = max(rank_a, rank_b) / dimension
            if not -1e-10 <= aligned <= 1 + 1e-10:
                raise ValueError("E04-R aligned overlap falls outside [0,1]")
            pair_rows.append({"system": system, "seed_a": left["seed"],
                              "seed_b": right["seed"], "rank_a": rank_a,
                              "rank_b": rank_b, "rank_gap": abs(rank_a - rank_b),
                              "input_dimension": dimension,
                              "projector_trace": trace,
                              "min_rank_overlap": aligned,
                              "random_subspace_expected_overlap": chance,
                              "chance_adjusted_overlap": (aligned - chance) / (1 - chance)})
        for bank in banks:
            seed = bank["seed"]
            paired = [row for row in pair_rows if row["system"] == system and
                      seed in (row["seed_a"], row["seed_b"])]
            model_row = model_by_bank[(system, seed)]
            if len(paired) != 2 or model_row["train_seed_count"] != 3:
                raise ValueError(f"E04-R bank pairing is incomplete: {system}/{seed}")
            bank_rows.append({"system": system, "bank_seed": seed,
                              "rank": bank["rank"], "train_seed_count": 3,
                              "mse_mean": model_row["mse_mean"],
                              "mse_sample_sd": model_row["mse_sample_sd"],
                              "residual_mean": model_row["prediction_residual_mean"],
                              "residual_sample_sd": model_row["prediction_residual_sample_sd"],
                              "mean_min_rank_overlap": statistics.mean(row["min_rank_overlap"] for row in paired),
                              "min_min_rank_overlap": min(row["min_rank_overlap"] for row in paired),
                              "mean_chance_adjusted_overlap": statistics.mean(
                                  row["chance_adjusted_overlap"] for row in paired),
                              "max_pair_rank_gap": max(row["rank_gap"] for row in paired)})
    if len(pair_rows) != 9 or len(bank_rows) != 9:
        raise ValueError("E04-R rank-aligned matrix is incomplete")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(bank_rows)
    report = {"status": "E04_R_RANK_ALIGNED_OVERLAP_AND_DUAL_METRIC_EXPLORATORY",
              "bank_rows": len(bank_rows), "pair_rows": len(pair_rows),
              "alignment_rule": "tr(P_A P_B) / min(rank_A, rank_B)",
              "alignment_interpretation": "Fraction of the smaller selected subspace covered by the larger; equals ordinary normalized overlap when ranks match.",
              "random_subspace_expectation": "max(rank_A, rank_B) / input_dimension",
              "chance_adjustment_rule": "(min_rank_overlap - random_subspace_expectation) / (1 - random_subspace_expectation)",
              "alignment_rule_selected_after_rank_observation": True,
              "rank_consistent_across_banks": False,
              "test_used_for_alignment_rule": False,
              "paper_faithful_result": False,
              "model_level_mse_and_residual_present": True,
              "bank_rows_data": bank_rows, "pairwise": pair_rows,
              "bank_response_sha256": bank_hashes,
              "source_hashes": {"response_overlap": sha(old_path),
                                "model_dual_metrics": sha(model_path),
                                "bank_table_csv": sha(csv_path),
                                "code": sha(Path(__file__))},
              "scope": "Post hoc descriptive rank alignment of train-only response-bank projectors, paired with existing bank/seed MSE and physical residual. No stability threshold, preregistered overlap gate, or paper-faithful GA-NAR claim is inferred."}
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root, args.csv, args.out)
    print(json.dumps({"status": report["status"],
                      "bank_rows": report["bank_rows"],
                      "pair_rows": report["pair_rows"],
                      "alignment_rule": report["alignment_rule"]}, indent=2))


if __name__ == "__main__":
    main()

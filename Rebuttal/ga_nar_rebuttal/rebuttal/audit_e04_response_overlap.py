"""Compare exploratory E04-R response-bank projectors and intensity summaries."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
BANK_SEEDS = (101, 202, 303)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    summary = json.loads((root / "response_summary.json").read_text())
    if summary["status"] != "RESPONSE_BANK_PREP_ONLY_GATE_FAILED_NOT_MODEL_RESULT":
        raise ValueError("response bank summary is not exploratory")
    rows = []
    by_system = {}
    for system in SYSTEMS:
        banks = []
        for seed in BANK_SEEDS:
            bank_dir = root / system / str(seed)
            meta = json.loads((bank_dir / "response_manifest.json").read_text())
            with np.load(bank_dir / "response_bank.npz", allow_pickle=False) as data:
                scores, valid, directions = data["scores"], data["valid"], data["directions"]
            if (meta["response_bank_sha256"] != sha(bank_dir / "response_bank.npz") or
                    not valid.all() or not np.isfinite(scores).all()):
                raise ValueError(f"response bank changed: {system}/{seed}")
            selected = scores[:, 0]
            moment = np.einsum("nk,nki,nkj->ij", selected, directions, directions) / len(selected)
            projected, eigenvalues, _ = project_response_operator(moment)
            projector, rank, _ = extract_dominant_response_subspace(projected)
            banks.append({"seed": seed, "projector": projector,
                          "rank": rank, "eigenvalues": eigenvalues,
                          "mean_score": float(np.mean(selected)),
                          "bank_sha256": meta["response_bank_sha256"]})
            rows.append({"system": system, "bank_seed": seed, "rank": rank,
                         "mean_response_score": float(np.mean(selected)),
                         "eigengap": float((eigenvalues[rank - 1] - eigenvalues[rank]) /
                                            (eigenvalues[0] + 100 * np.finfo(float).eps))
                         if rank < len(eigenvalues) else 0.0,
                         "response_bank_sha256": meta["response_bank_sha256"]})
        rank_consistent = len({bank["rank"] for bank in banks}) == 1
        pair_rows = []
        for left, right in itertools.combinations(banks, 2):
            trace_overlap = float(np.trace(left["projector"] @ right["projector"]))
            # The usual normalized projector overlap is only comparable when
            # both banks select the same subspace rank. Keep the raw trace for
            # diagnosis when rank selection itself is unstable.
            overlap = (trace_overlap / left["rank"] if rank_consistent else None)
            pair_rows.append({"system": system, "seed_a": left["seed"],
                              "seed_b": right["seed"], "projector_overlap": overlap,
                              "projector_trace_overlap": trace_overlap,
                              "mean_score_relative_difference": abs(left["mean_score"] - right["mean_score"]) /
                              (0.5 * (left["mean_score"] + right["mean_score"]) + 1e-30)})
        by_system[system] = {"rank": banks[0]["rank"],
                             "ranks": [bank["rank"] for bank in banks],
                             "rank_consistent": rank_consistent, "pairwise": pair_rows,
                             "min_projector_overlap": (min(item["projector_overlap"] for item in pair_rows)
                                                        if rank_consistent else None),
                             "max_mean_score_relative_difference": max(
                                 item["mean_score_relative_difference"] for item in pair_rows)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".csv").write_text("system,bank_seed,rank,mean_response_score,eigengap,response_bank_sha256\n" +
        "\n".join(",".join(str(row[key]) for key in rows[0]) for row in rows) + "\n")
    report = {"status": "E04_R_RESPONSE_OVERLAP_DIAGNOSTIC_COMPLETE_NOT_MODEL_STABILITY",
              "selected_scale": 0.02, "systems": by_system,
              "bank_rows": len(rows), "model_training_started": False,
              "model_level_mse_result": False, "model_level_residual_result": False,
              "rank_consistency": all(item["rank_consistent"] for item in by_system.values()),
              "response_summary_sha256": sha(root / "response_summary.json"),
              "rows_csv_sha256": sha(output.with_suffix(".csv")),
              "scope": "Projector overlaps and response-score consistency across three train-only banks per system. No neural training, test targets, MSE or physical residual comparison."}
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.out)
    print(json.dumps({"status": report["status"], "bank_rows": report["bank_rows"],
                      "systems": {s: {"rank": v["rank"],
                                      "min_projector_overlap": v["min_projector_overlap"],
                                      "max_mean_score_relative_difference": v["max_mean_score_relative_difference"]}
                                  for s, v in report["systems"].items()}}, indent=2))


if __name__ == "__main__":
    main()

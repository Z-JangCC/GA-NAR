"""Independently verify the direction, Hutchinson, and allocation pilots."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import diagnostics as direction_diagnostics
from rebuttal.run_e04j_hutch_budget_pilot import diagnostics as hutch_diagnostics
from rebuttal.run_e04j_allocation_hutch_pilot import metrics as allocation_metrics


COHORTS = {
    "direction_256": ("E04J_IEEE_DIRECTION_BUDGET_PILOT_V1", "run_e04j_direction_budget_pilot.py"),
    "direction_1024": ("E04J_IEEE_DIRECTION_BUDGET_PILOT_V2", "run_e04j_direction_budget_v2.py"),
    "hutch_256": ("E04J_IEEE_HUTCH_BUDGET_PILOT_V1", "run_e04j_hutch_budget_pilot.py"),
    "allocation_hutch_256": ("E04J_IEEE_ALLOCATION_HUTCH_PILOT_V1", "run_e04j_allocation_hutch_pilot.py"),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def same_rows(actual: list[dict], saved: list[dict]) -> bool:
    if len(actual) != len(saved):
        return False
    for left, right in zip(actual, saved):
        if set(left) != set(right):
            return False
        for key, value in left.items():
            expected = right[key]
            if isinstance(value, float):
                if not np.isclose(value, expected, rtol=1e-10, atol=1e-10):
                    return False
            elif value != expected:
                return False
    return True


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        train = data["train"].astype(int)
    with np.load(root / "data_store/geometry/ieee118_acpf_v3_4096/score_bank.npz",
                 allow_pickle=False) as source:
        center_states = source["states"][:1024]
        hutch_base = source["hutchinson"][:1024]
    system = make_system("ieee118_acpf")
    summaries = {}
    spot_checks = []
    for label, (folder_name, source_file) in COHORTS.items():
        folder = root / "rebuttal_runs" / folder_name
        summary_path, bank_path = folder / "summary.json", folder / "response_bank.npz"
        summary = json.loads(summary_path.read_text())
        if (summary["source_hashes"]["response_bank"] != sha(bank_path) or
                summary["source_hashes"]["code"] != sha(
                    root / "rebuttal" / source_file) or
                summary["test_data_used"] or summary["full_appendix_j_certified"]):
            raise ValueError(f"E04-J pilot source hash or claim boundary changed: {folder}")
        with np.load(bank_path, allow_pickle=False) as bank:
            center_indices = bank["center_indices"].astype(int)
            centers = bank["centers"]
            raw = bank["raw_scores"] if "raw_scores" in bank.files else bank["raw_allocation"]
            valid = bank["valid"]
            directions = bank["directions"]
            hutch = bank["hutchinson"] if "hutchinson" in bank.files else hutch_base[:len(centers)]
        if (not np.isin(center_indices, train).all() or
                not np.isfinite(raw).all() or not valid.all()):
            raise ValueError(f"E04-J pilot has non-train or invalid responses: {folder}")
        if label.startswith("direction"):
            actual = direction_diagnostics(raw.mean(axis=-1), directions, valid,
                                           summary["direction_budgets"])
            index = 8
            new_hutch = hutch_base[0]
            expected = raw[0, index]
        elif label == "hutch_256":
            actual = hutch_diagnostics(raw, directions, valid,
                                       summary["hutchinson_budgets"])
            index = 0
            new_hutch = hutch[0, 8:]
            expected = raw[0, index, 8:]
        else:
            meta = json.loads((root / "data_store/geometry/ieee118_acpf_v2/geometry.json").read_text())
            actual = allocation_metrics(raw, summary["rank"], directions.shape[-1],
                                        float(np.trace(np.asarray(meta["moment"]))),
                                        summary["hutchinson_budgets"])
            index = 0
            new_hutch = hutch[0, 8:]
            expected = raw[0, index, 8:]
        if not same_rows(actual, summary["rows"]):
            raise ValueError(f"E04-J pilot summary differs from saved raw vectors: {folder}")
        scores, ok = response_scores_v2(system, center_states[0], centers[0],
                                        q_scale, z_scale, retained,
                                        directions[0, index], summary["scale"], new_hutch)
        if not ok or not np.allclose(scores, expected, rtol=1e-9, atol=1e-10):
            raise ValueError(f"E04-J physical response spot check differs: {folder}")
        spot_checks.append({"cohort": label, "direction_index": index,
                            "max_abs_difference": float(np.max(np.abs(scores - expected)))})
        summaries[label] = {"status": summary["status"], "centers": summary["center_count"],
                            "summary_sha256": sha(summary_path),
                            "response_bank_sha256": sha(bank_path)}
    independent_path = root / "audits/e04j_direction_independent_signal.json"
    independent = json.loads(independent_path.read_text())
    if (independent["status"] != "E04J_DIRECTION_PILOTS_INDEPENDENT_HUTCH_SIGNAL_FAILED" or
            independent["row_count"] != 8 or
            not independent["all_64_direction_independent_hutch_S_rho_below_2"] or
            independent["full_appendix_j_certified"]):
        raise ValueError("independent-Hutch signal correction is incomplete")
    report = {"status": "PASS_E04J_DIRECTION_HUTCH_ALLOCATION_PILOTS_NOT_CERTIFICATE",
              "pilots": summaries, "physical_spot_checks": spot_checks,
              "max_physical_spot_abs_difference": max(item["max_abs_difference"]
                                                      for item in spot_checks),
              "independent_signal_sha256": sha(independent_path),
              "rho_signal_at_64_hutch": next(row["S_rho"] for row in
                                             json.loads((root / "rebuttal_runs/E04J_IEEE_HUTCH_BUDGET_PILOT_V1/summary.json").read_text())["rows"]
                                             if row["hutchinson_probes_per_center"] == 64),
              "pi_signal_at_64_hutch": next(row["S_pi"] for row in
                                            json.loads((root / "rebuttal_runs/E04J_IEEE_ALLOCATION_HUTCH_PILOT_V1/summary.json").read_text())["rows"]
                                            if row["hutchinson_probes_per_center"] == 64),
              "test_data_used": False,
              "full_appendix_j_certified": False,
              "code_sha256": sha(Path(__file__)),
              "scope": "All four new response banks are hash-, shape- and row-recomputed; one direct physical response per cohort is checked. Independent-Hutch rho passes numerically at 64 probes on 256 centers, but allocation signal and global criteria fail, and no full Appendix J certificate is claimed."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"], "rho_signal_at_64_hutch": report["rho_signal_at_64_hutch"],
                      "pi_signal_at_64_hutch": report["pi_signal_at_64_hutch"],
                      "max_physical_spot_abs_difference": report["max_physical_spot_abs_difference"]}, indent=2))


if __name__ == "__main__":
    main()

"""Independently replay the four Q1 launcher-factorial checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.run_one import build_model


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(workspace: Path, config_path: Path, runs: Path,
           output: Path, table: Path) -> dict:
    workspace, config_path, runs, output, table = (path.resolve() for path in
                                                   (workspace, config_path, runs,
                                                    output, table))
    config = json.loads(config_path.read_text())
    summary_path = runs / "ABOK_Q1_PROTOCOL_FACTORIAL_V1/summary.json"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "PASS_Q1_FACTORIAL_DIAGNOSTIC" or
            summary["jobs"] != 4 or summary["test_used_for_selection"] or
            summary["historical_command_proven"]):
        raise ValueError("Q1 factorial is incomplete or test-selected")
    data_root = workspace / config["protocols"]["h7_script"]["release"]
    data = load_independent_dataset("nonlinear_heat_fem", data_root)
    x_test = torch.as_tensor(data.x[data.test], dtype=torch.float64)
    y_test = torch.as_tensor(data.y[data.test], dtype=torch.float64)
    rows = []
    for record in summary["results"]:
        role, init_seed = record["role"], int(record["initialization_seed"])
        spec = config["protocols"][role]
        run_dir = runs / "ABOK_Q1_PROTOCOL_FACTORIAL_V1" / role / str(init_seed) / "results" / "nonlinear_heat_fem" / "ganar_softplus" / "0"
        metrics_path = run_dir / "metrics.json"
        checkpoint_path = run_dir / "checkpoint.pt"
        metrics = json.loads(metrics_path.read_text())
        if (metrics["model"] != "ganar_softplus" or metrics["system"] != "nonlinear_heat_fem" or
                metrics["seed"] != 0 or metrics["ridge_adapter"] is not True or
                metrics["protocol_hash"] != "ba5190a4490ba542db31e67bec5553cc181209bbe4e4e577d780b554632706e1" or
                metrics["data_manifest"]["dataset_sha256"] != data.manifest["dataset_sha256"] or
                metrics["data_manifest"]["geometry_sha256"] != data.manifest["geometry_sha256"] or
                not checkpoint_path.is_file()):
            raise ValueError(f"invalid Q1 factorial artifact: {run_dir}")
        model = build_model("ganar_softplus", data, gamma_init=-8.0,
                            anchor_features=False)
        model.anchor_only = True
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state, strict=True)
        model = model.double().eval()
        with torch.no_grad():
            prediction = model(x_test)
            replay_mse = float(torch.mean((prediction - y_test) ** 2))
        if not np.isclose(replay_mse, metrics["mse_std"], rtol=1e-8, atol=1e-12):
            raise ValueError(f"Q1 checkpoint MSE mismatch: {run_dir}")
        rows.append({"role": role, "initialization_seed": init_seed,
                     "lambda_rho": spec["lambda_rho"],
                     "lambda_pi": spec["lambda_pi"],
                     "replayed_test_mse": replay_mse,
                     "saved_test_mse": metrics["mse_std"],
                     "relative_error": abs(replay_mse - metrics["mse_std"]) /
                                       max(abs(replay_mse), 1e-30),
                     "best_val": metrics["best_val"],
                     "best_epoch": metrics["best_epoch"],
                     "wall_time": metrics["wall_time"],
                     "checkpoint_sha256": sha(checkpoint_path),
                     "metrics_sha256": sha(metrics_path)})
    rows.sort(key=lambda r: (r["role"], r["initialization_seed"]))
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_role = []
    for role in ("main_script", "h7_script"):
        members = [row for row in rows if row["role"] == role]
        values = [row["replayed_test_mse"] for row in members]
        by_role.append({"role": role,
                        "lambda_rho": members[0]["lambda_rho"],
                        "lambda_pi": members[0]["lambda_pi"],
                        "seed_count": len(values),
                        "mse_mean": statistics.mean(values),
                        "mse_sample_sd": statistics.stdev(values),
                        "mse_min": min(values), "mse_max": max(values),
                        "mse_range_pct_of_mean": 100 * (max(values) - min(values)) /
                                                 statistics.mean(values)})
    report = {"status": "PASS_Q1_FACTORIAL_CHECKPOINT_REPLAY",
              "jobs": len(rows), "test_used_for_selection": False,
              "historical_command_proven": False, "paper_faithful_result": False,
              "rows": rows, "by_role": by_role,
              "source_sha256": {"config": sha(config_path),
                                "launcher_summary": sha(summary_path),
                                "table": sha(table), "code": sha(Path(__file__))},
              "claim_boundary": "The four new checkpoints replay exactly under the locked data and model path. They diagnose the released launcher settings; they do not recover the historical commands or replace the legacy Table 3/Table 9 checkpoints."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace, args.config, args.runs, args.out, args.table)
    print(json.dumps({"status": report["status"], "by_role": report["by_role"]}, indent=2))


if __name__ == "__main__":
    main()

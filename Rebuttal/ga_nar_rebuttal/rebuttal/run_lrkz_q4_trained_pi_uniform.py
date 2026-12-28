"""Versioned trained pi-uniform control under the gate-failed E03 protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import torch

from rebuttal import run_exploratory_e03 as source
from rebuttal.model import PaperFaithfulGANR


EXPERIMENT = "LRKZ_Q4_TRAINED_PI_UNIFORM_V1"
STATUS = "EXPLORATORY_GATE_FAILED_TRAINED_PI_UNIFORM_NOT_PAPER_CLAIM"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class UniformPiGANR(PaperFaithfulGANR):
    def forward(self, x, *, return_aux=False, return_diagnostics=False,
                controls=None, projector_override=None):
        if controls and "pi" in controls:
            raise ValueError("pi control is fixed by this experiment")
        fixed = torch.full((len(x), 2), .5, dtype=x.dtype, device=x.device)
        merged = dict(controls or {}, pi=fixed)
        return super().forward(x, return_aux=return_aux,
                               return_diagnostics=return_diagnostics,
                               controls=merged, projector_override=projector_override)


def load_config(root: Path) -> tuple[dict, Path]:
    path = root / "configs/lrkz_q4_trained_pi_uniform_v1.json"
    config = json.loads(path.read_text())
    if (config["protocol_id"] != "LRKZ_Q4_TRAINED_PI_UNIFORM_V1_EXPLORATORY" or
            config["status"] != "LOCKED_BEFORE_TRAINED_PI_UNIFORM_OUTCOMES" or
            config["settings"] != [["ieee118_acpf", "relu"], ["kuramoto64", "relu"],
                                   ["nonlinear_heat_fem", "softplus"]] or
            config["seeds"] != [0, 1, 2] or config["epochs"] != 200 or
            config["batch_size"] != 256 or config["uniform_pi"] != [.5, .5] or
            config["uniform_applied_at"] != ["training", "validation", "test"] or
            config["adapter_scales"] != {"ieee118_acpf": .01, "kuramoto64": .1,
                                          "nonlinear_heat_fem": .1} or
            config["rho_pi_supervision_used"] or config["test_used_for_selection"] or
            config["appendix_j_certified"] or config["paper_faithful_claim_allowed"]):
        raise ValueError("locked trained pi-uniform configuration changed")
    return config, path


def single(workspace: Path, output: Path, system: str, activation: str,
           seed: int, device: str) -> None:
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    config, config_path = load_config(root)
    if [system, activation] not in config["settings"] or seed not in config["seeds"]:
        raise ValueError("job outside locked matrix")
    run_dir = output / EXPERIMENT / system / activation / "pi_uniform_fixed" / str(seed)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"job already exists: {run_dir}")
    # The original E03 trainer uses this class for train, val and test calls.
    source.train_one.__globals__["PaperFaithfulGANR"] = UniformPiGANR
    report = source.train_one(workspace, output, system, activation,
                              "pi_uniform_fixed", seed, config["epochs"],
                              config["batch_size"], device,
                              experiment_id=EXPERIMENT, gate_status=STATUS,
                              adapter_scale=config["adapter_scales"][system])
    if (report["experiment_id"] != EXPERIMENT or report["variant"] != "pi_uniform_fixed" or
            report["test_used_for_selection"] or report["rho_pi_supervision_used"] or
            report["scientific_performance_result"]):
        raise ValueError("trained pi-uniform run violated its scope")
    proof = {"status": STATUS, "system": system, "activation": activation, "seed": seed,
             "uniform_pi": [.5, .5], "uniform_applied_at": ["training", "validation", "test"],
             "same_initialization_and_batch_order_as_source_physics_true": True,
             "source_cohort": config["source_cohort"],
             "training_code_sha256": sha(Path(source.__file__)),
             "uniform_wrapper_code_sha256": sha(Path(__file__)),
             "config_sha256": sha(config_path),
             "metrics_sha256": sha(run_dir / "metrics.json"),
             "checkpoint_sha256": sha(run_dir / "checkpoint.pt"),
             "vectors_sha256": sha(run_dir / "predictions_test.npz"),
             "appendix_j_certified": False, "paper_faithful_result": False}
    (run_dir / "pi_uniform_protocol_proof.json").write_text(json.dumps(proof, indent=2) + "\n")


def launch(workspace: Path, output: Path, devices: list[str]) -> None:
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    config, config_path = load_config(root)
    if not devices:
        raise ValueError("provide at least one CUDA device")
    jobs = deque((system, activation, seed) for system, activation in config["settings"]
                 for seed in config["seeds"])
    logs = output / EXPERIMENT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    active = {}
    records = []
    while jobs or active:
        for device in devices:
            if device in active or not jobs:
                continue
            system, activation, seed = jobs.popleft()
            log_path = logs / f"{system}_{activation}_{seed}.log"
            log = log_path.open("w")
            env = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                       CUDA_VISIBLE_DEVICES=device, OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-m", "rebuttal.run_lrkz_q4_trained_pi_uniform",
                       "--workspace", str(workspace), "--out", str(output),
                       "--system", system, "--activation", activation,
                       "--seed", str(seed), "--device", "cuda:0"]
            process = subprocess.Popen(command, cwd=workspace, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            active[device] = (process, system, activation, seed, log, log_path)
            print(f"START {system}/{activation}/{seed} GPU {device}", flush=True)
        for device, task in list(active.items()):
            process, system, activation, seed, log, log_path = task
            code = process.poll()
            if code is None:
                continue
            log.close()
            records.append({"system": system, "activation": activation, "seed": seed,
                            "device": device, "exit_code": code, "log": str(log_path)})
            del active[device]
            print(f"DONE {system}/{activation}/{seed} exit={code}", flush=True)
        if jobs or active:
            time.sleep(2)
    summary = {"status": "TRAINED_PI_UNIFORM_JOBS_FINISHED",
               "protocol_id": config["protocol_id"], "config_sha256": sha(config_path),
               "jobs_expected": 9, "jobs_finished": len(records),
               "jobs_passed": sum(row["exit_code"] == 0 for row in records),
               "jobs": records}
    (output / EXPERIMENT / "launch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if summary["jobs_passed"] != 9:
        raise RuntimeError("one or more trained pi-uniform jobs failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices")
    parser.add_argument("--system")
    parser.add_argument("--activation")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    workspace, output = args.workspace.resolve(), args.out.resolve()
    if args.devices:
        launch(workspace, output, args.devices.split(","))
    else:
        if args.system is None or args.activation is None or args.seed is None:
            raise ValueError("single job requires system, activation and seed")
        single(workspace, output, args.system, args.activation, args.seed, args.device)


if __name__ == "__main__":
    main()

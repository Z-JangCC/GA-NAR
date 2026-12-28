"""Prepare three solvable physical operating sweeps without test data."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.solvers.newton import solve_regular_root
from ganar.systems import make_system


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _kuramoto_modes(system):
    laplacian = np.diag(system.A.sum(axis=1))-system.A
    _, basis = np.linalg.eigh(laplacian[:63,:63])
    modes = basis[:, :2]
    return modes/np.maximum(np.max(np.abs(modes),axis=0),1e-12)


def _sample(system_name: str, count: int, seed: int, config: dict):
    system = make_system(system_name)
    rng = np.random.default_rng(seed)
    if system_name == "ieee118_acpf":
        low, high = config["load_scale_range"]
        scale = rng.uniform(low,high,(count,1))
        eps = rng.uniform(-config["load_heterogeneity"],
                          config["load_heterogeneity"],
                          (count,system.parameter_dimension))
        return scale*(1+eps)
    if system_name == "kuramoto64":
        mode = _kuramoto_modes(system)
        amplitude = rng.uniform(-config["phase_mode_amplitude"],
                                config["phase_mode_amplitude"],(count,2))
        states = amplitude@mode.T
        parameters = np.stack([system.parameter_from_state(z) for z in states])
        return parameters
    q = np.zeros((count,16))
    q[:,config["source_mode_indices"]] = rng.uniform(
        *config["source_mode_range"],size=(count,2))
    return q


def _solve_chunk(task):
    system_name, q = task
    system = make_system(system_name)
    states = []
    q0 = np.ones(system.parameter_dimension) if system_name == "ieee118_acpf" else None
    for parameter in q:
        if system_name == "kuramoto64":
            raise ValueError("Kuramoto states are supplied by the inverse sampler")
        state = (system.reference_state() if system_name == "ieee118_acpf"
                 else np.zeros(system.state_dimension))
        if system_name == "ieee118_acpf":
            for t in np.linspace(.05,1,20):
                result = solve_regular_root(system,state,q0+t*(parameter-q0),max_updates=20)
                if not result.converged:
                    raise ValueError("IEEE stress continuation failed")
                state = result.state
        else:
            for lam in (.25,.5,.75,1.):
                system.homotopy_lambda=lam
                result = solve_regular_root(system,state,parameter,max_updates=20)
                if not result.converged:
                    raise ValueError("Heat stress homotopy failed")
                state = result.state
            system.homotopy_lambda=1.
        states.append(state)
    return np.asarray(states)


def _states(system_name, q, seed, config):
    if system_name == "kuramoto64":
        system = make_system(system_name)
        rng = np.random.default_rng(seed)
        mode = _kuramoto_modes(system)
        amplitude = rng.uniform(-config["phase_mode_amplitude"],
                                config["phase_mode_amplitude"],(len(q),2))
        states = amplitude@mode.T
        if not np.allclose(np.stack([system.parameter_from_state(z) for z in states]),q,
                           atol=1e-12):
            raise ValueError("Kuramoto inverse sampling mismatch")
        return states
    chunks = np.array_split(q,min(16,max(1,math.ceil(len(q)/32))))
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        return np.concatenate(list(pool.map(_solve_chunk,
                                            [(system_name,part) for part in chunks])))


def prepare(root: Path, output: Path, system_name: str) -> dict:
    config_path = root / "configs/local_physical_stress_v1.json"
    config = json.loads(config_path.read_text())
    if (config["protocol"] != "LOCAL_PHYSICAL_STRESS_V1" or
            config["status"] != "TRAIN_VALIDATION_GEOMETRY_ONLY_BEFORE_TEST" or
            system_name not in config["systems"] or
            not config["test_data_generated_after_validation_selection"]):
        raise ValueError("stress configuration invalid")
    spec = config[system_name]
    qtrain = _sample(system_name,spec["train_count"],spec["sampling_seeds"][0],spec)
    qval = _sample(system_name,spec["validation_count"],spec["sampling_seeds"][1],spec)
    qgeo = _sample(system_name,spec["geometry_count"],spec["sampling_seeds"][2],spec)
    ztrain_full = _states(system_name,qtrain,spec["sampling_seeds"][0],spec)
    zval_full = _states(system_name,qval,spec["sampling_seeds"][1],spec)
    zgeo_full = _states(system_name,qgeo,spec["sampling_seeds"][2],spec)
    physics = make_system(system_name)
    residuals = []
    for parameters,states in ((qtrain,ztrain_full),(qval,zval_full),(qgeo,zgeo_full)):
        residuals.extend(np.linalg.norm(physics.residual(z,q))/math.sqrt(physics.state_dimension)
                         for q,z in zip(parameters,states))
    if not np.isfinite(residuals).all() or max(residuals)>1e-8:
        raise ValueError("stress physical solutions invalid")
    if system_name == "ieee118_acpf":
        source = np.load(root/"data_store/processed/ieee118_acpf_v2/dataset.npz")
        retained = source["retained_output_indices"].astype(int)
        ztrain,zval,zgeo = (array[:,retained] for array in
                            (ztrain_full,zval_full,zgeo_full))
    else:
        retained = np.arange(ztrain_full.shape[1])
        ztrain,zval,zgeo = ztrain_full,zval_full,zgeo_full
    qmean = qtrain.mean(axis=0)
    qstd = qtrain.std(axis=0)
    qscale = np.where(qstd>1e-10,qstd,1.0)
    zmean = ztrain.mean(axis=0)
    zscale = np.maximum(ztrain.std(axis=0),1e-6)
    folder = output / system_name
    folder.mkdir(parents=True,exist_ok=False)
    dataset_path = folder / "dataset.npz"
    np.savez_compressed(dataset_path,qtrain=qtrain,qval=qval,qgeo=qgeo,
                        ztrain=ztrain,zval=zval,zgeo=zgeo,
                        ztrain_full=ztrain_full,zval_full=zval_full,zgeo_full=zgeo_full,
                        q_mean=qmean,q_scale=qscale,z_mean=zmean,z_scale=zscale,
                        retained_output_indices=retained)
    result = {"protocol":config["protocol"],"system":system_name,
              "train":len(qtrain),"validation":len(qval),"geometry":len(qgeo),
              "physical_residual_max":float(max(residuals)),
              "sources":{"config":sha(config_path),"dataset":sha(dataset_path),
                         "builder":sha(Path(__file__))}}
    (folder/"manifest.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--system",required=True)
    a=p.parse_args()
    print(json.dumps(prepare(a.root.resolve(),a.out.resolve(),a.system),indent=2))


if __name__=="__main__":main()

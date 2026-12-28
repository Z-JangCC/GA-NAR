"""Pilot whether increased independent Hutchinson probes resolve S_pi."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import signal_ratio


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def task_score(task):
    start, centers, states, q_scale, z_scale, retained, dirs_r, dirs_c, hutch = task
    system = make_system("ieee118_acpf")
    raw_r = np.full((len(centers), dirs_r.shape[1], hutch.shape[1]), np.nan)
    raw_c = np.full((len(centers), dirs_c.shape[1], hutch.shape[1]), np.nan)
    for i, (center, state) in enumerate(zip(centers, states)):
        for source, target in ((dirs_r[i], raw_r[i]), (dirs_c[i], raw_c[i])):
            for j, direction in enumerate(source):
                values, valid = response_scores_v2(system, state, center, q_scale,
                                                   z_scale, retained, direction, .02, hutch[i])
                if not valid:
                    raise ValueError(f"V20 invalid response at center {start+i}")
                target[j] = values
    return start, raw_r, raw_c


def run(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_Q2_IEEE_ALLOCATION_NOISE_PILOT_V20" or
            config["status"] != "LOCKED_BEFORE_HUTCHINSON_NOISE_PILOT" or
            config["center_count"] != 256 or config["rank"] != 7 or
            config["latent_directions_per_subspace"] != 128 or
            config["hutchinson_probes_per_center"] != 64 or config["scale"] != .02 or
            config["workers"] != 32 or config["test_data_used"] or
            config["appendix_j_certified"] or config["model_training_started"]):
        raise ValueError("V20 protocol changed")
    if (output / "summary.json").is_file():
        raise FileExistsError("V20 output already finalized")
    v18_summary_path, v18_bank_path = root / config["source_v18_summary"], root / config["source_v18_bank"]
    state_path, dataset_path = root / config["source_state_bank"], root / config["source_dataset"]
    summary = json.loads(v18_summary_path.read_text())
    if (summary["status"] != "LRKZ_Q2_V18_IEEE_1536_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED" or
            summary["source_hashes"]["response_bank"] != sha(v18_bank_path) or summary["test_data_used"]):
        raise ValueError("V18 source not verified")
    with np.load(v18_bank_path, allow_pickle=False) as bank:
        directions, scores = bank["directions"], bank["scores"]
        centers, indices = bank["centers"][:256], bank["center_indices"][:256]
    with np.load(state_path, allow_pickle=False) as state:
        states = state["states"][:256]
    with np.load(dataset_path, allow_pickle=False) as data:
        train, q_scale, z_scale = data["train"].astype(int), data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        if not np.isin(indices, train).all() or not np.array_equal(centers, data["q"][indices]):
            raise ValueError("V20 centers are not train-only")
    # The projector is frozen from the full V18 1024-center bank; only the
    # allocation noise pilot is restricted to its first 256 centers.
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / len(scores)
    projected, _, _ = __import__('ganar.nrgd.dominant_subspace', fromlist=['project_response_operator']).project_response_operator(moment)
    _, _, eigvecs = np.linalg.svd(projected)
    # Use the already frozen V18 rank-7 projector from its score bank.
    from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace
    projector, rank, _ = extract_dominant_response_subspace(projected)
    if rank != 7:
        raise ValueError(f"V20 rank differs from V18: {rank}")
    eigvals, eigbasis = np.linalg.eigh(projector)
    basis_r, basis_c = eigbasis[:, eigvals > .5], eigbasis[:, eigvals <= .5]
    rng_r = scientific_rng("latent", config["latent_namespace_dominant"])
    rng_c = scientific_rng("latent", config["latent_namespace_complement"])
    rng_h = scientific_rng("hutchinson", config["hutchinson_namespace"])
    latent_r = rng_r.normal(size=(256, 128, 7)); latent_c = rng_c.normal(size=(256, 128, 92))
    dirs_r = np.einsum("ij,nkj->nki", basis_r, latent_r); dirs_c = np.einsum("ij,nkj->nki", basis_c, latent_c)
    dirs_r /= np.linalg.norm(dirs_r, axis=-1, keepdims=True); dirs_c /= np.linalg.norm(dirs_c, axis=-1, keepdims=True)
    hutch = rng_h.choice([-1., 1.], size=(256, 64, 99))
    output.mkdir(parents=True, exist_ok=True)
    raw_r = np.full((256, 128, 64), np.nan); raw_c = np.full((256, 128, 64), np.nan)
    tasks=[]
    for start in range(0,256,8):
        stop=min(start+8,256); tasks.append((start,centers[start:stop],states[start:stop],q_scale,z_scale,retained,dirs_r[start:stop],dirs_c[start:stop],hutch[start:stop]))
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=32) as pool:
        futures=[pool.submit(task_score,t) for t in tasks]; done=0
        for f in as_completed(futures):
            start,a,b=f.result(); raw_r[start:start+len(a)]=a; raw_c[start:start+len(b)]=b; done+=len(a)
            if done%64==0: print(f"V20 {done}/256 centers",flush=True)
    wall=time.perf_counter()-started
    half_d,half_h=64,32; cr,cc=7,92
    tr_a=cr*raw_r[:,:half_d,:half_h].mean((1,2)); tc_a=cc*raw_c[:,:half_d,:half_h].mean((1,2))
    tr_b=cr*raw_r[:,half_d:,half_h:].mean((1,2)); tc_b=cc*raw_c[:,half_d:,half_h:].mean((1,2))
    valid=np.isfinite(tr_a+tc_a+tr_b+tc_b)&(tr_a+tc_a>0)&(tr_b+tc_b>0)
    pa=np.stack((tr_a[valid],tc_a[valid]),1); pb=np.stack((tr_b[valid],tc_b[valid]),1); pa/=pa.sum(1,keepdims=True);pb/=pb.sum(1,keepdims=True)
    qalloc=float(np.mean(np.sqrt(pa*pb).sum(1))); spi=signal_ratio(pa[:,0],pb[:,0])
    target=np.stack((cr*raw_r.mean((1,2)),cc*raw_c.mean((1,2))),1);target/=target.sum(1,keepdims=True)
    bank_path=output/'allocation_noise_bank.npz';np.savez_compressed(bank_path,center_indices=indices,centers=centers,projector=projector,raw_dominant=raw_r,raw_complement=raw_c,pi=target,valid=valid)
    report={"status":"LRKZ_Q2_V20_IEEE_ALLOCATION_NOISE_PILOT_NOT_CERTIFIED","protocol_id":config["protocol_id"],"centers":256,"rank":7,"latent_directions_per_subspace":128,"hutchinson_probes_per_center":64,"valid_fraction":float(valid.mean()),"Q_alloc":qalloc,"S_pi":spi,"S_pi_pass":spi>=2,"target_pi_dominant_sd":float(target[:,0].std(ddof=1)),"wall_sec":wall,"test_data_used":False,"appendix_j_certified":False,"model_training_started":False,"source_hashes":{"config":sha(config_path),"v18_summary":sha(v18_summary_path),"v18_bank":sha(v18_bank_path),"state_bank":sha(state_path),"dataset":sha(dataset_path),"allocation_bank":sha(bank_path),"code":sha(Path(__file__))},"scope":"Fixed 256 train-only centers, rank-7 V18 projector, 128 latent directions per subspace and 64 independent Hutchinson probes. This tests probe-noise sensitivity only; no gate promotion or training."}
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n');return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(a.root.resolve(),a.config.resolve(),a.out.resolve());print(json.dumps({k:r[k] for k in ('status','valid_fraction','Q_alloc','S_pi','target_pi_dominant_sd')},indent=2))


if __name__=='__main__': main()

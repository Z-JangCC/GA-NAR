from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from ..data import load_dataset,build_geometry_banks,GeometryBanks
from ..protocol.reproducibility import protocol_hash
from .random_projector import build_random_projector
from ..nrgd.build_geometry import _allocation_chunk
from concurrent.futures import ProcessPoolExecutor
def build_random_allocation_targets(system='ieee118_acpf',workers=32):
    bundle=load_dataset(system); gp=Path('data_store/geometry')/system; meta=json.loads((gp/'geometry.json').read_text()); g=np.load(gp/'geometry.npz'); q=g['centers']; z=g['states']; P=build_random_projector(q.shape[1],int(meta['rank']),'p1_object_100'); banks=build_geometry_banks(len(q),q.shape[1],namespace=system); chunks=[]; size=max(4,int(np.ceil(len(q)/workers)))
    for start in range(0,len(q),size):
        sl=slice(start,min(len(q),start+size)); chunks.append((system,q[sl],z[sl],bundle.q_stats.scale,bundle.z_stats.scale,P,float(meta['h_pi']),GeometryBanks(banks.directions[sl],banks.hutchinson[sl],banks.dominant_latent[sl],banks.complement_latent[sl])))
    with ProcessPoolExecutor(max_workers=min(workers,len(chunks))) as ex: parts=list(ex.map(_allocation_chunk,chunks))
    alloc=np.concatenate([p[0] for p in parts]); valid=np.concatenate([p[1] for p in parts]); pi=alloc/np.sum(alloc,axis=1,keepdims=True); np.savez_compressed(gp/'random_allocation.npz',allocation=pi,valid=valid,projector=P); return {'system':system,'valid_fraction':float(valid.mean()),'rank':int(meta['rank']),'projector_hash':protocol_hash()}

from __future__ import annotations
import json,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from ..data import load_dataset,build_geometry_banks,GeometryBanks
from ..protocol.rng import scientific_rng,derived_seed
from ..systems import make_system
from .finite_scale import estimate_standardized_response_score

def _probe_chunk(args):
    system,q,z,qs,zs,h,P,banks=args; s=make_system(system); sphere=np.full((len(q),8),np.nan); valid=np.zeros((len(q),8),bool); alloc=np.full((len(q),8),np.nan); aval=np.zeros((len(q),8),bool); R=int(round(np.trace(P))); d=P.shape[0]; I=np.eye(d)
    for i,(qq,zz) in enumerate(zip(q,z)):
        for j,n in enumerate(banks.directions[i]): sphere[i,j],valid[i,j]=estimate_standardized_response_score(s,zz,qq,qs,zs,n,h,banks.hutchinson[i])
        for j,g in enumerate(banks.dominant_latent[i]):
            v=P@g; v=v/np.linalg.norm(v); alloc[i,j],aval[i,j]=estimate_standardized_response_score(s,zz,qq,qs,zs,v,h,banks.hutchinson[i])
        for j,g in enumerate(banks.complement_latent[i]):
            v=(I-P)@g; v=v/np.linalg.norm(v); alloc[i,j+4],aval[i,j+4]=estimate_standardized_response_score(s,zz,qq,qs,zs,v,h,banks.hutchinson[i])
    return sphere,valid,alloc,aval

def build_probe(system,root="data_store/probe"):
    bundle=load_dataset(system); n=512 if system=="ieee118_acpf" else 256; rng=scientific_rng("heldout_probe",system); s=make_system(system)
    if system=="ieee118_acpf": q=rng.uniform(.85,1.15,(n,1))* (1+rng.uniform(-.05,.05,(n,s.parameter_dimension)))
    elif system=="kuramoto64":
        th=rng.uniform(-.3,.3,(n,63)); q=np.asarray([s.parameter_from_state(t) for t in th])
    else: q=rng.uniform(-1,1,(n,s.parameter_dimension))
    if system=="ieee118_acpf": z0=s.reference_state(); args=(system,q,z0,bundle.q_stats.scale,bundle.z_stats.scale,None,None); z=[]
    elif system=="kuramoto64": z=np.asarray([s.state_from_parameter(qq) for qq in q])
    else: z=np.asarray([np.zeros(s.state_dimension) for _ in range(n)])
    # Use the same ordinary-label protocol as dataset generation, with deterministic chunks.
    from ..data.dataset import _generate_chunk
    z=_generate_chunk((system,q))
    meta=json.loads((Path('data_store/geometry')/system/'geometry.json').read_text()); P=np.asarray(meta['projector']); h=float(meta['h_rho']); banks=build_geometry_banks(n,q.shape[1],namespace=f'probe_{system}')
    chunks=[]; size=max(4,int(np.ceil(n/32)))
    for start in range(0,n,size):
        sl=slice(start,min(n,start+size)); chunks.append((system,q[sl],z[sl],bundle.q_stats.scale,bundle.z_stats.scale,h,P,GeometryBanks(banks.directions[sl],banks.hutchinson[sl],banks.dominant_latent[sl],banks.complement_latent[sl])))
    with ProcessPoolExecutor(max_workers=min(32,len(chunks))) as ex: parts=list(ex.map(_probe_chunk,chunks))
    sphere=np.concatenate([p[0] for p in parts]); valid=np.concatenate([p[1] for p in parts]); alloc=np.concatenate([p[2] for p in parts]); aval=np.concatenate([p[3] for p in parts]); geom=valid.all(1); alloc_ok=aval.all(1); out={"system":system,"n_raw":n,"geometry_coverage":float(geom.mean()),"allocation_coverage":float(alloc_ok.mean()),"h":h,"status":"resolved" if geom.mean()>=.95 else "unresolved","probe_hash":hashlib.sha256(q.tobytes()).hexdigest()}; p=Path(root)/system;p.mkdir(parents=True,exist_ok=True);(p/'probe.json').write_text(json.dumps(out,indent=2));np.savez_compressed(p/'probe.npz',q=q,z=z,sphere_scores=sphere,sphere_valid=valid,allocation_scores=alloc,allocation_valid=aval,directions=banks.directions,hutchinson=banks.hutchinson,dominant_latent=banks.dominant_latent,complement_latent=banks.complement_latent);return out

from __future__ import annotations
import hashlib, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from ..data import load_dataset,build_geometry_banks,GeometryBanks
from ..protocol.reproducibility import protocol_hash,object_hash
from ..systems import make_system
from .finite_scale import estimate_standardized_response_score,estimate_standardized_response_scores
from .dominant_subspace import project_response_operator,extract_dominant_response_subspace
from .local_descriptors import estimate_local_response_intensity,estimate_subspace_response_allocation
SCALES=(.02,.01,.005,.0025)

def _ordered_centers(bundle,n):
    train=np.asarray(bundle.split['train']); keys=[hashlib.sha256(f"{protocol_hash()}|{bundle.system}|{int(i)}|geometry_order".encode()).hexdigest() for i in train]; return train[np.argsort(keys)[:n]]

def _score_chunk(args):
    system,q,z,qs,zs,banks,scales=args; s=make_system(system); result=np.full((len(q),len(scales),8),np.nan); raw=np.full((len(q),len(scales),8,8),np.nan); valid=np.zeros_like(result,dtype=bool)
    for i,(qq,zz) in enumerate(zip(q,z)):
        for si,h in enumerate(scales):
            for j,n in enumerate(banks.directions[i]):
                vals,ok=estimate_standardized_response_scores(s,zz,qq,qs,zs,n,h,banks.hutchinson[i]);
                if ok: raw[i,si,j]=vals; result[i,si,j]=float(np.mean(vals))
                valid[i,si,j]=ok and np.isfinite(result[i,si,j])
    return result,valid,raw

def _run_parallel(args_list):
    if len(args_list)==1:return _score_chunk(args_list[0])
    workers=min(32,len(args_list))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts=list(ex.map(_score_chunk,args_list))
    return np.concatenate([p[0] for p in parts]),np.concatenate([p[1] for p in parts]),np.concatenate([p[2] for p in parts])

def _allocation_chunk(args):
    system,q,z,qs,zs,P,h,banks=args; s=make_system(system); R=int(round(np.trace(P))); d=P.shape[0]; taus=[]; valid=[]; raw_all=[]
    for i,(qq,zz) in enumerate(zip(q,z)):
        nr=[]; nc=[]
        for g in banks.dominant_latent[i]:
            v=P@g; nr.append(v/np.linalg.norm(v))
        for g in banks.complement_latent[i]:
            v=(np.eye(d)-P)@g; nc.append(v/np.linalg.norm(v))
        sr=[]; sc=[]; rawrow=[]
        for v in nr:
            vals,ok=estimate_standardized_response_scores(s,zz,qq,qs,zs,v,h,banks.hutchinson[i]); sr.append(float(np.mean(vals))); rawrow.append(vals)
        for v in nc:
            vals,ok=estimate_standardized_response_scores(s,zz,qq,qs,zs,v,h,banks.hutchinson[i]); sc.append(float(np.mean(vals))); rawrow.append(vals)
        tr=R*np.mean(sr); tc=(d-R)*np.mean(sc); taus.append((tr,tc)); valid.append(np.isfinite(tr+tc) and tr+tc>0)
        raw_all.append(np.asarray(rawrow))
    return np.asarray(taus),np.asarray(valid),np.asarray(raw_all)

def build_geometry(system,root="data_store/geometry",formal=True,workers=32):
    bundle=load_dataset(system); n_geo=1024 if system in ("quartic","ieee118_acpf") else 512; idx=_ordered_centers(bundle,n_geo); q=bundle.q[idx]; z=bundle.z[idx]; d=q.shape[1]; banks=build_geometry_banks(n_geo,d,namespace=system)
    if system=="quartic": return _build_q0(bundle,idx,root)
    chunks=[]; chunk_size=max(4,int(np.ceil(n_geo/max(1,workers))))
    for start in range(0,n_geo,chunk_size):
        sl=slice(start,min(n_geo,start+chunk_size)); chunks.append((system,q[sl],z[sl],bundle.q_stats.scale,bundle.z_stats.scale,GeometryBanks(banks.directions[sl],banks.hutchinson[sl],banks.dominant_latent[sl],banks.complement_latent[sl]),SCALES))
    scores,valid,raw_scores=_run_parallel(chunks); A=slice(0,n_geo//2); B=slice(n_geo//2,n_geo); pair_rows=[]
    for si in range(3):
        den_a=valid[A,si].all(1)&valid[A,si+1].all(1); den_b=valid[B,si].all(1)&valid[B,si+1].all(1); cov_a=float(den_a.mean()); cov_b=float(den_b.mean()); vals=[]
        for sl in (A,B):
            a=np.nanmean(scores[sl,si],axis=1); b=np.nanmean(scores[sl,si+1],axis=1); vals.append(float(2*abs(a.mean()-b.mean())/(a.mean()+b.mean()+1e-300)))
        pair_rows.append({"pair":si,"h_large":SCALES[si],"h_small":SCALES[si+1],"coverage_A":cov_a,"coverage_B":cov_b,"scale_error_A":vals[0],"scale_error_B":vals[1],"signal_A":float(np.nanmean(scores[A,si])),"signal_B":float(np.nanmean(scores[B,si]))})
    selected=None
    for row in pair_rows:
        if row['coverage_A']>=.95 and row['coverage_B']>=.95 and row['scale_error_A']<=.25 and row['scale_error_B']<=.25 and row['signal_A']>=1e-8 and row['signal_B']>=1e-8: selected=row; break
    status="resolved" if selected else "unresolved"; out={"system":system,"status":status,"n_geo":n_geo,"pair_rows":pair_rows,"protocol_hash":protocol_hash()}
    if selected:
        si=selected['pair']; h=SCALES[si]; good=valid[:,si].all(1); dirs=banks.directions[good]; ss=scores[good,si]; S=np.einsum('nk,nki,nkj->ij',ss,dirs,dirs)/len(ss); S=(S+S.T)/2; M,lam,_=project_response_operator(S); P,R,eigs=extract_dominant_response_subspace(M); rho,bar=estimate_local_response_intensity(ss,d)
        achunks=[]; achunk=max(4,int(np.ceil(n_geo/max(1,workers))))
        for start in range(0,n_geo,achunk):
            sl=slice(start,min(n_geo,start+achunk)); achunks.append((system,q[sl],z[sl],bundle.q_stats.scale,bundle.z_stats.scale,P,h,GeometryBanks(banks.directions[sl],banks.hutchinson[sl],banks.dominant_latent[sl],banks.complement_latent[sl])))
        if len(achunks)==1: alloc,alloc_valid,raw_alloc=_allocation_chunk(achunks[0])
        else:
            with ProcessPoolExecutor(max_workers=min(workers,len(achunks))) as ex: ap=list(ex.map(_allocation_chunk,achunks))
            alloc=np.concatenate([a[0] for a in ap]); alloc_valid=np.concatenate([a[1] for a in ap]); raw_alloc=np.concatenate([a[2] for a in ap])
        pi=np.divide(alloc,np.sum(alloc,axis=1,keepdims=True),out=np.zeros_like(alloc),where=np.sum(alloc,axis=1,keepdims=True)>0)
        out.update({"h_rho":h,"h_pi":h,"coverage":float(good.mean()),"rank":R,"rank_fraction":R/d,"captured_mass":float(lam[:R].sum()),"projector":P.tolist(),"eigenvalues":lam.tolist(),"rho_normalizer":bar,"rho":rho.tolist(),"allocation":pi.tolist(),"allocation_valid":alloc_valid.tolist(),"moment":S.tolist(),"geometry_hash":object_hash({"P":P,"S":S})})
        out["allocation_raw_shape"]=list(raw_alloc.shape)
    p=Path(root)/system; p.mkdir(parents=True,exist_ok=True); (p/"geometry.json").write_text(json.dumps(out,indent=2)); np.savez_compressed(p/"geometry.npz",scores=scores,raw_scores=raw_scores,raw_allocation=raw_alloc if selected else np.empty((0,)),valid=valid,directions=banks.directions,hutchinson=banks.hutchinson,centers=q,states=z)
    return out

def _build_q0(bundle,idx,root):
    from ..systems.quartic_oracle import AnisotropicQuartic
    x=bundle.q[idx]; banks=build_geometry_banks(len(idx),16,namespace="quartic"); oracle=AnisotropicQuartic(); scores=np.asarray([[[oracle.response_score(xx,n,h) for n in banks.directions[i]] for h in SCALES] for i,xx in enumerate(x)]); si=1; S=oracle.analytic_response_moment(); M,lam,_=project_response_operator(S); P,R,_=extract_dominant_response_subspace(M); rho,bar=estimate_local_response_intensity(scores[:,si],16); out={"system":"quartic","status":"resolved","n_geo":len(idx),"h_rho":SCALES[si],"h_pi":SCALES[si],"rank":R,"projector":P.tolist(),"eigenvalues":lam.tolist(),"rho_normalizer":bar,"rho":rho.tolist(),"moment":S.tolist(),"geometry_hash":object_hash({"P":P,"S":S}),"protocol_hash":protocol_hash()}; p=Path(root)/"quartic";p.mkdir(parents=True,exist_ok=True);(p/"geometry.json").write_text(json.dumps(out,indent=2));np.savez_compressed(p/"geometry.npz",scores=scores,directions=banks.directions,hutchinson=banks.hutchinson,centers=x);return out

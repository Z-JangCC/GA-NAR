from __future__ import annotations
import numpy as np
def estimate_local_response_intensity(scores,d):
    tau=d*np.mean(np.asarray(scores),axis=-1); bar=float(np.mean(tau)); return tau/(tau+bar),bar
def estimate_subspace_response_allocation(scores_r,scores_c,r,d):
    tr=r*np.mean(scores_r,axis=-1); tc=(d-r)*np.mean(scores_c,axis=-1); total=tr+tc; return np.stack([tr/total,tc/total],-1),tr,tc
def h_squared(p,q): return 1-np.sum(np.sqrt(np.clip(p,0,1)*np.clip(q,0,1)),axis=-1)

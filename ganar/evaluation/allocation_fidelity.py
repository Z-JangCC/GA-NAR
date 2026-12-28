from __future__ import annotations
import numpy as np
def evaluate_allocator_fidelity(rho_pred,rho_true,pi_pred,pi_true):
    out={}
    if rho_pred is not None: out["E_int"]=float(np.mean(np.abs(np.asarray(rho_pred)-np.asarray(rho_true))))
    if pi_pred is not None: out["E_alloc"]=float(np.mean(1-np.sum(np.sqrt(np.clip(pi_pred,0,1)*np.clip(pi_true,0,1)),axis=-1)))
    return out

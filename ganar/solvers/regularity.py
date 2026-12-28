from __future__ import annotations
import numpy as np
def residual_rms(system,z,q): return np.linalg.norm(system.residual(z,q))/np.sqrt(len(z))
def reciprocal_condition(J):
    try: return 1.0/np.linalg.cond(np.asarray(J),1)
    except Exception: return 0.0
def is_regular_root(system,z,q,tol=1e-10,rcond_tol=1e-8):
    J=system.jacobian_state(z,q)
    if hasattr(J,'toarray'): J=J.toarray()
    return np.all(np.isfinite(J)) and residual_rms(system,z,q)<=tol and reciprocal_condition(J)>=rcond_tol
def is_valid_continuation_track(system,track): return all(is_regular_root(system,z,q) for z,q in track)

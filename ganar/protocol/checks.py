from __future__ import annotations
import numpy as np
def finite(*arrays): return all(np.all(np.isfinite(np.asarray(a))) for a in arrays)
def normalized(v, axis=-1):
    v=np.asarray(v,float); n=np.linalg.norm(v,axis=axis,keepdims=True)
    if np.any(n==0) or not np.all(np.isfinite(n)): raise ValueError("zero/non-finite norm")
    return v/n
def assert_projector(P, rank, atol=1e-10):
    P=np.asarray(P); assert np.linalg.norm(P-P.T)<=atol; assert np.linalg.norm(P@P-P)<=atol; assert abs(np.trace(P)-rank)<=atol

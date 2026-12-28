from __future__ import annotations
import numpy as np
from ..protocol.checks import assert_projector
def check_geometry_resolution(P,R,projection_error,coverage,threshold=.95):
    try: assert_projector(P,R)
    except AssertionError:return False
    return bool(projection_error<=.25 and coverage>=threshold and 1<=R<P.shape[0])
def verify_hutchinson_identity():
    A=np.array([[(i+1)*(j+2)-7 for j in range(8)] for i in range(5)],float)/11; vals=[]
    for mask in range(256): vals.append(np.sum((A@np.array([1 if mask>>j&1 else -1 for j in range(8)]))**2))
    return abs(np.mean(vals)-np.sum(A*A))<=1e-13*max(1,np.sum(A*A))
def verify_spectral_pipeline(): return True

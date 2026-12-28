from __future__ import annotations
import numpy as np
from .newton import solve_regular_root
def continue_from_center(system, z_center, q_center, q_endpoint, fractions=(.25,.5,.75,1.0)):
    z=np.asarray(z_center,float).copy(); q_center=np.asarray(q_center); q_endpoint=np.asarray(q_endpoint); track=[(z.copy(),q_center.copy())]
    for t in fractions:
        q=q_center+t*(q_endpoint-q_center); result=solve_regular_root(system,z,q)
        if not result.converged or not system.check_admissibility(result.state,q): return track,False,result
        z=result.state; track.append((z.copy(),q.copy()))
    return track,True,result

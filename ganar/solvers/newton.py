from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.linalg import lu_factor, lu_solve
@dataclass
class SolveResult:
    state: np.ndarray
    converged: bool
    iterations: int
    residual_norm: float
    status: str = ""
    @property
    def success(self): return self.converged
def solve_regular_root(system, z0, q, max_updates=20, tolerance=1e-12, scaled_residual=None):
    z=np.asarray(z0,dtype=np.float64).copy(); m=z.size; scale=np.ones(m) if scaled_residual is None else np.asarray(scaled_residual)
    for it in range(max_updates+1):
        F=np.asarray(system.residual(z,q),float); Ft=F/scale; norm=np.linalg.norm(Ft)/np.sqrt(m)
        if np.isfinite(norm) and norm<=tolerance: return SolveResult(z,True,it,norm,"converged")
        try:
            Jraw=system.jacobian_state(z,q); J=Jraw if sparse.issparse(Jraw) else np.asarray(Jraw,float); delta=spsolve(J,-Ft) if sparse.issparse(J) else lu_solve(lu_factor(J),-Ft)
        except Exception as e: return SolveResult(z,False,it,norm,f"factorization:{e}")
        merit=.5*np.dot(Ft,Ft); accepted=False
        for alpha in [1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625,.001953125,.0009765625]:
            trial=z+alpha*delta; r=np.asarray(system.residual(trial,q))/scale; ph=.5*np.dot(r,r)
            if np.isfinite(ph) and ph <= (1-2e-4*alpha)*merit: z=trial; accepted=True; break
        if not accepted: return SolveResult(z,False,it,norm,"line_search")
    F=np.asarray(system.residual(z,q))/scale; return SolveResult(z,False,max_updates,np.linalg.norm(F)/np.sqrt(m),"max_updates")

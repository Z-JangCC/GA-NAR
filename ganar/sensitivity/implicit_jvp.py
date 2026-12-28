from __future__ import annotations
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy import sparse
from scipy.sparse.linalg import spsolve
def solution_sensitivity_jvp(system,z,q,v):
    Jraw=system.jacobian_state(z,q); Jz=Jraw if sparse.issparse(Jraw) else np.asarray(Jraw,float); Jq=np.asarray(system.jacobian_parameter(z,q),float)
    return spsolve(Jz,-(Jq@np.asarray(v))) if sparse.issparse(Jz) else lu_solve(lu_factor(Jz),-(Jq@np.asarray(v)))
def solution_sensitivity_matrix(system,z,q):
    Jraw=system.jacobian_state(z,q); Jz=Jraw if sparse.issparse(Jraw) else np.asarray(Jraw,float); Jq=np.asarray(system.jacobian_parameter(z,q),float)
    return np.column_stack([spsolve(Jz,-Jq[:,i]) for i in range(Jq.shape[1])]) if sparse.issparse(Jz) else np.linalg.solve(Jz,-Jq)
def solution_sensitivity_jvps(system,z,q,V):
    """Solve a fixed residual-Jacobian factorization against multiple RHS."""
    Jraw=system.jacobian_state(z,q); J=Jraw if sparse.issparse(Jraw) else np.asarray(Jraw,float); Jq=np.asarray(system.jacobian_parameter(z,q),float); rhs=-(Jq@np.asarray(V).T)
    if sparse.issparse(J):
        from scipy.sparse.linalg import splu
        return splu(J.tocsc()).solve(rhs).T
    return lu_solve(lu_factor(J),rhs).T
def output_residual_jacobian_fd(system,z,q,v,delta=1e-6): return (system.residual(z+delta*v,q)-system.residual(z-delta*v,q))/(2*delta)
def input_residual_jacobian_fd(system,z,q,v,delta=1e-6): return (system.residual(z,q+delta*v)-system.residual(z,q-delta*v))/(2*delta)

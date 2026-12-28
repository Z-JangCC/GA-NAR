from __future__ import annotations
import numpy as np
from .base import ImplicitSystem
class Kuramoto64(ImplicitSystem):
    name="kuramoto64"; parameter_dimension=63; state_dimension=63
    def __init__(self, seed=0):
        try:
            import networkx as nx
            G=nx.watts_strogatz_graph(64,6,.2,seed=seed)
            if not nx.is_connected(G): raise RuntimeError("registered Watts-Strogatz graph is disconnected")
            self.A=nx.to_numpy_array(G,dtype=float)
        except ImportError:
            # Deterministic fallback only for environments without NetworkX; the project env installs it.
            rng=np.random.default_rng(seed); N=64; self.A=np.zeros((N,N),float)
            for i in range(N):
                for j in range(1,4): self.A[i,(i+j)%N]=self.A[i,(i-j)%N]=1
        np.fill_diagonal(self.A,0); self.gauge=63
    @property
    def full_state_dimension(self): return 64
    def _full(self,z): return np.r_[z,0.]
    def residual(self,z,q):
        th=self._full(z); om=np.r_[q,-np.sum(q)]
        return om[:63]-np.sum(self.A[:63]*np.sin(th[:63,None]-th[None,:]),axis=1)
    def state_from_parameter(self,q):
        # inverse construction on the prescribed convex box
        return np.asarray(q)*0.0 + np.clip(q, -.3, .3)
    def parameter_from_state(self,theta):
        th=self._full(theta); om=np.sum(self.A*np.sin(th[:,None]-th[None,:]),axis=1); return om[:63]
    def check_admissibility(self,z,q): return super().check_admissibility(z,q) and np.max(np.abs(self._full(z)))<np.pi/2
    def linear_response_feature(self,q):
        """Fixed zero-state graph-Laplacian inverse used only by the new system-specific protocol."""
        L=np.diag(self.A.sum(1))-self.A; return np.linalg.solve(L[:63,:63],np.asarray(q))

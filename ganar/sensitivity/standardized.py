from __future__ import annotations
import numpy as np
class StandardizedImplicitSystem:
    def __init__(self,system,q_stats,z_stats,residual_scale=None): self.system=system; self.q_stats=q_stats; self.z_stats=z_stats; self.residual_scale=np.ones(system.state_dimension) if residual_scale is None else np.asarray(residual_scale)
    def physical(self,x,y): return self.z_stats.inverse(y),self.q_stats.inverse(x)
    def residual(self,y,x):
        z,q=self.physical(x,y); return self.system.residual(z,q)/self.residual_scale
    def jacobian_state(self,y,x):
        z,q=self.physical(x,y); return np.diag(1/self.residual_scale)@self.system.jacobian_state(z,q)@np.diag(self.z_stats.scale)
    def jacobian_parameter(self,y,x):
        z,q=self.physical(x,y); return np.diag(1/self.residual_scale)@self.system.jacobian_parameter(z,q)@np.diag(self.q_stats.scale)
    def solution_sensitivity_jvp(self,y,x,v): return np.linalg.solve(self.jacobian_state(y,x),-self.jacobian_parameter(y,x)@v)

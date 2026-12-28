from __future__ import annotations
from abc import ABC
import numpy as np
class ImplicitSystem(ABC):
    name: str
    parameter_dimension: int
    state_dimension: int
    def residual(self,z,q): raise NotImplementedError
    def jacobian_state(self,z,q): return finite_difference_jacobian(lambda zz:self.residual(zz,q),z)
    def jacobian_parameter(self,z,q): return finite_difference_jacobian(lambda qq:self.residual(z,qq),q)
    def jacobian_parameter_action(self,z,q,v): return self.jacobian_parameter(z,q)@v
    def check_admissibility(self,z,q): return np.all(np.isfinite(z)) and np.all(np.isfinite(q))
    def reference_state(self): return np.zeros(self.state_dimension)
def finite_difference_jacobian(fn,x,eps=1e-6):
    x=np.asarray(x,float); y=np.asarray(fn(x)); J=np.empty((y.size,x.size))
    for i in range(x.size):
        h=eps*max(1,abs(x[i])); xp=x.copy(); xm=x.copy(); xp[i]+=h; xm[i]-=h; J[:,i]=(fn(xp)-fn(xm))/(2*h)
    return J

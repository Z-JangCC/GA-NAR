from __future__ import annotations
import numpy as np
from .base import ImplicitSystem
class AnisotropicQuartic:
    name="quartic"; parameter_dimension=16; state_dimension=1
    def __init__(self): self.a=np.linspace(1,2,16)
    def evaluate(self,x): x=np.asarray(x); return .25*np.sum(self.a*x**4,axis=-1)
    def jacobian(self,x): return self.a*np.asarray(x)**3
    def directional_variation(self,x,n,h): return self.a*(3*x*x*n+h*h*n**3)
    def response_score(self,x,n,h): return np.sum(self.directional_variation(x,n,h)**2)
    def analytic_moment(self):
        M=np.diag(self.a**2); return M/np.trace(M)
    def analytic_response_moment(self):
        T=np.diag(self.a**2); d=16; return (np.trace(T)*np.eye(d)+2*T)/(d*(d+2)*np.trace(T))

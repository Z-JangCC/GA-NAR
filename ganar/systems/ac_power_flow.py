from __future__ import annotations
import numpy as np
try:
    from pypower.api import case118
    from pypower.makeYbus import makeYbus
    from pypower.dSbus_dV import dSbus_dV
except Exception:
    case118=None
from .base import ImplicitSystem
class IEEE118ACPowerFlow(ImplicitSystem):
    """Pinned IEEE-118 AC power-flow residual with fixed PV/PQ sets."""
    name="ieee118_acpf"
    def __init__(self):
        if case118 is None: raise ImportError("pypower is required for IEEE-118")
        c=case118(); self.baseMVA=float(c['baseMVA']); self.bus=c['bus'].copy(); self.gen=c['gen'].copy(); self.branch=c['branch'].copy(); self.bus[:,0]-=1; self.gen[:,0]-=1; self.branch[:,:2]-=1
        self.n=118; self.slack=int(np.where(self.bus[:,1]==3)[0][0]); self.pv=np.where(self.bus[:,1]==2)[0]; self.pq=np.where(self.bus[:,1]==1)[0]; self.non_slack=np.array([i for i in range(self.n) if i!=self.slack]); self.load_buses=np.where((self.bus[:,1]!=3)&((np.abs(self.bus[:,2])+np.abs(self.bus[:,3]))>0))[0]; self.parameter_dimension=len(self.load_buses); self.state_dimension=len(self.non_slack)+len(self.pq); self.Ybus,_,_=makeYbus(self.baseMVA,self.bus,self.branch)
        self.Pg=np.zeros(self.n); self.Qg=np.zeros(self.n)
        for row in self.gen: self.Pg[int(row[0])]+=row[1]/self.baseMVA; self.Qg[int(row[0])]+=row[2]/self.baseMVA
        self.Pd0=self.bus[:,2]/self.baseMVA; self.Qd0=self.bus[:,3]/self.baseMVA
    def unpack(self,z):
        z=np.asarray(z); th=np.zeros(self.n); th[self.non_slack]=z[:len(self.non_slack)]; V=self.bus[:,7].copy(); V[self.pq]=z[len(self.non_slack):]; return th,V
    def residual(self,z,q):
        th,V=self.unpack(z); VV=V*np.exp(1j*th); S=VV*np.conj(self.Ybus@VV); ell=np.ones(self.n); ell[self.load_buses]=np.asarray(q); Psp=self.Pg-ell*self.Pd0; Qsp=self.Qg-ell*self.Qd0; return np.r_[Psp[self.non_slack]-S.real[self.non_slack],Qsp[self.pq]-S.imag[self.pq]]
    def jacobian_state(self,z,q):
        th,V=self.unpack(z); VV=V*np.exp(1j*th); dS_dVm,dS_dVa=dSbus_dV(self.Ybus,VV); dS_dVm=np.asarray(dS_dVm.toarray() if hasattr(dS_dVm,'toarray') else dS_dVm); dS_dVa=np.asarray(dS_dVa.toarray() if hasattr(dS_dVa,'toarray') else dS_dVa); rp=self.non_slack; rq=self.pq; ct=self.non_slack; cv=self.pq
        return np.block([[-dS_dVa.real[np.ix_(rp,ct)],-dS_dVm.real[np.ix_(rp,cv)]],[-dS_dVa.imag[np.ix_(rq,ct)],-dS_dVm.imag[np.ix_(rq,cv)]]])
    def jacobian_parameter(self,z,q):
        J=np.zeros((self.state_dimension,self.parameter_dimension))
        for j,b in enumerate(self.load_buses):
            k=np.where(self.non_slack==b)[0]
            if k.size: J[k[0],j]=-self.Pd0[b]
            kq=np.where(self.pq==b)[0]
            if kq.size: J[len(self.non_slack)+kq[0],j]=-self.Qd0[b]
        return J
    def reference_state(self): return np.r_[np.deg2rad(self.bus[self.non_slack,8]-self.bus[self.slack,8]),self.bus[self.pq,7]]

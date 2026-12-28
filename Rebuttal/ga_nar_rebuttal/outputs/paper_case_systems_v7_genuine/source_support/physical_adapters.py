"""Two-input sections of the paper's full-dimensional seven physical systems.

No state dimension is reduced. Scalar outputs are named physical state entries.
Field/Kuramoto batch Newton and heat sparse Newton accelerate the SAME residuals;
they are independently checked against the downloaded implementation.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import sys,ast,time,hashlib
ROOT=Path(__file__).resolve().parents[1]
REPO=Path(__file__).resolve().parents[5]/'ganar_reproducibility'
sys.dont_write_bytecode=True
for p in (ROOT/'tmp/project_runtime',ROOT/'tmp/torch_runtime',REPO/'src'):sys.path.insert(0,str(p))
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from implicit_surrogate.systems.synthetic.model import SyntheticImplicitSystem
from implicit_surrogate.systems.field_equilibria import CoupledDuffingEquilibriumSystem,AllenCahn2DEquilibriumSystem,ShallowWater2DFreeSurfaceSystem
from implicit_surrogate.systems.power_flow.rich_power_flow import RichIEEE118PowerFlowSystem

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class Section:
    def __init__(self):
        self.cache={};self.evaluations=0;self.max_residual=0.;self.started=time.time()
    def evaluate(self,xy):
        xy=np.asarray(xy,dtype=float);shape=xy.shape[:-1];flat=xy.reshape(-1,2)
        unique,inv=np.unique(flat,axis=0,return_inverse=True)
        keys=[tuple(row) for row in unique];missing=[i for i,k in enumerate(keys) if k not in self.cache]
        for start in range(0,len(missing),128):
            selected=missing[start:start+128]
            f,g=self._batch(unique[selected])
            if not np.isfinite(f).all() or not np.isfinite(g).all():raise RuntimeError('Nonfinite physical solve')
            for i,y,jac in zip(selected,f,g):self.cache[keys[i]]=(float(y),jac.copy())
            self.evaluations+=len(selected)
        f=np.array([self.cache[k][0] for k in keys])[inv].reshape(shape)
        g=np.array([self.cache[k][1] for k in keys])[inv].reshape(shape+(2,))
        return f,g
    def metadata(self):return {**self.info,'evaluations':self.evaluations,'maximum_equation_residual':self.max_residual,'seconds':time.time()-self.started}

class SyntheticSection(Section):
    def __init__(self):
        super().__init__();self.system=SyntheticImplicitSystem();c=self.system.nonlinear_projection_matrix
        # Fixed output z_1; use its strongest and weakest nonzero canonical modes.
        order=np.argsort(abs(c[:,0]));self.modes=[int(order[-1]),int(order[0])]
        self.B=c[self.modes].T*1.8;self.output=0
        self.info={'name':'Synthetic','equation':'(77)','physical_input_dimension':50,'physical_state_dimension':50,
            'section':'q = 1.8*u*C_row_strong + 1.8*v*C_row_weak, other modal inputs zero',
            'mode_indices_zero_based':self.modes,'scalar_output':'z_1','output_index':0,
            'input_domain_u_v':[-1,1],'source_files':[str(REPO/'src/implicit_surrogate/systems/synthetic/model.py')]}
    def _batch(self,xy):
        q=xy@self.B.T;z=self.system.solve_states(q);c=self.system.nonlinear_projection_matrix
        w=z@c.T;a=1/(1+.8/np.cosh(w)**2)-1
        g=self.B[0][None]+(a*c[:,0])@(c@self.B)
        residual=z+.8*np.tanh(w)@c-q;self.max_residual=max(self.max_residual,float(abs(residual).max()))
        return z[:,0],g
    def independent(self,xy):
        q=self.B@xy;z=self.system.solve_state(q)
        dz=la.solve(self.system.state_jacobian(z,q),self.B,assume_a='pos')
        return z[0],dz[0]

class PolynomialSection(Section):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='duffing':
            self.system=CoupledDuffingEquilibriumSystem();sites=[5,6];scale=1.8
            name='Coupled Duffing';eq='(78)'
            self.c2=np.zeros(16);self.c3=self.system.cubic_coefficient
        elif kind=='allen_cahn':
            self.system=AllenCahn2DEquilibriumSystem();sites=[27,28];scale=.8
            name='Allen–Cahn';eq='(79)'
            self.c2=np.zeros(64);self.c3=np.full(64,.55)
        else:
            self.system=ShallowWater2DFreeSurfaceSystem();sites=[27,28];scale=.35
            name='Shallow-water';eq='(80)'
            self.c2=np.full(64,.72);self.c3=np.full(64,.50)
        self.A=self.system.linear_operator;self.dim=len(self.A);self.output=sites[0]
        self.B=np.eye(self.dim)[:,sites]*scale
        self.info={'name':name,'equation':eq,'physical_input_dimension':self.dim,'physical_state_dimension':self.dim,
            'section':f'q = {scale}*u*e_{sites[0]+1} + {scale}*v*e_{sites[1]+1}; remaining forcing entries zero',
            'scalar_output':f'z_{self.output+1}','output_index':self.output,'input_domain_u_v':[-1,1],
            'population_note':'Admissible two-site forcing section; not a reproduction of the original training sampling population.',
            'source_files':[str(REPO/'src/implicit_surrogate/systems/field_equilibria.py')]}
    def _batch(self,xy):
        q=xy@self.B.T;z=la.solve(self.A,q.T,assume_a='pos').T
        for iteration in range(40):
            r=z@self.A.T+self.c2*z*z+self.c3*z**3-q
            norms=abs(r).max(axis=1);active=norms>2e-12
            if not active.any():break
            zz=z[active];J=np.broadcast_to(self.A,(len(zz),self.dim,self.dim)).copy()
            di=np.arange(self.dim);J[:,di,di]+=2*self.c2*zz+3*self.c3*zz*zz
            step=np.linalg.solve(J,r[active,:,None])[...,0]
            candidate=zz-step
            for _ in range(12):
                rc=candidate@self.A.T+self.c2*candidate**2+self.c3*candidate**3-q[active]
                bad=abs(rc).max(axis=1)>norms[active]
                if not bad.any():break
                step[bad]*=.5;candidate[bad]=zz[bad]-step[bad]
            z[active]=candidate
        else:raise RuntimeError('Field Newton failed')
        r=z@self.A.T+self.c2*z*z+self.c3*z**3-q
        self.max_residual=max(self.max_residual,float(abs(r).max()))
        if abs(r).max()>1e-10:raise RuntimeError('Field residual exceeds paper tolerance')
        J=np.broadcast_to(self.A,(len(z),self.dim,self.dim)).copy();di=np.arange(self.dim)
        J[:,di,di]+=2*self.c2*z+3*self.c3*z*z
        dz=np.linalg.solve(J,np.broadcast_to(self.B,(len(z),)+self.B.shape))
        if self.kind=='shallow_water' and (1+z).min()<=0:raise RuntimeError('Nonpositive shallow-water depth')
        return z[:,self.output],dz[:,self.output]
    def independent(self,xy):
        q=self.B@xy;z=self.system.solve_state(q,tolerance=1e-12)
        dz=la.solve(self.system.state_jacobian(z,q),self.B,assume_a='pos')
        return z[self.output],dz[self.output]

class IEEESection(Section):
    def __init__(self):
        super().__init__();self.system=RichIEEE118PowerFlowSystem();s=self.system
        self.q0=s.base_parameter;self.B=np.zeros((36,2));self.B[0,0]=.4;self.B[6,1]=.4
        pq=s.full_system.pq_bus_indices;p_rows=s.full_system.nonreference_bus_indices
        valid=[]
        for bus in pq:
            full_index=len(p_rows)+int(np.flatnonzero(pq==bus)[0])
            found=np.flatnonzero(s.reduced.retained_state_indices==full_index)
            if s.bus_zone[bus]==0 and len(found):valid.append((s.full_system.base_p_demand[bus],int(bus),int(found[0])))
        _,self.bus,self.output=max(valid)
        self.info={'name':'IEEE-118 rich','equation':'(81); common AC equations of P1',
            'physical_input_dimension':36,'physical_state_dimension':int(s.state_dimension),
            'section':'regional load multipliers 1 and 7: lambda_1=1+0.4*u, lambda_7=1+0.4*v; other controls at reference',
            'scalar_output':f'voltage magnitude at bus {int(s.bus_numbers[self.bus])}',
            'output_index':self.output,'input_domain_u_v':[-1,1],
            'deduplication_note':'One IEEE-118 figure, using E.1 rich-control parameterization, not claiming the P1 load-only parameterization is identical.',
            'source_files':[str(REPO/'src/implicit_surrogate/systems/power_flow/rich_power_flow.py'),str(REPO/'src/implicit_surrogate/systems/power_flow/equations.py')]}
    def _one(self,xy):
        q=self.q0+self.B@xy;s=self.system
        z=s.continue_to_parameter(q);r=s.residual(z,q)
        self.max_residual=max(self.max_residual,float(abs(r).max()))
        if abs(r).max()>2e-9:raise RuntimeError('Power-flow residual too large')
        dz=la.solve(s.state_jacobian(z,q),-s.parameter_jacobian(z,q)@self.B)
        return z[self.output],dz[self.output]
    def _batch(self,xy):
        values=[self._one(p) for p in xy]
        return np.array([p[0] for p in values]),np.array([p[1] for p in values])
    def independent(self,xy):return self._one(xy)

class KuramotoSection(Section):
    def __init__(self):
        super().__init__();import networkx as nx
        self.graph=nx.watts_strogatz_graph(64,6,.2,seed=0);self.A=nx.to_numpy_array(self.graph,dtype=float)
        self.edges=np.array(list(self.graph.edges()),dtype=int);i,j=self.edges.T
        incidence=np.zeros((len(i),63))
        for k,(a,b) in enumerate(self.edges):
            if a<63:incidence[k,a]=1
            if b<63:incidence[k,b]=-1
        self.D=incidence;self.L=incidence.T@incidence
        self.B=np.eye(63)[:,[0,32]]*.75;self.output=0
        self.info={'name':'Kuramoto-64','equation':'(87)–(90)','physical_input_dimension':63,'physical_state_dimension':63,
            'section':'omega_1=0.75*u, omega_33=0.75*v; other non-slack frequencies zero; theta_64=0',
            'scalar_output':'phase theta_1 (radians)','output_index':0,'input_domain_u_v':[-1,1],
            'graph':'Watts–Strogatz(64,6,0.2), seed=0 from supplied registered residual; K=1',
            'source_files':[str(REPO/'src/ganar_lw_independent/physics_satisfaction.py')]}
    def _batch(self,xy):
        omega=xy@self.B.T;z=la.solve(self.L,omega.T,assume_a='pos').T
        D=self.D
        for _ in range(20):
            phase=z@D.T;r=np.sin(phase)@D-omega
            active=abs(r).max(axis=1)>2e-12
            if not active.any():break
            J=np.einsum('ei,be,ej->bij',D,np.cos(phase[active]),D,optimize=True)
            z[active]-=np.linalg.solve(J,r[active,:,None])[...,0]
        else:raise RuntimeError('Kuramoto Newton failed')
        phase=z@D.T;r=np.sin(phase)@D-omega
        self.max_residual=max(self.max_residual,float(abs(r).max()))
        if abs(phase).max()>=np.pi/2:raise RuntimeError('Kuramoto branch outside stable small-angle regime')
        J=np.einsum('ei,be,ej->bij',D,np.cos(phase),D,optimize=True)
        dz=np.linalg.solve(J,np.broadcast_to(self.B,(len(z),)+self.B.shape))
        return z[:,0],dz[:,0]
    def independent(self,xy):
        # Generic original solver uses slack node 0: permute paper node 64 to 0.
        from nonlinear_geometry.systems import KuramotoSystem
        perm=np.r_[63,np.arange(63)];s=KuramotoSystem(64,injection_scale=1.,adjacency=self.A[np.ix_(perm,perm)])
        omega=self.B@xy;z,diag=s.solve(omega,tol=1e-12)
        theta=np.r_[z,0.];diff=theta[:,None]-theta[None,:]
        weighted=self.A*np.cos(diff);J=(np.diag(weighted.sum(axis=1))-weighted)[:63,:63]
        return z[0],la.solve(J,self.B,assume_a='pos')[0]

class HeatSection(Section):
    def __init__(self):
        super().__init__();source=REPO/'src/ganar_lw_independent/physics_satisfaction.py'
        tree=ast.parse(source.read_text(encoding='utf-8'));node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_ExactHeatFEM')
        scope={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
        self.original=scope['_ExactHeatFEM']();fem=self.original
        self.ints=fem.elem_int;self.mask=self.ints>=0;self.safe=np.maximum(self.ints,0);self.N=fem.quad_N;self.w=fem.quad_w
        self.S=np.einsum('eai,ebi->eab',fem.elem_grads,fem.elem_grads)
        self.mass=np.einsum('eg,ega,egb->eab',self.w,self.N,self.N);self.area=self.w.sum(axis=1)
        xy=fem.quad_xy
        basis=np.stack([np.sin(a*np.pi*xy[...,0])*np.sin(b*np.pi*xy[...,1]) for a,b in fem.modes],axis=-1)
        local0=10*np.einsum('eg,ega->ea',self.w,self.N)
        localB=.5*np.einsum('eg,egk,ega->eak',self.w,basis,self.N)
        self.rhs0=self._assemble_vector(local0);self.rhsB=np.zeros((529,16))
        for k in range(16):self.rhsB[:,k]=self._assemble_vector(localB[:,:,k])
        ii=np.broadcast_to(self.ints[:,:,None],(len(self.ints),3,3));jj=np.broadcast_to(self.ints[:,None,:],ii.shape)
        self.jmask=(ii>=0)&(jj>=0);self.rows=ii[self.jmask];self.cols=jj[self.jmask]
        self.B=np.eye(16)[:,[0,1]];self.output=(6-1)*23+(6-1)
        self.base=np.zeros(529);self.base=self._solve(np.zeros(16),np.zeros(529))
        J=self._residual_jacobian(self.base,np.zeros(16))[1]
        self.base_sensitivity=sla.splu(J).solve(self.rhsB@self.B)
        self.info={'name':'Nonlinear heat conduction','equation':'(91)–(95)',
            'physical_input_dimension':16,'physical_state_dimension':529,
            'section':'source coefficients q_11=u, q_12=v; remaining q_ab=0; unchanged 24x24 triangular grid',
            'scalar_output':'temperature T(0.25,0.25)','output_index':self.output,'input_domain_u_v':[-1,1],
            'source_files':[str(source)],'quadrature':'same registered seven-point degree-5 triangular FEM quadrature',
            'solver':'sparse Newton using exactly differentiated registered element residual'}
    def _assemble_vector(self,local):
        result=np.zeros(529)
        np.add.at(result,self.ints[self.mask],local[self.mask]);return result
    def _residual_jacobian(self,z,q):
        ze=z[self.safe]*self.mask
        Tg=np.einsum('ega,ea->eg',self.N,ze)
        mz=np.einsum('eab,eb->ea',self.mass,ze);sz=np.einsum('eab,eb->ea',self.S,ze)
        coefficient=self.area+np.sum(ze*mz,axis=1)
        local=coefficient[:,None]*sz+.1*np.einsum('eg,ega->ea',self.w*Tg**3,self.N)
        residual=self._assemble_vector(local)-self.rhs0-self.rhsB@q
        jac=coefficient[:,None,None]*self.S+2*sz[:,:,None]*mz[:,None,:]+.3*np.einsum('eg,ega,egb->eab',self.w*Tg*Tg,self.N,self.N)
        matrix=sp.coo_matrix((jac[self.jmask],(self.rows,self.cols)),shape=(529,529)).tocsc()
        return residual,matrix
    def _solve(self,q,initial):
        z=initial.copy()
        for _ in range(20):
            r,J=self._residual_jacobian(z,q);norm=abs(r).max()
            if norm<2e-12:
                self.max_residual=max(self.max_residual,float(norm));return z
            step=sla.spsolve(J,r);alpha=1.
            for __ in range(14):
                candidate=z-alpha*step;rc,_=self._residual_jacobian(candidate,q)
                if abs(rc).max()<norm:break
                alpha*=.5
            z=candidate
        raise RuntimeError('Heat FEM Newton did not converge')
    def _batch(self,xy):
        f=[];g=[]
        for p in xy:
            q=self.B@p;z=self._solve(q,self.base+self.base_sensitivity@p)
            r,J=self._residual_jacobian(z,q);dz=sla.splu(J).solve(self.rhsB@self.B)
            f.append(z[self.output]);g.append(dz[self.output])
        return np.array(f),np.array(g)
    def independent(self,xy):
        q=self.B@xy;z=self._solve(q,self.base+self.base_sensitivity@xy)
        original_r=self.original.residual(z,q)
        if abs(original_r).max()>1e-10:raise RuntimeError('Registered heat FEM residual disagrees')
        # Independent finite difference of the original element residual.
        eps=2e-6;_,J=self._residual_jacobian(z,q)
        direction=np.sin(np.arange(529)+1);direction/=np.linalg.norm(direction)
        fd=(self.original.residual(z+eps*direction,q)-self.original.residual(z-eps*direction,q))/(2*eps)
        if np.max(abs(fd-J@direction))>2e-7:raise RuntimeError('Heat Jacobian directional check failed')
        dz=sla.splu(J).solve(self.rhsB@self.B)
        return z[self.output],dz[self.output]

REGISTRY={'synthetic':SyntheticSection,'duffing':lambda:PolynomialSection('duffing'),
 'allen_cahn':lambda:PolynomialSection('allen_cahn'),'shallow_water':lambda:PolynomialSection('shallow_water'),
 'ieee118':IEEESection,'kuramoto':KuramotoSection,'heat':HeatSection}

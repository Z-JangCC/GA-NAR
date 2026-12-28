from __future__ import annotations
import numpy as np
from .base import ImplicitSystem
class NonlinearHeatFEM(ImplicitSystem):
    name="nonlinear_heat_fem"; parameter_dimension=16; state_dimension=529
    def __init__(self, grid=24):
        self.grid=grid; self.n=grid-1; self.homotopy_lambda=1.0; self._lap=self._build_laplacian()
        xy=np.linspace(1/grid,(grid-1)/grid,self.n); X,Y=np.meshgrid(xy,xy,indexing='ij'); self.coords=np.c_[X.ravel(),Y.ravel()]
        self.modes=np.array([(a,b) for a in range(1,5) for b in range(1,5)])
        self.basis=np.stack([np.sin(a*np.pi*self.coords[:,0])*np.sin(b*np.pi*self.coords[:,1]) for a,b in self.modes],1)
        self._build_fem_geometry()
    def _build_fem_geometry(self):
        # Degree-5 Dunavant rule on the reference triangle.
        self.quad=np.array([[1/3,1/3,0.225000000000000],[0.470142064105115,0.470142064105115,0.132394152788506],[0.470142064105115,0.059715871789770,0.132394152788506],[0.059715871789770,0.470142064105115,0.132394152788506],[0.101286507323456,0.101286507323456,0.125939180544827],[0.101286507323456,0.797426985353087,0.125939180544827],[0.797426985353087,0.101286507323456,0.125939180544827]])
        self.elements=[]; h=1/self.grid
        def node(i,j): return i*(self.grid+1)+j
        for i in range(self.grid):
            for j in range(self.grid):
                self.elements += [(np.array([node(i,j),node(i+1,j),node(i+1,j+1)]),),(np.array([node(i,j),node(i+1,j+1),node(i,j+1)]),)]
        self.elements=[e[0] for e in self.elements]; self.full_to_int={node(i,j):(i-1)*self.n+(j-1) for i in range(1,self.grid) for j in range(1,self.grid)}
        self.elem_data=[]
        for nodes in self.elements:
            ij=np.array([(u//(self.grid+1),u%(self.grid+1)) for u in nodes]); xy=ij*h; x1,x2,x3=xy; B=np.array([[x2[0]-x1[0],x3[0]-x1[0]],[x2[1]-x1[1],x3[1]-x1[1]]]); det=np.linalg.det(B); invB=np.linalg.inv(B); grads=np.c_[invB.T@np.array([-1.,-1.]),invB.T@np.array([1.,0.]),invB.T@np.array([0.,1.])].T; pts=[]
            for a,b,w in self.quad: pts.append((x1+B@np.array([a,b]),np.array([1-a-b,a,b]),0.5*w*abs(det)))
            self.elem_data.append((nodes,grads,pts))
        self.elem_nodes=np.asarray(self.elements,dtype=int)
        self.elem_int=np.full_like(self.elem_nodes,-1)
        for e,nodes in enumerate(self.elem_nodes):
            for a,u in enumerate(nodes):
                if u in self.full_to_int:self.elem_int[e,a]=self.full_to_int[u]
        self.elem_grads=np.asarray([x[1] for x in self.elem_data])
        self.quad_xy=np.asarray([[p[0] for p in x[2]] for x in self.elem_data])
        self.quad_N=np.asarray([[p[1] for p in x[2]] for x in self.elem_data])
        self.quad_w=np.asarray([[p[2] for p in x[2]] for x in self.elem_data])
    def _build_laplacian(self):
        n=self.n; L=np.zeros((n*n,n*n))
        for i in range(n):
            for j in range(n):
                k=i*n+j; L[k,k]=4
                for di,dj in ((-1,0),(1,0),(0,-1),(0,1)):
                    ii,jj=i+di,j+dj
                    if 0<=ii<n and 0<=jj<n: L[k,ii*n+jj]=-1
        return L
    def source(self,q): return 10*(1+.05*self.basis@np.asarray(q))
    def residual(self,z,q):
        z=np.asarray(z); q=np.asarray(q); tv=np.zeros((len(self.elem_int),3)); mask=self.elem_int>=0; tv[mask]=z[self.elem_int[mask]]
        gradT=np.einsum('eai,ea->ei',self.elem_grads,tv); Tg=np.einsum('ega,ea->eg',self.quad_N,tv)
        x=self.quad_xy; f=self.homotopy_lambda*10*(1+.05*np.einsum('egk, k->eg',np.stack([np.sin(a*np.pi*x[...,0])*np.sin(b*np.pi*x[...,1]) for a,b in self.modes],axis=-1),q))
        gradterm=np.einsum('eai,ei->ea',self.elem_grads,gradT)
        local=self.quad_w[...,None]*((1+Tg*Tg)[...,None]*gradterm[:,None,:]+.1*Tg[...,None]**3*self.quad_N-f[...,None]*self.quad_N)
        out=np.zeros(self.state_dimension)
        for a in range(3):
            good=self.elem_int[:,a]>=0; np.add.at(out,self.elem_int[good,a],local[good,:,a].sum(1))
        return out
    def jacobian_state(self,z,q):
        z=np.asarray(z); tv=np.zeros((len(self.elem_int),3)); mask=self.elem_int>=0; tv[mask]=z[self.elem_int[mask]]; gradT=np.einsum('eai,ea->ei',self.elem_grads,tv); Tg=np.einsum('ega,ea->eg',self.quad_N,tv)
        grad_dot=np.einsum('eai,ebi->eab',self.elem_grads,self.elem_grads); gradT_dot=np.einsum('ei,ebi->eb',gradT,self.elem_grads)
        local=(self.quad_w[...,None,None]*((1+Tg*Tg)[:,:,None,None]*grad_dot[:,None,:,:]+2*Tg[:,:,None,None]*gradT_dot[:,None,:,None]*self.quad_N[:,:,None,:]+.3*Tg[:,:,None,None]**2*self.quad_N[:,:,:,None]*self.quad_N[:,:,None,:])).sum(1)
        from scipy.sparse import coo_matrix
        rows=[]; cols=[]; vals=[]
        for a in range(3):
            for b in range(3):
                good=(self.elem_int[:,a]>=0)&(self.elem_int[:,b]>=0); rows.append(self.elem_int[good,a]); cols.append(self.elem_int[good,b]); vals.append(local[good,a,b])
        return coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(self.state_dimension,self.state_dimension)).tocsr()
    def jacobian_parameter(self,z,q):
        x=self.quad_xy; basis=np.stack([np.sin(a*np.pi*x[...,0])*np.sin(b*np.pi*x[...,1]) for a,b in self.modes],axis=-1); local=-self.quad_w[...,None,None]*self.homotopy_lambda*10*.05*self.quad_N[..., :,None]*basis[...,None,:]
        J=np.zeros((self.state_dimension,16))
        for a in range(3):
            good=self.elem_int[:,a]>=0; J_part=local[good,:,a,:].sum(1); np.add.at(J,self.elem_int[good,a],J_part)
        return J
    def check_admissibility(self,z,q): return super().check_admissibility(z,q)
    def linear_response_feature(self,q):
        """Linear FEM response around T=0 for the fixed source parameterization."""
        from scipy.sparse.linalg import spsolve
        z0=np.zeros(self.state_dimension); return spsolve(self.jacobian_state(z0,q),-self.residual(z0,q))

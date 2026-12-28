from __future__ import annotations
import numpy as np
def project_simplex(v):
    v=np.asarray(v,float); u=np.sort(v)[::-1]; css=np.cumsum(u); rho=np.nonzero(u*np.arange(1,len(v)+1)>css-1)[0][-1]; theta=(css[rho]-1)/(rho+1); return np.maximum(v-theta,0)
def project_response_operator(S):
    S=(np.asarray(S)+np.asarray(S).T)/2; tr=np.trace(S); G=S/tr if tr>0 else np.eye(S.shape[0])/S.shape[0]; d=G.shape[0]; K=((d+2)*G-np.eye(d))/2; vals,V=np.linalg.eigh(K); lam=project_simplex(vals); ix=np.argsort(lam)[::-1]; lam=lam[ix]; V=V[:,ix]; return V@np.diag(lam)@V.T,lam,V
def extract_dominant_response_subspace(M,mass=.90):
    vals,V=np.linalg.eigh((M+M.T)/2); ix=np.argsort(vals)[::-1]; vals=vals[ix]; V=V[:,ix]; r=int(np.searchsorted(np.cumsum(vals),mass*vals.sum())+1); return V[:,:r]@V[:,:r].T,r,vals

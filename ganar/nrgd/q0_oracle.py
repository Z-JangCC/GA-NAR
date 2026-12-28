from __future__ import annotations
import numpy as np
from ..protocol.rng import scientific_rng
from ..systems.quartic_oracle import AnisotropicQuartic
def q0_centers(n=1024): return scientific_rng("geometry_order","quartic").uniform(-np.sqrt(3),np.sqrt(3),(n,16))
def q0_directions(n,half=8):
    g=scientific_rng("sphere_direction","quartic").normal(size=(n,half,16)); return g/np.linalg.norm(g,axis=-1,keepdims=True)
def q0_hutchinson(n,half=8): return scientific_rng("hutchinson","quartic").choice([-1.,1.],size=(n,half,16))
def q0_finite_scale_scores(x,directions,h=.01):
    s=AnisotropicQuartic(); x=np.asarray(x); n=np.asarray(directions); delta=np.asarray([s.directional_variation(x,nj,h) for nj in n]); return np.mean(np.sum(delta**2,axis=-1),axis=-1)
def q0_analytical_moment(): return AnisotropicQuartic().analytic_moment()
def verify_q0_formula(n=16):
    s=AnisotropicQuartic(); rng=scientific_rng("q0_verify"); x=rng.uniform(-1,1,16); direction=rng.normal(size=16); direction/=np.linalg.norm(direction); h=0.003; lhs=s.directional_variation(x,direction,h); xp=x+h*direction; xm=x-h*direction; fd=(s.jacobian(xp)-s.jacobian(xm))/(2*h); return float(np.max(np.abs(lhs-fd)))

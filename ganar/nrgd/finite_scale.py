from __future__ import annotations
import numpy as np
from ..sensitivity import solution_sensitivity_jvp,solution_sensitivity_jvps
from ..solvers import continue_from_center

def finite_scale_jacobian_variation(system,z_center,q_center,direction,h,hutchinson=None):
    qp=np.asarray(q_center)+h*np.asarray(direction); qm=np.asarray(q_center)-h*np.asarray(direction)
    tp,okp,_=continue_from_center(system,z_center,q_center,qp); tm,okm,_=continue_from_center(system,z_center,q_center,qm)
    if not(okp and okm): return None,False
    zp,zm=tp[-1][0],tm[-1][0]
    if hutchinson is None:
        Jp=system.jacobian_state(zp,qp); Jqp=system.jacobian_parameter(zp,qp); Jm=system.jacobian_state(zm,qm); Jqm=system.jacobian_parameter(zm,qm)
        return (np.linalg.solve(Jp,-Jqp)-np.linalg.solve(Jm,-Jqm))/(2*h),True
    jp=solution_sensitivity_jvps(system,zp,qp,hutchinson); jm=solution_sensitivity_jvps(system,zm,qm,hutchinson)
    return (jp-jm)/(2*h),True

def estimate_directional_response_score(system,z,q,n,h,hutchinson):
    d,valid=finite_scale_jacobian_variation(system,z,q,n,h,hutchinson)
    return float(np.mean(np.sum(np.asarray(d)**2,axis=-1))) if valid else np.nan

def standardized_finite_scale_response(system,z_center,q_center,q_scale,z_scale,direction,h,hutchinson):
    """Finite-scale Jacobian variation in train-standardized coordinates."""
    direction=np.asarray(direction); q_scale=np.asarray(q_scale); z_scale=np.asarray(z_scale)
    qp=np.asarray(q_center)+h*q_scale*direction; qm=np.asarray(q_center)-h*q_scale*direction
    tp,okp,_=continue_from_center(system,z_center,q_center,qp); tm,okm,_=continue_from_center(system,z_center,q_center,qm)
    if not(okp and okm): return None,False
    zp,zm=tp[-1][0],tm[-1][0]; out=[]
    vp=q_scale*np.asarray(hutchinson); jp=solution_sensitivity_jvps(system,zp,qp,vp)/z_scale; jm=solution_sensitivity_jvps(system,zm,qm,vp)/z_scale
    return (jp-jm)/(2*h),True

def estimate_standardized_response_score(system,z,q,q_scale,z_scale,n,h,hutchinson):
    delta,valid=standardized_finite_scale_response(system,z,q,q_scale,z_scale,n,h,hutchinson)
    return (float(np.mean(np.sum(delta**2,axis=-1))) if valid else np.nan),valid
def estimate_standardized_response_scores(system,z,q,q_scale,z_scale,n,h,hutchinson):
    delta,valid=standardized_finite_scale_response(system,z,q,q_scale,z_scale,n,h,hutchinson)
    return (np.sum(delta**2,axis=-1) if valid else None),valid

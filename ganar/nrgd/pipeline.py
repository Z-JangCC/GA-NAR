from __future__ import annotations
import numpy as np
from .finite_scale import estimate_directional_response_score,estimate_standardized_response_score
from .response_moment import estimate_global_response_moment
from .dominant_subspace import project_response_operator,extract_dominant_response_subspace
from .local_descriptors import estimate_local_response_intensity
class NonlinearResponseGeometryDecomposition:
    """Protocol-facing orchestration object for NRGD geometry construction."""
    def __init__(self,system,scale=.01): self.system=system; self.scale=scale; self.resolved=False
    def fit(self,centers,states,banks):
        scores=[]
        for q,z,directions,hutch in zip(centers,states,banks.directions,banks.hutchinson):
            scores.append([estimate_directional_response_score(self.system,z,q,n,self.scale,hutch) for n in directions])
        self.scores=np.nan_to_num(np.asarray(scores)); self.directions=banks.directions; self.moment=estimate_global_response_moment(self.scores,self.directions); self.projected_operator,self.eigenvalues,_=project_response_operator(self.moment); self.projector,self.rank,self.eigenvalues=extract_dominant_response_subspace(self.projected_operator); self.rho,self.rho_normalizer=estimate_local_response_intensity(self.scores,centers.shape[1]); self.resolved=True; return self
    def descriptor(self,index): return self.projector,self.rho[index]
    def fit_standardized(self,x_centers,q_centers,z_centers,q_scale,z_scale,banks):
        scores=[]
        for q,z,directions,hutch in zip(q_centers,z_centers,banks.directions,banks.hutchinson):
            scores.append([estimate_standardized_response_score(self.system,z,q,q_scale,z_scale,n,self.scale,hutch)[0] for n in directions])
        self.scores=np.nan_to_num(np.asarray(scores)); self.directions=banks.directions; self.moment=estimate_global_response_moment(self.scores,self.directions); self.projected_operator,self.eigenvalues,_=project_response_operator(self.moment); self.projector,self.rank,self.eigenvalues=extract_dominant_response_subspace(self.projected_operator); self.rho,self.rho_normalizer=estimate_local_response_intensity(self.scores,banks.directions.shape[-1]); self.resolved=True; return self

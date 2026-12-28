from __future__ import annotations
import numpy as np
def estimate_global_response_moment(scores,directions):
    scores=np.asarray(scores); directions=np.asarray(directions); S=np.einsum('nk,nki,nkj->ij',scores,directions,directions)/max(1,scores.shape[0]); return (S+S.T)/2

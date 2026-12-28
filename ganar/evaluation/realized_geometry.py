from __future__ import annotations
import numpy as np
def evaluate_realized_geometry(physical_scores,neural_scores,directions,rank):
    def moment(s):
        M=np.einsum('nk,nki,nkj->ij',s,directions,directions)/len(s); return (M+M.T)/2
    Pg=moment(physical_scores); Pn=moment(neural_scores); vg,Vg=np.linalg.eigh(Pg); vn,Vn=np.linalg.eigh(Pn); pg=Vg[:,-rank:]@Vg[:,-rank:].T; pn=Vn[:,-rank:]@Vn[:,-rank:].T
    return {"D_sub_pen":float(1-np.trace(pg@pn)/rank),"D_int":float(np.median(np.abs(np.log((np.mean(neural_scores,1)+1e-12)/(np.mean(physical_scores,1)+1e-12)))))}

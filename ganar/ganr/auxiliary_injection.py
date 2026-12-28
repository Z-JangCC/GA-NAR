from __future__ import annotations
import torch
def auxiliary_injection(rho,pi,er,ep):
    return rho[:,None]*(torch.sqrt(pi[:,0:1])*er+torch.sqrt(pi[:,1:2])*ep)

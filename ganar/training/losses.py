from __future__ import annotations
import torch
def prediction_loss(pred,target): return torch.mean((pred-target)**2)
def intensity_loss(pred,target): return torch.mean((pred-target)**2)
def allocation_loss(pred,target): return torch.mean(1-torch.sum(torch.sqrt(torch.clamp(pred,0,1)*torch.clamp(target,0,1)),dim=-1))
def combined_loss(pred,target,rho=None,rho_target=None,pi=None,pi_target=None):
    loss=prediction_loss(pred,target)
    if rho is not None and rho_target is not None: loss=loss+intensity_loss(rho,rho_target)
    if pi is not None and pi_target is not None: loss=loss+allocation_loss(pi,pi_target)
    return loss

from __future__ import annotations
import torch
def initialize_deterministic(model,seed=0):
    torch.manual_seed(seed)
    for p in model.parameters():
        if p.ndim>1: torch.nn.init.xavier_uniform_(p)
        else: torch.nn.init.zeros_(p)
    return model

def initialize_registered(model):
    """Registered dense initialization: Xavier-uniform weights and zero biases."""
    from torch import nn
    for module in model.modules():
        if isinstance(module,(nn.Linear,nn.Conv1d,nn.Conv2d,nn.Conv3d)):
            nn.init.xavier_uniform_(module.weight,gain=1.0)
            if module.bias is not None: nn.init.zeros_(module.bias)
    # The geometry allocation output heads are explicitly zero-initialized by protocol.
    if hasattr(model,'head'):
        nn.init.zeros_(model.head.rho.weight); nn.init.zeros_(model.head.rho.bias); nn.init.zeros_(model.head.pi.weight); nn.init.zeros_(model.head.pi.bias)
        if getattr(model.head, 'beta', None) is not None:
            nn.init.zeros_(model.head.beta.weight); nn.init.zeros_(model.head.beta.bias)
    return model

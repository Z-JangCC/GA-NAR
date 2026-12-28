from __future__ import annotations
import torch
from torch import nn


class SwiGLUBlock(nn.Module):
    def __init__(self,h=128,ff=256):
        super().__init__()
        self.a=nn.Linear(h,ff)
        self.b=nn.Linear(h,ff)
        self.c=nn.Linear(ff,h)

    def forward(self, x, modulation=None, return_diagnostics=False):
        base_gate = self.a(x)
        gate = base_gate if modulation is None else base_gate + modulation
        value = self.b(x)
        activation = torch.nn.functional.silu(gate)
        out = x + self.c(activation * value)
        if return_diagnostics:
            return out, {"base_gate": base_gate, "gate": gate,
                         "activation": activation, "value": value}
        return out


class SwiGLUBackbone(nn.Module):
    def __init__(self,h=128,ff=256,blocks=4):
        super().__init__()
        self.blocks=nn.ModuleList([SwiGLUBlock(h,ff) for _ in range(blocks)])

    def forward(self, x, modulations=None, return_diagnostics=False):
        diagnostics = []
        for i, block in enumerate(self.blocks):
            modulation = None if modulations is None else modulations[:, i, :]
            if return_diagnostics:
                x, diag = block(x, modulation, return_diagnostics=True)
                diagnostics.append(diag)
            else:
                x = block(x, modulation)
        return (x, diagnostics) if return_diagnostics else x

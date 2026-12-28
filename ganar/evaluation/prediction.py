from __future__ import annotations
import numpy as np, torch
def evaluate_prediction(model,x,y,system=None,q=None):
    dtype=next(model.parameters()).dtype
    with torch.no_grad(): pred=model(torch.as_tensor(x,dtype=dtype)).detach().cpu().numpy()
    return {"mse_std":float(np.mean((pred-y)**2)),"pred":pred}
def evaluate_model(model,x,y): return evaluate_prediction(model,x,y)

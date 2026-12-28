from __future__ import annotations
import numpy as np
from ..protocol.rng import scientific_rng
def build_random_projector(d,rank,namespace="random_projector"):
    Q,_=np.linalg.qr(scientific_rng("random_subspace",namespace).normal(size=(d,rank))); return Q@Q.T
class RandomProjectorControl:
    def __init__(self,d,rank,namespace="random_projector"): self.projector=build_random_projector(d,rank,namespace)

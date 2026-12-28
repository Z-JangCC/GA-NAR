from __future__ import annotations
from .baselines import ParameterMatchedReLU,ParameterMatchedSwiGLU
from .ganar import (GeometryAdaptiveNonlinearRepresentation, GANRPred, GANRInt,
                    GANRAlloc, GANRUniformDepth, GANRPreBackbone)
from .fno import FourierNeuralOperatorBaseline
MODEL_REGISTRY={"pm_relu":ParameterMatchedReLU,"pm_swiglu":ParameterMatchedSwiGLU,
                "ganar":GeometryAdaptiveNonlinearRepresentation,
                "ganr_pred":GANRPred,"ganr_int":GANRInt,"ganr_alloc":GANRAlloc,
                "ganar_uniformdepth":GANRUniformDepth,
                "ganar_prebackbone":GANRPreBackbone,
                "fno":FourierNeuralOperatorBaseline}
def create_model(name,**kwargs): return MODEL_REGISTRY[name](**kwargs)

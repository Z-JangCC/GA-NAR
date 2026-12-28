from __future__ import annotations
import hashlib
import numpy as np

PROTOCOL = "ganar-main-protocol"
MASTER_SEED = 20260922

def derived_seed(namespace: str, object_id: str = "") -> int:
    raw = f"{PROTOCOL}|{MASTER_SEED}|{namespace}|{object_id}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big", signed=False)

def scientific_rng(namespace: str, object_id: str = "") -> np.random.Generator:
    return np.random.Generator(np.random.PCG64DXSM(derived_seed(namespace, object_id)))

def seed_everything(seed: int) -> None:
    import random
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass

from __future__ import annotations
import hashlib, json, platform, subprocess, sys
from pathlib import Path
import numpy as np
from .rng import PROTOCOL, MASTER_SEED

def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
def object_hash(obj) -> str:
    if isinstance(obj, np.ndarray):
        return sha256_bytes(np.ascontiguousarray(obj).tobytes())
    return sha256_bytes(json.dumps(obj, sort_keys=True, default=str).encode())
def protocol_hash(path: str | Path = "protocol.yaml") -> str:
    p = Path(path)
    return sha256_bytes(p.read_bytes()) if p.exists() else sha256_bytes(PROTOCOL.encode())
def environment_manifest(path: str | Path = "environment_manifest.json") -> dict:
    d = {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(), "protocol": PROTOCOL, "master_seed": MASTER_SEED}
    try:
        import scipy, torch
        d.update({"scipy": scipy.__version__, "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version()})
        try:
            import networkx, pypower
            d.update({"networkx":networkx.__version__,"pypower":"installed"})
        except Exception: pass
    except Exception: pass
    Path(path).write_text(json.dumps(d, indent=2, default=str))
    return d

from __future__ import annotations
import json
from pathlib import Path
from .reproducibility import protocol_hash,object_hash
def write_manifest(path,**kwargs):
    d=dict(kwargs); d["protocol_hash"]=protocol_hash(); d["object_hash"]=object_hash(d); Path(path).parent.mkdir(parents=True,exist_ok=True); Path(path).write_text(json.dumps(d,indent=2,default=str)); return d

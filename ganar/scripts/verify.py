from __future__ import annotations
import json
from ..nrgd.validation import verify_hutchinson_identity,verify_spectral_pipeline
def main():
    out={"hutchinson_identity":bool(verify_hutchinson_identity()),"spectral_pipeline":bool(verify_spectral_pipeline())}; print(json.dumps(out,indent=2)); return out
if __name__=="__main__": main()

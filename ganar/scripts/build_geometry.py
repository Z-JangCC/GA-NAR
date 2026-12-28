from __future__ import annotations
import argparse,json
from ..nrgd.build_geometry import build_geometry
def main():
    p=argparse.ArgumentParser(); p.add_argument('--system',default='all'); a=p.parse_args(); systems=['quartic','ieee118_acpf','kuramoto64','nonlinear_heat_fem'] if a.system=='all' else [a.system]; out={s:build_geometry(s) for s in systems}; print(json.dumps({k:{kk:v for kk,v in val.items() if kk not in ('projector','moment','rho')} for k,val in out.items()},indent=2))
if __name__=='__main__':main()

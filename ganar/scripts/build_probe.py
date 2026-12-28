from __future__ import annotations
import argparse,json
from ..nrgd.probe import build_probe
def main():
 p=argparse.ArgumentParser();p.add_argument('--system',default='all');a=p.parse_args(); ss=['ieee118_acpf','kuramoto64','nonlinear_heat_fem'] if a.system=='all' else [a.system]; print(json.dumps({s:build_probe(s) for s in ss},indent=2))
if __name__=='__main__':main()

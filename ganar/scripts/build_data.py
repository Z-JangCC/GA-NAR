from __future__ import annotations
import argparse
from ..data import build_dataset
def main():
    p=argparse.ArgumentParser(); p.add_argument("--system",default="all"); p.add_argument("--full",action="store_true"); a=p.parse_args(); systems=["quartic","ieee118_acpf","kuramoto64","nonlinear_heat_fem"] if a.system=="all" else [a.system]
    for s in systems: build_dataset(s,quick=not a.full)
if __name__=="__main__": main()

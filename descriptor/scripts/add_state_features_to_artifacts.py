"""Reconstruct train-only standardized center states for frozen GA-NRL artifacts."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from implicit_surrogate.data.standardization import Standardizer
from implicit_surrogate.ga_nrl import make_train_validation_indices
from implicit_surrogate.systems import AllenCahn2DEquilibriumSystem, CoupledDuffingEquilibriumSystem, ShallowWater2DFreeSurfaceSystem
from implicit_surrogate.systems.power_flow import RichIEEE118PowerFlowSystem
from implicit_surrogate.systems.synthetic import SyntheticImplicitSystem

SPECS={'synthetic':(SyntheticImplicitSystem,2025),'ieee118_rich':(RichIEEE118PowerFlowSystem,4321),'coupled_duffing':(CoupledDuffingEquilibriumSystem,6101),'allen_cahn_2d':(AllenCahn2DEquilibriumSystem,6102),'shallow_water_2d':(ShallowWater2DFreeSurfaceSystem,6103)}

def main(root: str)->int:
 rootp=Path(root)
 for index,(name,(cls,seed)) in enumerate(SPECS.items()):
  a=np.load(rootp/'artifacts'/f'{name}_allocation_target.npz'); n=len(a['valid_centers']); system=cls(); q=system.sample_parameters(n,seed+index); z=system.solve_states(q); tr,_=make_train_validation_indices(n,seed=17000+seed+index); stats=Standardizer.fit(q[tr],z[tr]).statistics; zstd=(z-stats.z_mean)/stats.z_std
  arrays={k:a[k] for k in a.files}; arrays['standardized_states']=zstd; np.savez_compressed(rootp/'artifacts'/f'{name}_allocation_target.npz',**arrays)
  artifact_path=rootp/'artifacts'/f'{name}_allocation_target.npz'; meta_path=artifact_path.with_suffix('.npz.metadata.json'); meta=json.loads(meta_path.read_text()); meta['standardized_states']='train_only_standardized_center_states'; meta['artifact_sha256']=hashlib.sha256(artifact_path.read_bytes()).hexdigest(); meta['arrays']={key:hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() for key,value in arrays.items()}; meta_path.write_text(json.dumps(meta,indent=2,sort_keys=True))
  print(name,zstd.shape)
 return 0
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');a=p.parse_args();raise SystemExit(main(a.root))

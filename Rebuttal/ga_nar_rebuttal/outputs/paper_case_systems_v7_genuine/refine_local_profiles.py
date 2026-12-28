"""Densify only the six displayed local profiles with fresh physical solves."""
import argparse,json
from pathlib import Path
from adapters import np,REGISTRY,ROOT,sha
parser=argparse.ArgumentParser();parser.add_argument('case',choices=REGISTRY);args=parser.parse_args()
folder=ROOT/'paper_case_figures_v7_search'/args.case;source=folder/'computed.npz'
d={k:v.copy() for k,v in np.load(source).items()};m=json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))
assert sha(source)==m['npz_sha256'];prior_hash=m['npz_sha256']
section=REGISTRY[args.case]();sigma=d['q_std'];sf=float(d['f_std'][0]);h=float(d['h'])
angle=np.arange(96)*2*np.pi/96;n=np.column_stack([np.cos(angle),np.sin(angle)])
p=d['locations_modal'][:,None]+h*n*sigma
minus=d['locations_modal'][:,None]-h*n*sigma
f,gp=section.evaluate(p);gm=section.evaluate(minus)[1]
score=np.sum((((gp-gm)*sigma/sf)/(2*h))**2,axis=-1)
d['locations_n']=n;d['locations_r']=score;d['locations_response_vectors']=np.sqrt(score)[:,:,None]*n[None]
d['ring_modal']=p;d['ring_f']=f
np.savez_compressed(source,**d)
m.update({'previous_npz_sha256':prior_hash,'npz_sha256':sha(source),'displayed_location_direction_count':96,
 'profile_refinement':'96 actual solver-evaluated local directions; global and heatmap quadrature remains unchanged',
 'profile_refinement_script_sha256':sha(Path(__file__)),'profile_refinement_source_residual':section.max_residual})
source.with_suffix('.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
print(args.case+': refined six local profiles with real 96-direction physical evaluations',flush=True)

"""Reselect shared points with physical spacing for legible local probe planes.

The complete computed maps, global statistics and response operator stay fixed.
The same original calculation block recomputes ALL derived local fields.
"""
import argparse,json
from pathlib import Path
from adapters import np,REGISTRY,ROOT,sha
parser=argparse.ArgumentParser();parser.add_argument('case',choices=REGISTRY);args=parser.parse_args()
folder=ROOT/'paper_case_figures_v7_search'/args.case;source=folder/'computed.npz'
d={k:v.copy() for k,v in np.load(source).items()};m=json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))
assert sha(source)==m['npz_sha256'];oldhash=m['npz_sha256']
section=REGISTRY[args.case]();sigma=d['q_std'];sf=float(d['f_std'][0]);H=float(d['h'])
def measure(xy,directions):
    if directions.ndim==2:directions=np.broadcast_to(directions,(len(xy),)+directions.shape)
    gp=section.evaluate(xy[:,None]+H*directions*sigma)[1]*sigma/sf
    gm=section.evaluate(xy[:,None]-H*directions*sigma)[1]*sigma/sf
    return np.sum(((gp-gm)/(2*H))**2,axis=-1)
text=(ROOT/'paper_case_figures_v7_search/run_case.py').read_text(encoding='utf-8')
block=text[text.index('# Point selection is numerical'):text.index("log('Independent equation/derivative checks')")]
block=block.replace('np.array([.05,.20])','np.array([-.18,.24])').replace('>.30','>.55').replace('>.23','>.31')
axis=d['grid_axis'];tt,ss=np.meshgrid(axis,axis);grid=np.column_stack([tt.ravel(),ss.ravel()])
scope={'np':np,'grid':grid,'rho':d['grid_rho'],'pi':d['grid_pi_R'],'pi_valid':d['grid_pi_valid'],
 'section':section,'measure':measure,'H':H,'sigma':sigma,'sf':sf,'mean':d['q_mean'],
 'dirs':d['global_n'][0],'Q':d['eigenbasis'],'eig':d['eigenvalues'],'M':d['response_operator'],
 'moment':d['moment'],'global_r':d['global_r'],'global_n':d['global_n'],'centres':d['global_centres'],
 'axis':axis,'gf':d['grid_f'],'tau':d['grid_tau'],'tauR':d['grid_tau_R'],'tauC':d['grid_tau_C'],
 'normalizer':float(d['normalizer']),'log':lambda s:print(args.case+': '+s,flush=True)}
exec(compile(block,str(ROOT/'paper_case_figures_v7_search/run_case.py')+'[shared local stage]','exec'),scope)
new=scope['arrays'];notes=scope['notes']
for key in ('grid_f','grid_rho','grid_pi_R','global_r','global_n','moment','response_operator','eigenvalues','eigenbasis'):
    assert np.array_equal(new[key],d[key],equal_nan=True),key
errors=[]
for point in np.vstack([new['locations_modal'],new['local_probe_modal'][:,[0,2]].reshape(-1,2)]):
    f,g=section.independent(point);a,b=section.evaluate(point)
    errors.append([float(abs(f-a)),float(abs(g-b).max())])
assert np.max(errors)<1e-7
np.savez_compressed(source,**new)
m.update({'point_spreading_previous_npz_sha256':oldhash,'npz_sha256':sha(source),'comparison_notes':notes,
 'point_selection':'Data-selected A/B/E separated by >0.55 section units, remaining locations spread by >0.31; maps/operator unchanged.',
 'locations':{label:{'u_v':new['locations_modal'][j].tolist(),'value':float(new['locations_f'][j]),'rho':float(new['locations_rho'][j]),'pi_R':float(new['locations_pi_R'][j])} for j,label in enumerate('ABCDEF')},
 'point_spreading_script_sha256':sha(Path(__file__)),'point_spreading_independent_max_error':float(np.max(errors))})
source.with_suffix('.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
print(args.case+': spread shared points without changing maps/operator',flush=True)

from pathlib import Path
import json
from adapters import np,REGISTRY
P=Path(__file__).resolve().parent;axis=np.linspace(-1,1,25);u,v=np.meshgrid(axis,axis);xy=np.c_[u.ravel(),v.ravel()];records={}
s=REGISTRY['kuramoto']();z,g=s.full(xy);phase=s.phase(z);J=s.jacobian(z)
records['kuramoto']={'control_box':[-1,1],'grid_points':len(xy),'max_edge_phase':float(abs(phase).max()),'stability_limit':float(np.pi/2),'min_jacobian_eigenvalue':float(np.linalg.eigvalsh(J)[:,0].min()),'max_residual':s.max_residual,'observed_raw_phase_range':[float(z[:,s.output].min()),float(z[:,s.output].max())],'linear_first_control_gain_at_observed_node':s.info['linear_response_at_observed_node_for_first_control'],'note':'Original sine-coupled graph, stable branch. First mode has a null linear response at this raw state; no output subtraction.'}
assert records['kuramoto']['max_edge_phase']<np.pi/2 and records['kuramoto']['min_jacobian_eigenvalue']>0
s=REGISTRY['shallow_water']();z,g=s.full(xy);records['shallow_water']={'control_box':[-1,1],'grid_points':len(xy),'minimum_depth':float((1+z).min()),'max_residual':s.max_residual};assert (1+z).min()>0
s=REGISTRY['heat']();f,g=s.evaluate(xy);records['heat']={'control_box':[-1,1],'grid_points':len(xy),'max_residual':s.max_residual,'positive_source_factor_lower_bound':.1,'temperature_range':[float(f.min()),float(f.max())],'initializer_only_interpolated':True,'final_states_exact_original_equation':True};assert s.max_residual<2e-12
(P/'operating_regime_checks.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print(json.dumps(records,indent=2))

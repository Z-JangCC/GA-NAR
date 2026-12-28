from __future__ import annotations
import json
from pathlib import Path
from ..data import load_dataset
EXPECTED={"ieee118_acpf":(20000,2000,2000),"kuramoto64":(10000,1000,1000),"nonlinear_heat_fem":(10000,1000,1000)}
MATRIX={"ieee118_acpf":7,"kuramoto64":2,"nonlinear_heat_fem":3}
def main():
    checks={"venv":Path('.venv').exists(),"data":{},"geometry":{},"probes":{},"formal_runs":False,"figures":False,"tables":False}
    for s,sz in EXPECTED.items():
        b=load_dataset(s); checks['data'][s]=list(map(int,[len(b.split['train']),len(b.split['val']),len(b.split['test'])]))==list(sz)
        g=json.loads((Path('data_store/geometry')/s/'geometry.json').read_text()); p=json.loads((Path('data_store/probe')/s/'probe.json').read_text()); checks['geometry'][s]=g.get('GRG_status'); checks['probes'][s]=p.get('geometry_coverage')
    rows=json.loads(Path('paper_outputs/summaries/all_runs.json').read_text()); checks['formal_runs']=len(rows)==36 and all({r['seed'] for r in rows if r['system']==s and r['model']==m}=={0,1,2} for s in MATRIX for m in ({'pm_relu','pm_swiglu','ganr_pred','ganr_int','ganr_alloc','ganar','ganar_randproj'} if s=='ieee118_acpf' else {'pm_swiglu','ganar'} if s=='kuramoto64' else {'pm_swiglu','ganar','fno'})); checks['figures']=all(Path(f'paper_outputs/figures/{f}').exists() for f in ('figure1_solution_response_geometry.png','figure2_component_analysis.png','figure3_cross_system.png')); checks['tables']=all(Path(f'paper_outputs/tables/{f}').exists() for f in ('geometry_resolution_diagnostics.json','surrogate_performance_geometry_metrics.json')); checks['all_pass']=checks['venv'] and all(checks['data'].values()) and checks['formal_runs'] and checks['figures'] and checks['tables']; Path('outputs/final_audit.json').write_text(json.dumps(checks,indent=2)); print(json.dumps(checks,indent=2)); return checks
if __name__=='__main__': main()

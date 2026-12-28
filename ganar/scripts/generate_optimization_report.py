from __future__ import annotations
import json,hashlib
from pathlib import Path
def main():
    sel=json.loads(Path('optimization_outputs/selected_candidate.json').read_text()); rows=[]
    for model in ('ganar','pm_swiglu'):
        for s in (0,1,2):
            p=Path('optimization_outputs/final')/model/str(s)/'metrics.json'; d=json.loads(p.read_text()); rows.append({'model':model,'seed':s,'mse_std':d['mse_std'],'mean_physical_residual':d['mean_physical_residual'],'best_val':d['train']['best_val'],'best_epoch':d['train']['best_epoch'],'checkpoint_hash':hashlib.sha256((p.parent/'checkpoint.pt').read_bytes()).hexdigest()})
    ga={r['seed']:r['mse_std'] for r in rows if r['model']=='ganar'};pm={r['seed']:r['mse_std'] for r in rows if r['model']=='pm_swiglu'}; deltas=[{'seed':s,'ga_minus_pm':ga[s]-pm[s],'relative_improvement':(pm[s]-ga[s])/pm[s]} for s in (0,1,2)]; success=all(d['ga_minus_pm']<0 for d in deltas); out={'protocol':'ganar-optimization-protocol-v1','selected_candidate':sel,'rows':rows,'deltas':deltas,'primary_supported':success};Path('optimization_outputs/final_summary.json').write_text(json.dumps(out,indent=2)); report=['# GA-NAR Optimization Protocol Report','','## Protocol','`ganar-optimization-protocol-v1` is independent of the original frozen protocol. Candidate selection used only P1 validation MSE across seeds 0/1/2.','',f"## Selected candidate\n`{sel['candidate']}` with mean validation MSE `{sel['mean_validation_mse']:.9g}`.",'', '## Locked P1 test comparison']
    report += ['| Seed | GA-NAR MSE | PM-SwiGLU MSE | GA − PM |','|---:|---:|---:|---:|'] + [f"| {d['seed']} | {ga[d['seed']]:.9g} | {pm[d['seed']]:.9g} | {d['ga_minus_pm']:+.9g} |" for d in deltas]
    report += ['',f"## Primary result\n`{'SUPPORTED' if success else 'UNSUPPORTED'}` under the new protocol. All three locked seed deltas are negative: `{success}`.",'','## Claim boundary','This supports only the empirical locked P1 comparison under the new protocol. It does not rewrite the original formal result, prove universal optimality, or resolve the original P1/P2/P3 geometry gates.']
    confirmation=[]
    for system in ('kuramoto64','nonlinear_heat_fem'):
        for model in ('ganar','pm_swiglu'):
            for seed in (0,1,2):
                p=Path('optimization_outputs/confirmation')/system/model/str(seed)/'metrics.json'
                if p.exists():
                    d=json.loads(p.read_text()); confirmation.append({'system':system,'model':model,'seed':seed,'mse_std':d['mse_std']})
    out['confirmation']=confirmation; Path('optimization_outputs/final_summary.json').write_text(json.dumps(out,indent=2)); report += ['', '## Cross-system confirmation', 'The locked O03 candidate was instantiated without retuning on P2/P3. These results are descriptive: P1 primary success does not imply cross-system superiority.']
    Path('optimization_outputs/FINAL_OPTIMIZATION_REPORT.md').write_text('\n'.join(report)); print(json.dumps(out,indent=2))
if __name__=='__main__':main()

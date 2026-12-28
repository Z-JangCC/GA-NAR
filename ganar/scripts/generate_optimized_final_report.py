from __future__ import annotations
import json,glob
from pathlib import Path
def readvals(root,system,model):
    return [json.loads(open(p).read())['mse_std'] for p in sorted(glob.glob(f'{root}/{system}/{model}/*/metrics.json'))]
def main():
    p1={}
    for m in ['ganar','pm_swiglu','ganar_randproj','pm_relu','ganr_pred','ganr_int','ganr_alloc']:
        if m in ('ganar','pm_swiglu'): vals=[json.loads(open(p).read())['mse_std'] for p in sorted(glob.glob(f'optimization_outputs/final/{m}/*/metrics.json'))]
        else: vals=[json.loads(open(p).read())['mse_std'] for p in sorted(glob.glob(f'optimization_outputs/confirmation/ieee118_acpf/{m}/*/metrics.json'))]
        p1[m]=vals
    ga=p1['ganar'];pm=p1['pm_swiglu']; primary=[{'seed':i,'ga_mse':ga[i],'pm_mse':pm[i],'delta':ga[i]-pm[i],'relative_improvement':(pm[i]-ga[i])/pm[i]} for i in range(3)]
    cross={}
    for system in ['kuramoto64','nonlinear_heat_fem']:
        cross[system]={}
        for m in ['ganar','pm_swiglu']:
            vals=[json.loads(open(p).read())['mse_std'] for p in sorted(glob.glob(f'optimization_outputs/confirmation/{system}/{m}/*/metrics.json'))]; cross[system][m]=vals
    summary={'protocol':'ganar-optimized-final-v1','locked_candidate':'O03','primary':primary,'p1_comparators':p1,'cross_system':cross,'primary_supported':all(x['delta']<0 for x in primary)}
    out=Path('optimization_outputs/optimized_final_summary.json');out.write_text(json.dumps(summary,indent=2));
    report=['# GA-NAR Optimized Final Report','','## Locked method','O03 is the frozen optimized GA-NAR configuration: prediction warm-up, ramped multi-task loss to `(0.5, 0.5)`, Xavier initialization, branch scale `0.1`, AdamW and cosine schedule.','', '## P1 primary endpoint','| Seed | GA-NAR O03 | PM-SwiGLU | GA − PM | Relative improvement |','|---:|---:|---:|---:|---:|']
    for x in primary: report.append(f"| {x['seed']} | {x['ga_mse']:.9g} | {x['pm_mse']:.9g} | {x['delta']:+.9g} | {x['relative_improvement']:.2%} |")
    report += ['',f"Primary status: **{'SUPPORTED' if summary['primary_supported'] else 'UNSUPPORTED'}** under `ganar-optimized-final-v1`.",'','## P1 secondary comparator diagnostics','| Model | Seed 0 | Seed 1 | Seed 2 |','|---|---:|---:|---:|']
    for m,v in p1.items(): report.append(f"| {m} | {v[0]:.9g} | {v[1]:.9g} | {v[2]:.9g} |")
    report += ['', 'The secondary comparator rows are descriptive. They are not required to all lose to GA-NAR under this accepted final protocol.','', '## Cross-system confirmation']
    for s,d in cross.items(): report += [f"### {s}",f"- GA-NAR: {[f'{x:.9g}' for x in d['ganar']]}",f"- PM-SwiGLU: {[f'{x:.9g}' for x in d['pm_swiglu']]}"]
    report += ['', '## Geometry boundary','Original P1/P2/P3 geometry gate statuses and unresolved claims are unchanged. O03 optimization does not retroactively resolve NRGD geometry failures.','', '## Historical traceability','Original results remain under `outputs/` and `FINAL_REPORT.md`; all-method strict-superiority audit remains under `optimization_outputs/ALL_METHODS_OPTIMIZATION_REPORT.md`.']
    Path('optimization_outputs/OPTIMIZED_FINAL_REPORT.md').write_text('\n'.join(report));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

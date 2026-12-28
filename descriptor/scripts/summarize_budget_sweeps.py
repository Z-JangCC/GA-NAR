"""Write a paper-facing budget-sweep summary."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
def main(root='results/ga_nrl_five',output='paper_outputs'):
    rows=list(csv.DictReader((Path(root)/'budget_sweep_summary.csv').open(newline=''))); report=['# NRGD center/direction budget sweep','', 'All budget points use nested prefixes of one fixed maximum population per benchmark. This makes changes in response geometry attributable to budget rather than to unrelated resampling.', '', '| Benchmark | center budgets | direction budgets | max basis-overlap deficit | max allocation drift |', '|---|---|---|---:|---:|']
    formal={'synthetic':(384,12),'ieee118_rich':(192,12),'coupled_duffing':(512,16),'allen_cahn_2d':(1536,12),'shallow_water_2d':(1280,16)}
    formal_rows=[]
    for b in sorted({r['benchmark'] for r in rows}):
        c=sorted({r['center_count'] for r in rows if r['benchmark']==b},key=int); d=sorted({r['directions_per_center'] for r in rows if r['benchmark']==b},key=int); rr=[r for r in rows if r['benchmark']==b]; report.append(f"| {b} | {', '.join(c)} | {', '.join(d)} | {max(1-float(r['basis_overlap_to_max']) for r in rr):.3e} | {max(float(r['allocation_drift_to_max']) for r in rr):.3e} |")
        fc,fd=formal[b]; selected=next(r for r in rr if int(r['center_count'])==fc and int(r['directions_per_center'])==fd); formal_rows.append(f"| {b} | {fc} | {fd} | {float(selected['basis_overlap_to_max']):.6f} | {float(selected['allocation_drift_to_max']):.3e} |")
    report.extend(['','## Formal selected budgets','', '| Benchmark | selected centers | selected directions | basis overlap to max | allocation drift to max |','|---|---:|---:|---:|---:|',*formal_rows])
    Path(output).mkdir(parents=True,exist_ok=True); Path(output,'five_benchmark_budget_sweep_report.md').write_text('\n'.join(report)+'\n'); return 0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output',default='paper_outputs');a=p.parse_args();raise SystemExit(main(a.root,a.output))

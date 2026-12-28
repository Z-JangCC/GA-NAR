"""Audit whether each benchmark has enough allocation heterogeneity to test routing."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np

def main(root='results/ga_nrl_five', output='paper_outputs'):
    root_path=Path(root); rows=[]
    allocation=list(csv.DictReader((root_path/'baseline_comparison.csv').open(newline='')))
    summary=list(csv.DictReader((root_path/'five_benchmark_summary.csv').open(newline='')))
    for row in summary:
        name=row['benchmark']; artifact=np.load(root_path/'artifacts'/f'{name}_allocation_target.npz'); valid=artifact['valid_centers'].astype(bool); alpha=artifact['total_capacity'][valid]; frac=artifact['mode_fractions'][valid]; comparison=[r for r in allocation if r.get('benchmark')==name]
        # The target is suitable for routing when either total capacity or
        # mode fractions vary materially across operating points.
        alpha_std=float(np.std(alpha)); fraction_std=float(np.mean(np.std(frac,axis=0))); ga_mse=float(np.mean([float(r['allocation_mse']) for r in comparison if r.get('method')=='ga_nrl_geometry_router'])); constant_mse=float(np.mean([float(r['allocation_mse']) for r in comparison if r.get('method')=='constant_mean_target'])); constant_ratio=constant_mse/(ga_mse+1e-12)
        suitable=bool(alpha_std>=0.05 or fraction_std>=0.01)
        rows.append({'benchmark':name,'alpha_std':alpha_std,'mean_mode_fraction_std':fraction_std,'constant_to_ga_nrl_mse_ratio':constant_ratio,'routing_heterogeneity_gate':'PASS' if suitable else 'LOW_VARIANCE','recommendation':'main routing benchmark' if suitable else 'retain as geometry/negative-control benchmark; add a preregistered heterogeneous regime population before claiming routing superiority'})
    output_path=Path(output); output_path.mkdir(parents=True,exist_ok=True); fields=list(rows[0]);
    with (root_path/'benchmark_suitability.csv').open('w',newline='') as handle: writer=csv.DictWriter(handle,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    report=['# Five-benchmark routing suitability audit','', 'This audit separates physical-geometry validity from whether a benchmark has enough sample-to-sample allocation heterogeneity to test a learned router. A low-variance benchmark is retained as a transparent negative control; it is not silently removed after observing baseline results.', '', '| Benchmark | alpha std | mean mode-fraction std | constant/GA-NRL MSE | gate | recommendation |','|---|---:|---:|---:|---|---|']
    for row in rows: report.append(f"| {row['benchmark']} | {float(row['alpha_std']):.4f} | {float(row['mean_mode_fraction_std']):.4f} | {float(row['constant_to_ga_nrl_mse_ratio']):.3f}× | {row['routing_heterogeneity_gate']} | {row['recommendation']} |")
    (output_path/'five_benchmark_suitability_report.md').write_text('\n'.join(report)+'\n'); print('\n'.join(report)); return 0
if __name__=='__main__': raise SystemExit(main())

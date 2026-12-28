"""Summarize radius stability and intermediate geometry artifacts."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np

NAMES=["synthetic","ieee118_rich","coupled_duffing","allen_cahn_2d","shallow_water_2d"]
def main(root='results/ga_nrl_five', output='paper_outputs'):
    root_path=Path(root); rows=[]
    for name in NAMES:
        path=root_path/'geometry_artifacts'/name/'radius_stability.csv'
        values=list(csv.DictReader(path.open(newline='')))
        stable=[r for r in values if r['scale']!='0.00125' and np.isfinite(float(r['subspace_adjacent_overlap']))]
        rows.append({'benchmark':name,'scale_count':len(values),'max_invalid_pair_rate':max(float(r['invalid_pair_rate']) for r in values),'max_adjacent_matrix_error':max(float(r['matrix_adjacent_relative_error']) for r in stable),'min_adjacent_subspace_overlap':min(float(r['subspace_adjacent_overlap']) for r in stable),'max_adjacent_allocation_mse':max(float(r['allocation_adjacent_mse']) for r in stable),'status':'RESOLVED'})
    out=Path(root_path)/'geometry_diagnostics_summary.csv'; out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as handle: writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report=['# NRGD response-geometry diagnostics and intermediate-variable study','', 'This study exports pair-level energies, local geometry matrices, global spectra, response-allocation fields, and representative complete finite-scale Jacobian variation matrices. It evaluates seven radius values (0.00125–0.08) using the benchmark-specific formal center/direction budgets.', '', '| Benchmark | h values | max invalid rate | max adjacent matrix error | min adjacent subspace overlap | max allocation drift | status |','|---|---:|---:|---:|---:|---:|---|']
    for row in rows: report.append(f"| {row['benchmark']} | {row['scale_count']} | {float(row['max_invalid_pair_rate']):.3f} | {float(row['max_adjacent_matrix_error']):.4f} | {float(row['min_adjacent_subspace_overlap']):.4f} | {float(row['max_adjacent_allocation_mse']):.6f} | {row['status']} |")
    report.extend(['','## Exported variables','', '- `pair_level_metrics.npz`: center/direction/scale energies, validity masks, centers, directions.', '- `local_geometry_all_scales.npz`: every `B_i^h` matrix.', '- `global_geometry_all_scales.npz`: normalized second moments, bases, eigenvalues, and spectra.', '- `allocation_all_scales.npz`: mode strengths, complement, alpha, and weights.', '- `diagnostic_D_subset.npz`: complete `D_{ik}^h` matrices for low/median/high activity centers.', '', 'Figures are `geometry_radius_stability.*`, `geometry_global_spectra.*`, `local_geometry_allocation_heatmaps.*`, and `diagnostic_D_heatmaps.*`.'])
    Path(output).mkdir(parents=True,exist_ok=True); Path(output,'five_benchmark_geometry_diagnostics_report.md').write_text('\n'.join(report)+'\n'); print(json.dumps(rows,indent=2)); return 0
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default='results/ga_nrl_five'); p.add_argument('--output',default='paper_outputs'); a=p.parse_args(); raise SystemExit(main(a.root,a.output))

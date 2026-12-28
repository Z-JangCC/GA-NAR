"""Create the OOD allocation report."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
def main(root='results/ga_nrl_five',output='paper_outputs'):
    with (Path(root)/'ood_summary.csv').open(newline='') as h: rows=list(csv.DictReader(h))
    report=['# GA-NRL OOD allocation evaluation','', 'The router is trained on in-distribution allocation targets and evaluated on an expanded operating region. OOD physical targets are recomputed from the implicit system; no OOD target is fabricated by the router.', '', '| Benchmark | OOD factor | OOD/ID MSE | ID–OOD basis overlap | capacity shift | OOD status |','|---|---:|---:|---:|---:|---|']
    for r in rows: report.append(f"| {r['benchmark']} | {r['ood_factor']} | {float(r['ood_vs_id_mse_ratio']):.3f}× | {float(r['basis_overlap_id_ood']):.4f} | {float(r['capacity_shift']):+.5f} | {r['status']} |")
    Path(output).mkdir(parents=True,exist_ok=True);Path(output,'five_benchmark_ood_report.md').write_text('\n'.join(report)+'\n');return 0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output',default='paper_outputs');a=p.parse_args();raise SystemExit(main(a.root,a.output))

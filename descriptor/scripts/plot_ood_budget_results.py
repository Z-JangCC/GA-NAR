"""Paper figures for budget and OOD geometry experiments."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

NAMES=['synthetic','ieee118_rich','coupled_duffing','allen_cahn_2d','shallow_water_2d']; LABELS=['Synthetic','IEEE-118','Duffing','Allen-Cahn','Shallow-water']
def main(root='results/ga_nrl_five',out='paper_outputs'):
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader((root/'ood_summary.csv').open(newline=''))); fig,axes=plt.subplots(1,3,figsize=(13,4.2)); x=np.arange(len(NAMES)); ood=[float(next(r['ood_vs_id_mse_ratio'] for r in rows if r['benchmark']==n)) for n in NAMES]; overlap=[float(next(r['basis_overlap_id_ood'] for r in rows if r['benchmark']==n)) for n in NAMES]; shift=[float(next(r['capacity_shift'] for r in rows if r['benchmark']==n)) for n in NAMES]
    axes[0].bar(x,ood,color='#0F4D92',edgecolor='black'); axes[0].axhline(1,color='#B64342',ls='--'); axes[0].set_ylabel('OOD / ID allocation MSE'); axes[0].set_title('OOD degradation')
    axes[1].bar(x,overlap,color='#42949E',edgecolor='black'); axes[1].set_ylim(0,1.05); axes[1].set_ylabel('ID–OOD basis overlap'); axes[1].set_title('Mode stability')
    axes[2].bar(x,shift,color='#B64342',edgecolor='black'); axes[2].axhline(0,color='black',lw=.8); axes[2].set_ylabel('Mean capacity shift'); axes[2].set_title('Capacity demand shift')
    for ax in axes: ax.set_xticks(x,LABELS,rotation=20,ha='right'); ax.grid(axis='y',alpha=.35)
    fig.tight_layout(); fig.savefig(out/'ood_allocation_summary.png',dpi=300,bbox_inches='tight'); fig.savefig(out/'ood_allocation_summary.pdf',bbox_inches='tight'); fig.savefig(out/'ood_allocation_summary.svg',bbox_inches='tight'); plt.close(fig)
    rows=list(csv.DictReader((root/'budget_sweep_summary.csv').open(newline=''))); fig,axes=plt.subplots(1,2,figsize=(11,4));
    for n,label in zip(NAMES,LABELS):
        c=[r for r in rows if r['benchmark']==n]; axes[0].plot([int(r['num_pairs']) for r in c],[float(r['basis_overlap_to_max']) for r in c],'.-',label=label); axes[1].plot([int(r['num_pairs']) for r in c],[float(r['captured_mass']) for r in c],'.-',label=label)
    axes[0].set_ylabel('Basis overlap to maximum budget'); axes[1].set_ylabel('Captured spectral mass');
    for ax in axes: ax.set_xlabel('geometry pairs'); ax.set_xscale('log'); ax.grid(alpha=.35)
    axes[0].legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig(out/'budget_sweep_summary.png',dpi=300,bbox_inches='tight'); fig.savefig(out/'budget_sweep_summary.pdf',bbox_inches='tight'); fig.savefig(out/'budget_sweep_summary.svg',bbox_inches='tight'); plt.close(fig); return 0
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='results/ga_nrl_five');p.add_argument('--output',default='paper_outputs');a=p.parse_args();raise SystemExit(main(a.root,a.output))

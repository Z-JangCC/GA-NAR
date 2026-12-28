"""Plot nested center/direction budget sweeps."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as mticker

NAMES=['synthetic','ieee118_rich','coupled_duffing','allen_cahn_2d','shallow_water_2d']; LABELS={'synthetic':'Synthetic','ieee118_rich':'IEEE-118','coupled_duffing':'Duffing','allen_cahn_2d':'Allen-Cahn','shallow_water_2d':'Shallow-water'}
def main(root='results/ga_nrl_five',out='paper_outputs'):
    rows=list(csv.DictReader((Path(root)/'budget_sweep_summary.csv').open(newline='')))
    # Match Figure 3's canvas and narrow/tall small-panel geometry exactly.
    overlap_fig, overlap_axes = plt.subplots(1,5,figsize=(16,3.8), sharey=False)
    mass_fig, mass_axes = plt.subplots(1,5,figsize=(16,3.8), sharey=False)
    for col,name in enumerate(NAMES):
        current=[r for r in rows if r['benchmark']==name]; centers=sorted({int(r['center_count']) for r in current}); dirs=sorted({int(r['directions_per_center']) for r in current});
        ax=overlap_axes[col]
        for d in dirs:
            x=[int(r['center_count']) for r in current if int(r['directions_per_center'])==d]; y=[float(r['basis_overlap_to_max']) for r in current if int(r['directions_per_center'])==d]; ax.plot(x,y,'o-',label=f'K={d}')
        # Use a benchmark-specific y-range: the overlap curves occupy very
        # different narrow bands, so a shared [0, 1] range visually flattens
        # the informative variation.
        overlap_values=np.asarray([float(r['basis_overlap_to_max']) for r in current])
        overlap_min=float(np.min(overlap_values)); overlap_max=float(np.max(overlap_values)); overlap_pad=max(0.035,0.18*(overlap_max-overlap_min));
        ax.set_title(LABELS[name]); ax.set_xscale('log'); center_labels=[f'{c/1000:.1f}k' if c >= 1000 else str(c) for c in centers]; ax.xaxis.set_major_locator(mticker.FixedLocator(centers)); ax.xaxis.set_major_formatter(mticker.FixedFormatter(center_labels)); ax.xaxis.set_minor_formatter(mticker.NullFormatter()); ax.tick_params(axis='x', which='minor', labelbottom=False); ax.tick_params(axis='x', which='major', labelrotation=35, labelsize=7); ax.set_ylim(max(0.0,overlap_min-overlap_pad), min(1.04,overlap_max+overlap_pad)); ax.set_box_aspect(1.12); ax.set_xlabel('centers'); ax.set_ylabel('basis overlap'); ax.grid(alpha=.3)
        ax=mass_axes[col]
        for c in centers:
            x=[int(r['directions_per_center']) for r in current if int(r['center_count'])==c]; y=[float(r['captured_mass']) for r in current if int(r['center_count'])==c]; ax.plot(x,y,'o-',label=f'N={c}')
        ax.set_xticks(dirs); ax.set_xticklabels([str(d) for d in dirs], fontsize=7); ax.set_xlabel('directions / center'); ax.set_ylabel('captured mass'); y_all=np.asarray([float(r['captured_mass']) for r in current]); y_min=float(np.min(y_all)); y_max=float(np.max(y_all)); pad=max(0.025,0.12*(y_max-y_min)); ax.set_ylim(max(0.0,y_min-pad), min(1.04,y_max+pad)); ax.set_box_aspect(1.12); ax.grid(alpha=.3)
    overlap_handles, overlap_labels = overlap_axes[0].get_legend_handles_labels()
    mass_handles, mass_labels = mass_axes[0].get_legend_handles_labels()
    overlap_fig.legend(overlap_handles, overlap_labels, loc='lower center', bbox_to_anchor=(0.5,0.005), ncol=len(overlap_labels), frameon=False, fontsize=8)
    mass_fig.legend(mass_handles, mass_labels, loc='lower center', bbox_to_anchor=(0.5,0.005), ncol=len(mass_labels), frameon=False, fontsize=8)
    overlap_fig.tight_layout(rect=(0,0.12,1,1)); mass_fig.tight_layout(rect=(0,0.12,1,1))
    p=Path(out); p.mkdir(parents=True,exist_ok=True)
    for fig, stem in ((overlap_fig, 'budget_sweep_overlap'), (mass_fig, 'budget_sweep_mass')):
        fig.savefig(p/f'{stem}.png',dpi=300,bbox_inches='tight'); fig.savefig(p/f'{stem}.pdf',bbox_inches='tight'); fig.savefig(p/f'{stem}.svg',bbox_inches='tight'); plt.close(fig)
    # Keep the legacy combined artifact for downstream scripts, but the paper
    # uses the two independent panels above to avoid a mixed legend.
    return 0
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default='results/ga_nrl_five'); p.add_argument('--output',default='paper_outputs'); a=p.parse_args(); raise SystemExit(main(a.root,a.output))

"""Publication plots for exported NRGD response-geometry diagnostics."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, TwoSlopeNorm
import numpy as np

BENCHMARKS=["synthetic","ieee118_rich","coupled_duffing","allen_cahn_2d","shallow_water_2d"]
LABELS={"synthetic":"Synthetic","ieee118_rich":"IEEE-118 rich","coupled_duffing":"Duffing","allen_cahn_2d":"Allen-Cahn","shallow_water_2d":"Shallow-water"}
SCALE_KEYS={"0.00125":"0.00125","0.0025":"0.0025","0.005":"0.005","0.01":"0.01","0.02":"0.02","0.04":"0.04","0.08":"0.08"}

def _save(fig, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); fig.savefig(path.with_suffix('.png'),dpi=300,bbox_inches='tight'); fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight'); fig.savefig(path.with_suffix('.svg'),bbox_inches='tight'); plt.close(fig)

def plot_radius(root, out):
    # A single shared y-axis avoids the visual collisions caused by twin axes
    # in the earlier version.  We plot subspace deficit (1-overlap), so all
    # three diagnostics share the same log-scaled discrepancy semantics.
    fig,axes=plt.subplots(1,5,figsize=(16,3.8),sharey=True); axes=axes.ravel()
    all_values=[]
    cached=[]
    for ax,name in zip(axes,BENCHMARKS):
        path=Path(root)/'geometry_artifacts'/name/'radius_stability.csv'; rows=list(csv.DictReader(path.open()))
        h=np.array([float(r['scale']) for r in rows]); err=np.maximum(np.array([float(r['matrix_adjacent_relative_error']) for r in rows]),1e-20); overlap=np.clip(np.array([float(r['subspace_adjacent_overlap']) for r in rows]),0.0,1.0); drift=np.maximum(np.array([float(r['allocation_adjacent_mse']) for r in rows]),1e-20); deficit=1.0-overlap; deficit=np.where(deficit < 1e-14, 1e-20, deficit)
        cached.append((ax,name,h,err,drift,deficit)); all_values.extend(np.concatenate([err[np.isfinite(err)],drift[np.isfinite(drift)],deficit[np.isfinite(deficit)]]))
    ymin=max(1e-20,10**(np.floor(np.log10(min(all_values)))-0.2)); ymax=10**(np.ceil(np.log10(max(all_values)))+0.2)
    for index,(ax,name,h,err,drift,deficit) in enumerate(cached):
        ax.plot(h,err,'o-',color='#2678B5',label='matrix error'); ax.plot(h,drift,'s-',color='#FF7F0E',label='allocation drift'); ax.plot(h,deficit,'^-',color='#B64342',label='subspace deficit ($1-$overlap)')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(ymin,ymax); ax.set_title(LABELS[name]); ax.set_xlabel('finite-scale radius $h$',color='black',fontsize=8); ax.set_ylabel('error / deficit (log)',color='black',fontsize=8)
        # Match the spectra figure's compact typography: show only four
        # representative radius labels, while retaining all seven plotted
        # points and the logarithmic scale.
        shown=np.array([0.00125,0.005,0.02,0.08]); ax.set_xticks(shown); ax.set_xticklabels([f'{value:g}' for value in shown],fontsize=7); ax.tick_params(axis='x',colors='black',labelbottom=True); ax.tick_params(axis='y',colors='black',labelleft=True,labelsize=7)
        # Match one individual panel in geometry_global_spectra: vertically
        # elongated, narrow axes rather than a wide squat panel.
        ax.set_box_aspect(1.12)
        # Deliberately omit grid lines in this compact five-panel diagnostic.
    handles=[plt.Line2D([0],[0],color='#2678B5',marker='o',label='matrix error'), plt.Line2D([0],[0],color='#FF7F0E',marker='s',label='allocation drift'), plt.Line2D([0],[0],color='#B64342',marker='^',label='subspace deficit ($1-$overlap)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(0.5,0.002),ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.24, top=0.90, wspace=0.18); _save(fig,Path(out)/'geometry_radius_stability')

def plot_spectra(root,out):
    fig,axes=plt.subplots(1,5,figsize=(16,3.8));
    for ax,name in zip(axes,BENCHMARKS):
        archive=np.load(Path(root)/'geometry_artifacts'/name/'global_geometry_all_scales.npz'); eig=archive['0.02_eigenvalues']; eig=np.maximum(eig,0); eig=eig/eig.sum(); cum=np.cumsum(eig); x=np.arange(1,min(30,len(eig))+1); ax.plot(x,eig[:len(x)],'o-',color='#0F4D92',label='lambda'); ax2=ax.twinx(); ax2.plot(x,cum[:len(x)],'-',color='#B64342',label='cumulative'); ax2.axhline(.9,color='#B64342',ls='--',lw=.8); ax.set_title(LABELS[name]); ax.set_xlabel('mode'); ax.set_ylabel('mass'); ax2.set_ylim(0,1.05)
    handles=[plt.Line2D([0],[0],color='#0F4D92',marker='o',label='eigenvalue mass'), plt.Line2D([0],[0],color='#B64342',label='cumulative mass'), plt.Line2D([0],[0],color='#B64342',linestyle='--',label='90% cumulative-mass threshold')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(0.5,0.005),ncol=3,frameon=False,fontsize=9)
    fig.tight_layout(rect=(0,0.10,1,1)); _save(fig,Path(out)/'geometry_global_spectra')

def plot_B_allocation(root,out):
    # Four explicit rows per benchmark: low/median/high local B_i and the
    # mode-fraction allocation. The previous line plots overlaid all B_i rows
    # and the raw weights were dominated by smooth capacity; both effects made
    # the physical mode structure unreadable.
    fig = plt.figure(figsize=(17.2, 10.0))
    # Reserve a dedicated sixth column for row-level colorbars.  Placing the
    # bars in explicit axes avoids the previous behavior where they were
    # squeezed into / visually attached to the right-most benchmark panel.
    grid = fig.add_gridspec(
        4, 6,
        width_ratios=[1, 1, 1, 1, 1, 0.085],
        left=0.055, right=0.985, bottom=0.075, top=0.925,
        wspace=0.24, hspace=0.34,
    )
    axes = np.empty((4, 5), dtype=object)
    for row in range(4):
        for col in range(5):
            axes[row, col] = fig.add_subplot(grid[row, col])
    cbar_axes = [fig.add_subplot(grid[row, 5]) for row in range(4)]
    activity_labels = ('low activity', 'median activity', 'high activity')
    # Keep one representative mappable per row so every row receives its own
    # colorbar.  This is intentional: a reader can interpret any row without
    # having to scan to a shared legend belonging to another visual encoding.
    row_images = [None, None, None, None]
    records = []
    all_fraction_values = []
    for col, name in enumerate(BENCHMARKS):
        art = Path(root) / 'geometry_artifacts' / name
        local = np.load(art / 'local_geometry_all_scales.npz')['B_0.02']
        allocation = np.load(art / 'allocation_all_scales.npz')
        weights = allocation['0.02_weights']
        strength = np.trace(local, axis1=1, axis2=2)
        order = np.argsort(strength)
        picks = (order[0], order[len(order) // 2], order[-1])
        records.append((col, name, local, weights, picks, strength))
        # Exclude smooth capacity here: mode-fraction is explicitly the
        # physical modes plus complement, normalized to sum to one.
        fractions = weights[:, 1:]
        fractions = fractions / np.maximum(fractions.sum(axis=1, keepdims=True), 1e-12)
        sorted_fraction = fractions[np.argsort(1.0 - weights[:, 0])]
        show = sorted_fraction[:min(512, len(sorted_fraction))]
        all_fraction_values.append(show.ravel())

    # The absolute B_i magnitudes differ by several orders across benchmarks.
    # Normalize each benchmark by its own robust 99.5th-percentile magnitude;
    # the row-level colorbars then have a common, valid interpretation while
    # retaining visible structure in every benchmark panel.
    fraction_vmax = max(float(np.percentile(np.concatenate(all_fraction_values), 99.5)), 1e-8)

    for col, name, local, weights, picks, strength in records:
        geometry_vmax = max(float(np.percentile(np.abs(local[list(picks)]), 99.5)), 1e-15)
        for row, (pick, label) in enumerate(zip(picks, activity_labels)):
            ax = axes[row, col]
            # B_i is positive semidefinite, but its signed off-diagonal entries
            # made a diverging map spend most of the first-row dynamic range on
            # near-zero pale colors.  Use an independent robust magnitude scale
            # and a power-normalized sequential map for each panel.  This keeps
            # the panels comparable in structure while making weak geometry
            # visible in every benchmark.
            panel_values = np.clip(np.abs(local[pick]) / geometry_vmax, 0.0, 1.0)
            # Low-saturation YlOrRd sequential palette requested for the local
            # geometry panels; panel-wise normalization preserves weak detail.
            image = ax.imshow(panel_values, cmap='YlOrRd', norm=PowerNorm(gamma=0.65, vmin=0.0, vmax=1.0), aspect='auto', interpolation='nearest')
            if row_images[row] is None:
                row_images[row] = image
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0: ax.set_ylabel(f'{label}\nlocal $B_i$', fontsize=9)
            if row == 0: ax.set_title(LABELS[name], fontsize=11, pad=10)
        fractions = weights[:, 1:]
        fractions = fractions / np.maximum(fractions.sum(axis=1, keepdims=True), 1e-12)
        sorted_fraction = fractions[np.argsort(1.0 - weights[:, 0])]
        show = sorted_fraction[:min(512, len(sorted_fraction))]
        ax = axes[3, col]
        image = ax.imshow(show.T, aspect='auto', interpolation='nearest', cmap='YlOrRd', norm=PowerNorm(gamma=0.75, vmin=0.0, vmax=fraction_vmax))
        row_images[3] = image
        ax.set_xlabel('centers sorted by total capacity', fontsize=8)
        ax.set_xticks([])
        ax.set_yticks(np.arange(show.shape[1]))
        ax.set_yticklabels(['m{}'.format(i + 1) for i in range(show.shape[1])], fontsize=6)
        if col == 0: ax.set_ylabel('mode fractions\n(+ complement)', fontsize=9)
    # A separate row-level colorbar is required for every row.  The first three
    # rows share the same signed geometry semantics and limits, but retaining a
    # colorbar beside each row makes the figure self-contained when cropped or
    # read row-by-row.  The allocation row has a distinct nonlinear fraction
    # scale and therefore uses its own mappable and label.
    for row in range(3):
        cbar = fig.colorbar(row_images[row], cax=cbar_axes[row])
        cbar.set_label('panel-normalized $|B_i|$', fontsize=8, labelpad=5)
        cbar.ax.tick_params(labelsize=6)
    cbar = fig.colorbar(row_images[3], cax=cbar_axes[3])
    cbar.set_label('mode-fraction allocation', fontsize=8, labelpad=5)
    cbar.ax.tick_params(labelsize=6)
    fig.suptitle('Local geometry and sample-wise physical mode allocation', y=0.995, fontsize=15)
    _save(fig, Path(out) / 'local_geometry_allocation_heatmaps')

def plot_D(root,out):
    scales=np.array([.00125,.0025,.005,.01,.02,.04,.08])
    fig,axes=plt.subplots(1,5,figsize=(17,4))
    for ax,name in zip(axes,BENCHMARKS):
        data=np.load(Path(root)/'geometry_artifacts'/name/'diagnostic_D_subset.npz')
        key=sorted(data.files)[0]
        matrix=data[key][np.argmin(np.abs(scales-.02))]
        value=np.log10(np.abs(matrix)+1e-12)
        ax.imshow(value,aspect='auto',cmap='viridis')
        ax.set_title(LABELS[name]); ax.set_xlabel('input'); ax.set_ylabel('state')
    fig.suptitle('Representative finite-scale Jacobian variation $D_{ik}^h$ at h=0.02',y=1.03)
    fig.tight_layout(); _save(fig,Path(out)/'diagnostic_D_heatmaps')

def main(root='results/ga_nrl_five',out='paper_outputs'):
    plot_radius(root,out); plot_spectra(root,out); plot_B_allocation(root,out); plot_D(root,out); return 0

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default='results/ga_nrl_five'); p.add_argument('--output',default='paper_outputs'); a=p.parse_args(); raise SystemExit(main(a.root,a.output))

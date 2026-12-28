"""Plot allocation MSE and mode-fraction MSE for the five-benchmark ablation."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
METHODS=["ga_nrl_geometry_router","input_only_simplex_router","random_geometry_router","scalar_capacity_uniform_router","constant_mean_target"]
LABELS=["NRGD","Raw-input control","Random-projector control","Intensity-only control","Mean-target control"]
def main(root="results/ga_nrl_five",output="paper_outputs/five_benchmark_baseline_figure"):
    with (Path(root)/"baseline_comparison.csv").open(newline="") as h: rows=list(csv.DictReader(h))
    all_benchmarks=["synthetic","ieee118_rich","coupled_duffing","allen_cahn_2d","shallow_water_2d"]; all_labels={"synthetic":"Synthetic","ieee118_rich":"IEEE-118","coupled_duffing":"Duffing","allen_cahn_2d":"Allen-Cahn","shallow_water_2d":"Shallow-water"}
    benchmarks=[b for b in all_benchmarks if any(r["benchmark"]==b for r in rows)]; labels=[all_labels[b] for b in benchmarks]
    mse=np.zeros((len(METHODS),len(benchmarks))); frac=np.zeros_like(mse)
    for i,m in enumerate(METHODS):
        for j,b in enumerate(benchmarks):
            c=[r for r in rows if r["method"]==m and r["benchmark"]==b]; mse[i,j]=np.mean([float(r["allocation_mse"]) for r in c]); frac[i,j]=np.mean([float(r["mode_fraction_mse"]) for r in c])
    ratio=mse/mse[0][None,:]
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":1.4,"svg.fonttype":"none"})
    fig,axes=plt.subplots(1,2,figsize=(12,4.5)); x=np.arange(len(benchmarks)); width=.15; colors=["#0F4D92","#3775BA","#9A4D8E","#B64342","#CFCECE"]
    for i,(label,color) in enumerate(zip(LABELS,colors)):
        axes[0].bar(x+(i-2)*width,ratio[i],width,label=label,color=color,edgecolor="black",linewidth=.4); axes[1].bar(x+(i-2)*width,frac[i],width,label=label,color=color,edgecolor="black",linewidth=.4)
    axes[0].axhline(1,color="#B64342",linewidth=1.2,linestyle="--"); axes[0].set_ylabel("Allocation MSE / NRGD MSE"); axes[0].set_title("Relative allocation error"); axes[0].set_yscale("log")
    axes[1].set_ylabel("Mode-fraction MSE"); axes[1].set_title("Physical mode allocation error")
    for ax in axes: ax.set_xticks(x,labels,rotation=20,ha="right"); ax.grid(axis="y",color="#CFCECE",alpha=.45)
    axes[0].legend(frameon=False,fontsize=8,ncol=2); fig.tight_layout(pad=1.3); path=Path(output); path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path.with_suffix(".png"),dpi=300,bbox_inches="tight"); fig.savefig(path.with_suffix(".pdf"),bbox_inches="tight"); fig.savefig(path.with_suffix(".svg"),bbox_inches="tight"); plt.close(fig); return 0
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--root",default="results/ga_nrl_five"); p.add_argument("--output",default="paper_outputs/five_benchmark_baseline_figure"); a=p.parse_args(); raise SystemExit(main(a.root,a.output))

from pathlib import Path
import json,sys,os
P=Path(__file__).resolve().parent;R=P.parent
sys.path.insert(0,str(R/'tmp/paper_plot_deps'))
os.environ.setdefault('MPLCONFIGDIR',str(R/'tmp/mpl_cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'mathtext.fontset':'stix','font.size':11})
CASES=['duffing','allen_cahn','shallow_water','ieee118','kuramoto','heat']
fig=plt.figure(figsize=(15,10));records=[]
for i,name in enumerate(CASES):
 d=dict(np.load(P/name/'computed.npz'));m=json.loads((P/name/'computed.json').read_text(encoding='utf-8'));u,v=np.meshgrid(d['grid_axis'],d['grid_axis']);z=d['grid_f'].reshape(u.shape)
 ax=fig.add_subplot(2,3,i+1,projection='3d');ax.plot_surface(u,v,z,color='#c5d4df',edgecolor='#8295a5',linewidth=.28,alpha=.55,rstride=2,cstride=2,antialiased=True)
 ax.set_xlabel('$u$',labelpad=3);ax.set_ylabel('$v$',labelpad=3);ax.set_zlabel(m['display']['z_label'],labelpad=10)
 ax.view_init(elev=27,azim=-75);ax.set_box_aspect((1,1,.76));ax.set_xticks([-.8,0,.8]);ax.set_yticks([-.8,0,.8]);ax.set_zticks(m['display']['z_ticks']);ax.ticklabel_format(useOffset=False,axis='z',style='plain');ax.zaxis.set_tick_params(pad=6)
 for a in [ax.xaxis,ax.yaxis,ax.zaxis]:a.pane.set_alpha(0)
 ax.grid(False);ax.set_title(m['name'],fontsize=14,pad=2)
 records.append({'case':name,'raw_output':m['scalar_output'],'values_exactly_from_case_grid':True,'equation_coefficients_unchanged':True,'output_transform':'none'})
fig.subplots_adjust(left=.015,right=.97,top=.94,bottom=.055,hspace=.16,wspace=.12)
fig.savefig(P/'真实曲面总览.png',dpi=220);plt.close(fig)
(P/'overview_sources.json').write_text(json.dumps(records,indent=2),encoding='utf-8')

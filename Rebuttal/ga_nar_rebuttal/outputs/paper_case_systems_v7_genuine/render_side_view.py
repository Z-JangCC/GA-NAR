"""ABE comparison; unchanged other panels, bottom-centred local legend."""
from pathlib import Path
import sys,os,json,hashlib
import argparse
parser=argparse.ArgumentParser(description="Render a six-panel NRGD section.")
parser.add_argument("--data",required=True)
parser.add_argument("--metadata")
parser.add_argument("--output",required=True)
args=parser.parse_args()
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.text import Text
from mpl_toolkits.mplot3d import proj3d
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':11,
 'mathtext.fontset':'stix','axes.linewidth':.65,'xtick.labelsize':9,'ytick.labelsize':9,'svg.fonttype':'none'})
BLUE='#3265a8';RED='#bd4651';DARK='#252b31';GREY='#a7b1bb'
LOC=['#4b8b6a','#ae8730','#9b76a3','#bd7866','#548ba2','#86846a']
MARK=['o','s','^','D','v','P']
CMAP=LinearSegmentedColormap.from_list('redblue',['#3265a8','#aecbdc','#faf9f7','#e7b3b5','#bd4651'])
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=Path(args.data).resolve();d=np.load(source);m=json.loads((Path(args.metadata).resolve() if args.metadata else source.with_suffix('.json')).read_text(encoding='utf-8'))
assert sha(source)==m['npz_sha256']

DISPLAY=m.get('display',{})
for field in ['grid_pi_R','comparison_ids','locations_modal']:
    if field not in d.files:raise ValueError('Missing computed field: '+field)
    if not np.isfinite(d[field]).all():
        if field=='grid_pi_R' and m.get('allocation_undefined_at_zero_response'):
            if not np.array_equal(np.isfinite(d[field]),d['grid_pi_valid']):raise ValueError('Invalid allocation mask')
            if not np.isnan(d[field][~d['grid_pi_valid']]).all():raise ValueError('Undefined allocation must be NaN')
        else:raise ValueError('Nonfinite computed field: '+field)
if m.get('comparison_labels')!=['A','B','E']:raise ValueError('The frozen comparison labels are A/B/E.')
if not np.array_equal(d['comparison_ids'],[0,1,4]):raise ValueError('A/B/E must refer to the shared A-F point array.')
if not np.array_equal(d['comparison_modal'],d['locations_modal'][[0,1,4]]):raise ValueError('Point correspondence is inconsistent.')
rank=int(np.searchsorted(np.cumsum(d['eigenvalues']),.90)+1)
if rank!=1:raise ValueError('Measured rank is not one; do not force a two-axis dominant/complement story.')
notes=m.get('comparison_notes')
if not isinstance(notes,list) or len(notes)!=3:raise ValueError('Provide three comparison notes supported by the new data.')
if notes[1]=='Higher intensity' and not d['comparison_rho'][1]>d['comparison_rho'][0]:
    raise ValueError('Higher intensity is not supported by the B/A measurements.')
if notes[2]=='More complement' and not d['comparison_pi_R'][2]<d['comparison_pi_R'][0]:
    raise ValueError('More complement is not supported by the E/A measurements.')

fig=plt.figure(figsize=(16,10),facecolor='white');used={};point_handles=[]
HEADINGS={'a':'Response probes','b':'Global response orientation','c':'Finite-scale Jacobian variation',
 'd':'Local intensity','e':'Subspace allocation','f':'Local directional responses'}
caption_groups={}
t=d['grid_axis'];tt,ss=np.meshgrid(t,t);f=d['grid_f'].reshape(len(t),len(t))
def style3d(ax,elev=35,azim=-60):
    ax.view_init(elev=elev,azim=azim);ax.set_box_aspect((1,1,.76));ax.grid(False)
    ax.set(xlabel=DISPLAY.get('t_label',r'$t=(Cq)_1$'),ylabel=DISPLAY.get('s_label',r'$s=(Cq)_2$'),zlabel=DISPLAY.get('z_label',r'$f_{\rm cap}$'))
    ax.set_xticks(DISPLAY.get('t_ticks',[-2,0,2]));ax.set_yticks(DISPLAY.get('s_ticks',[-2,0,2]));ax.set_zticks(DISPLAY.get('z_ticks',[0,1,2]));ax.tick_params(labelsize=8,pad=-1);ax.zaxis.set_tick_params(pad=4)
    if DISPLAY.get('z_no_offset'):ax.ticklabel_format(axis='z',style='plain',useOffset=False)
    for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
        axis.pane.fill=False;axis.pane.set_edgecolor('white');axis.line.set_linewidth(.55)
def point3d(ax,j,offset,clear_label=False):
    p=d['locations_modal'][j];z=d['locations_f'][j]
    ax.scatter(*p,z,s=38,c=LOC[j],marker=MARK[j],edgecolor='white',lw=.65,depthshade=False,zorder=10)
    x,y,_=proj3d.proj_transform(*p,z,ax.get_proj())
    return ax.annotate('ABCDEF'[j],(x,y),xycoords='data',xytext=offset,textcoords='offset points',fontsize=11.5,weight='bold',color=LOC[j],zorder=13,
        bbox={'facecolor':'white','edgecolor':'none','alpha':.82,'pad':.5} if clear_label else None,
        arrowprops={'arrowstyle':'-','color':LOC[j],'lw':.55} if clear_label else None)

# (a) Keep the original response mesh, adding foreground locations only.
a=fig.add_axes([.003,.535,.318,.382],projection='3d',computed_zorder=False)
mesh_step=max(1,int(round(len(t)/24)));point_step=max(1,int(round(len(t)/40)))
a.plot_wireframe(tt,ss,f,rstride=mesh_step,cstride=mesh_step,color=GREY,lw=.43,alpha=.60,zorder=1)
a.scatter(tt[::point_step,::point_step],ss[::point_step,::point_step],f[::point_step,::point_step],s=.7,c=GREY,alpha=.48,depthshade=False,zorder=2)
for j in range(6):
    ring_step=max(1,int(round(d['ring_modal'].shape[1]/32)))
    p=d['ring_modal'][j,::ring_step];z=d['ring_f'][j,::ring_step]
    sizes=5+10*d['locations_r'][j,::ring_step]/d['locations_r'].max()
    a.scatter(p[:,0],p[:,1],z,s=sizes,c=LOC[j],alpha=.80,lw=0,depthshade=False,zorder=3)
style3d(a,elev=28,azim=-75)
a_offsets=DISPLAY.get('a_label_offsets_points',[(7,-10),(7,5),(-16,7),(-15,-7),(7,-12),(-15,5)])
if len(a_offsets)!=6:raise ValueError('Provide one panel-a label offset for each A-F point.')
for j,offset in enumerate(a_offsets):point3d(a,j,offset,clear_label=DISPLAY.get('a_clear_labels',False))
used['a']=d['locations_modal'].tolist()
caption_groups['a']=[a]

# (b) Keep ONE overlaid cloud, adding individual labels and matching symbols.
b=fig.add_axes([.393,.582,.244,.325])
allv=(np.sqrt(d['global_r'])[:,:,None]*d['global_n']).reshape(-1,2)
b.scatter(allv[:,0],allv[:,1],s=.75,c=GREY,alpha=.055,rasterized=True)
vectors=d['locations_response_vectors']
for j in range(6):
    v=vectors[j];closed=np.vstack([v,v[0]])
    b.plot(closed[:,0],closed[:,1],color=LOC[j],lw=.75,alpha=.70)
    marker_step=max(1,int(round(len(v)/12)))
    b.scatter(v[::marker_step,0],v[::marker_step,1],s=15,c=LOC[j],marker=MARK[j],alpha=.95,lw=.3,edgecolor='white',zorder=5)
Q=d['eigenbasis'];mass=d['eigenvalues'];radius=float(np.linalg.norm(allv,axis=1).max())*1.06
for j,col in enumerate((BLUE,RED)):
    e=Q[:,j]*radius*.93*np.sqrt(mass[j]/mass[0])
    b.add_patch(FancyArrowPatch(-e,e,arrowstyle='<|-|>',mutation_scale=11,lw=1.7 if j==0 else 1.3,color=col,zorder=4))
b.axhline(0,c='#d0d5da',lw=.4);b.axvline(0,c='#d0d5da',lw=.4)
b.set_aspect('equal');b.set_xlim(-radius,radius);b.set_ylim(-radius,radius)
b.set_xticks(DISPLAY.get('response_ticks',[-4,-2,0,2,4]));b.set_yticks(DISPLAY.get('response_ticks',[-4,-2,0,2,4]));b.spines[['top','right']].set_visible(False)
b.set_xlabel(r'$\sqrt{r_h(x,n)}\,n_1$',labelpad=3)
b.set_ylabel(r'$\sqrt{r_h(x,n)}\,n_2$',labelpad=3)
# One labelled point on each measured trace; labels stay short and non-overlapping.
targets=[(55,(-10,10)),(10,(8,9)),(33,(-15,8)),(60,(-16,-13)),(92,(9,-12)),(2,(9,-5))]
b_label_boxes=[];b_label_offsets=[]
fig.canvas.draw();b_renderer=fig.canvas.get_renderer()
for j,(k,offset) in enumerate(targets):
    k=int(round(k*len(vectors[j])/96))%len(vectors[j])
    p=vectors[j,k];b.scatter(*p,s=28,c=LOC[j],marker=MARK[j],edgecolor='white',lw=.4,zorder=7)
    text=b.annotate('ABCDEF'[j],p,xytext=offset,textcoords='offset points',color=LOC[j],weight='bold',fontsize=11,
        arrowprops={'arrowstyle':'-','lw':.55,'color':LOC[j]},zorder=8)
    candidates=[offset]+[(offset[0]+dx,offset[1]+dy) for r in (12,24,36,48) for dx,dy in [(0,r),(-r,0),(r,0),(0,-r),(-r,r),(r,r),(-r,-r),(r,-r)]]
    for trial in candidates:
        text.set_position(trial);text.update_positions(b_renderer)
        box=Text.get_window_extent(text,b_renderer).expanded(1.22,1.22)
        if not any(box.overlaps(prior) for prior in b_label_boxes):break
    b_label_boxes.append(box);b_label_offsets.append(list(trial))
used['b']=d['locations_modal'].tolist()
caption_groups['b']=[b]
fig.add_artist(FancyArrowPatch((.326,.744),(.368,.744),transform=fig.transFigure,arrowstyle='-|>',mutation_scale=11,lw=.9,color=DARK))

# (c) Same cap and centres: symmetric probes with actual endpoint Jacobians.
c=fig.add_axes([.672,.545,.302,.380],projection='3d',computed_zorder=False)
c.plot_surface(tt,ss,f,color='#e4edf4',alpha=.48,shade=True,rstride=max(1,int(round(len(t)/30))),cstride=max(1,int(round(len(t)/30))),lw=0,zorder=1)
c.plot_wireframe(tt,ss,f,rstride=max(1,int(round(len(t)/15))),cstride=max(1,int(round(len(t)/15))),color='#8fa1b0',lw=.47,alpha=.75,zorder=2)
for j in range(3):
    p=d['pair_modal'][j]
    c.plot(p[:,0],p[:,1],d['pair_f'][j],c='#9aa5ae',lw=.55,alpha=.45,zorder=3)
for j,global_id in enumerate(d['comparison_ids'].astype(int)):
    col=LOC[global_id];p=d['local_section_modal'][j]
    c.plot(p[:,0],p[:,1],d['local_section_f'][j],c=col,lw=1.7,zorder=5)
    for e,idx in enumerate((0,2)):
        p=d['endpoint_planes_modal'][j,e];z=d['endpoint_planes_f'][j,e]
        c.plot_surface(p[:,:,0],p[:,:,1],z,color=col,alpha=.26,shade=False,lw=0,zorder=6)
        for row,column in ((0,slice(None)),(-1,slice(None)),(slice(None),0),(slice(None),-1)):
            c.plot(p[row,column,0],p[row,column,1],z[row,column],color=col,lw=.75,
                ls=(0,(2,2)) if e==0 else '-',zorder=7)
        for bidx in range(2):
            p=d['endpoint_cross_modal'][j,e,bidx]
            c.plot(p[:,0],p[:,1],d['endpoint_cross_f'][j,e,bidx],c=col,lw=1.25,zorder=8)
        p=d['local_probe_modal'][j,idx];z=d['local_probe_f'][j,idx]
        c.scatter(*p,z,s=22,marker='o',facecolor='white' if e==0 else col,edgecolor=col,lw=.8,depthshade=False,zorder=9)
style3d(c,elev=30,azim=-75)
c_texts=[]
for j,offset in zip(d['comparison_ids'].astype(int),[(-26,3),(14,9),(-23,-3)]):c_texts.append(point3d(c,j,offset,clear_label=True))
negative_label_offsets=[(-4,-24),(20,-5),(-11,-24)]
for j,global_id in enumerate(d['comparison_ids'].astype(int)):
    for idx,sign,offset in ((0,r'$-h$',negative_label_offsets[j]),(2,r'$+h$',(5,6))):
        p=d['local_probe_modal'][j,idx];z=d['local_probe_f'][j,idx]
        x,y,_=proj3d.proj_transform(*p,z,c.get_proj())
        c_texts.append(c.annotate(sign,(x,y),xycoords='data',xytext=offset,textcoords='offset points',
            fontsize=9.5,color=LOC[global_id],zorder=12,
            bbox={'facecolor':'white','edgecolor':'none','alpha':.86,'pad':.35} if idx==0 else None,
            arrowprops={'arrowstyle':'-','color':LOC[global_id],'lw':.5,'shrinkA':2,'shrinkB':3} if idx==0 or DISPLAY.get('auto_probe_labels') else None))
used['c']=d['comparison_modal'].tolist()
caption_groups['c']=[c]

# (d,e) Preserve the maps, add matching foreground IDs, move C labels left.
for name,field,pos,cbpos,cmap in (
    ('d','grid_rho',[.055,.087,.260,.330],[.322,.087,.009,.330],CMAP),
    ('e','grid_pi_R',[.398,.087,.260,.330],[.665,.087,.009,.330],CMAP.reversed())):
    ax=fig.add_axes(pos);val=np.ma.masked_invalid(d[field].reshape(len(t),len(t)))
    if np.ma.is_masked(val):ax.set_facecolor('#e3e6e8')
    cmap=cmap.copy();cmap.set_bad('#e3e6e8')
    im=ax.pcolormesh(t,t,val,shading='gouraud',cmap=cmap,vmin=0,vmax=1,rasterized=True)
    ax.contour(t,t,val,levels=[.2,.35,.5,.65] if name=='d' else [.65,.8,.9,.97],colors='#7b8792',linewidths=.45,alpha=.6)
    ax.set_xticks(DISPLAY.get('t_ticks',[-2,0,2]));ax.set_yticks(DISPLAY.get('s_ticks',[-2,0,2]));ax.tick_params(length=3,pad=3)
    ax.set_xlabel(DISPLAY.get('t_label',r'$t=(Cq)_1$'),labelpad=3);ax.set_ylabel(DISPLAY.get('s_label',r'$s=(Cq)_2$'),labelpad=3)
    for j,label in enumerate('ABCDEF'):
        p=d['locations_modal'][j];ax.scatter(*p,s=34,c=LOC[j],marker=MARK[j],edgecolor='white',lw=.65,zorder=5)
        ax.annotate(label,p,xytext=[(7,-11),(7,5),(-16,-12),(-15,-10),(7,-11),(-15,5)][j],textcoords='offset points',fontsize=11,color=DARK,weight='bold')
    cb=fig.colorbar(im,cax=fig.add_axes(cbpos),ticks=[0,.5,1])
    cb.ax.tick_params(labelsize=8,length=2)
    cb.ax.set_title(r'$\rho_f^\star$' if name=='d' else r'$\pi_{f,R}^\star$',fontsize=13,pad=9)
    used[name]=d['locations_modal'].tolist()
    caption_groups[name]=[ax,cb.ax]

# (f) Preserve directional spokes and fixed blue/red orientations; actual
# response lengths now show strength, and component arrows show allocation.
glyph_size=1.22;w=glyph_size/16;hh=glyph_size/10;scale=float(d['comparison_scale'])
row_notes=m['comparison_notes']
for j,label in enumerate(m['comparison_labels']):
    bottom=.304-j*.122
    ax=fig.add_axes([.786,bottom,w,hh]);ax.set_aspect('equal');ax.axis('off')
    for k,v in enumerate(d['comparison_rays'][j]/scale):
        ax.plot([0,v[0]],[0,v[1]],c='#b4bdc5',lw=.75,alpha=.55,solid_capstyle='round')
    for k,col in enumerate((BLUE,RED)):
        end=d['comparison_components'][j,k]/scale
        ax.add_patch(FancyArrowPatch(-end,end,arrowstyle='<|-|>',mutation_scale=min(7.5,40*float(np.linalg.norm(end))),
            shrinkA=0,shrinkB=0,lw=2.0,color=col,zorder=5))
    ax.scatter(0,0,s=8,c=DARK,zorder=6);ax.set_xlim(-1.15,1.15);ax.set_ylim(-1.15,1.15)
    fig.text(.754,bottom+hh/2,label,fontsize=13,weight='bold',color=LOC[int(d['comparison_ids'][j])],ha='right',va='center')
    fig.text(.874,bottom+hh/2,row_notes[j],fontsize=10.5,color=DARK,ha='left',va='center')
used['f']=d['comparison_modal'].tolist()
legend_ax=fig.add_axes([.697,.014,.301,.036]);legend_ax.axis('off')
legend_ax.legend(handles=[Line2D([0],[0],color=BLUE,lw=2,label='Dominant'),
    Line2D([0],[0],color=RED,lw=2,label='Complement')],loc='center',ncol=2,frameon=False,
    fontsize=10,handlelength=2.0,columnspacing=2.1)

# Place every subfigure title BELOW the plotted content. Centre on actual tight
# bounds (including axis letters / colourbar), rather than left-aligning it.
fig.canvas.draw();renderer=fig.canvas.get_renderer();caption_positions={}
c_label_positions=[]
if DISPLAY.get('auto_probe_labels'):
    obstacles=[]
    for plane in d['endpoint_planes_modal'].reshape(-1,7,7,2):
        # Height is indexed in the same ordering as the modal plane array.
        index=len(obstacles);z=d['endpoint_planes_f'].reshape(-1,7,7)[index]
        px,py,_=proj3d.proj_transform(plane[:,:,0].ravel(),plane[:,:,1].ravel(),z.ravel(),c.get_proj())
        screen=c.transData.transform(np.column_stack([np.ravel(px),np.ravel(py)]))
        obstacles.append(Bbox.from_extents(screen[:,0].min()-2,screen[:,1].min()-2,screen[:,0].max()+2,screen[:,1].max()+2))
    occupied=[]
    candidates=[(x,y) for r in (14,22,30,38) for x,y in ((r,0),(-r,0),(0,r),(0,-r),(r,r),(-r,r),(r,-r),(-r,-r))]
    for annotation in c_texts:
        original=annotation.get_position();best=None
        for position in [original]+candidates:
            annotation.set_position(position);annotation.update_positions(renderer)
            box=Text.get_window_extent(annotation,renderer).expanded(1.10,1.18)
            overlap=0.
            for target in obstacles+occupied:
                intersection=Bbox.intersection(box,target)
                if intersection is not None:overlap+=intersection.width*intersection.height
            outside=box.x0<fig.bbox.width*.665 or box.x1>fig.bbox.width*.997 or box.y0<fig.bbox.height*.52 or box.y1>fig.bbox.height*.95
            score=overlap*20+(1e6 if outside else 0)+.01*(position[0]**2+position[1]**2)
            if best is None or score<best[0]:best=(score,position,box)
        annotation.set_position(best[1]);annotation.update_positions(renderer);occupied.append(best[2])
        c_label_positions.append(list(best[1]))
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
for name,group in caption_groups.items():
    bbox=Bbox.union([ax.get_tightbbox(renderer) for ax in group]).transformed(fig.transFigure.inverted())
    x=(bbox.x0+bbox.x1)/2;y=.486 if name in 'abc' else -.018
    fig.text(x,y,'('+name+') '+HEADINGS[name],fontsize=13,ha='center',va='top')
    caption_positions[name]=[x,y]
x=(.697+.998)/2;y=-.018
fig.text(x,y,'(f) '+HEADINGS['f'],fontsize=13,ha='center',va='top')
caption_positions['f']=[x,y]

out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
for ext in ('png','svg','pdf'):fig.savefig(out/f'NRGD_complete.{ext}',dpi=240,bbox_inches='tight',pad_inches=.11)
fig.savefig(out/'NRGD_local_response_detail.png',dpi=280,
    bbox_inches=Bbox.from_extents(.69*16,-.05*10,.998*16,.45*10),pad_inches=.06)
fig.savefig(out/'NRGD_jacobian_probe_detail.png',dpi=280,
    bbox_inches=Bbox.from_extents(.65*16,.455*10,.998*16,.95*10),pad_inches=.06)
plt.close(fig)
(out/'render_manifest.json').write_text(json.dumps({'source_sha256':sha(source),'renderer_sha256':sha(__file__),
 'base_layout':'NRGD-SIX-PANEL-1.0','point_correspondences':used,
 'b_six_locations_in_one_overlaid_cloud':True,'b_label_offsets_points':b_label_offsets,'b_avoid_label_collisions':True,'b_labeled_curve_indices':[v[0] for v in targets],
 'comparison_labels':m['comparison_labels'],'comparison_ids':d['comparison_ids'].tolist(),
 'c_tangent_inset_removed':True,'c_pair_names':m['pair_names'],'c_pair_paths_from_solver':True,
 'c_main_message':'same n and h at A/B/E; compare actual endpoint Jacobian planes',
 'c_symmetric_probe_steps':d['local_probe_steps'].tolist(),'c_all_same_n':d['local_probe_n'].tolist(),
 'c_pair_connections_background_only':True,
 'c_minus_h_label_offsets_points':negative_label_offsets,
 'f_directional_glyphs_not_pie':True,'f_all_three_share_response_scale':scale,
 'f_visual_style':'uniform pale grey spokes; blue/red measured component arrows; no circle or dashed reference axes',
 'f_row_notes':row_notes,'f_color_legend':['Dominant','Complement'],
 'f_legend_placement':'below panel f, centred on its column','f_legend_axes':[.697,.014,.301,.036],
 'visible_text_policy':'short panel headings, axis symbols, colorbar symbols, point names, brief local comparisons, endpoint signs and numeric ticks; no long explanations or standalone equations',
 'headings':HEADINGS,'axis_and_colorbar_symbols_restored':True,
 'subfigure_titles_placement':'below each panel and horizontally centred',
 'subfigure_title_positions':caption_positions,
 'c_data_adaptive_label_offsets':c_label_positions,
 'map_limits':[0,1]},indent=2),encoding='utf-8')
print('Rendered frozen NRGD six-panel template.')

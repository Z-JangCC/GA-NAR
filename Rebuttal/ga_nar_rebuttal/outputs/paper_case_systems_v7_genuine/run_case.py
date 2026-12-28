"""Recompute all six panels for one declared physical-system scalar section."""
import argparse,json,time,csv
from pathlib import Path
from adapters import np,la,REGISTRY,ROOT,sha
from implicit_surrogate.sensitivity.spectral_projection import project_sensitivity_spectrum
parser=argparse.ArgumentParser();parser.add_argument('case',choices=REGISTRY);parser.add_argument('--grid',type=int,default=41)
args=parser.parse_args();name=args.case;section=REGISTRY[name]();start=time.time()
OUT=ROOT/'paper_case_figures_v7_search'/name;OUT.mkdir(exist_ok=True,parents=True)
SEED=20261110;H=.35;BOUND=.8
def log(s):print(name+': '+s,flush=True)
log('Preparing standardisation on the declared two-input physical section')
rng=np.random.default_rng(SEED)
train=rng.uniform(-BOUND,BOUND,(512,2));tf,tg=section.evaluate(train)
sigma=train.std(axis=0);sf=float(tf.std());mean=train.mean(axis=0)
if sf<1e-12:raise RuntimeError('Scalar output is constant; cannot invent a response.')
centres=rng.uniform(-BOUND,BOUND,(256,2))
angle=np.arange(16)*2*np.pi/16;dirs=np.column_stack([np.cos(angle),np.sin(angle)])

def measure(xy,directions):
    xy=np.asarray(xy,dtype=float);directions=np.asarray(directions)
    if directions.ndim==2:directions=np.broadcast_to(directions,(len(xy),)+directions.shape)
    energies=np.empty(directions.shape[:2])
    for begin in range(0,len(xy),64):
        end=min(begin+64,len(xy));ns=directions[begin:end]
        gp=section.evaluate(xy[begin:end,None]+H*ns*sigma)[1]*sigma/sf
        gm=section.evaluate(xy[begin:end,None]-H*ns*sigma)[1]*sigma/sf
        energies[begin:end]=np.sum(((gp-gm)/(2*H))**2,axis=-1)
    return energies

log('Computing global directional responses')
# r(n)=r(-n) for symmetric central Jacobian differences, so antipodal pairs
# need not duplicate physical solves. This is an exact identity, not an approximation.
global_half=measure(centres,dirs[:8]);global_r=np.tile(global_half,(1,2))
global_n=np.broadcast_to(dirs,(len(centres),len(dirs),2)).copy()
moment=np.einsum('ij,jk,jl->kl',global_r,dirs,dirs)/global_r.size
if np.trace(moment)<=1e-18:raise RuntimeError('No measurable nonlinear response in this section.')
M,eig,Q=project_sensitivity_spectrum(moment/np.trace(moment))
rank=int(np.searchsorted(np.cumsum(eig),.90)+1)
log('Measured spectrum '+str(eig.tolist())+'; rank '+str(rank))
if rank!=1:
    (OUT/'incompatible_rank.json').write_text(json.dumps({'rank':rank,'eigenvalues':eig.tolist(),'section':section.metadata()},indent=2),encoding='utf-8')
    raise RuntimeError('Measured rank differs from template; no forced rank.')
normalizer=float((2*global_r.mean(axis=1)).mean())
axis=np.linspace(-BOUND,BOUND,args.grid);tt,ss=np.meshgrid(axis,axis)
grid=np.column_stack([tt.ravel(),ss.ravel()]);gf,gg=section.evaluate(grid)
log(f'Computing {len(grid)} heatmap locations')
half=measure(grid,dirs[:8]);tau=2*half.mean(axis=1);rho=tau/(tau+normalizer)
tauR=measure(grid,Q[:,0][None])[:,0];tauC=measure(grid,Q[:,1][None])[:,0]
total=tauR+tauC
pi_valid=total>max(float(total.max())*1e-14,1e-24)
pi=np.full(len(total),np.nan);pi[pi_valid]=tauR[pi_valid]/total[pi_valid]

# Point selection is numerical and recorded; it never changes the maps or spectra.
eligible=(abs(grid[:,0])<=.52+1e-10)&(abs(grid[:,1])<=.52+1e-10)&pi_valid
pool=np.flatnonzero(eligible);rp=rho[pool];pp=pi[pool]
def choose(score,mask=eligible):
    values=np.asarray(score).copy();values[~mask]=np.inf;return int(np.argmin(values))
targetA=float(np.quantile(rp,.30));targetB=float(np.quantile(rp,.93))
iA=choose(((rho-targetA)/.08)**2+.12*np.linalg.norm(grid-np.array([.05,.20]),axis=1))
maskB=eligible&(np.linalg.norm(grid-grid[iA],axis=1)>.30)
iB=choose(((rho-targetB)/.06)**2+((pi-pi[iA])/.08)**2+.10*np.linalg.norm(grid-np.array([.48,.30]),axis=1),maskB)
maskE=eligible&(np.linalg.norm(grid-grid[iA],axis=1)>.30)&(np.linalg.norm(grid-grid[iB],axis=1)>.30)
targetP=float(np.quantile(pp,.08))
iE=choose(((rho-rho[iA])/.10)**2+((pi-targetP)/max(.02,float(pp.max()-pp.min())))**2+.08*np.linalg.norm(grid-np.array([.05,-.44]),axis=1),maskE)
chosen={'A':iA,'B':iB,'E':iE}
for label,target in [('C',[-.45,.48]),('D',[-.48,-.40]),('F',[-.50,.08])]:
    mask=eligible.copy()
    for idx in chosen.values():mask&=np.linalg.norm(grid-grid[idx],axis=1)>.23
    chosen[label]=choose(np.linalg.norm(grid-np.array(target),axis=1),mask)
ids=np.array([chosen[x] for x in 'ABCDEF']);locations=grid[ids];lf=gf[ids]
cmp_ids=np.array([0,1,4]);cmp=locations[cmp_ids];cmp_f=lf[cmp_ids]
location_r=measure(locations,dirs)
ring=locations[:,None]+H*dirs[None]*sigma;ring_f=section.evaluate(ring)[0]
location_R=measure(locations,Q[:,0][None])[:,0];location_C=measure(locations,Q[:,1][None])[:,0]
cmp_r=location_r[cmp_ids]
cmp_ray=np.sqrt(cmp_r)[:,:,None]*dirs[None]
cmp_components=np.sqrt(np.stack([location_R[cmp_ids],location_C[cmp_ids]],axis=1))[:,:,None]*Q.T[None]
scale=float(max(np.linalg.norm(cmp_ray,axis=-1).max(),np.linalg.norm(cmp_components,axis=-1).max()))

log('Computing exact signed probes, endpoint Jacobians and tangent planes')
n=Q[:,0];perp=Q[:,1];steps=np.array([-H,0,H])
probe=cmp[:,None]+steps[None,:,None]*n*sigma
probe_f,probe_g=section.evaluate(probe)
probe_J=probe_g*sigma/sf;delta=(probe_J[:,2]-probe_J[:,0])/(2*H)
probe_score=np.sum(delta*delta,axis=-1)
assert np.allclose(probe_score,location_R[cmp_ids],rtol=1e-8,atol=1e-10)
u=np.linspace(-.42,.42,101)
sec=cmp[:,None]+u[None,:,None]*n*sigma;sec_f=section.evaluate(sec)[0]
patch=np.linspace(-.20,.20,7);du,dv=np.meshgrid(patch,patch)
offset=(du[:,:,None]*n+dv[:,:,None]*perp)*sigma
planes=probe[:,[0,2],None,None,:]+offset[None,None]
planes_f=probe_f[:,[0,2],None,None]+np.einsum('ijd,ked->keij',offset,probe_g[:,[0,2]])
cross_u=np.linspace(-.20,.20,21)
cross_offset=cross_u[None,:,None]*(np.stack([n,perp])*sigma)[:,None]
cross=probe[:,[0,2],None,None,:]+cross_offset[None,None]
cross_f=probe_f[:,[0,2],None,None]+np.einsum('bjd,ked->kebj',cross_offset,probe_g[:,[0,2]])
pairs=np.array([[0,1],[0,2],[2,1]]);path_u=np.linspace(0,1,121)
paths=cmp[pairs[:,0],None]*(1-path_u[None,:,None])+cmp[pairs[:,1],None]*path_u[None,:,None]
path_f=section.evaluate(paths)[0]

notes=['Reference','Higher intensity' if rho[ids[1]]-rho[ids[0]]>.05 else 'State B',
    'More complement' if pi[ids[0]]-pi[ids[4]]>.02 else 'State E']
arrays={'grid_axis':axis,'grid_f':gf,'grid_rho':rho,'grid_pi_R':pi,'grid_pi_valid':pi_valid,'grid_tau':tau,'grid_tau_R':tauR,'grid_tau_C':tauC,
 'global_r':global_r,'global_n':global_n,'global_centres':centres,'moment':moment,'response_operator':M,
 'eigenvalues':eig,'eigenbasis':Q,'projector':Q[:,:1]@Q[:,:1].T,
 'locations_modal':locations,'locations_f':lf,'locations_r':location_r,'location_indices':ids,
 'locations_rho':rho[ids],'locations_pi_R':pi[ids],'locations_n':dirs,'locations_response_vectors':np.sqrt(location_r)[:,:,None]*dirs[None],
 'location_tau_R':location_R,'location_tau_C':location_C,
 'ring_modal':ring,'ring_f':ring_f,'comparison_ids':cmp_ids,'comparison_modal':cmp,'comparison_f':cmp_f,
 'comparison_rho':rho[ids[cmp_ids]],'comparison_pi_R':pi[ids[cmp_ids]],
 'comparison_rays':cmp_ray,'comparison_components':cmp_components,'comparison_scale':np.array(scale),
 'pair_indices':pairs,'pair_modal':paths,'pair_f':path_f,
 'local_probe_steps':steps,'local_probe_n':n,'local_probe_modal':probe,'local_probe_f':probe_f,
 'local_probe_grad_modal':probe_g,'local_probe_jacobian_std':probe_J,'local_probe_response':probe_score,
 'local_section_modal':sec,'local_section_f':sec_f,
 'endpoint_planes_modal':planes,'endpoint_planes_f':planes_f,'endpoint_cross_modal':cross,'endpoint_cross_f':cross_f,
 'h':np.array(H),'q_std':sigma,'q_mean':mean,'f_std':np.array([sf]),'normalizer':np.array(normalizer)}
for key,val in arrays.items():
    if key=='grid_pi_R':assert np.array_equal(np.isfinite(val),pi_valid)
    else:assert np.isfinite(val).all(),key

log('Independent equation/derivative checks')
errors=[];finite_difference=[]
for point in np.vstack([locations,probe[:,[0,2]].reshape(-1,2)]):
    ff,jj=section.independent(point);af,ag=section.evaluate(point)
    errors.append([float(abs(ff-af)),float(abs(jj-ag).max())])
for point in cmp:
    fd=[];eps=2e-5
    for j in range(2):
        step=np.eye(2)[j]*eps
        fd.append((section.evaluate(point+step)[0]-section.evaluate(point-step)[0])/(2*eps))
    finite_difference.append(float(np.max(abs(np.array(fd)-section.evaluate(point)[1]))))
maxerrors=np.max(errors,axis=0)
if maxerrors[0]>1e-8 or maxerrors[1]>1e-7:raise RuntimeError('Independent physical check failed')
if max(finite_difference)>2e-5:raise RuntimeError('Scalar gradient finite difference failed')
np.savez_compressed(OUT/'computed.npz',**arrays)
radius=float(np.linalg.norm(np.sqrt(global_r)[:,:,None]*global_n,axis=-1).max())*1.06
exp=10**np.floor(np.log10(radius));tick=np.floor(radius/exp)*exp
if tick<=0:tick=radius*.7
minf=float(gf.min());maxf=float(gf.max());zticks=np.linspace(minf,maxf,3)
zticks=[float(f'{x:.3g}') for x in zticks]
zlabels={'synthetic':r'$z_1$','duffing':r'$z_6$','allen_cahn':r'$z_{28}$','shallow_water':r'$\eta_{28}$',
 'ieee118':r'$V_{45}$','kuramoto':r'$\theta_1$','heat':r'$T$'}
metadata={**section.metadata(),'case':name,'function':'Original full-dimensional implicit equation restricted to declared two-input section; scalar output is the named state coordinate.',
 'scope':'2D scalar mechanism section of the paper system; not the original full-dimensional NRGD spectrum or benchmark replication.',
 'paper_pdf':str(ROOT/'materials/submission.pdf'),'paper_pages':[31,32,33],
 'h':H,'h_note':'Illustrative two-input section uses frozen-template h=0.35; paper Table 8 full-dimensional benchmark uses 0.02.',
 'geometry_centres':256,'angular_directions':16,'angular_rule':'uniform 2D spherical quadrature; antipodal response identity used exactly',
 'display_domain':[-BOUND,BOUND],'physical_section_coordinate_domain':[-1,1],
 'geometry_population':'uniform over this declared two-dimensional section; not the paper full-dimensional training population',
 'rank_used':rank,'eigenvalues':eig.tolist(),'comparison_labels':['A','B','E'],'comparison_ids':[0,1,4],
 'comparison_notes':notes,'pair_names':['A-B','A-E','E-B'],
 'display':{'t_label':r'$u$','s_label':r'$v$','z_label':section.info.get('display_z_label',zlabels[name]),
 't_ticks':[-.8,0,.8],'s_ticks':[-.8,0,.8],'z_ticks':zticks,'response_ticks':[-tick,0,tick]},
 'rho_range':[float(rho.min()),float(rho.max())],'pi_R_range':[float(np.nanmin(pi)),float(np.nanmax(pi))],
 'allocation_undefined_at_zero_response':True,'allocation_undefined_grid_count':int((~pi_valid).sum()),
 'allocation_undefined_display':'masked grey, never assigned an invented fraction',
 'locations':{label:{'u_v':locations[j].tolist(),'value':float(lf[j]),'rho':float(rho[ids[j]]),'pi_R':float(pi[ids[j]])} for j,label in enumerate('ABCDEF')},
 'point_selection':'A near 30% intensity quantile; B high intensity with similar allocation; E seeking lower dominant fraction at comparable intensity; remaining C/D/F spread spatially. All chosen from one computed grid.',
 'independent_solver_or_original_residual_max_value_error':float(maxerrors[0]),'independent_gradient_max_error':float(maxerrors[1]),
 'gradient_finite_difference_max_error':max(finite_difference),'npz_sha256':sha(OUT/'computed.npz'),
 'generator_sha256':sha(Path(__file__)),'adapter_sha256':sha(Path(__file__).with_name('adapters.py')),
 'original_source_hashes':{p:sha(p) for p in section.info['source_files']}}
(OUT/'computed.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
with (OUT/'point_table.csv').open('w',newline='',encoding='utf-8-sig') as handle:
    writer=csv.writer(handle);writer.writerow(['point','u','v','value','rho','pi_R'])
    for label,record in metadata['locations'].items():writer.writerow([label,*record['u_v'],record['value'],record['rho'],record['pi_R']])
log('COMPLETE '+json.dumps({'seconds':time.time()-start,'rho_range':metadata['rho_range'],'pi_range':metadata['pi_R_range'],'notes':notes,'checks':maxerrors.tolist()}))

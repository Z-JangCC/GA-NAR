"""Untransformed original-system responses on declared physical input sections."""
from pathlib import Path
import importlib.util,json,sys
ROOT=Path(__file__).resolve().parents[1]
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
physical=load_module('complete_original_physics',Path(__file__).resolve().parent/'physical_adapters.py')
raw=load_module('complete_genuine_sections',Path(__file__).resolve().parent/'prior_scan.py')
np,la,sha=physical.np,physical.la,physical.sha

class IEEESection(physical.Section):
    def __init__(self,config):
        super().__init__();p=physical.IEEESection();self.system=p.system;self.config=config
        self.q0=self.system.base_parameter.copy();self.B=np.zeros((36,2));self.output=config.get('output_index',p.output)
        mode=config['mode']
        if mode=='load_shunt':self.B[:12,0]=.45;self.B[28,1]=1.2
        elif mode=='voltage_shunt':self.B[20,0]=.20;self.B[28,1]=1.2
        elif mode=='stressed_load_shunt':
            self.q0[:12]=1.22;self.q0[20:28]=-.10;self.B[:12,0]=.20;self.B[28,1]=1.0
        else:raise ValueError(mode)
        self.minimum_vm=float('inf');self.maximum_vm=0.
        self.voltage_indices=np.flatnonzero(self.system.reduced.retained_state_indices>=len(self.system.full_system.nonreference_bus_indices))
        self.info={**p.info,'scalar_output':config.get('scalar_output','voltage magnitude at selected PQ bus'),'output_index':self.output,
          'section':config['section'],'input_matrix':self.B.tolist(),'reference_parameter':self.q0.tolist(),
          'population_note':'Disclosed operating section of the original rich-control equation, not the original independent-control training population.',
          'output_transform':'none','equation_coefficients_changed':False}
        if 'scalar_output' in config:self.info['display_z_label']=r'$V_{'+config['scalar_output'].rsplit(' ',1)[-1]+r'}$'
    def full(self,xy):
        zs=[];gs=[];s=self.system
        for point in np.asarray(xy):
            q=self.q0+self.B@point;z=s.continue_to_parameter(q);res=s.residual(z,q)
            self.max_residual=max(self.max_residual,float(abs(res).max()))
            if abs(res).max()>2e-9:raise RuntimeError('IEEE equation residual too large')
            dz=la.solve(s.state_jacobian(z,q),-s.parameter_jacobian(z,q)@self.B)
            vm=z[self.voltage_indices];self.minimum_vm=min(self.minimum_vm,float(vm.min()));self.maximum_vm=max(self.maximum_vm,float(vm.max()))
            zs.append(z);gs.append(dz)
        return np.array(zs),np.array(gs)
    def _batch(self,xy):
        z,g=self.full(xy);return z[:,self.output],g[:,self.output]
    def independent(self,xy):
        z,g=self.full(np.asarray(xy)[None]);return z[0,self.output],g[0,self.output]
    def metadata(self):return {**super().metadata(),'minimum_vm_evaluated':self.minimum_vm,'maximum_vm_evaluated':self.maximum_vm,'section_implementation_sha256':sha(__file__)}

class KuramotoSection(physical.Section):
    def __init__(self,config):
        super().__init__();p=physical.KuramotoSection();self.physical=p;self.config=config;self.D=p.D;self.L=p.L
        self.output=config['node'];i,j,k,l=config['nodes'];degree=float(p.A[i].sum());amplitude=config['amplitude']*degree
        self.B=np.zeros((63,2));self.B[i,0]=amplitude;self.B[j,0]=-amplitude
        self.B[k,1]=.6;self.B[l,1]=-.6
        self.q0=np.zeros(63);self.q0[i]=config['bias']*degree;self.q0[j]=-config['bias']*degree
        self.maximum_phase=0.;self.maximum_edge_phase=0.
        self.info={**p.info,'scalar_output':f'phase theta_{self.output+1} (radians)','output_index':self.output,
          'section':f'balanced frequency dipoles at nodes {i+1}/{j+1} and {k+1}/{l+1}; first bias={config["bias"]}*degree, amplitude={config["amplitude"]}*degree; theta_64=0',
          'input_matrix':self.B.tolist(),'reference_parameter':self.q0.tolist(),
          'population_note':'Stable small-edge-angle operating section; phases may exceed the paper training interval [-0.30,0.30]. Not the original phase-sampling population.',
          'output_transform':'none','equation_coefficients_changed':False}
        self.info['display_z_label']=r'$\theta_{'+str(self.output+1)+r'}$'
    def full(self,xy):
        omega=self.q0+np.asarray(xy)@self.B.T;D=self.D;z=la.solve(self.L,omega.T,assume_a='pos').T
        for _ in range(60):
            phase=z@D.T;r=np.sin(phase)@D-omega;norm=abs(r).max(axis=1);active=norm>2e-12
            if not active.any():break
            J=np.einsum('ei,be,ej->bij',D,np.cos(phase[active]),D,optimize=True)
            zz=z[active];step=np.linalg.solve(J,r[active,:,None])[...,0];alpha=np.ones(len(zz))
            for __ in range(20):
                candidate=zz-alpha[:,None]*step;cp=candidate@D.T;cr=np.sin(cp)@D-omega[active]
                bad=(abs(cr).max(axis=1)>norm[active])|(abs(cp).max(axis=1)>=np.pi/2-1e-7)
                if not bad.any():break
                alpha[bad]*=.5
            z[active]=candidate
        else:raise RuntimeError('Kuramoto stable branch Newton failed')
        phase=z@D.T;r=np.sin(phase)@D-omega
        if abs(phase).max()>=np.pi/2:raise RuntimeError('Kuramoto section left stable branch')
        self.max_residual=max(self.max_residual,float(abs(r).max()))
        self.maximum_phase=max(self.maximum_phase,float(abs(z).max()));self.maximum_edge_phase=max(self.maximum_edge_phase,float(abs(phase).max()))
        J=np.einsum('ei,be,ej->bij',D,np.cos(phase),D,optimize=True)
        dz=np.linalg.solve(J,np.broadcast_to(self.B,(len(z),)+self.B.shape))
        return z,dz
    def _batch(self,xy):
        z,g=self.full(xy);return z[:,self.output],g[:,self.output]
    def independent(self,xy):
        from nonlinear_geometry.systems import KuramotoSystem
        p=self.physical;perm=np.r_[63,np.arange(63)];s=KuramotoSystem(64,injection_scale=1.,adjacency=p.A[np.ix_(perm,perm)])
        q=self.q0+self.B@xy;z,_=s.solve(q,tol=1e-12);theta=np.r_[z,0.]
        weighted=p.A*np.cos(theta[:,None]-theta[None,:]);J=(np.diag(weighted.sum(axis=1))-weighted)[:63,:63]
        return z[self.output],la.solve(J,self.B,assume_a='pos')[self.output]
    def metadata(self):return {**super().metadata(),'maximum_absolute_phase_evaluated':self.maximum_phase,'maximum_edge_phase_evaluated':self.maximum_edge_phase,'stable_edge_phase_limit':float(np.pi/2),'section_implementation_sha256':sha(__file__)}

class HeatSection(physical.HeatSection):
    def __init__(self,config):
        super().__init__();self.config=config;self.B=np.zeros((16,2));x,y=config.get('point',[.25,.25]);modes=self.original.modes
        for k,(a,b) in enumerate(modes):
            sign=1. if np.sin(a*np.pi*x)*np.sin(b*np.pi*y)>=0 else -1.
            self.B[k,(a+b)%2]=sign
        ix=int(round(x*24));iy=int(round(y*24));self.output=(ix-1)*23+iy-1
        self.base_sensitivity=physical.sla.splu(self._residual_jacobian(self.base,np.zeros(16))[1]).solve(self.rhsB@self.B)
        self.info.update({'section':'q_ab=sign[sin(a*pi*x0)*sin(b*pi*y0)] times u for even a+b and v for odd a+b; every coefficient remains in [-1,1]',
          'input_matrix':self.B.tolist(),'scalar_output':f'temperature T({x:g},{y:g})','output_index':self.output,
          'population_note':'Correlated two-control section entirely inside the original [-1,1]^16 coefficient box, not the original independent-uniform population.',
          'output_transform':'none','equation_coefficients_changed':False})
    def _batch(self,xy):
        if abs(np.asarray(xy)@self.B.T).max()>1+1e-10:raise RuntimeError('Heat coefficient left original box')
        return super()._batch(xy)
    def metadata(self):return {**super().metadata(),'section_implementation_sha256':sha(__file__)}

def make(config):
    name=config['system']
    if name in ('synthetic','duffing','allen_cahn','shallow_water'):return raw.DirectSection(config)
    if name=='ieee118':return IEEESection(config)
    if name=='kuramoto':return KuramotoSection(config)
    if name=='heat':return HeatSection(config)
    raise ValueError(name)

def scan_remaining():
    from implicit_surrogate.sensitivity.spectral_projection import project_sensitivity_spectrum
    OUT=Path(__file__).resolve().parent;axis=np.linspace(-.95,.95,9);u,v=np.meshgrid(axis,axis);xy=np.column_stack([u.ravel(),v.ravel()]);design=np.c_[np.ones(len(xy)),xy]
    candidates=[]
    for r in raw.candidates():
        if r['key']=='allen_cahn_mean_mode_0.65':
            for scale in (.9,1.3):
                q=dict(r);q['key']=f'allen_mean_{scale}';q['input_matrix']=(np.asarray(r['input_matrix'])*scale/.65).tolist();q['section']=f'q={scale}u*1+{scale*.4:g}v*cos(pi*grid_x); raw z_28';candidates.append(q)
    for mode in ('load_shunt','voltage_shunt','stressed_load_shunt'):
        candidates.append({'key':'ieee_'+mode,'system':'ieee118','mode':mode,'section':{
          'load_shunt':'all regional load multipliers = 1+0.45u; first shunt =1.2v; other controls at reference',
          'voltage_shunt':'first generator voltage shift=0.20u; first shunt=1.2v; other controls at reference',
          'stressed_load_shunt':'all regional load multipliers=1.22+0.20u; all controlled voltage shifts=-0.10; first shunt=1.0v'}[mode]})
    p=physical.KuramotoSection();degrees=p.A.sum(axis=1);i=int(np.argmin(degrees[:63]));j=next(int(x) for x in np.flatnonzero(p.A[i]) if x!=63)
    k=next(x for x in (32,40,50,10) if x not in (i,j));l=next(int(x) for x in np.flatnonzero(p.A[k]) if x not in (63,i,j,k))
    for bias,amplitude in ((0.,.85),(.25,.60),(.40,.50)):
        candidates.append({'key':f'kuramoto_{bias}_{amplitude}','system':'kuramoto','node':i,'nodes':[i,j,k,l],'bias':bias,'amplitude':amplitude})
    for point in ([.25,.25],[.5,.5]):candidates.append({'key':f'heat_{point[0]}','system':'heat','point':point})
    records=[];selected={}
    for config in candidates:
        try:
            section=make(config)
            if config['system']=='ieee118':
                z,g=section.full(xy);res=z-design@np.linalg.lstsq(design,z,rcond=None)[0];span=np.ptp(z,axis=0)
                scores=np.sqrt(np.mean(res**2,axis=0))/np.maximum(span,1e-8);allowed=section.voltage_indices[span[section.voltage_indices]>.002]
                idx=int(allowed[np.argmax(scores[allowed])]);section.output=idx
                full_index=section.system.reduced.retained_state_indices[idx];offset=full_index-len(section.system.full_system.nonreference_bus_indices);bus=section.system.full_system.pq_bus_indices[offset]
                config['output_index']=idx;config['scalar_output']=f'voltage magnitude at bus {int(section.system.bus_numbers[bus])}'
                section.info.update({'output_index':idx,'scalar_output':config['scalar_output']});f=z[:,idx];gradient=g[:,idx]
            else:f,gradient=section.evaluate(xy)
            res=f-design@np.linalg.lstsq(design,f,rcond=None)[0];departure=float(abs(res).max()/np.ptp(f));rms=float(np.sqrt(np.mean(res**2))/np.ptp(f))
            rng=np.random.default_rng(20261110);train=rng.uniform(-.8,.8,(128,2));tf,_=section.evaluate(train);sigma=train.std(axis=0);sf=tf.std();centres=rng.uniform(-.8,.8,(32,2));angle=np.arange(16)*np.pi/8;n=np.c_[np.cos(angle),np.sin(angle)];h=.35
            gp=section.evaluate(centres[:,None]+h*n*sigma)[1]*sigma/sf;gm=section.evaluate(centres[:,None]-h*n*sigma)[1]*sigma/sf
            r=np.sum(((gp-gm)/(2*h))**2,axis=-1);moment=np.einsum('ij,jk,jl->kl',r,n,n)/r.size;_,eig,Q=project_sensitivity_spectrum(moment/np.trace(moment));rank=int(np.searchsorted(np.cumsum(eig),.9)+1)
            errors=[]
            for point in [[0,0],[.6,-.4],[-.6,.4]]:
                point=np.array(point);a,b=section.independent(point);c,d=section.evaluate(point);errors.append(max(float(abs(a-c)),float(abs(b-d).max())))
            assert max(errors)<1e-7
            record={'config':config,'status':'passed','planar_departure':departure,'rms_departure':rms,'rank':rank,'spectrum':eig.tolist(),'independent_max_error':max(errors),'metadata':section.metadata()}
            np.savez_compressed(OUT/(config['key']+'_screen.npz'),axis=axis,f=f,gradient=gradient)
            if rank==1 and (config['system'] not in selected or rms>selected[config['system']]['rms_departure']):selected[config['system']]=record
        except Exception as e:record={'config':config,'status':'failed','error':str(e)}
        records.append(record);print(json.dumps({k:record.get(k) for k in ('status','planar_departure','rank','error')}|{'case':config['key']}),flush=True)
        (OUT/'remaining_screening.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    previous=json.loads((ROOT/'genuine_nonlinear_sections/selected_sections.json').read_text(encoding='utf-8'))
    configs=previous+[selected[n]['config'] for n in ('allen_cahn','ieee118','kuramoto','heat')]
    (OUT/'selected_sections.json').write_text(json.dumps(configs,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Selected all seven systems.',flush=True)
if __name__=='__main__':scan_remaining()

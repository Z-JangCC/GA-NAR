"""Search direct, untransformed physical readouts on disclosed affine sections."""
from pathlib import Path
import sys
import importlib.util,inspect,textwrap,json
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('original_physics',Path(__file__).resolve().parent/'physical_adapters.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
np,la,sha=p.np,p.la,p.sha

def full_field_method():
    source=textwrap.dedent(inspect.getsource(p.PolynomialSection._batch))
    source=source.replace('return z[:,self.output],dz[:,self.output]','return z,dz')
    scope=dict(p.PolynomialSection._batch.__globals__);exec(compile(source,str(__file__)+'[same full-state Newton]','exec'),scope)
    return scope['_batch']

class DirectSection(p.Section):
    def __init__(self,definition):
        super().__init__();self.definition=definition;kind=definition['system']
        self.physical=p.SyntheticSection() if kind=='synthetic' else p.PolynomialSection(kind)
        self.B=np.asarray(definition['input_matrix']);self.output=definition['output_index']
        self.physical.B=self.B;self.physical.output=self.output
        self.full_method=full_field_method() if kind!='synthetic' else None
        self.minimum_depth=1.;self.maximum_parameter_magnitude=0.
        self.info={**self.physical.info,'section':definition['section'],'scalar_output':f'z_{self.output+1}' if kind!='shallow_water' else f'eta_{self.output+1}',
          'output_index':self.output,'input_domain_u_v':[-1,1],'input_matrix':self.B.tolist(),
          'population_note':definition['population_note'],'output_transform':'none',
          'equation_coefficients_changed':False,'section_kind':'affine physical-parameter section q=B[u,v] with no output transformation'}
    def full(self,xy):
        xy=np.asarray(xy);s=self.physical;self.maximum_parameter_magnitude=max(self.maximum_parameter_magnitude,float(abs(xy@self.B.T).max()))
        if self.definition['system']=='synthetic':
            z=s.system.solve_states(xy@self.B.T);c=s.system.nonlinear_projection_matrix;w=z@c.T
            factor=1/(1+.8/np.cosh(w)**2)-1
            dz=self.B[None]+np.einsum('bi,ik,ij->bkj',factor,c,c@self.B)
            residual=z+.8*np.tanh(w)@c-xy@self.B.T
            self.max_residual=max(self.max_residual,float(abs(residual).max()))
        else:
            z,dz=self.full_method(s,xy);self.max_residual=max(self.max_residual,s.max_residual)
            if self.definition['system']=='shallow_water':self.minimum_depth=min(self.minimum_depth,float((1+z).min()))
        return z,dz
    def _batch(self,xy):
        z,dz=self.full(xy);return z[:,self.output],dz[:,self.output]
    def independent(self,xy):
        s=self.physical;q=self.B@xy;z=s.system.solve_state(q,tolerance=1e-12)
        dz=la.solve(s.system.state_jacobian(z,q),self.B,assume_a='pos')
        return z[self.output],dz[self.output]
    def metadata(self):
        return {**super().metadata(),'maximum_abs_physical_input_evaluated':self.maximum_parameter_magnitude,
                'minimum_water_depth_evaluated':self.minimum_depth if self.definition['system']=='shallow_water' else None,
                'section_implementation_sha256':sha(__file__),
                'original_physics_adapter_sha256':sha(Path(__file__).resolve().parent/'physical_adapters.py')}

def candidates():
    records=[]
    def add(key,kind,B,output,section,note):
        records.append({'key':key,'system':kind,'input_matrix':B.tolist(),'output_index':output,'section':section,'population_note':note})
    s=p.SyntheticSection();c=s.system.nonlinear_projection_matrix
    coupling=abs((c.T@c)[0]);coupling[0]=0;j,k=np.argsort(coupling)[-2:]
    B=np.eye(50)[:,[j,k]]*3
    add('synthetic_cross_coordinates','synthetic',B,0,f'q_{j+1}=3u, q_{k+1}=3v; q_1 and remaining inputs fixed to zero',
        'Direct coordinate section of the original N(0,I) input law, covering at most 3 marginal standard deviations; not the full training distribution.')
    strong=int(np.argmax(abs(c[:,0])));other=int(np.argsort(abs(c[:,0]))[-2]);B=c[[strong,other]].T.copy();B[0]=0;B/=np.linalg.norm(B,axis=0);B*=3
    add('synthetic_cross_modes','synthetic',B,0,f'q=3u*b1+3v*b2; b1,b2 are original C rows {strong+1},{other+1}, restricted to inputs 2..50 and unit-normalized; q_1=0',
        'Disclosed affine forcing-mode section, keeping the observed coordinate forcing fixed; equation and raw z_1 unchanged. Within the support of original Gaussian law; not a full-distribution benchmark.')
    weak=int(np.argmin(abs(c[:,0])));B=c[[strong,weak]].T.copy();B[0]=0;B/=np.linalg.norm(B,axis=0);B*=3
    add('synthetic_cross_strong_weak','synthetic',B,0,f'q=3u*b1+3v*b2; b1,b2 are original C rows {strong+1},{weak+1}, restricted to inputs 2..50 and unit-normalized; q_1=0',
        'Disclosed affine strong/weak forcing-mode section with the observed coordinate forcing fixed; raw z_1, equation coefficients and all 50 states unchanged. Within Gaussian support, not the full training distribution.')
    for kind in ('duffing','allen_cahn','shallow_water'):
        system=p.PolynomialSection(kind);dim=system.dim;sites=np.flatnonzero(np.any(system.B!=0,axis=1));oldscale=float(abs(system.B).max())
        scales=[oldscale,2.7] if kind=='duffing' else ([oldscale,1.3] if kind=='allen_cahn' else [oldscale,.45,.5])
        for scale in scales:
            add(f'{kind}_two_site_{scale}',''+kind,np.eye(dim)[:,sites]*scale,int(sites[0]),
                f'q_{sites[0]+1}={scale}u, q_{sites[1]+1}={scale}v; remaining forcing zero',
                'Original-equation two-site forcing. Duffing 2.7 is 3 marginal standard deviations of original 0.9 Gaussian; field cases are declared operating sections, not the original structured forcing population.')
        side=system.system.side;axis=np.linspace(0,1,side);xx,yy=np.meshgrid(axis,axis,indexing='ij');pattern=np.cos(np.pi*xx).ravel()
        scales=[.9,1.8] if kind=='duffing' else ([.35,.65] if kind=='allen_cahn' else [.16,.20,.24])
        for amplitude in scales:
            B=np.column_stack([np.ones(dim)*amplitude,pattern*(.12 if kind=='shallow_water' else amplitude*.4)])
            add(f'{kind}_mean_mode_{amplitude}',kind,B,int(sites[0]),
                f'q={amplitude}u*1 + {float(abs(B[:,1]).max()):g}v*cos(pi*grid_x); raw state {sites[0]+1}',
                'Mean forcing plus spatial forcing mode, unchanged physical equation. This is an illustrative operating section; for structured-field systems it is outside the exact original sampling design and must be labelled as such.')
    return records

def run():
    axis=np.linspace(-.8,.8,25);u,v=np.meshgrid(axis,axis);xy=np.column_stack([u.ravel(),v.ravel()]);design=np.column_stack([np.ones(len(xy)),xy])
    summaries=[]
    for definition in candidates():
        if len(sys.argv)>1 and definition['key'] not in sys.argv[1:]:continue
        key=definition['key'];s=DirectSection(definition)
        try:
            f,g=s.evaluate(xy);res=f-design@np.linalg.lstsq(design,f,rcond=None)[0];span=float(np.ptp(f));departure=float(abs(res).max()/span)
            # Compare physical derivatives without subtracting anything from the plotted state.
            derivative=g[:,0];gain_ratio=float(abs(derivative).max()/max(abs(derivative).min(),1e-12))
            errors=[]
            for point in np.array([[0,0],[-.65,.3],[.65,-.3]]):
                ff,jj=s.independent(point);af,ag=s.evaluate(point);errors.append(max(float(abs(ff-af)),float(abs(jj-ag).max())))
            assert max(errors)<1e-7
            summary={**definition,**s.metadata(),'surface_max_planar_departure_fraction':departure,
              'surface_rms_planar_departure_fraction':float(np.sqrt(np.mean(res**2))/span),
              'raw_state_range':[float(f.min()),float(f.max())],'derivative_gain_ratio':gain_ratio,
              'minimum_depth':s.minimum_depth,'maximum_abs_physical_input':s.maximum_parameter_magnitude,
              'independent_check_max_error':max(errors),'status':'passed'}
            np.savez_compressed(OUT/(key+'.npz'),axis=axis,f=f,gradient=g)
        except Exception as e:summary={**definition,'status':'failed','error':str(e)}
        summaries.append(summary);print(json.dumps({k:summary.get(k) for k in ('key','status','surface_max_planar_departure_fraction','derivative_gain_ratio','minimum_depth','error')},ensure_ascii=False),flush=True)
    (OUT/'screening.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':run()

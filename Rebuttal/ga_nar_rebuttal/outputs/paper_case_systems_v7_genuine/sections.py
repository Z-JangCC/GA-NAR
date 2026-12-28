"""Broader affine operating sections, always returning raw solved states.

No physical coefficient or output nonlinearity is added. Extrapolation beyond
the submitted sampling population is explicitly recorded. Heat interpolation is
used solely to initialize exact Newton solves, never to generate final outputs.
"""
from pathlib import Path
import importlib.util,inspect,textwrap,json,time
ROOT=Path(__file__).resolve().parents[1];P=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
base=load('v7_original_physics',P/'source_support/physical_adapters.py')
old=load('v7_prior_sections',P/'source_support/prior_ieee_sections.py')
np,la,sha=base.np,base.la,base.sha

def original_field_body():
    method=base.PolynomialSection._batch;source=textwrap.dedent(inspect.getsource(method))
    source=source.replace('q=xy@self.B.T','q=self.q0+xy@self.B.T').replace('return z[:,self.output],dz[:,self.output]','return z,dz')
    scope=dict(method.__globals__);exec(compile(source,str(__file__)+'[original residual and Newton]','exec'),scope);return scope['_batch']

class FieldSection(base.Section):
    def __init__(self,c):
        super().__init__();self.config=c;self.model=base.PolynomialSection(c['system']);self.output=c['output_index']
        self.B=np.array(c['input_matrix']);self.q0=np.array(c.get('reference_parameter',np.zeros(self.model.dim)))
        self.model.B=self.B;self.model.output=self.output;self.model.q0=self.q0;self.body=original_field_body();self.minimum_depth=1.
        prefix='eta' if c['system']=='shallow_water' else 'z'
        self.info={**self.model.info,'scalar_output':f'{prefix}_{self.output+1}','output_index':self.output,
          'section':c['section'],'input_matrix':self.B.tolist(),'reference_parameter':self.q0.tolist(),
          'population_note':'Extended deterministic forcing section of the original equation, outside the submitted training sampling design. Numerical model solution, not experimental measurement.',
          'output_transform':'none','equation_coefficients_changed':False,'display_z_label':fr'$\{prefix}_{{{self.output+1}}}$' if prefix=='eta' else fr'$z_{{{self.output+1}}}$'}
    def full(self,xy):
        z,g=self.body(self.model,np.asarray(xy));self.max_residual=max(self.max_residual,self.model.max_residual)
        if self.config['system']=='shallow_water':self.minimum_depth=min(self.minimum_depth,float((1+z).min()))
        return z,g
    def _batch(self,xy):
        z,g=self.full(xy);return z[:,self.output],g[:,self.output]
    def independent(self,xy):
        q=self.q0+self.B@xy;s=self.model.system;z=s.solve_state(q,tolerance=1e-12)
        g=la.solve(s.state_jacobian(z,q),self.B,assume_a='pos');return z[self.output],g[self.output]
    def metadata(self):return {**super().metadata(),'minimum_water_depth_evaluated':self.minimum_depth if self.config['system']=='shallow_water' else None,'section_implementation_sha256':sha(__file__)}

class SyntheticSection(base.Section):
    def __init__(self,c):
        super().__init__();self.config=c;self.model=base.SyntheticSection();self.B=np.array(c['input_matrix']);self.output=c['output_index']
        self.info={**self.model.info,'scalar_output':f'z_{self.output+1}','output_index':self.output,
          'section':c['section'],'input_matrix':self.B.tolist(),'reference_parameter':[0.]*50,
          'population_note':'Extended affine forcing-mode section of original Gaussian support; not the original population or a full-dimensional experiment.',
          'output_transform':'none','equation_coefficients_changed':False,'display_z_label':fr'$z_{{{self.output+1}}}$'}
    def _batch(self,xy):
        q=np.asarray(xy)@self.B.T;s=self.model.system;z=s.solve_states(q);C=s.nonlinear_projection_matrix;w=z@C.T
        factor=1/(1+.8/np.cosh(w)**2)-1;g=self.B[None]+np.einsum('bi,ik,ij->bkj',factor,C,C@self.B)
        r=z+.8*np.tanh(w)@C-q;self.max_residual=max(self.max_residual,float(abs(r).max()))
        return z[:,self.output],g[:,self.output]
    def independent(self,xy):
        q=self.B@xy;s=self.model.system;z=s.solve_state(q);g=la.solve(s.state_jacobian(z,q),self.B,assume_a='pos')
        return z[self.output],g[self.output]
    def metadata(self):return {**super().metadata(),'section_implementation_sha256':sha(__file__)}

class KuramotoSection(base.Section):
    def __init__(self,c):
        super().__init__();self.config=c;self.original=base.KuramotoSection();self.edges=self.original.edges
        self.i,self.j=self.edges.T;self.mi=self.i<63;self.mj=self.j<63;self.mb=self.mi&self.mj
        self.B=np.array(c['input_matrix']);self.q0=np.array(c.get('reference_parameter',np.zeros(63)));self.output=c['output_index']
        self.linear_gain=la.solve(self.original.L,self.B,assume_a='pos');self.linear_offset=la.solve(self.original.L,self.q0,assume_a='pos')
        self.maximum_edge_phase=0.;self.maximum_phase=0.;self.max_jacobian_assembly_error=0.
        self.info={**self.original.info,'scalar_output':f'phase theta_{self.output+1} (radians)','output_index':self.output,
          'input_matrix':self.B.tolist(),'reference_parameter':self.q0.tolist(),'section':c['section'],
          'population_note':'Structured affine frequency excitation of the unchanged oscillator graph. Not the submitted independent phase-sampling population.',
          'output_transform':'none','equation_coefficients_changed':False,'display_z_label':fr'$\theta_{{{self.output+1}}}$',
          'linear_response_at_observed_node_for_first_control':float(self.linear_gain[self.output,0]),
          'input_design_note':'The first forcing mode fixes the observed component in the linearized phase pattern. Any measured raw phase there is generated by original sine coupling, not by subtracting a linear output.'}
    def phase(self,z):
        theta=np.column_stack([z,np.zeros(len(z))]);return theta[:,self.i]-theta[:,self.j]
    def residual(self,z,omega):
        value=np.sin(self.phase(z));r=-omega.copy();rows=np.arange(len(z))[:,None]
        np.add.at(r,(rows,self.i[self.mi][None]),value[:,self.mi]);np.add.at(r,(rows,self.j[self.mj][None]),-value[:,self.mj]);return r
    def jacobian(self,z):
        w=np.cos(self.phase(z));rows=np.arange(len(z))[:,None];diag=np.zeros((len(z),63))
        np.add.at(diag,(rows,self.i[self.mi][None]),w[:,self.mi]);np.add.at(diag,(rows,self.j[self.mj][None]),w[:,self.mj])
        J=np.zeros((len(z),63,63));idx=np.arange(63);J[:,idx,idx]=diag
        J[:,self.i[self.mb],self.j[self.mb]]=-w[:,self.mb];J[:,self.j[self.mb],self.i[self.mb]]=-w[:,self.mb]
        return J
    def full(self,xy):
        xy=np.asarray(xy);omega=self.q0+xy@self.B.T;z=self.linear_offset+xy@self.linear_gain.T
        for _ in range(60):
            r=self.residual(z,omega);norm=abs(r).max(axis=1);active=norm>2e-12
            if not active.any():break
            zz=z[active];step=np.linalg.solve(self.jacobian(zz),r[active,:,None])[...,0];alpha=np.ones(len(zz))
            for __ in range(22):
                candidate=zz-alpha[:,None]*step;cr=self.residual(candidate,omega[active]);cp=self.phase(candidate)
                bad=(abs(cr).max(axis=1)>norm[active])|(abs(cp).max(axis=1)>=np.pi/2-1e-7)
                if not bad.any():break
                alpha[bad]*=.5
            if bad.any():raise RuntimeError('No stable Newton descent for frequency section')
            z[active]=candidate
        else:raise RuntimeError('Kuramoto Newton did not converge')
        phase=self.phase(z)
        if abs(phase).max()>=np.pi/2:raise RuntimeError('Oscillator section left stable edge-angle branch')
        self.max_residual=max(self.max_residual,float(abs(self.residual(z,omega)).max()));self.maximum_edge_phase=max(self.maximum_edge_phase,float(abs(phase).max()));self.maximum_phase=max(self.maximum_phase,float(abs(z).max()))
        g=np.linalg.solve(self.jacobian(z),np.broadcast_to(self.B,(len(z),)+self.B.shape));return z,g
    def _batch(self,xy):
        z,g=self.full(xy);return z[:,self.output],g[:,self.output]
    def independent(self,xy):
        from nonlinear_geometry.systems import KuramotoSystem
        A=self.original.A;perm=np.r_[63,np.arange(63)];s=KuramotoSystem(64,injection_scale=1.,adjacency=A[np.ix_(perm,perm)])
        q=self.q0+self.B@xy;z,_=s.solve(q,tol=1e-12);theta=np.r_[z,0.];weighted=A*np.cos(theta[:,None]-theta[None,:]);J=(np.diag(weighted.sum(axis=1))-weighted)[:63,:63]
        assembly_error=float(abs(self.jacobian(z[None])[0]-J).max());self.max_jacobian_assembly_error=max(self.max_jacobian_assembly_error,assembly_error);assert assembly_error<1e-10
        return z[self.output],la.solve(J,self.B,assume_a='pos')[self.output]
    def metadata(self):return {**super().metadata(),'maximum_edge_phase_evaluated':self.maximum_edge_phase,'maximum_absolute_phase_evaluated':self.maximum_phase,'jacobian_vs_original_graph_formula_max_error':self.max_jacobian_assembly_error,'section_implementation_sha256':sha(__file__)}

class HeatSection(base.Section):
    def __init__(self,c):
        super().__init__();self.config=c;self.original=base.HeatSection();self.output=c['output_index'];self.B=np.array(c['input_matrix']);self.q0=np.array(c['reference_parameter'])
        self.maximum_temperature=0.;self.minimum_source_factor=1.;self.newton_iterations=0;self.warm_seed_axis=np.linspace(-1,1,17);self.seed_states=None
        self.info={**self.original.info,'output_index':self.output,'scalar_output':'temperature T(0.5,0.5)',
          'input_matrix':self.B.tolist(),'reference_parameter':self.q0.tolist(),'section':c['section'],
          'population_note':'Positive-source extrapolation of the unchanged original FEM equation, beyond the paper coefficient sampling box [-1,1]. This is a numerical model operating study, not a reproduction or measured physical data.',
          'output_transform':'none','equation_coefficients_changed':False,
          'source_positivity_note':'q_11>=0; |q_12|<=18 over [-1,1]^2, so 1+0.05*(q_11*sin(pi*x)*sin(pi*y)+q_12*sin(pi*x)*sin(2*pi*y))>=0.1.',
          'initialization_note':'A 17x17 grid of exact full-state solves supplies only Newton initial guesses. Every final state is independently converged against the original residual; outputs are not interpolated.'}
    def solve_exact(self,q,initial):
        z=initial.copy();s=self.original
        for iteration in range(35):
            r,J=s._residual_jacobian(z,q);norm=float(abs(r).max())
            if norm<2e-12:
                self.max_residual=max(self.max_residual,norm);self.newton_iterations+=iteration;self.maximum_temperature=max(self.maximum_temperature,float(z.max()));return z,J
            step=base.sla.spsolve(J,r);alpha=1.
            for _ in range(20):
                candidate=z-alpha*step;rr,_=s._residual_jacobian(candidate,q)
                if abs(rr).max()<norm:break
                alpha*=.5
            else:raise RuntimeError('Heat exact Newton failed to descend')
            z=candidate
        raise RuntimeError('Heat exact Newton did not converge')
    def prepare_seeds(self):
        s=self.original;axis=self.warm_seed_axis;states=np.empty((len(axis),len(axis),529))
        initial=s.base.copy()
        for i,u in enumerate(axis):
            for j,v in enumerate(axis):
                if j==0 and i:initial=states[i-1,0]
                q=self.q0+self.B@np.array([u,v]);initial,_=self.solve_exact(q,initial);states[i,j]=initial
        self.seed_states=states
    def initial_state(self,xy):
        if self.seed_states is None:self.prepare_seeds()
        position=(np.asarray(xy)+1)*8;ij=np.clip(np.floor(position).astype(int),0,15);fraction=position-ij;i,j=ij;a,b=fraction;S=self.seed_states
        return (1-a)*(1-b)*S[i,j]+a*(1-b)*S[i+1,j]+(1-a)*b*S[i,j+1]+a*b*S[i+1,j+1]
    def _batch(self,xy):
        values=[];gradients=[];s=self.original
        for point in xy:
            if abs(point).max()>1+1e-9:raise RuntimeError('Thermal input outside declared positive-source box')
            q=self.q0+self.B@point
            assert q[0]>=-1e-9 and abs(q[1])<=18+1e-9 and np.max(abs(q[2:]))<1e-12
            z,J=self.solve_exact(q,self.initial_state(point));dz=base.sla.splu(J).solve(s.rhsB@self.B)
            values.append(z[self.output]);gradients.append(dz[self.output])
        return np.array(values),np.array(gradients)
    def independent(self,xy):
        s=self.original;q=self.q0+self.B@xy;J0=s._residual_jacobian(s.base,np.zeros(16))[1];initial=s.base+base.sla.splu(J0).solve(s.rhsB@q)
        z=s._solve(q,initial);r=s.original.residual(z,q);assert abs(r).max()<1e-9
        _,J=s._residual_jacobian(z,q);direction=np.sin(np.arange(529)+1);direction/=np.linalg.norm(direction);eps=2e-6
        fd=(s.original.residual(z+eps*direction,q)-s.original.residual(z-eps*direction,q))/(2*eps);assert abs(fd-J@direction).max()<1e-6
        dz=base.sla.splu(J).solve(s.rhsB@self.B);return z[self.output],dz[self.output]
    def metadata(self):return {**super().metadata(),'maximum_temperature_evaluated':self.maximum_temperature,'positive_source_factor_lower_bound':.1,'newton_iteration_total':self.newton_iterations,'all_final_values_from_exact_original_equation':True,'section_implementation_sha256':sha(__file__)}

def make(c):
    if c['system']=='synthetic':return SyntheticSection(c)
    if c['system'] in ('duffing','allen_cahn','shallow_water'):return FieldSection(c)
    if c['system']=='kuramoto':return KuramotoSection(c)
    if c['system']=='heat':return HeatSection(c)
    if c['system']=='ieee118':return old.make(c)
    raise ValueError(c['system'])

def candidates():
    result=[]
    def add(key,system,B,out,section,q0=None):
        c={'key':key,'system':system,'input_matrix':B.tolist(),'output_index':out,'section':section}
        if q0 is not None:c['reference_parameter']=q0.tolist()
        result.append(c)
    for name,scales in [('duffing',[4.,8.]),('allen_cahn',[3.,6.])]:
        model=base.PolynomialSection(name);side=model.system.side;xx,yy=np.meshgrid(np.linspace(0,1,side),np.linspace(0,1,side),indexing='ij');pattern=np.cos(np.pi*xx).ravel()
        for a in scales:
            b=1.2 if name=='duffing' else .8;B=np.c_[np.ones(model.dim)*a,pattern*b]
            add(f'{name}_wide_{a}',name,B,model.output,f'q={a}u*1+{b}v*cos(pi*grid_x); unchanged original raw state')
    model=base.PolynomialSection('shallow_water');xx,yy=np.meshgrid(np.linspace(0,1,8),np.linspace(0,1,8),indexing='ij')
    for offset,amp in [(1.2,1.5),(2.2,2.5)]:
        B=np.c_[np.ones(64)*amp,.1*np.cos(np.pi*xx).ravel()];q0=np.ones(64)*offset
        add(f'shallow_biased_{offset}','shallow_water',B,27,f'q=({offset}+{amp}u)*1+0.1v*cos(pi*grid_x); positive-depth operating section',q0)
    C=base.SyntheticSection().system.nonlinear_projection_matrix;observed=int(np.argmax(abs(C).max(axis=0)));strong=int(np.argmax(abs(C[:,observed])));weak=int(np.argmin(abs(C[:,observed])))
    for amplitude in (5.,8.):
        B=C[[strong,weak]].T.copy();B[observed]=0;B/=np.linalg.norm(B,axis=0);B*=amplitude
        add(f'synthetic_wide_{amplitude}','synthetic',B,observed,f'q={amplitude}u*b1+{amplitude}v*b2; original C-mode forcing restricted to q_{observed+1}=0; raw z_{observed+1}')
    kur=base.KuramotoSection();node=0;w=np.sin(np.linspace(0,2*np.pi,64))[:63];w[node]=0
    for amplitude in (.35,.50,.65):
        B=np.c_[kur.L@(w*amplitude),np.eye(63)[:,node]*.01]
        add(f'kuramoto_null_linear_{amplitude}','kuramoto',B,node,f'first frequency drive = L*(amplitude {amplitude} sinusoidal linear-phase pattern with theta_1=0); second drive =0.01v*e1; raw theta_1')
    for mean in (30.,100.):
        B=np.zeros((16,2));B[0,0]=mean;B[1,1]=18.;q0=np.zeros(16);q0[0]=mean
        add(f'heat_positive_source_{mean}','heat',B,264,f'q_11={mean}*(1+u), q_12=18v; remaining coefficients zero; original raw T(0.5,0.5)',q0)
    return result

def scan():
    from implicit_surrogate.sensitivity.spectral_projection import project_sensitivity_spectrum
    axis=np.linspace(-.8,.8,17);u,v=np.meshgrid(axis,axis);xy=np.c_[u.ravel(),v.ravel()];X=np.c_[np.ones(len(xy)),xy];records=[];chosen={}
    for c in candidates():
        print('BEGIN '+c['key'],flush=True)
        try:
            s=make(c);f,g=s.evaluate(xy);res=f-X@np.linalg.lstsq(X,f,rcond=None)[0];span=float(np.ptp(f));rms=float(np.sqrt(np.mean(res**2))/span)
            rng=np.random.default_rng(20261111);train=rng.uniform(-.8,.8,(128,2));tf,_=s.evaluate(train);sigma=train.std(axis=0);sf=tf.std();centres=rng.uniform(-.8,.8,(32,2));angle=np.arange(16)*np.pi/8;n=np.c_[np.cos(angle),np.sin(angle)];h=.35
            gp=s.evaluate(centres[:,None]+h*n*sigma)[1]*sigma/sf;gm=s.evaluate(centres[:,None]-h*n*sigma)[1]*sigma/sf;r=np.sum(((gp-gm)/(2*h))**2,axis=-1)
            moment=np.einsum('ij,jk,jl->kl',r,n,n)/r.size;_,eig,Q=project_sensitivity_spectrum(moment/np.trace(moment));rank=int(np.searchsorted(np.cumsum(eig),.9)+1)
            errors=[]
            for point in [np.array([0.,0.]),np.array([-.65,.4]),np.array([.65,-.4])]:
                a,b=s.independent(point);d,e=s.evaluate(point);errors.append(max(float(abs(a-d)),float(abs(b-e).max())))
            assert max(errors)<1e-7
            record={'config':c,'status':'passed','rms_planar_departure':rms,'max_planar_departure':float(abs(res).max()/span),'state_range':[float(f.min()),float(f.max())],'rank':rank,'eigenvalues':eig.tolist(),'independent_error':max(errors),'metadata':s.metadata()}
            np.savez_compressed(P/(c['key']+'_screen.npz'),axis=axis,f=f,gradient=g)
            if rank==1 and (c['system'] not in chosen or rms>chosen[c['system']]['rms_planar_departure']):chosen[c['system']]=record
        except Exception as e:record={'config':c,'status':'failed','reason':str(e)}
        records.append(record);(P/'screening.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps({'key':c['key'],**{k:record.get(k) for k in ['status','max_planar_departure','rank','reason']} }),flush=True)
    oldconfigs=json.loads((P/'selected_sections.json').read_text(encoding='utf-8'))
    configs=[chosen[name]['config'] for name in ['duffing','allen_cahn','shallow_water','kuramoto','heat','synthetic']]
    configs.append(next(c for c in oldconfigs if c['system']=='ieee118'))
    (P/'selected_sections.json').write_text(json.dumps(configs,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Selected six new raw targets plus original curved IEEE case.',flush=True)
if __name__=='__main__':scan()

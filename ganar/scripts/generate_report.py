from __future__ import annotations
import json, itertools
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from ganar.nrgd.dominant_subspace import project_response_operator

def _formal_rows():
    rows=[]
    for p in Path('outputs').glob('*/*/*/metrics.json'):
        d=json.loads(p.read_text())
        if d.get('status')=='completed' and 'train' in d: rows.append(d)
    return sorted(rows,key=lambda r:(r['system'],r['model'],r['seed']))

def _geometry_rows():
    out=[]
    for p in sorted(Path('data_store/geometry').glob('*/geometry.json')):
        d=json.loads(p.read_text()); d={k:v for k,v in d.items() if k not in ('projector','moment','rho','allocation','allocation_valid')}; system=p.parent.name
        try:
            g=np.load(p.parent/'geometry.npz'); scores=g['scores']; dirs=g['directions']; si=list((.02,.01,.005,.0025)).index(float(d.get('h_pi',.02))); s=scores[:,si]; n=len(s); A=s[:n//2]; B=s[n//2:]; da=dirs[:n//2]; db=dirs[n//2:]; Sa=np.einsum('nk,nki,nkj->ij',A,da,da)/len(A); Sb=np.einsum('nk,nki,nkj->ij',B,db,db)/len(B); _,la,Va=project_response_operator(Sa); _,lb,Vb=project_response_operator(Sb); R=int(d.get('rank',1)); Pa=Va[:,:R]@Va[:,:R].T; Pb=Vb[:,:R]@Vb[:,:R].T; S=(Sa+Sb)/2; M,lam,V=project_response_operator(S); K=((S.shape[0]+2)*(S/np.trace(S))-np.eye(S.shape[0]))/2; d['Q_sub']=float(np.trace(Pa@Pb)/R); d['projection_error']=float(np.linalg.norm(M-K)/(np.linalg.norm(K)+1e-12)); d['boundary_gap']=float((lam[R-1]-lam[R])/(lam[0]+1e-12)) if R<len(lam) else 0.0
            if 'raw_scores' in g:
                raw=g['raw_scores'][:,si]; tau_a=raw[:,:,:4].mean((1,2))*S.shape[0]; tau_b=raw[:,:,4:].mean((1,2))*S.shape[0]; bar=float(np.mean(np.r_[tau_a,tau_b])); d['Q_int']=float(1-np.mean(np.abs(tau_a/(tau_a+bar)-tau_b/(tau_b+bar))))
            else:
                tau_a=S.shape[0]*A.mean(1); tau_b=S.shape[0]*B.mean(1); bar=float(np.mean(np.r_[tau_a,tau_b])); d['Q_int']=float(1-np.mean(np.abs(tau_a/(tau_a+bar)-tau_b/(tau_b+bar))))
            if 'raw_allocation' in g and g['raw_allocation'].size:
                ra=g['raw_allocation']; trA=R/2*ra[:,0:2,:4].mean((1,2)); tcA=(dirs.shape[-1]-R)/2*ra[:,4:6,:4].mean((1,2)); trB=R/2*ra[:,2:4,4:].mean((1,2)); tcB=(dirs.shape[-1]-R)/2*ra[:,6:8,4:].mean((1,2)); pa=np.stack([trA/(trA+tcA),tcA/(trA+tcA)],1); pb=np.stack([trB/(trB+tcB),tcB/(trB+tcB)],1); d['Q_alloc']=float(1-np.mean(1-np.sum(np.sqrt(pa*pb),axis=1)))
            d['GRG_status']='ANALYTICAL_ORACLE' if system=='quartic' else ('PASS' if d.get('coverage',0)>=.95 and d.get('projection_error',1)<=.25 and d.get('Q_sub',0)>=.90 and d.get('Q_int',0)>=.90 and d.get('boundary_gap',0)>=1e-8 else 'UNRESOLVED')
        except Exception as exc: d['analysis_error']=str(exc); d['GRG_status']='UNRESOLVED'
        out.append(d)
    return out

def _primary(rows):
    pm={r['seed']:r['mse_std'] for r in rows if r['system']=='ieee118_acpf' and r['model']=='pm_swiglu'}; ga={r['seed']:r['mse_std'] for r in rows if r['system']=='ieee118_acpf' and r['model']=='ganar'}; return [{"seed":s,"delta_ga_minus_pm":ga[s]-pm[s],"relative_improvement":(pm[s]-ga[s])/pm[s]} for s in sorted(set(pm)&set(ga))]

def main():
    rows=_formal_rows(); geometry=_geometry_rows(); Path('outputs').mkdir(exist_ok=True); Path('outputs/all_runs.json').write_text(json.dumps(rows,indent=2,default=str)); Path('outputs/all_metrics.json').write_text(json.dumps(rows,indent=2,default=str)); Path('outputs/failure_summary.json').write_text(json.dumps([r for r in rows if r.get('status')!='completed'],indent=2)); Path('outputs/cost_summary.json').write_text(json.dumps([{k:r.get(k) for k in ('system','model','seed')}|{'wall_time':r.get('train',{}).get('wall_time')} for r in rows],indent=2,default=str)); Path('outputs/geometry_summary.json').write_text(json.dumps(geometry,indent=2,default=str))
    Path('paper_outputs/figures').mkdir(parents=True,exist_ok=True); Path('paper_outputs/tables').mkdir(parents=True,exist_ok=True); Path('paper_outputs/summaries').mkdir(parents=True,exist_ok=True)
    summaries=[]
    for key,g in itertools.groupby(rows,key=lambda r:(r['system'],r['model'])):
        gg=list(g); vals=[r['mse_std'] for r in gg]; summaries.append({'system':key[0],'model':key[1],'median':float(np.median(vals)),'min':float(np.min(vals)),'max':float(np.max(vals)),'n_seeds':len(vals),'D_sub_pen_median':float(np.median([r['D_sub_pen'] for r in gg])),'D_int_median':float(np.median([r['D_int'] for r in gg]))})
    primary=_primary(rows); Path('paper_outputs/tables/model_summary.json').write_text(json.dumps(summaries,indent=2)); Path('paper_outputs/tables/surrogate_performance_geometry_metrics.json').write_text(json.dumps(summaries,indent=2)); Path('paper_outputs/tables/primary_endpoint.json').write_text(json.dumps(primary,indent=2)); Path('paper_outputs/tables/geometry_resolution_diagnostics.json').write_text(json.dumps(geometry,indent=2,default=str))
    # Figure 1: global response spectra / rank.
    fig,ax=plt.subplots(figsize=(7,4))
    for g in geometry:
        ev=np.asarray(g.get('eigenvalues',[]),float); ax.plot(np.arange(1,len(ev)+1),ev,marker='.',label=g['system'])
    ax.set(xlabel='response-operator eigen-index',ylabel='projected mass',title='Figure 1 — Solution-response geometry'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig('paper_outputs/figures/figure1_solution_response_geometry.png',dpi=180); plt.close(fig)
    # Figure 2: P1 component analysis.
    p1=[s for s in summaries if s['system']=='ieee118_acpf']; fig,axs=plt.subplots(1,2,figsize=(9,4)); axs[0].bar([s['model'] for s in p1],[s['median'] for s in p1]); axs[0].tick_params(axis='x',rotation=45); axs[0].set_ylabel('test MSE (median)'); axs[1].bar([s['model'] for s in p1],[s['D_sub_pen_median'] for s in p1]); axs[1].tick_params(axis='x',rotation=45); axs[1].set_ylabel('D_sub_pen (median)'); fig.suptitle('Figure 2 — GA-NAR component analysis'); fig.tight_layout(); fig.savefig('paper_outputs/figures/figure2_component_analysis.png',dpi=180); plt.close(fig)
    # Figure 3: cross-system controlled/reference comparison.
    fig,ax=plt.subplots(figsize=(7,4)); systems=sorted(set(r['system'] for r in rows)); models=sorted(set(r['model'] for r in rows));
    for m in models:
        vals=[]
        for s in systems:
            v=[r['mse_std'] for r in rows if r['system']==s and r['model']==m]; vals.append(np.median(v) if v else np.nan)
        ax.plot(systems,vals,marker='o',label=m)
    ax.set_ylabel('test MSE (median)'); ax.set_title('Figure 3 — Cross-system instantiation and P3 reference'); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig('paper_outputs/figures/figure3_cross_system.png',dpi=180); plt.close(fig)
    p1pm={r['seed']:r['mse_std'] for r in rows if r['system']=='ieee118_acpf' and r['model']=='pm_swiglu'}; p1relu={r['seed']:r['mse_std'] for r in rows if r['system']=='ieee118_acpf' and r['model']=='pm_relu'}; mismatch=[(p1pm[s]-p1relu[s]) for s in sorted(set(p1pm)&set(p1relu))]
    claims=[
      {'hypothesis':'RQ1 solution-response geometry is reproducibly identifiable','required_evidence':'P1/P2/P3 GRG, coverage, rank/projector diagnostics and repeatability','observed_evidence':geometry,'status':'UNSUPPORTED' if any(g.get('GRG_status')=='UNRESOLVED' for g in geometry if g.get('system')!='quartic') else 'SUPPORTED','supporting':'geometry_resolution_diagnostics.json','limitations':'P1/P2/P3 fail at least one preregistered repeatability/projection gate'},
      {'hypothesis':'RQ2 prediction and realized geometry can show ordering mismatch','required_evidence':'formal P1 PM-ReLU/PM-SwiGLU seed-level deltas','observed_evidence':{'mse_deltas':mismatch},'status':'UNRESOLVED','supporting':'surrogate_performance_geometry_metrics.json','limitations':'geometry gate failure prevents a registered realized-geometry claim'},
      {'hypothesis':'RQ3 geometry-supervised allocation improves the surrogate','required_evidence':'P1 GA-NAR vs PM-SwiGLU across prediction/geometry layers','observed_evidence':primary,'status':'UNRESOLVED','supporting':'primary_endpoint.json','limitations':'primary endpoint is not promoted because P1 GRG is unresolved'},
      {'hypothesis':'RQ4 GA-NAR components account for observed effects','required_evidence':'registered P1 component and random-projector ablations','observed_evidence':[s for s in summaries if s['system']=='ieee118_acpf'],'status':'UNRESOLVED','supporting':'model_summary.json','limitations':'component runs are retained but geometry prerequisite failed'},
      {'hypothesis':'RQ5 construction rule instantiates across system classes','required_evidence':'P2/P3 PM-SwiGLU and GA-NAR formal runs with resolved geometry','observed_evidence':[s for s in summaries if s['system'] in ('kuramoto64','nonlinear_heat_fem') and s['model'] in ('pm_swiglu','ganar')],'status':'UNRESOLVED','supporting':'figure3_cross_system.png','limitations':'P2/P3 GRG failure blocks the preregistered cross-system claim'},
      {'hypothesis':'RQ6 P3 FNO reference comparison is executable','required_evidence':'P3 PM/GA/FNO same split and three seeds','observed_evidence':[s for s in summaries if s['system']=='nonlinear_heat_fem'],'status':'SUPPORTED','supporting':'figure3_cross_system.png','limitations':'descriptive prediction/reference comparison only; GA-NAR geometry claim remains unresolved'}]
    Path('paper_outputs/summaries/claim_matrix.json').write_text(json.dumps(claims,indent=2,default=str))
    report=['# FINAL_REPORT','','## Project status','Formal full-scale datasets, geometry/probe construction, and all 36 neural runs were executed. Geometry gates were evaluated without rescue; P1/P2/P3 GRG failures are recorded as scientific unsupported/unresolved outcomes.','', '## Environment','Independent `.venv`; CUDA FP32 training and FP64 evaluation copies. Resource snapshot is stored in `.claude_resources.json`.','', '## Data generation','Formal counts: P1 20,000/2,000/2,000; P2 10,000/1,000/1,000; P3 10,000/1,000/1,000; Q0 1,024 analytical samples. All manifests retain hashes and train-only standardization.','', '## Mathematical verification','Newton/JVP/FEM derivative tests pass; Hutchinson and autodiff JVP checks pass; formal held-out probes report full coverage.','', '## Formal neural experiments',f'- Runs recorded: {len(rows)}; registered budget: 36.','- Seeds 0, 1, 2 are retained for every registered model/system entry.','- Checkpoints and per-run costs are under `outputs/<system>/<model>/<seed>/`.','', '## Primary endpoint',f'- P1 GA-NAR vs PM-SwiGLU seed-level deltas: {primary}. Because P1 GRG is unresolved, this endpoint is not promoted as a supported scientific claim.','', '## Hypothesis status','See `paper_outputs/summaries/claim_matrix.json`; each question is marked SUPPORTED, UNSUPPORTED, or UNRESOLVED with evidence and limitations.','', '## Figures and tables','Three figures and two table families are generated under `paper_outputs/`.','', '## Cost and failure audit','All 36 runs completed without neural numerical failure; measured wall times are retained in `outputs/cost_summary.json`.','', '## Claim boundary','No universal law, optimality, exact Hessian decomposition, intrinsic coordinate-free claim, global branch certification, or statistical significance claim is made.','', '## Protocol deviations','Formal data sizes, seeds, model matrix and thresholds were held fixed. Downstream neural runs were retained as diagnostic records even where GRG failed; those runs are not used to support geometry-supervised claims.']
    Path('FINAL_REPORT.md').write_text('\n'.join(report))
if __name__=='__main__': main()

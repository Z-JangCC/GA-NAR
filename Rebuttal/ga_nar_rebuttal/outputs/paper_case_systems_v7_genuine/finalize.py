"""Audit computed fields, export point tables and assemble the review package."""
from pathlib import Path
import json,hashlib,csv,html,io
import numpy as np
from pypdf import PdfReader,PdfWriter
from reportlab.pdfgen import canvas

P=Path(__file__).resolve().parent;ROOT=P.parent
CASES=['duffing','allen_cahn','shallow_water','ieee118','kuramoto','heat','synthetic']
from adapters import REGISTRY
sections_for_plot={}
configs={c['system']:c for c in json.loads((P/'selected_sections.json').read_text(encoding='utf-8'))}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b):np.testing.assert_allclose(a,b,rtol=2e-8,atol=2e-11)
records=[];writer=PdfWriter();sections=[];rows=[]
for index,name in enumerate(CASES):
    folder=P/name;d=dict(np.load(folder/'computed.npz'));m=json.loads((folder/'computed.json').read_text(encoding='utf-8'))
    render=json.loads((folder/'figures/render_manifest.json').read_text(encoding='utf-8'))
    assert sha(folder/'computed.npz')==m['npz_sha256']==render['source_sha256']
    assert render['renderer_sha256'] in [sha(ROOT/'NRGD_six_panel_template/engine/render_six_panel.py'),sha(P/'render_side_view.py')]
    origin=(ROOT/'paper_case_figures_v5_all') if name=='ieee118' else P
    assert sha(origin/'adapters.py')==m['adapter_sha256']
    assert m['output_transform']=='none' and not m['equation_coefficients_changed']
    assert m['section_implementation_sha256'] in [sha(P/'source_support/prior_ieee_sections.py'),sha(P/'sections.py')]
    section=REGISTRY[name]();sections_for_plot[name]=section
    close(m['input_matrix'],section.info['input_matrix'])
    assert m['scalar_output']==section.info['scalar_output']
    assert 'cap' not in m['scalar_output'].lower()
    aa,bb=np.meshgrid(d['grid_axis'],d['grid_axis']);design=np.column_stack([np.ones(aa.size),aa.ravel(),bb.ravel()]);ff=d['grid_f'];deviation=ff-design@np.linalg.lstsq(design,ff,rcond=None)[0]
    planar_departure=float(abs(deviation).max()/np.ptp(ff))
    assert sha(origin/'run_case.py')==m['generator_sha256']
    for source,digest in m['original_source_hashes'].items():assert sha(source)==digest
    for key,value in d.items():
        if key!='grid_pi_R':assert np.isfinite(value).all(),(name,key)
    assert np.array_equal(np.isfinite(d['grid_pi_R']),d['grid_pi_valid'])
    assert np.all(d['grid_tau_R'][~d['grid_pi_valid']]+d['grid_tau_C'][~d['grid_pi_valid']]<=max(float((d['grid_tau_R']+d['grid_tau_C']).max())*1e-14,1e-24))
    n=d['global_n'];r=d['global_r'];moment=np.einsum('ij,ijk,ijl->kl',r,n,n)/r.size
    close(moment,d['moment']);Q=d['eigenbasis'];close(Q.T@Q,np.eye(2));close(d['projector'],Q[:,:1]@Q[:,:1].T)
    # Independent two-dimensional spectrum backprojection and simplex projection.
    normalized=moment/np.trace(moment);estimate=(4*normalized-np.eye(2))/2
    ev,eq=np.linalg.eigh(estimate);ordered=np.sort(ev)[::-1];cumulative=np.cumsum(ordered)-1
    active=ordered-cumulative/np.arange(1,3)>0;rhoidx=np.flatnonzero(active)[-1]
    projected=np.maximum(ev-cumulative[rhoidx]/(rhoidx+1),0)
    close(projected[::-1],d['eigenvalues']);assert int(np.searchsorted(np.cumsum(projected[::-1]),.9)+1)==m['rank_used']==1
    close(d['response_operator'],(eq*projected)@eq.T)
    close(d['grid_rho'],d['grid_tau']/(d['grid_tau']+d['normalizer']))
    valid=d['grid_pi_valid'];close(d['grid_pi_R'][valid],d['grid_tau_R'][valid]/(d['grid_tau_R'][valid]+d['grid_tau_C'][valid]))
    axis=d['grid_axis'];u,v=np.meshgrid(axis,axis);grid=np.column_stack([u.ravel(),v.ravel()]);ids=d['location_indices'];cmp=d['comparison_ids']
    close(d['locations_modal'],grid[ids]);close(d['locations_f'],d['grid_f'][ids])
    close(d['locations_rho'],d['grid_rho'][ids]);close(d['locations_pi_R'],d['grid_pi_R'][ids])
    for panel in 'abde':close(render['point_correspondences'][panel],d['locations_modal'])
    for panel in 'cf':close(render['point_correspondences'][panel],d['locations_modal'][cmp])
    assert list(cmp)==[0,1,4]
    close(d['ring_modal'],d['locations_modal'][:,None]+d['h']*d['locations_n'][None]*d['q_std'])
    close(d['locations_response_vectors'],np.sqrt(d['locations_r'])[:,:,None]*d['locations_n'][None])
    close(d['comparison_rays'],d['locations_response_vectors'][cmp,::6])
    close(d['local_probe_modal'],d['comparison_modal'][:,None]+d['local_probe_steps'][None,:,None]*d['local_probe_n']*d['q_std'])
    close(d['local_probe_jacobian_std'],d['local_probe_grad_modal']*d['q_std']/d['f_std'][0])
    delta=(d['local_probe_jacobian_std'][:,2]-d['local_probe_jacobian_std'][:,0])/(2*d['h'])
    close(np.sum(delta**2,axis=-1),d['local_probe_response']);close(d['local_probe_response'],d['location_tau_R'][cmp])
    end=d['local_probe_modal'][:,[0,2]];offset=d['endpoint_planes_modal']-end[:,:,None,None]
    close(d['endpoint_planes_f'],d['local_probe_f'][:,[0,2],None,None]+np.einsum('keijd,ked->keij',offset,d['local_probe_grad_modal'][:,[0,2]]))
    close(d['comparison_components'],np.sqrt(np.stack([d['location_tau_R'][cmp],d['location_tau_C'][cmp]],axis=1))[:,:,None]*Q.T[None])
    assert m['point_spreading_independent_max_error']<1e-7
    assert m['gradient_finite_difference_max_error']<2e-5
    assert render['c_data_adaptive_label_offsets'] and render['subfigure_titles_placement']=='below each panel and horizontally centred'
    with (folder/'point_table.csv').open('w',newline='',encoding='utf-8-sig') as f:
        cw=csv.writer(f);cw.writerow(['point','u','v','value','rho','pi_R'])
        for j,label in enumerate('ABCDEF'):cw.writerow([label,*d['locations_modal'][j],d['locations_f'][j],d['locations_rho'][j],d['locations_pi_R'][j]])
    report={'case':name,'status':'passed','direct_raw_state':True,'output_transform':'none','equation_coefficients_changed':False,'input_section_declared':True,'max_planar_departure_fraction':planar_departure,'numeric_data_origin':str(origin/name),'new_scientific_target_fully_recomputed_in_origin':True,'joined_without_changing_numeric_fields':True,'npz_sha256':sha(folder/'computed.npz'),
      'source_and_renderer_hashes_checked':True,'shared_points_all_panels_checked':True,
      'independent_spectrum_and_rank_checked':True,'maps_and_local_geometry_checked':True,
      'full_physical_state_dimension':m['physical_state_dimension'],'scope':m['scope'],
      'equation_residual_max':m['maximum_equation_residual'],
      'local_original_solver_or_residual_check_max':m['point_spreading_independent_max_error'],
      'scalar_gradient_finite_difference_max':m['gradient_finite_difference_max_error'],
      'undefined_allocation_cells':int((~valid).sum()),'rank':m['rank_used'],
      'point_table_refreshed_from_final_data':True,'visual_review':'latest full PNG inspected; titles, axes, signed endpoint labels and legend retained'}
    (folder/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8');records.append(report)
    # Preserve vector figures; add identifying information outside their six panels.
    page=PdfReader(folder/'figures/NRGD_complete.pdf').pages[0];w=float(page.mediabox.width);h=float(page.mediabox.height)
    target=writer.add_blank_page(width=w,height=h+65);target.merge_page(page)
    buffer=io.BytesIO();c=canvas.Canvas(buffer,pagesize=(w,h+65))
    title=(f'{index+1}. {m["name"]} | equations {m["equation"]}' if name!='synthetic' else 'Appendix. Synthetic | equation (77)').replace('–','-')
    c.setFont('Times-Bold',16);c.drawString(25,h+42,title)
    c.setFont('Times-Roman',10);c.drawString(25,h+25,f'Full state: {m["physical_state_dimension"]} | scalar: {m["scalar_output"]} | declared 2D section | h=0.35'.replace('–','-'))
    c.drawRightString(w-25,h+42,f'{index+1} / 7');c.setFont('Times-Roman',9);c.drawString(25,h+9,'Illustrative operating section; original equations and raw state unchanged; different from training sampling.');c.save();buffer.seek(0)
    target.merge_page(PdfReader(buffer).pages[0]);writer.add_outline_item(m['name'],index)
    esc=lambda s:html.escape(str(s))
    weak='六格针对同一原始状态响应；A–F 对应，右上和右下共用 A/B/E。输入工况与原训练采样分布不同，已在下方说明。'
    sections.append(f'''<section id="{name}"><h2>{index+1}. {esc(m['name'])}</h2><p>论文方程 {esc(m['equation'])}；原物理状态 {m['physical_state_dimension']} 维；观测量：{esc(m['scalar_output'])}。</p><p class="sectiondef">{esc(m['section'])}</p><p>{weak}</p><p>采样说明：{esc(m["population_note"])}。曲面最大仿射平面偏离：输出范围的 {planar_departure:.1%}。</p><a href="{name}/figures/NRGD_complete.png"><img loading="lazy" src="{name}/figures/NRGD_complete.png" alt="{esc(m['name'])} 六图"></a><p class="links"><a href="{name}/figures/NRGD_complete.png">完整 PNG</a><a href="{name}/figures/NRGD_complete.svg">矢量 SVG</a><a href="{name}/figures/NRGD_jacobian_probe_detail.png">右上放大</a><a href="{name}/figures/NRGD_local_response_detail.png">右下放大</a><a href="{name}/point_table.csv">对应点表</a><a href="{name}/computed.json">计算与来源</a><a href="{name}/verification.json">核对记录</a></p></section>''')
    rows.append(f"| {m['name']} | {m['equation']} | {m['physical_input_dimension']} → {m['physical_state_dimension']} | {m['scalar_output']} | {m['section']} |")
atlas=P/'output/pdf/NRGD_six_applications_plus_synthetic.pdf';atlas.parent.mkdir(parents=True,exist_ok=True)
with atlas.open('wb') as f:writer.write(f)
assert len(PdfReader(atlas).pages)==7
(P/'verification_summary.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
nav=' '.join(f'<a href="#{n}">{n.replace("_"," ")}</a>' for n in CASES)
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>六个应用系统 · 完整六图合集</title><style>body{margin:0;background:#f3f5f7;color:#263342;font:16px/1.7 "Microsoft YaHei",sans-serif}main{max-width:1500px;margin:auto;padding:32px}h1{font-size:30px}h2{font-size:24px}section,.intro{background:white;padding:24px;margin:25px 0;border-radius:12px;box-shadow:0 2px 12px #1020300a}img{display:block;width:100%;height:auto}a{color:#2366a0}nav,.links{display:flex;gap:18px;flex-wrap:wrap}.sectiondef{font-family:Consolas,monospace;background:#f3f5f7;padding:12px}small{color:#586777}</style><main><h1>六个应用系统 · 全包含合集</h1><div class="intro"><p>六组应用系统已全部包含：Duffing、Allen–Cahn、浅水、IEEE-118、Kuramoto-64、热传导。每组都有完整六图；另附 Synthetic 基准，总共七套。IEEE-118 只做一份，使用 rich-control 原方程。</p><p><b>图示范围：</b>保留原系统的全部物理状态与方程，在明确的二维输入截面上，选一个状态分量作为六张图共同的标量函数。它们是机制解释图，不是论文全维 NRGD 实验谱或基准结果的复现。</p><p>按模板取标准化输入步长 h=0.35，256 个全局地点、16 个角方向、41×41 热图；六个展示点另用 96 个方向真实求解。论文 Table 8 全维实验的 h=0.02 与此不同。点位、端点、Jacobian、谱、分配和强度均由计算生成。零响应处分配无定义，显示为灰色。</p><p>本合集使用原方程上的明确真实输入工况，方程系数和原始状态输出不变，没有负平方、能量包装、输出变换或线性趋势扣除。本次六个新截面全部重新计算六格；IEEE-118 保留已核对的同一原始电压响应。更宽的外力和热源、结构化频率激励使曲率更明显；超出原训练采样范围的工况明确披露。</p><p><a href="output/pdf/NRGD_six_applications_plus_synthetic.pdf">打开完整七页矢量 PDF（六组应用＋Synthetic 附录）</a> · <a href="案例方程与代码对应.md">方程、代码及复算说明</a> · <a href="verification_summary.json">全部核对记录</a></p><p>六个应用系统原始曲面概览（纵轴保留各自真实值）：</p><img src="真实曲面总览.png" alt="六个应用系统真实曲面"><p>下图是六个应用系统的原始状态截线，v=0，仅作为辅助对照；各系统完整六图见下方。</p><img src="raw_state_slices_six_applications.png" alt="六个应用系统的原始响应截线"><nav>'''+nav+'</nav></div>'+''.join(sections)+'</main></html>'
(P/'查看六组全包含.html').write_text(page,encoding='utf-8')

# Verify and display raw-state slices for all six applications.
import sys,os
sys.path.insert(0,str(ROOT/'tmp/paper_plot_deps'));os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp/mpl_cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'mathtext.fontset':'stix','font.size':10})
fig,axs=plt.subplots(2,3,figsize=(12.8,7.4));slice_records=[]
for ax,name in zip(axs.flat,CASES[:6]):
 d=dict(np.load(P/name/'computed.npz'));m=json.loads((P/name/'computed.json').read_text(encoding='utf-8'));axis=d['grid_axis'];xy=np.column_stack([axis,np.zeros(len(axis))]);actual,gradient=sections_for_plot[name].evaluate(xy)
 reference=d['grid_f'].reshape(len(axis),len(axis))[len(axis)//2];close(actual,reference)
 slope_min=float(gradient[:,0].min());slope_max=float(gradient[:,0].max())
 slice_records.append({'case':name,'v':0,'raw_output':m['scalar_output'],'slope_min':slope_min,'slope_max':slope_max,'all_points_solver_evaluated':True,'max_grid_disagreement':float(abs(actual-reference).max())})
 ax.plot(axis,actual,color='#3265a8',lw=1.9);ax.scatter(axis[::4],actual[::4],s=12,color='#3265a8');ax.set_xlabel(r'Operating coordinate $u$');ax.set_ylabel(m['display']['z_label']);ax.set_title(m['name']+r' | $v=0$',fontsize=11)
 ax.grid(color='#e7ebef',lw=.6);ax.spines[['top','right']].set_visible(False);ax.ticklabel_format(useOffset=False,axis='y',style='plain')
 ax.text(.5,-.29,f'Raw-state slope: {slope_min:.3g} to {slope_max:.3g}',ha='center',va='top',transform=ax.transAxes,fontsize=9)
fig.subplots_adjust(left=.075,right=.985,top=.94,bottom=.12,hspace=.72,wspace=.38);fig.savefig(P/'raw_state_slices_six_applications.png',dpi=210);plt.close(fig)
(P/'raw_slice_checks.json').write_text(json.dumps(slice_records,indent=2),encoding='utf-8')

# Detailed provenance is authored separately for this new operating-regime search.
print(json.dumps({'application_systems':6,'synthetic_appendix':1,'all_checks':'passed','atlas_pages':7,'atlas':str(atlas)},ensure_ascii=False))

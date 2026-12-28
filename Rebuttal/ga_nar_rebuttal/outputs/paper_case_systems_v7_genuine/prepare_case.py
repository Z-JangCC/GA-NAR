"""Finish local-point spacing/profile density and render one completed case."""
import sys,subprocess,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];name=sys.argv[1];python=sys.executable
for script in ('spread_points.py','refine_local_profiles.py'):
    subprocess.run([python,str(R/'paper_case_figures_v7_search'/script),name],check=True)
path=R/'paper_case_figures_v7_search'/name/'computed.json';m=json.loads(path.read_text(encoding='utf-8'))
m['display']['auto_probe_labels']=True
path.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
subprocess.run([python,str(R/'paper_case_figures_v7_search/render_side_view.py'),
 '--data',str(R/'paper_case_figures_v7_search'/name/'computed.npz'),'--output',str(R/'paper_case_figures_v7_search'/name/'figures')],check=True)

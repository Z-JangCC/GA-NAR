from pathlib import Path
import shutil,json,hashlib
R=Path.cwd();P=R/'paper_case_figures_v7_search';D=Path('D:/ICLR rebuttal/figures/paper_case_systems_v7_genuine')
assert D.resolve().is_relative_to(Path('D:/ICLR rebuttal/figures').resolve())
D.mkdir(parents=True,exist_ok=True)
items=[]
for src in P.rglob('*'):
 if not src.is_file() or '__pycache__' in src.parts or src.suffix in ['.pyc','.log']:continue
 rel=src.relative_to(P)
 if src.suffix=='.pdf' and 'output' not in rel.parts:continue
 dst=D/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
 digest=hashlib.sha256(src.read_bytes()).hexdigest();assert digest==hashlib.sha256(dst.read_bytes()).hexdigest()
 items.append({'file':rel.as_posix(),'sha256':digest,'bytes':src.stat().st_size})
for case in ['duffing','allen_cahn','shallow_water','ieee118','kuramoto','heat','synthetic']:
 for name in ['computed.npz','computed.json','point_table.csv','verification.json','figures/NRGD_complete.png','figures/NRGD_complete.svg','figures/render_manifest.json']:assert (D/case/name).is_file()
assert len(list(D.rglob('*.pdf')))==1
(D/'package_manifest.json').write_text(json.dumps({'applications':6,'synthetic_appendix':1,'complete_six_panels_each':True,'all_copied_files_sha256_verified':True,'files':items},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'folder':str(D),'files_verified':len(items),'pdf_count':1},ensure_ascii=False))

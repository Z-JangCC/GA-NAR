from __future__ import annotations
import json
from pathlib import Path
def main():
    summary=json.loads(Path('outputs/geometry_summary.json').read_text())
    for row in summary:
        p=Path('data_store/geometry')/row['system']/'geometry.json'
        if not p.exists(): continue
        d=json.loads(p.read_text()); d['GRG_status']='ANALYTICAL_ORACLE' if row['system']=='quartic' else row.get('GRG_status','UNRESOLVED'); d['GRG_metrics']={k:row.get(k) for k in ('Q_sub','Q_int','projection_error','boundary_gap','coverage')}; p.write_text(json.dumps(d,indent=2))
if __name__=='__main__': main()

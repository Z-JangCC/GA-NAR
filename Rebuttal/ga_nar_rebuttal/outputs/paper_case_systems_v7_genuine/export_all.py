from pathlib import Path
import subprocess,sys
P=Path(__file__).resolve().parent
for name in ['duffing','allen_cahn','shallow_water','ieee118','kuramoto','heat','synthetic']:
 subprocess.run([sys.executable,str(P/'render_side_view.py'),'--data',str(P/name/'computed.npz'),'--output',str(P/name/'figures')],check=True)
subprocess.run([sys.executable,str(P/'make_overview.py')],check=True)
subprocess.run([sys.executable,str(P/'finalize.py')],check=True)

from pathlib import Path
import subprocess,sys,json,time
P=Path(__file__).resolve().parent
cases=['duffing','allen_cahn','shallow_water','kuramoto','heat','synthetic']
for name in cases:
    for script in ['run_case.py','prepare_case.py']:
        print(name+' '+script,flush=True)
        with (P/(name+'_'+script+'.log')).open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,str(P/script),name],stdout=log,stderr=subprocess.STDOUT,check=True)
    print('COMPLETE '+name,flush=True)

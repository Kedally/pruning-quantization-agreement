from pathlib import Path
import subprocess,sys,time
root=Path(__file__).parent
for name in ['importance','budget','robustness']:
    print('START',name,flush=True); t=time.time()
    with open(root/(name+'_all.log'),'w',encoding='utf8') as log:
        r=subprocess.run([sys.executable,'-u',str(root/(name+'.py')),'--all'],stdout=log,stderr=subprocess.STDOUT)
    print('END',name,r.returncode,round(time.time()-t,1),flush=True)
    if r.returncode:raise SystemExit(r.returncode)

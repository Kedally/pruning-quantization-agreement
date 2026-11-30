"""Phase-1 coordinator: per-model accuracy gates, CPU/training overlap, GPU serialized."""
import sys,json,time,subprocess,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from resnet18_cifar10.common import ROOT, WORK, configure, atomic_json, event
from resnet18_cifar10.data import prepare
from resnet18_cifar10.training import train_seed,load_seed
from resnet18_cifar10.expanded_pipeline import prepare_expanded,audit_expanded,aggregate_expanded
from resnet18_cifar10.mixed_diagnostics import cpu64_pass
OUT=ROOT/'outputs/resnet18_cifar10_p0_p1.json'
OPT_PY=ROOT.parents[1]/'2026-11-14/https-chatgpt-com-s-t-6af83fc41a4c8191a5800cee2dab0ca4/work/asvd-env/Scripts/python.exe'

def main():
 schedule=json.loads((ROOT/'work/p0_p1/completion_schedule.json').read_text())
 assert schedule['launch_allowed'] and schedule['projected_total_seconds']<10800
 configure(2);data=prepare();result=json.loads(OUT.read_text());started=time.perf_counter();timing={'schedule':schedule,'training':{},'CPU':{},'GPU_diagnostics':{}}
 result['status']='completion_phase1';result['metadata']['protocol']='96 items; per-model >92% gate; CPU q6/q8 overlaps training of different models; GPU work serialized; TF32 off'
 jobs={}
 def submit(seed,pool):
  m,trained,folder,candidates,error,reuse=prepare_expanded(seed,data)
  assert trained['test']['accuracy']>.92
  jobs[seed]=pool.submit(cpu64_pass,seed,data['calibration'],folder,candidates,2,m)
  event('CPU work queued after own accuracy gate',seed=seed)
 try:
  with ThreadPoolExecutor(max_workers=2) as pool:
   for seed in [0,1,2]:submit(seed,pool)
   for seed in [0,1,2,3,4]:
    t=time.perf_counter();row=train_seed(seed,data);timing['training'][str(seed)]=time.perf_counter()-t
    result['training']=[r for r in result['training'] if r['seed']!=seed]+[row];atomic_json(OUT,result)
    if seed not in jobs:submit(seed,pool)
   # First consume already-ready seeds while the final CPU job progresses.
   for seed in [0,1,2,3]:
    timing['CPU'][str(seed)]=jobs[seed].result();t=time.perf_counter();row=audit_expanded(seed,data,cpu_ready=True);timing['GPU_diagnostics'][str(seed)]=time.perf_counter()-t
    result['runs']=[r for r in result['runs'] if r['seed']!=seed]+[row];atomic_json(OUT,result)
   t=time.perf_counter()
   with (ROOT/'work/p0_p1/opt_completion_run.log').open('a',encoding='utf8') as log:
    subprocess.run([str(OPT_PY),'-u',str(ROOT/'work/plan_audit/transformer_completion.py')],stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
   timing['OPT_seconds']=time.perf_counter()-t
   timing['CPU']['4']=jobs[4].result();t=time.perf_counter();row=audit_expanded(4,data,cpu_ready=True);timing['GPU_diagnostics']['4']=time.perf_counter()-t
   result['runs']=[r for r in result['runs'] if r['seed']!=4]+[row]
  result['aggregate']=aggregate_expanded(sorted(result['runs'],key=lambda r:r['seed']))
  result['status']='complete';result['execution_state']={'training_running':False,'all_five_accuracy_gates_passed':True,'full_expanded_diagnostics_launched':True,'OPT_controls_complete':True}
  timing['phase1_wall_seconds']=time.perf_counter()-started;result['completion_timing']=timing;atomic_json(OUT,result)
  atomic_json(ROOT/'work/p0_p1/completion_actual_timing.json',timing);event('completion phase1 finished',seconds=timing['phase1_wall_seconds'])
 except Exception:
  result['status']='completion_interrupted';result['error']=traceback.format_exc();timing['elapsed_to_failure_seconds']=time.perf_counter()-started
  atomic_json(OUT,result);atomic_json(ROOT/'work/p0_p1/completion_actual_timing.json',timing);raise
if __name__=='__main__':main()

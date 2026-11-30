"""P0/P1 runner; frozen original results, gated five-seed expansion."""
import json,time,traceback
from pathlib import Path
from .common import ROOT, WORK, configure, atomic_json, event
from .data import prepare
from .training import train_seed,load_seed,DEFAULT

OUTPUT=ROOT/'outputs/resnet18_cifar10_p0_p1.json'

def run(args):
    assert len(set(args.seeds))==len(args.seeds),'Duplicate seeds are not replicates'
    if args.mode in ['all','audit']:assert len(args.seeds)>=5,'Expanded inference requires five gated models'
    configure(args.threads);data=prepare(download=args.download)
    result=json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {
        'status':'initializing','metadata':{'dataset':'CIFAR-10','architecture':'CIFAR-adapted ResNet-18',
        'architectural_proxy':True,'proxy_reason':'ImageNet is unavailable locally; this is an architectural proxy.',
        'training':DEFAULT,'coordinates_per_layer':12,'coupled_channels_per_block':12,
        'diagnostic_dtype':'CPU float64 scalar q6/q8; CUDA float32 scalar P/q2/q3/q4, channels and derivatives; TF32 disabled','bootstrap_replicates':3000,
        'exploratory_variants':['P20_absolute','P20_rank'],'data':data['metadata']},'training':[],'runs':[]}
    result['metadata'].update(coordinates_per_layer=12,coupled_channels_per_block=12,diagnostic_dtype='CPU float64 q6/q8 scalar; CUDA float32 otherwise; TF32 disabled')
    result['metadata']['requested_seeds']=args.seeds;result.pop('error',None)
    if args.mode in ['all','audit']:
        schedule_path=ROOT/'work/p0_p1/mixed_schedule.json'
        assert schedule_path.exists(),'Run the measured timing gate before full diagnostics.'
        schedule=json.loads(schedule_path.read_text())
        assert schedule['launch_allowed'] and schedule['conservative_total_seconds']<10800,'Three-hour timing gate failed; full diagnostics were not launched.'
        assert schedule['seed_ids']==args.seeds,'Timing gate was estimated for different seeds.'
    try:
        if args.mode in ['all','train','smoke']:
            for seed in (args.seeds[:1] if args.mode=='smoke' else args.seeds):
                result['status']='training';atomic_json(OUTPUT,result)
                row=train_seed(seed,data)
                result['training']=[r for r in result['training'] if r['seed']!=seed]+[row]
                atomic_json(OUTPUT,result)
            if args.mode in ['train','smoke']:
                result['status']='training_complete';atomic_json(OUTPUT,result);return
        for seed in args.seeds:
            m,row=load_seed(seed);del m
            assert row['test']['accuracy']>.92
            result['training']=[r for r in result['training'] if r['seed']!=seed]+[row]
        from .expanded_pipeline import audit_expanded,aggregate_expanded,prepare_expanded
        from .mixed_diagnostics import cpu64_pass
        from concurrent.futures import ThreadPoolExecutor
        import os,psutil
        result['metadata'].update(coordinates_per_layer=12,coupled_channels_per_block=12,diagnostic_dtype='CPU float64 q6/q8 scalar; GPU FP32 otherwise; TF32 disabled')
        result['status']='diagnostics';atomic_json(OUTPUT,result)
        workers=min(args.cpu_workers,len(args.seeds),max(1,(os.cpu_count() or 1)//2))
        available=psutil.virtual_memory().available
        # Each CPU worker needs model + prefixes + suffix workspace; avoid paging.
        if available<1536*1024**2:workers=1
        assert workers==schedule['cpu_workers'],'CPU worker availability differs from the timing gate; re-estimate before launch.'
        result['metadata']['cpu_parallelism']={'workers':workers,'requested':args.cpu_workers,'available_bytes':available,'threads_per_worker':2,'GPU_workers':1,'executor':'threads; shared PyTorch runtime, distinct seed models'}
        jobs=[]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for seed in args.seeds:
                folded,trained,folder,candidates,fold_error,reuse=prepare_expanded(seed,data)
                del folded
                jobs.append((seed,pool.submit(cpu64_pass,seed,data['calibration'],folder,candidates,2)))
            for seed,future in jobs:
                future.result()
                row=audit_expanded(seed,data,cpu_ready=True)
                result['runs']=[r for r in result['runs'] if r['seed']!=seed]+[row];atomic_json(OUTPUT,result)
        result['aggregate']=aggregate_expanded(result['runs'])
        result['status']='complete';atomic_json(OUTPUT,result);event('P0 P1 CIFAR complete',seeds=args.seeds)
    except Exception:
        result['status']='aborted';result['error']=traceback.format_exc();atomic_json(OUTPUT,result);raise

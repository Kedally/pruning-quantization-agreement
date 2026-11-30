"""Measured one-seed timing; no synthetic scientific results or launch approval."""
import argparse,copy,json,os,time
from pathlib import Path
import numpy as np
import torch
from resnet18_cifar10.common import configure, quantize, atomic_json, ROOT, WORK
from resnet18_cifar10.data import prepare
from resnet18_cifar10.training import load_seed
from resnet18_cifar10.model import fold_batchnorm,target_layers
from resnet18_cifar10.mixed_engine import InterventionEngine

def timed(fn,cuda=False):
    if cuda:torch.cuda.synchronize()
    t=time.perf_counter();value=fn()
    if cuda:torch.cuda.synchronize()
    return value,time.perf_counter()-t

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=0);p.add_argument('--threads',type=int,default=2)
    a=p.parse_args();configure(a.threads);data=prepare();m,trained=load_seed(a.seed);folded=fold_batchnorm(m);del m
    from resnet18_cifar10.expanded_diagnostics import fixed_candidates
    candidates=fixed_candidates(folded)
    cpu=InterventionEngine(folded,*data['calibration'],batch=16)
    gpu_model=copy.deepcopy(folded).float().cuda();gpu=InterventionEngine(gpu_model,*data['calibration'],batch=4)
    out={'seed':a.seed,'accuracy_gate':trained['test']['accuracy'],
         'threads':a.threads,'logical_cpus':os.cpu_count(),'items_per_group':12,'calibration_images':256,
         'gpu':torch.cuda.get_device_name(0),'TF32':False,'concurrent_training':True,'layers':[]}
    for name in target_layers():
        indices=candidates['coordinates'][name][:12];index=indices[0]
        cp,cpu_prefix=timed(lambda:cpu.prefix(name));gp,gpu_prefix=timed(lambda:gpu.prefix(name),True)
        _,derivative=timed(lambda:gpu.derivatives(gp,indices),True)
        _,prune=timed(lambda:gpu.scalar(gp,index,-float(gpu_model.get_submodule(name).weight.flatten()[index])),True)
        _,gpu_base=timed(lambda:gpu.baseline_from_prefix(gp),True)
        error=gpu.validate_scalar(gp,index,-float(gpu_model.get_submodule(name).weight.flatten()[index]))
        w=folded.get_submodule(name).weight;cpu_times={};skips={}
        for bit in [6,8]:
            delta=float((quantize(w,bit,'tensor')-w).flatten()[index])
            skip=abs(delta)<1e-15 or abs(delta+float(w.flatten()[index]))<1e-15
            if skip:seconds=0.
            else:_,seconds=timed(lambda:cpu.scalar(cp,index,delta))
            cpu_times[str(bit)]=seconds;skips[str(bit)]=skip
        _,cpu_base=timed(lambda:cpu.baseline_from_prefix(cp))
        row={'layer':name,'CPU_prefix_seconds':cpu_prefix,'GPU_prefix_seconds':gpu_prefix,
             'GPU_12_coordinate_derivative_seconds':derivative,'GPU_scalar_seconds':prune,
             'GPU_baseline_seconds':gpu_base,'CPU_baseline_seconds':cpu_base,
             'CPU_scalar_seconds':cpu_times,'CPU_scalar_skipped':skips,'GPU_direct_edit_error':error}
        out['layers'].append(row);atomic_json(ROOT/'work/p0_p1/mixed_timing.json',out);print(json.dumps(row),flush=True)
        del cp,gp
    out['status']='scalar_timing_complete';atomic_json(ROOT/'work/p0_p1/mixed_timing.json',out)

if __name__=='__main__':main()

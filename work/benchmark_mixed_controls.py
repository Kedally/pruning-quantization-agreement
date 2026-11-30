"""Supplementary nonzero/channel/budget timings and explicit launch decision."""
import argparse,copy,json,time,gc
import numpy as np
import psutil,torch
import torch.nn.functional as F
from resnet18_cifar10.common import configure,quantize,atomic_json,ROOT,WORK,normalize
from resnet18_cifar10.data import prepare
from resnet18_cifar10.training import load_seed
from resnet18_cifar10.model import fold_batchnorm,blocks,rescale_internal,stage_groups
from resnet18_cifar10.mixed_engine import InterventionEngine
from resnet18_cifar10.mixed_diagnostics import fixed_candidates,displacement_kind
from benchmark_mixed_audit import timed

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu-only',action='store_true');args=parser.parse_args()
    configure(2);data=prepare();m,trained=load_seed(0);folded=fold_batchnorm(m);del m
    candidates=fixed_candidates(folded);xy=data['calibration']
    out={'seed':0,'calibration_images':256,'items_per_group':12,
        'concurrent_training':not args.gpu_only,'CPU_threads':2,'GPU_batch':8,'scalar':[],'channels':[],
        'memory':dict(psutil.virtual_memory()._asdict()),'status':'benchmarking'}
    dest=ROOT/'work/p0_p1/mixed_controls_timing.json'
    previous=json.loads(dest.read_text()) if args.gpu_only else None
    if args.gpu_only:
        out['CPU_timing_source']='mixed_controls_timing.json, measured during training; preserved unchanged'
        dest=ROOT/'work/p0_p1/mixed_controls_uncontended_timing.json'
    cpu=InterventionEngine(folded,*xy,batch=16);gm=copy.deepcopy(folded).float().cuda();gpu=InterventionEngine(gm,*xy,batch=8)
    for name,indices in candidates['coordinates'].items():
        w64=folded.get_submodule(name).weight;w=gm.get_submodule(name).weight
        counts={};cpu_times={};cpu_checks={};cp=None
        if args.gpu_only:
            prior=next(r for r in previous['scalar'] if r['layer']==name)
            counts=prior['CPU_action_counts'];cpu_times=prior['CPU_nonzero_seconds'];cpu_checks=prior['CPU_direct_edit_errors']
        for bit in (() if args.gpu_only else (6,8)):
            q=quantize(w64,bit,'tensor').flatten(); kinds=[displacement_kind(float(q[i]-w64.flatten()[i]),float(w64.flatten()[i])) for i in indices]
            counts[str(bit)]={k:kinds.count(k) for k in ['zero','pruning_reuse','measured']}
            if 'measured' in kinds:
                index=indices[kinds.index('measured')];delta=float(q[index]-w64.flatten()[index])
                if cp is None:cp=cpu.prefix(name)
                _,seconds=timed(lambda:cpu.scalar(cp,index,delta));cpu_times[str(bit)]=seconds
                cpu_checks[str(bit)]=cpu.validate_scalar(cp,index,delta)
            else:cpu_times[str(bit)]=0.
        gp=gpu.prefix(name);base=gpu.baseline_from_prefix(gp);needed=[];gpu_counts={}
        for index in indices:
            original=float(w.flatten()[index]);seen=[]
            for action in ['P',2,3,4]:
                delta=-original if action=='P' else float(quantize(w,action,'tensor').flatten()[index])-original
                kind=displacement_kind(delta,original)
                if action=='P' and kind=='pruning_reuse':kind='measured'
                if kind=='measured' and any(abs(delta-d)<1e-15 for d in seen):kind='duplicate_reuse'
                if kind=='measured':seen.append(delta);needed.append((index,delta))
                gpu_counts[kind]=gpu_counts.get(kind,0)+1
        if needed:
            index,delta=needed[0];loss,seconds=timed(lambda:gpu.scalar(gp,index,delta),True)
            direct=gpu.validate_scalar(gp,index,delta)
            # Exact repetition measures a numerical floor without claiming all FP32 signals exceed it.
            repeated=gpu.scalar(gp,index,delta)
            repeat_error=float(np.max(abs(loss-repeated)))
        else:seconds=0.;direct=0.;repeat_error=0.
        _,derivatives=timed(lambda:gpu.derivatives(gp,indices),True)
        row={'layer':name,'CPU_action_counts':counts,'CPU_nonzero_seconds':cpu_times,'CPU_direct_edit_errors':cpu_checks,
            'GPU_action_counts':gpu_counts,'GPU_nonzero_scalar_seconds':seconds,'GPU_12_derivatives_seconds':derivatives,
            'GPU_direct_edit_error':direct,'GPU_repeat_loss_error':repeat_error}
        out['scalar'].append(row);atomic_json(dest,out);print(json.dumps(row),flush=True)
        del cp,gp
    for name,indices in candidates['channels'].items():
        block=gm.get_submodule(name);p=gpu.prefix(name+'.conv1');ch=indices[0];times={};errors={}
        for action in ['P','tensor','channel']:
            if action=='P':a=torch.zeros_like(block.conv1.weight[ch]);b=torch.zeros_like(block.conv2.weight[:,ch])
            else:a=quantize(block.conv1.weight,4,action)[ch];b=quantize(block.conv2.weight,4,action)[:,ch]
            _,times[action]=timed(lambda:gpu.coupled(p,ch,a,b),True)
            errors[action]=gpu.validate_coupled(p,ch,a,b)
        row={'block':name,'seconds_per_channel':times,'direct_edit_errors':errors};out['channels'].append(row)
        atomic_json(dest,out);print(json.dumps(row),flush=True);del p
    del gpu,cpu;torch.cuda.empty_cache()
    gx=normalize(xy[0].cuda());gy=xy[1].cuda()
    @torch.inference_mode()
    def budget_forward():
        return torch.cat([F.cross_entropy(gm(gx[i:i+64]),gy[i:i+64],reduction='none') for i in range(0,256,64)]).cpu().numpy()
    budget_forward();budget=[]
    for _ in range(3):_,seconds=timed(budget_forward,True);budget.append(seconds)
    out['budget_calibration_forward_seconds']=budget
    out['status']='complete';atomic_json(dest,out)
    print(json.dumps({'stage':'supplemental timing complete','path':str(dest)}),flush=True)

if __name__=='__main__':main()

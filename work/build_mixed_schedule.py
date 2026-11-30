"""Project remaining work from measured timings; enforce the three-hour gate."""
import json,time
from pathlib import Path
import numpy as np
import torch
from resnet18_cifar10.common import ROOT, WORK, configure, atomic_json
from resnet18_cifar10.hierarchical_inference import hierarchical
from resnet18_cifar10.mixed_diagnostics import displacement_kind

def main():
    configure(2);p=ROOT/'work/p0_p1'
    first=json.loads((p/'mixed_timing.json').read_text())
    timing=json.loads((p/'mixed_controls_uncontended_timing.json').read_text());assert timing['status']=='complete'
    parallel=json.loads((p/'mixed_cpu_parallel_timing.json').read_text())
    assert timing['concurrent_training'] is False and parallel['parallel_equals_serial']
    baseline=json.loads((p/'baseline/outputs/resnet18_cifar10_audit.json').read_text())
    # No checkpoint selection or importance evaluation is performed on unfinished models.
    checkpoint=torch.load(WORK/'seed_3/last.pt',map_location='cpu',weights_only=False)
    saved_epoch=int(checkpoint['epoch']);del checkpoint
    history=json.loads((WORK/'seed_3/training_history.json').read_text())
    assert history[-1]['epoch']==saved_epoch
    # Epochs 2..15 preceded GPU timing contention. Use measured median, explicitly.
    epoch_seconds=float(np.median([r['seconds'] for r in history if 2<=r['epoch']<=15]))
    remaining={3:120-saved_epoch,4:120};training=sum(remaining.values())*epoch_seconds
    first_by_layer={r['layer']:r for r in first['layers']}
    cpu=[];gpu=[];action_reuse=[]
    base_forward=float(np.median(timing['budget_calibration_forward_seconds']))
    for seed in range(5):
        old=next((r for r in baseline['runs'] if r['seed']==seed),None)
        old_rows={r['id']:r for r in old['factor1']['rows']} if old else {}
        seconds=0.;reused=0
        for r in timing['scalar']:
            layer=r['layer'];f=first_by_layer[layer]
            # Alpha is a power of two: operation counts are projected from alpha=1.
            seconds+=3*(f['CPU_prefix_seconds']+f['CPU_baseline_seconds'])
            for bit in ['6','8']:
                existing=sum(displacement_kind(x['actions']['q'+bit]['delta_weight'],x['w'])=='measured' for x in old_rows.values() if x['layer']==layer)
                work=max(0,r['CPU_action_counts'][bit]['measured']-existing)
                seconds+=3*work*r['CPU_nonzero_seconds'][bit];reused+=3*existing
        cpu.append(seconds);action_reuse.append(reused)
        scalar=3*sum(r['GPU_12_derivatives_seconds']+r['GPU_action_counts'].get('measured',0)*r['GPU_nonzero_scalar_seconds'] for r in timing['scalar'])
        channels=12*sum(sum(r['seconds_per_channel'].values()) for r in timing['channels'])
        # Existing 625-point grids are cached for seeds0..2. Upper count of
        # 16 distinct selected test models per seed; physical caches can reduce it.
        budget=(625 if seed>=3 else 0)*base_forward+16*(10000/256)*base_forward
        budget+=(20+4*744/256)*base_forward
        checks=3*sum(f['GPU_prefix_seconds']+f['GPU_baseline_seconds']+f['GPU_scalar_seconds'] for f in first['layers'])
        # CPU unperturbed BN/function checks: one baseline plus three rescalings.
        checks+=4*first['layers'][0]['CPU_baseline_seconds']
        gpu.append(scalar+channels+budget+checks)
    # Effective worker slowdown is measured, not an assumed ideal 2x speedup.
    speedup=min(2.,parallel['measured_speedup']);worker_slowdown=2/speedup
    worker_available=[0.,0.];cpu_finished=[]
    for seconds in cpu:
        w=int(np.argmin(worker_available));worker_available[w]+=seconds*worker_slowdown;cpu_finished.append(worker_available[w])
    gpu_done=0.
    for ready,seconds in zip(cpu_finished,gpu):gpu_done=max(gpu_done,ready)+seconds
    # Runtime-only synthetic workload: no scientific statistic is retained.
    rng=np.random.default_rng(908);a=rng.normal(size=(5,96));b=rng.normal(size=(5,96))
    t=time.perf_counter();hierarchical(a,b,np.repeat(np.arange(8),12),reps=300);bench=time.perf_counter()-t
    statistics=bench*10*7
    projected=training+gpu_done+statistics
    source_names=['mixed_engine.py','mixed_diagnostics.py','expanded_diagnostics.py','expanded_pipeline.py','expanded_budget.py','hierarchical_inference.py','expanded.py']
    result={'status':'timing_gate_evaluated','seed_ids':[0,1,2,3,4],'cpu_workers':2,
        'remaining_training_epochs':{str(k):v for k,v in remaining.items()},'saved_seed3_epoch':saved_epoch,
        'measured_uncontended_median_epoch_seconds':epoch_seconds,'projected_training_seconds':training,
        'projected_CPU_serial_seconds_per_seed':cpu,'reusable_CPU_actions_per_seed':action_reuse,
        'measured_CPU_parallel_speedup':speedup,'projected_GPU_seconds_per_seed':gpu,
        'projected_CPU_ready_seconds':cpu_finished,'projected_diagnostic_makespan_seconds':gpu_done,
        'hierarchy_runtime_benchmark_300_replicates_seconds':bench,'projected_hierarchy_7x3000_seconds':statistics,
        'projected_total_seconds':projected,'scheduling_margin':0.10,'conservative_total_seconds':projected*1.10,
        'launch_allowed':bool(projected*1.10<10800),
        'protocol':{'schedule':'Complete remaining training and all accuracy gates first; then two CPU workers across seeds plus one serial GPU worker. CPU and GPU diagnostics overlap.',
            'estimate_scope':'Remaining CIFAR five-seed work only, excluding completed timing/implementation and any additional OPT P1 measurements.',
            'extrapolation':'Measured seed0 operation times/counts extrapolated to other seeds; legacy q6/q8 cache counts deducted for seeds0..2. Not newly measured five-seed runtimes.',
            'CPU_timing':'Measured during training, retained conservatively; GPU timing remeasured with training stopped.',
            'uncertainty':'10% operational margin, not a statistical confidence bound. Worker slowdown held constant even when a worker becomes idle.',
            'gate':'Do not launch full work unless conservative remaining total is below 10800 seconds.'}}
    atomic_json(p/'mixed_schedule.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()

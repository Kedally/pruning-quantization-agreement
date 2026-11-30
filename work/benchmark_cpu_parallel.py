"""One-seed two-worker throughput check using independent read-only engines."""
import copy,json,time
from concurrent.futures import ThreadPoolExecutor
import psutil,torch
from resnet18_cifar10.common import ROOT,configure,quantize,atomic_json
from resnet18_cifar10.data import prepare
from resnet18_cifar10.training import load_seed
from resnet18_cifar10.model import fold_batchnorm
from resnet18_cifar10.mixed_engine import InterventionEngine
from resnet18_cifar10.mixed_diagnostics import fixed_candidates,displacement_kind

def main():
    configure(2);data=prepare();m,_=load_seed(0);folded=fold_batchnorm(m);del m
    name='layer2.0.conv1';indices=fixed_candidates(folded)['coordinates'][name]
    engines=[InterventionEngine(folded,*data['calibration'],batch=16),InterventionEngine(copy.deepcopy(folded),*data['calibration'],batch=16)]
    prefixes=[e.prefix(name) for e in engines];w=folded.get_submodule(name).weight;q=quantize(w,8,'tensor').flatten()
    index=next(i for i in indices if displacement_kind(float(q[i]-w.flatten()[i]),float(w.flatten()[i]))=='measured')
    delta=float(q[index]-w.flatten()[index])
    def work(i):
        t=time.perf_counter();loss=engines[i].scalar(prefixes[i],index,delta)
        return time.perf_counter()-t,loss
    t=time.perf_counter();serial=[work(i) for i in range(2)];serial_s=time.perf_counter()-t
    t=time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:parallel=list(pool.map(work,range(2)))
    parallel_s=time.perf_counter()-t
    import numpy as np
    assert all(np.array_equal(serial[i][1],parallel[i][1]) for i in range(2))
    result={'seed':0,'layer':name,'bit':8,'calibration_images':256,'workers':2,'threads_per_worker':2,
        'serial_two_interventions_seconds':serial_s,'parallel_two_interventions_seconds':parallel_s,
        'measured_speedup':serial_s/parallel_s,'parallel_equals_serial':True,'memory':dict(psutil.virtual_memory()._asdict()),
        'note':'Both workers use seed0 in this timing control; production workers use distinct seeds. Setup/prefix creation excluded from speedup.'}
    atomic_json(ROOT/'work/p0_p1/mixed_cpu_parallel_timing.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()

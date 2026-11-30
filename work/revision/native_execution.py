"""Native CPU INT8 and physical-channel execution check, seed0 per task/model.
INT8 is a separate deployed baseline, NOT execution of the 2/4/8-bit search.
"""
import copy,json,time,platform,random
from pathlib import Path
import numpy as np
import torch
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx,convert_fx
from common import load_model,get_data
from budget import mask_hidden,physically_prune_hidden
from torch.nn import functional as F
ROOT=Path(__file__).parent;torch.set_num_threads(2);torch.set_num_interop_threads(1)
torch.backends.quantized.engine='fbgemm'

@torch.inference_mode()
def cpu_metrics(m,xy):
    x,y=xy;loss=0.;correct=0
    for start in range(0,len(y),256):
        z=m(x[start:start+256]);target=y[start:start+256]
        loss+=float(F.cross_entropy(z,target,reduction='sum'));correct+=int((z.argmax(1)==target).sum())
    return {'loss':loss/len(y),'acc':correct/len(y),'n':len(y)}

def run(d,ar):
    data=get_data(d);fp=load_model(d,ar,0).cpu().eval().requires_grad_(False)
    prepared=prepare_fx(copy.deepcopy(fp),get_default_qconfig_mapping('fbgemm'),(data['cal'][0][:1],))
    with torch.inference_mode():
        for x in data['cal'][0][:512].split(64):prepared(x)
    q=convert_fx(prepared).eval()
    b=json.loads((ROOT/f'budget_results_{d}_{ar}_0.json').read_text())
    rm=b['physical_pruning']['removed'];masked=copy.deepcopy(fp);mask_hidden(masked,fp.state_dict(),rm)
    small=physically_prune_hidden(masked,rm).cpu()
    models={'FP32':fp,'native_INT8':q,'physical_pruning_FP32':small};metrics={};artifacts={}
    dest=ROOT/'native_artifacts';dest.mkdir(exist_ok=True)
    for name,m in models.items():
        metrics[name]=cpu_metrics(m,data['test'])
        path=dest/f'{d}_{ar}_{name}.pt';torch.save(m.state_dict(),path);artifacts[name]=path.stat().st_size
    timing=[];rng=random.Random(981)
    with torch.inference_mode():
        for batch in [1,64]:
            x=data['test'][0][:batch].contiguous()
            for m in models.values():
                for _ in range(30):m(x)
            samples={name:[] for name in models}
            for rep in range(20):
                order=list(models);rng.shuffle(order)
                for name in order:
                    start=time.perf_counter_ns()
                    for _ in range(10):models[name](x)
                    samples[name].append((time.perf_counter_ns()-start)/1e6/10)
            timing.append({'batch_size':batch,'raw_ms_per_forward':samples,
                          'median_ms':{n:float(np.median(v)) for n,v in samples.items()},
                          'p90_ms':{n:float(np.quantile(v,.9)) for n,v in samples.items()}})
    ops={n:str(type(m)) for n,m in q.named_modules() if 'quantized' in str(type(m))}
    assert any('Conv' in s for s in ops.values()) and any('Linear' in s for s in ops.values())
    result={'dataset':d,'arch':ar,'seed':0,'metrics':metrics,'timings':timing,'torch_state_file_bytes':artifacts,
            'quantized_modules':ops,'quantized_graph':str(q.graph),
            'protocol':{'backend':'fbgemm','threads':2,'interop_threads':1,'calibration_samples':512,'test_samples':10000,
                        'timing':'30 warmups;20 repeats,10 forwards each; randomized order;resident CPU tensors;exclude load/preprocess',
                        'scope':'native full-model INT8 baseline separate from mixed-bit low-precision simulation; physically pruned FP network'},
            'environment':{'torch':torch.__version__,'processor':platform.processor(),'platform':platform.platform()}}
    (ROOT/f'native_execution_{d}_{ar}.json').write_text(json.dumps(result,indent=2));print(d,ar,metrics,timing[0]['median_ms'],flush=True)

if __name__=='__main__':
    for d in ['mnist','fashion']:
        for a in ['plain','residual']:run(d,a)

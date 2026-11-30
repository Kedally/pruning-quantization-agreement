"""Recovery of decisions from fixed-budget searches, no re-selection on test.
100 steps per decision. Compare mixed-bit QAT and fixed-mask pruning FT.
The feasible recovery spaces differ; this is not a claim of matched actions.
"""
from pathlib import Path
import copy,json,time
import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F
from common import load_model,get_data
from budget import predict_metrics,mask_hidden,quantize_weight,apply_config
ROOT=Path(__file__).parent
torch.set_num_threads(2)

def run(d,ar,s):
    dest=ROOT/f'decision_recovery_{d}_{ar}_{s}.json'
    if dest.exists():return
    b=json.loads((ROOT/f'budget_results_{d}_{ar}_{s}.json').read_text())
    data=get_data(d);base=load_model(d,ar,s);saved={k:v.detach().clone() for k,v in base.state_dict().items()}
    generator=torch.Generator().manual_seed(900+s)
    batches=torch.randperm(54000,generator=generator)[:12800].reshape(100,128)
    methods=['joint_calibration_optimum','additive_action_aware','pruning_raw_reuse']
    selected=[r for r in b['selected'] if r['budget_label']=='weight_equivalent_4bit' and r['method'] in methods]
    cache={};rows=[];samples={}
    for row in selected:
        config=tuple(row['bits']);key='_'.join(map(str,config))
        if config not in cache:
            model=copy.deepcopy(base).eval();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
            scales={n:quantize_weight(getattr(model,n).weight,bit)[2] for n,bit in zip(model.layer_names,config)}
            bits=dict(zip(model.layer_names,config))
            for ix in batches:
                x,y=(t[ix].cuda() for t in data['train']);opt.zero_grad(set_to_none=True)
                pd={}
                for n,w in model.named_parameters():
                    if n.endswith('.weight'):
                        layer=n.split('.')[0];q=2**(bits[layer]-1)-1;scale=float(scales[layer]);u=(w/scale).clamp(-q,q)
                        pd[n]=(u+(u.round()-u).detach())*scale
                    else:pd[n]=w
                loss=F.cross_entropy(functional_call(model,pd,(x,)),y);loss.backward();opt.step()
            with torch.no_grad():
                for name,bit in zip(model.layer_names,config):
                    w=getattr(model,name).weight;scale=float(scales[name]);q=2**(bit-1)-1;w.copy_((w/scale).round().clamp(-q,q)*scale)
            met,ls,co=predict_metrics(model,data['test']);cache[config]=met
            samples['q_'+key+'_loss']=ls;samples['q_'+key+'_correct']=co
        rows.append({'type':'quantization','method':row['method'],'bits':list(config),'before_loss':row['test_loss'],'before_acc':row['test_acc'],
                     'after':cache[config],'budget_bytes':row['budget_bytes'],'cost_bytes':row['cost_bytes']})
    cache={}
    for row in b['structured_selected']:
        rm=tuple(row['removed']);key='_'.join(map(str,rm))
        if rm not in cache:
            model=copy.deepcopy(base);mask_hidden(model,saved,rm);opt=torch.optim.Adam(model.parameters(),lr=1e-4)
            # Also constrain consumer columns to zero: fixed physically removable mask.
            def constrain():
                with torch.no_grad():
                    model.conv2.weight[list(rm)]=0;model.conv2.bias[list(rm)]=0;model.conv3.weight[:,list(rm)]=0
            constrain()
            for ix in batches:
                x,y=(t[ix].cuda() for t in data['train']);opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model(x),y);loss.backward();opt.step();constrain()
            met,ls,co=predict_metrics(model,data['test']);cache[rm]=met
            samples['p_'+key+'_loss']=ls;samples['p_'+key+'_correct']=co
        rows.append({'type':'pruning','method':row['method'],'removed':list(rm),'before_loss':row['test_loss'],'before_acc':row['test_acc'],'after':cache[rm]})
    dest.write_text(json.dumps({'dataset':d,'arch':ar,'seed':s,'rows':rows,
        'protocol':'100 steps Adam1e-4 batch128 same training order; quant QAT frozen original scales; pruning fixed masks; BN folded, eval; no selection after recovery'},indent=2))
    np.savez_compressed(ROOT/f'decision_recovery_samples_{d}_{ar}_{s}.npz',**samples)
    print('decision recovery',d,ar,s,flush=True)

if __name__=='__main__':
    for d in ['mnist','fashion']:
        for ar in ['plain','residual']:
            for s in range(5):run(d,ar,s)

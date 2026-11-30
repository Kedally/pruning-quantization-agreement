"""Calibration sampling variation, separate from training/test variability.
30 subset draws at each n=64,256,1024 from held-out2000, all5trainingseeds.
Same6bit storage cap and81 assignments. No tuning against test outcomes.
"""
import json,itertools
from pathlib import Path
import numpy as np
import torch
from common import load_model,get_data
from budget import quantize_weight,apply_config,predict_metrics
ROOT=Path(__file__).parent;torch.set_num_threads(2)

def run(d,ar,s):
    dest=ROOT/f'calibration_sensitivity_{d}_{ar}_{s}.json'
    if dest.exists():return
    data=get_data(d);m=load_model(d,ar,s);base={k:v.detach().clone() for k,v in m.state_dict().items()}
    b=json.loads((ROOT/f'budget_results_{d}_{ar}_{s}.json').read_text())
    cal=data['cal'];_,base_loss,_=predict_metrics(m,cal)
    keys=m.layer_names;quant={n:{bit:quantize_weight(getattr(m,n).weight,bit) for bit in [2,4,8]} for n in keys}
    isolated={}
    for name in keys:
        for bit in [2,4,8]:
            m.load_state_dict(base)
            with torch.no_grad():getattr(m,name).weight.copy_(quant[name][bit][0])
            _,ls,_=predict_metrics(m,cal);isolated[(name,bit)]=ls-base_loss
    m.load_state_dict(base);configs=list(itertools.product([2,4,8],repeat=4));full=[];add=[]
    for cfg in configs:
        apply_config(m,quant,cfg);_,ls,_=predict_metrics(m,cal);full.append(ls)
        add.append(base_loss+sum(isolated[(name,bit)] for name,bit in zip(keys,cfg)))
    full=np.stack(full);add=np.stack(add)
    cap=next(x['budget_bytes'] for x in b['selected'] if x['budget_label']=='weight_equivalent_6bit')
    costs=np.array([next(x['cost_bytes']['total'] for x in b['allocations'] if tuple(x['bits'])==cfg) for cfg in configs])
    feasible=np.flatnonzero(costs<=cap);cache={};rows=[];rng=np.random.default_rng(940+s)
    for n in [64,256,1024]:
        for repeat in range(30):
            idx=rng.choice(2000,n,replace=False)
            for method,matrix in [('joint',full),('additive',add)]:
                scores=matrix[feasible][:,idx].mean(1)
                # same documented ties: score, bytes, then lexicographic bits
                ix=min(feasible,key=lambda i:(float(matrix[i,idx].mean()),costs[i],configs[i]))
                if ix not in cache:
                    apply_config(m,quant,configs[ix]);cache[ix]=predict_metrics(m,data['test'])[0]
                rows.append({'calibration_n':n,'draw':repeat,'method':method,'bits':list(configs[ix]),
                             'selected_cal_ce':float(full[ix,idx].mean()),'full_cal_ce':float(full[ix].mean()),'test':cache[ix]})
    summary=[]
    for n in [64,256,1024]:
        for method in ['joint','additive']:
            rr=[r for r in rows if r['calibration_n']==n and r['method']==method]
            acc=[r['test']['acc'] for r in rr];ce=[r['test']['loss'] for r in rr]
            counts={str(tuple(r['bits'])):sum(v['bits']==r['bits'] for v in rr) for r in rr}
            summary.append({'n':n,'method':method,'distinct_configurations':len(counts),'configuration_counts':counts,
                'test_accuracy_mean':float(np.mean(acc)),'test_accuracy_p10_p90':np.quantile(acc,[.1,.9]).tolist(),
                'test_ce_mean':float(np.mean(ce)),'test_ce_p10_p90':np.quantile(ce,[.1,.9]).tolist()})
    dest.write_text(json.dumps({'dataset':d,'arch':ar,'seed':s,'protocol':'30 calibration subsets without replacement per size; overlapping across draws; descriptive within-model distribution, not90independentmodels','rows':rows,'summary':summary},indent=2))
    np.savez_compressed(ROOT/f'calibration_loss_matrix_{d}_{ar}_{s}.npz',joint_ce=full,additive_ce=add,configs=configs,costs=costs)
    print('calibration sensitivity',d,ar,s,flush=True)

if __name__=='__main__':
    for d in ['mnist','fashion']:
        for ar in ['plain','residual']:
            for s in range(5):run(d,ar,s)

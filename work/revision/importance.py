"""Action-specific importance on trained models. No test-based selection.
Groups: 32 sampled scalar weights, 8 structurally coupled conv2->conv3 hidden
channels (producer row+bias and consumer column), and 4 weight tensors.
Exact CE changes are signed. Taylor estimates are evaluated separately.
"""
import argparse, json, time, copy
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from common import get_data, load_model

ROOT=Path(__file__).parent
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)

def losses(model,xy):
    with torch.no_grad():
        logits=model(xy[0]); ce=F.cross_entropy(logits,xy[1],reduction='none')
    return ce.cpu().numpy()

def quant(w,b):
    q=2**(b-1)-1; s=w.abs().max().clamp_min(1e-12)/q
    return (w/s).round().clamp(-q,q)*s

def rho(a,b):
    def rank(x):
        x=np.asarray(x);order=np.argsort(x,kind='stable');r=np.empty(len(x),float)
        _,start,count=np.unique(x[order],return_index=True,return_counts=True)
        for s,c in zip(start,count):r[order[s:s+c]]=s+(c-1)/2
        return r-r.mean()
    ar,br=rank(a),rank(b);den=float(np.sqrt((ar*ar).sum()*(br*br).sum()))
    v=float((ar*br).sum()/den) if den else float('nan')
    return float(v) if np.isfinite(v) else None

def candidates(model,seed):
    named=dict(model.named_parameters()); rng=np.random.default_rng(seed+914)
    allgroups=[]
    for layer in model.layer_names:
        key=layer+'.weight'; w=named[key]
        for index in rng.choice(w.numel(),8,replace=False):
            mask=torch.zeros_like(w,dtype=torch.bool);mask.view(-1)[index]=True
            allgroups.append(dict(kind='weight',layer=layer,id=f'{key}:{index}',masks={key:mask}))
    for ch in range(8):
        masks={}
        for key,axis in [('conv2.weight',0),('conv2.bias',0),('conv3.weight',1)]:
            mask=torch.zeros_like(named[key],dtype=torch.bool)
            if axis==0:mask[ch]=True
            else:mask[:,ch]=True
            masks[key]=mask
        allgroups.append(dict(kind='channel',layer='conv2+conv3',id=f'hidden:{ch}',masks=masks))
    for layer in model.layer_names:
        key=layer+'.weight'
        allgroups.append(dict(kind='layer',layer=layer,id=layer,masks={key:torch.ones_like(named[key],dtype=torch.bool)}))
    # Matched-support control: the SAME 32 sampled coordinates, grouped 1/2/4/8.
    scalar=list(allgroups[:32])
    for size in [2,4,8]:
        for start in range(0,32,size):
            chunk=scalar[start:start+size];key=next(iter(chunk[0]['masks']))
            mask=torch.stack([g['masks'][key] for g in chunk]).any(0)
            allgroups.append(dict(kind=f'nested{size}',layer=chunk[0]['layer'],id=f'nested{size}:{start}',masks={key:mask}))
    return allgroups

def main(dataset,arch,seed):
    target=OUT/f'importance_{dataset}_{arch}_{seed}.json'
    if target.exists():return
    start=time.time(); model=load_model(dataset,arch,seed,folded=True);model.eval()
    data=get_data(dataset)
    cal=tuple(t[:256].cuda() for t in data['cal'])
    test=tuple(t[:512].cuda() for t in data['test'])
    base_c=losses(model,cal); base_t=losses(model,test)
    named=dict(model.named_parameters()); saved={k:p.detach().clone() for k,p in named.items()}
    params=list(named.values()); keys=list(named)
    grads=torch.autograd.grad(F.cross_entropy(model(cal[0]),cal[1]),params)
    gmap=dict(zip(keys,grads))
    qs={b:{k:quant(v,b) for k,v in saved.items()} for b in [2,4,8]}
    groups=candidates(model,seed)
    rows=[]; arrays={}; group_deltas=[]
    for gi,group in enumerate(groups):
        masks=group['masks']; n=sum(int(m.sum()) for m in masks.values())
        magnitude=sum(float((saved[k][m]**2).sum()) for k,m in masks.items())
        gp=sum(float((-saved[k][m]*gmap[k][m]).sum()) for k,m in masks.items())
        rows.append({k:v for k,v in group.items() if k!='masks'}|{'n':n,'magnitude':magnitude,'taylor_abs':abs(gp),'g_prune':gp})
        deltas={}
        for action in ['prune','relative','q2','q4','q8']:
            with torch.no_grad():
                for k,m in masks.items():
                    if action=='prune':new=torch.zeros_like(saved[k])
                    elif action=='relative':new=.9*saved[k]
                    else:new=qs[int(action[1:])][k]
                    named[k][m]=new[m]
                    deltas[k]=torch.where(m,new-saved[k],torch.zeros_like(saved[k]))
            dc=losses(model,cal)-base_c;dt=losses(model,test)-base_t
            rows[-1][action]={'cal_delta_ce':float(dc.mean()),'test_delta_ce':float(dt.mean()),
                             'delta_norm2':sum(float((v*v).sum()) for v in deltas.values()),
                             'first_order':sum(float((gmap[k]*v).sum()) for k,v in deltas.items())}
            arrays[f'{gi}_{action}_cal']=dc;arrays[f'{gi}_{action}_test']=dt
            with torch.no_grad():
                for k in masks:named[k].copy_(saved[k])
        group_deltas.append(masks)
    # True directional Hessian (not empirical Fisher) for a fixed small subset.
    # The same 256 calibration points define derivatives and exact loss changes.
    chosen=[0,8,16,24]+list(range(32,44))
    taylor=[]
    for gi in chosen:
        masks=group_deltas[gi]
        for action in ['prune','q4']:
            ds={k:torch.where(m,-saved[k] if action=='prune' else qs[4][k]-saved[k],torch.zeros_like(saved[k])) for k,m in masks.items()}
            loss=F.cross_entropy(model(cal[0]),cal[1])
            gs=torch.autograd.grad(loss,params,create_graph=True)
            linear=sum((gs[keys.index(k)]*d).sum() for k,d in ds.items())
            hvs=torch.autograd.grad(linear,params,allow_unused=True)
            quadratic=.5*sum((hvs[keys.index(k)]*d).sum() for k,d in ds.items() if hvs[keys.index(k)] is not None)
            pred=float((linear+quadratic).detach());actual=rows[gi][action]['cal_delta_ce']
            taylor.append({'candidate':gi,'kind':groups[gi]['kind'],'action':action,'first':float(linear.detach()),
                           'second':float(quadratic.detach()),'predicted':pred,'actual':actual,'abs_error':abs(pred-actual)})
    summaries=[]
    for kind in ['weight','channel','layer','nested2','nested4','nested8']:
        subset=[r for r in rows if r['kind']==kind]
        p=np.array([r['prune']['cal_delta_ce'] for r in subset])
        m=np.array([r['magnitude'] for r in subset]);t=np.array([r['taylor_abs'] for r in subset])
        # Layer mean normalization meaningful for sampled scalar weights only.
        pn=p.copy();mn=m.copy()
        if kind=='weight':
            for layer in model.layer_names:
                ix=[i for i,r in enumerate(subset) if r['layer']==layer]
                # Signed damages cannot define a guaranteed positive normalizer.
                pn[ix]/=max(float(np.mean(np.abs(p[ix]))),1e-12)
                mn[ix]/=max(float(np.mean(m[ix])),1e-12)
        for action in ['relative','q2','q4','q8']:
            q=np.array([r[action]['cal_delta_ce'] for r in subset])
            qtest=np.array([r[action]['test_delta_ce'] for r in subset])
            count=max(1,len(subset)//5); chosen_p=np.argsort(p,kind='stable')[:count];chosen_q=np.argsort(q,kind='stable')[:count]
            summaries.append({'kind':kind,'action':action,'n_candidates':len(subset),'rho_P_Q':rho(p,q),
                              'rho_magnitude_Q':rho(m,q),'rho_taylor_Q':rho(t,q),
                              'rho_normP_Q':rho(pn,q) if kind=='weight' else None,
                              'rho_normM_Q':rho(mn,q) if kind=='weight' else None,
                              'negative_P':int((p<0).sum()),'negative_Q':int((q<0).sum()),
                              'bottom_overlap':len(set(chosen_p)&set(chosen_q))/count,
                              'absolute_cal_excess':float(q[chosen_p].sum()-q[chosen_q].sum()),
                              'absolute_test_excess':float(qtest[chosen_p].sum()-qtest[chosen_q].sum())})
    # Example-level sampling uncertainty of rho, conditional on the fitted model.
    boot=[];rng=np.random.default_rng(5000+seed)
    for kind in ['weight','channel','layer']:
        ids=[i for i,g in enumerate(groups) if g['kind']==kind]
        p=np.stack([arrays[f'{i}_prune_test'] for i in ids]);q=np.stack([arrays[f'{i}_q4_test'] for i in ids])
        vals=[]
        for _ in range(200):
            ix=rng.integers(512,size=512); rr=rho(p[:,ix].mean(1),q[:,ix].mean(1))
            if rr is not None:vals.append(rr)
        boot.append({'kind':kind,'rho_test':rho(p.mean(1),q.mean(1)),
                     'example_bootstrap_ci95':np.quantile(vals,[.025,.975]).tolist() if vals else None})
    # Numerical spot checks: double precision on four prespecified 8-bit weights.
    md=copy.deepcopy(model).double(); nd=dict(md.named_parameters())
    cd=(cal[0].double(),cal[1]);bd=losses(md,cd);checks=[]
    for gi in [0,8,16,24]:
        for k,mask in group_deltas[gi].items():
            origin=nd[k].detach().clone()
            with torch.no_grad():nd[k][mask]=quant(origin,8)[mask]
            double_delta=float((losses(md,cd)-bd).mean())
            with torch.no_grad():nd[k].copy_(origin)
        checks.append({'candidate':gi,'float32_delta':rows[gi]['q8']['cal_delta_ce'],'float64_delta':double_delta})
    result={'dataset':dataset,'arch':arch,'seed':seed,'cal_n':256,'test_n_rank':512,
            'baseline_cal_ce':float(base_c.mean()),'baseline_test_ce':float(base_t.mean()),
            'rows':rows,'summary':summaries,'directional_taylor':taylor,'conditional_bootstrap':boot,
            'numeric_spotchecks':checks,'noop_max_abs_ce':float(np.max(np.abs(losses(model,cal)-base_c))),
            'seconds':time.time()-start,'quantizer':'symmetric tensor maxabs; biases quantized only for coupled-channel candidate; grids frozen'}
    np.savez_compressed(OUT/f'importance_samples_{dataset}_{arch}_{seed}.npz',**arrays)
    target.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(dataset,arch,seed,'importance done',round(time.time()-start,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset');p.add_argument('--arch');p.add_argument('--seed',type=int);p.add_argument('--all',action='store_true');a=p.parse_args()
    if a.all:
        for d in ['mnist','fashion']:
            for ar in ['plain','residual']:
                for s in range(5):main(d,ar,s)
    else:main(a.dataset,a.arch,a.seed)

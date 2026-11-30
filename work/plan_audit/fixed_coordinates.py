"""Separate model-seed variability from coordinate sampling. CPU float64 control."""
from pathlib import Path
import sys,time
R=Path(__file__).parent;REV=R.parent/'revision';sys.path.insert(0,str(REV))
import numpy as np
import torch
import torch.nn.functional as F
from common import load_model,get_data
from metrics import stats,partial_rank,paired_bootstrap,dump
torch.set_num_threads(2)

def main(dataset,arch,seed):
    dest=R/f'fixed_{dataset}_{arch}_{seed}.json'
    if dest.exists():return
    start=time.time();m=load_model(dataset,arch,seed).cpu().double();data=get_data(dataset)
    cal=(data['cal'][0][:256].double(),data['cal'][1][:256]);test=(data['test'][0][:512].double(),data['test'][1][:512])
    @torch.no_grad()
    def ce(xy):return F.cross_entropy(m(xy[0]),xy[1],reduction='none').numpy()
    bc=ce(cal);bt=ce(test);rng=np.random.default_rng(10017);rows=[];raw={};quant={}
    for ln in m.layer_names:
        p=getattr(m,ln).weight;saved=p.detach().clone()
        for b in [2,3,4,6,8]:
            k=2**(b-1)-1;s=saved.abs().max()/k;quant[b]=(saved/s).round().clamp(-k,k)*s
        for index in rng.choice(p.numel(),8,replace=False):
            i=len(rows);w=float(saved.flatten()[index]);g=torch.autograd.grad(F.cross_entropy(m(cal[0]),cal[1]),p,create_graph=True)[0]
            h=float(torch.autograd.grad(g.flatten()[index],p)[0].flatten()[index]);row={'id':f'{ln}:{int(index)}','layer':ln,'w':w,'Hii':h,'g':float(g.flatten()[index].detach()),'actions':{}}
            for action in ['P','q2','q3','q4','q6','q8']:
                new=0. if action=='P' else float(quant[int(action[1:])].flatten()[index])
                with torch.no_grad():p.flatten()[index]=new
                dc=ce(cal)-bc;dt=ce(test)-bt;raw[f'{i}_{action}_cal']=dc;raw[f'{i}_{action}_test']=dt
                row['actions'][action]={'cal_delta':float(dc.mean()),'test_delta':float(dt.mean()),'delta':new-w}
                with torch.no_grad():p.copy_(saved)
            rows.append(row)
    summary=[]
    for ln in ['all']+m.layer_names:
        ids=[i for i,r in enumerate(rows) if ln=='all' or r['layer']==ln]
        for b in [2,3,4,6,8]:
            p=np.stack([raw[f'{i}_P_test'] for i in ids]);q=np.stack([raw[f'{i}_q{b}_test'] for i in ids]);h=[rows[i]['Hii'] for i in ids]
            pc=[rows[i]['actions']['P']['cal_delta'] for i in ids];qc=[rows[i]['actions'][f'q{b}']['cal_delta'] for i in ids]
            summary.append({'layer':ln,'bits':b,'cal':stats(pc,qc),'test':stats(p.mean(1),q.mean(1)),
                            'partial_cal_Hii':partial_rank(pc,qc,h),**paired_bootstrap(p,q,seed+1401+b,200)})
    dump(dest,{'dataset':dataset,'arch':arch,'seed':seed,'coordinate_seed':10017,'precision':'CPU float64 for model, quantizer and CE','rows':rows,'summary':summary,
               'note':'Exactly the same32 coordinate indices across all20 checkpoints. Five model seeds; coordinate sample is fixed. 8 coordinates/layer remain a limited sample.','seconds':time.time()-start})
    np.savez_compressed(R/f'fixed_samples_{dataset}_{arch}_{seed}.npz',**raw);print('FIXED COMPLETE',dataset,arch,seed,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    for ds in ['mnist','fashion']:
        for ar in ['plain','residual']:
            for seed in range(5):main(ds,ar,seed)

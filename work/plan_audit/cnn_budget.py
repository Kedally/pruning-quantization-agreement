"""3/4-bit equal storage caps; native loss-Hessian trace and action loss controls."""
from pathlib import Path
import sys, time, itertools
R=Path(__file__).parent;REV=R.parent/'revision';sys.path.insert(0,str(REV))
import numpy as np
import torch
import torch.nn.functional as F
from common import load_model,get_data
from budget import PackedFormat,quantize_weight,apply_config,predict_metrics,pack_codes,unpack_codes,LAYERS
from metrics import dump
BITS=[2,3,4,6,8]

def check_packing():
    rng=np.random.default_rng(733);nchecks=0
    for b in range(2,9):
        for n in [0,1,2,3,7,9,127,512,5178]:
            qmax=2**(b-1)-1;a=rng.integers(-qmax,qmax+1,n,dtype=np.int16);p=pack_codes(a,b)
            assert len(p)==(n*b+7)//8;assert np.array_equal(unpack_codes(p,n,b),a);nchecks+=1
            if b in [2,4,8]:
                u=(a+qmax).astype(np.uint8);per=8//b;old=np.zeros((n+per-1)//per,dtype=np.uint8)
                for offset in range(per):old[:len(u[offset::per])]|=u[offset::per]<<(offset*b)
                assert p==old.tobytes()
    return nchecks

def main(dataset,arch,seed):
    dest=R/f'budget_{dataset}_{arch}_{seed}.json'
    if dest.exists():return
    started=time.time();m=load_model(dataset,arch,seed);data=get_data(dataset);cal=tuple(x[:512] for x in data['cal']);cx,cy=(v.cuda() for v in cal)
    base={k:v.detach().clone() for k,v in m.state_dict().items()};packing=PackedFormat(m,f'audit_{dataset}_{arch}_{seed}')
    basecal,_,_=predict_metrics(m,cal);basetest,base_loss,_=predict_metrics(m,data['test']);raw={'FP_loss':base_loss}
    rng=torch.Generator(device='cuda').manual_seed(91000+seed);curvature={};score={};quantized={}
    for ln in LAYERS:
        w=getattr(m,ln).weight;n=w.numel();diag=torch.zeros_like(w);draws=[]
        # Fixed 64 Rademacher probes. Variance is exposed; this is not an exact diagonal.
        for j in range(64):
            loss=F.cross_entropy(m(cx),cy);g=torch.autograd.grad(loss,w,create_graph=True)[0]
            z=torch.randint(0,2,w.shape,generator=rng,device='cuda',dtype=torch.int64).to(w.dtype)*2-1
            hz=torch.autograd.grad((g*z).sum(),w)[0];sample=z*hz;diag.add_(sample/64);draws.append(float(sample.sum()))
        trace=float(np.mean(draws));sd=float(np.std(draws,ddof=1)/8)
        ids=torch.argsort(w.detach().abs().flatten(),stable=True)[:n//5]
        pos=diag.clamp_min(0)
        score[ln]={'magnitude':float(w.detach().square().sum()),'OBD_positive_diagonal_20pct':float(.5*(pos.flatten()[ids]*w.detach().flatten()[ids]**2).sum()),
                   'HAWQ_trace_average':trace/n}
        curvature[ln]={'trace_estimate':trace,'trace_standard_error':sd,'trace_probes':draws,'negative_estimated_diagonal_fraction':float((diag<0).float().mean()),'n':n}
        np.savez_compressed(R/f'hessian_diagonal_{dataset}_{arch}_{seed}_{ln}.npz',estimate=diag.cpu().numpy())
        quantized[ln]={b:quantize_weight(w,b) for b in BITS}
        with torch.no_grad():w.flatten()[ids]=0
        met,_,_=predict_metrics(m,cal);score[ln]['P20_actual']=met['loss']-basecal['loss'];score[ln]['P20_count']=len(ids)
        m.load_state_dict(base)
        for b in BITS:
            with torch.no_grad():w.copy_(quantized[ln][b][0])
            met,_,_=predict_metrics(m,cal);e=(quantized[ln][b][0]-base[ln+'.weight']).double()
            score[ln][str(b)]={'isolated_Q':met['loss']-basecal['loss'],'trace_error':.5*trace/n*float(e.square().sum()),
                              'SQNR_inverse':float(e.square().sum()/base[ln+'.weight'].double().square().sum())}
            m.load_state_dict(base)
    allocations=[]
    for cfg in itertools.product(BITS,repeat=4):
        apply_config(m,quantized,cfg);met,_,_=predict_metrics(m,cal)
        row={'bits':list(cfg),'bytes':packing.cost(cfg)['total'],'cal_loss':met['loss']}
        row['isolated_Q']=sum(score[l][str(b)]['isolated_Q'] for l,b in zip(LAYERS,cfg))
        row['HAWQ_trace']=sum(score[l][str(b)]['trace_error'] for l,b in zip(LAYERS,cfg))
        for name in ['magnitude','OBD_positive_diagonal_20pct','P20_actual']:
            row[name]=sum(max(0,score[l][name])*2.**(-2*b) for l,b in zip(LAYERS,cfg))
        allocations.append(row)
    methods=['cal_loss','isolated_Q','HAWQ_trace','magnitude','OBD_positive_diagonal_20pct','P20_actual'];selected=[];cache={};packetdir=R/'packets';packetdir.mkdir(exist_ok=True)
    for avg in [3,4]:
        cap=packing.cost([avg]*4)['total'];feasible=[r for r in allocations if r['bytes']<=cap]
        choices={method:min(feasible,key=lambda r:(r[method],r['bytes'],r['bits'])) for method in methods}
        choices['uniform']=next(r for r in allocations if r['bits']==[avg]*4)
        for method,row in choices.items():
            cfg=tuple(row['bits']);apply_config(m,quantized,cfg)
            if cfg not in cache:
                met,loss,correct=predict_metrics(m,data['test']);cache[cfg]=met
                name='bits_'+'_'.join(map(str,cfg));raw[name+'_loss']=loss;raw[name+'_correct']=correct
            path=packetdir/f'{dataset}_{arch}_{seed}_{avg}_{method}.pqc';packing.write(path,cfg,quantized);decoded=packing.decode(path,m)
            with torch.no_grad():err=float((m(cx[:64])-decoded(cx[:64])).abs().max())
            assert err==0;del decoded
            selected.append({'cap_average_bits':avg,'cap_bytes':cap,'method':method,**row,'test':cache[cfg],
                             'packet':str(path.relative_to(R)),'decode_max_abs_logit_difference':err})
    result={'dataset':dataset,'arch':arch,'seed':seed,'cal_n':512,'baseline_cal':basecal,'baseline_test':basetest,'curvature':curvature,'scores':score,
            'allocations':allocations,'selected':selected,'bit_options':BITS,'packing_roundtrip_checks':check_packing(),'seconds':time.time()-started,
            'protocol':{'trace':'64 fixed Rademacher HVPs per layer of actual end-to-end calibration CE; report MC SE; negative values retained',
                        'HAWQ_label':'HAWQ-V2 trace-error sensitivity objective only, exact finite weight-only allocation. Not full published HAWQ pipeline (no activation search or QAT here).',
                        'OBD':'diagonal estimated by the same 64 probes; negative estimates clipped only for the explicitly named positive-diagonal allocation proxy',
                        'P20':'lowest-magnitude floor(0.2*n) weights of one layer zeroed, other parameters fixed',
                        'cost':'actual packet bytes including header, FP32 scales and biases. Common upper bound, not necessarily identical consumed bytes.',
                        'selection':'all625 configurations scored on calibration only; test data evaluated only after selection'}}
    dump(dest,result);np.savez_compressed(R/f'budget_samples_{dataset}_{arch}_{seed}.npz',**raw)
    print('BUDGET COMPLETE',dataset,arch,seed,round(time.time()-started,1),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.add_argument('--dataset',default='mnist');p.add_argument('--arch',default='plain');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    if a.all:
        for d in ['mnist','fashion']:
            for ar in ['plain','residual']:
                for s in range(5):main(d,ar,s)
    else:main(a.dataset,a.arch,a.seed)

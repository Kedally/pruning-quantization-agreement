"""Fixed quantizer ablations and matched 200-step recovery; test never calibrates.
Quantized inference uses dequantized FP kernels, not an integer latency claim.
"""
import argparse,copy,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.func import functional_call
from common import get_data,load_model
from budget import predict_metrics
ROOT=Path(__file__).parent
LAYERS=['conv1','conv2','conv3','fc']
torch.set_num_threads(2)

def thresholds(model,x):
    samples={};hs=[]
    for name in LAYERS:
        hs.append(getattr(model,name).register_forward_pre_hook(lambda m,a,n=name:samples.__setitem__(n,a[0].detach().clone())))
    with torch.no_grad():model(x)
    for h in hs:h.remove()
    result={}
    for name,a in samples.items():
        flat=a.flatten();p=torch.quantile(flat,.999);mx=flat.max()
        result[name]={'max':float(mx),'p999':float(p),'max_over_p999':float(mx/p.clamp_min(1e-12)),
                      'clipped_fraction':float((flat>p).float().mean()),'minimum':float(flat.min())}
    return result

def wscales(model,mode):
    result={}
    for name in LAYERS:
        w=getattr(model,name).weight.detach();flat=w.reshape(w.shape[0],-1).abs()
        if mode=='tensor':threshold=w.abs().max()
        elif mode=='channel':threshold=flat.max(1).values.reshape([-1]+[1]*(w.ndim-1))
        elif mode=='clip99':threshold=torch.quantile(flat,.99,dim=1).reshape([-1]+[1]*(w.ndim-1))
        result[name]=threshold.clamp_min(1e-12)/7
    return result

def qw(w,s,ste=False):
    a=(w/s).clamp(-7,7)
    return (a+(a.round()-a).detach())*s if ste else a.round()*s

def activation_hooks(model,stats,bits,clip,ste=False,errors=None):
    hooks=[]
    if bits==32:return hooks
    for name in LAYERS:
        scale=max(stats[name][clip],1e-12)/(2**bits-1)
        def hook(m,args,n=name,s=scale):
            a=args[0];u=(a/s).clamp(0,2**bits-1)
            out=(u+(u.round()-u).detach())*s if ste else u.round()*s
            if errors is not None:
                e=(out-a).detach();errors[n]={'mean_error':float(e.mean()),'mse':float((e*e).mean()),'variance':float(e.var(unbiased=False))}
            return (out,)
        hooks.append(getattr(model,name).register_forward_pre_hook(hook))
    return hooks

def quant_model(model,scales):
    result=copy.deepcopy(model)
    with torch.no_grad():
        for name in LAYERS:
            w=getattr(result,name).weight;w.copy_(qw(w,scales[name]))
    return result.eval()

def run(dataset,arch,seed):
    target=ROOT/f'robustness_{dataset}_{arch}_{seed}.json'
    if target.exists():return
    begin=time.time();data=get_data(dataset);base=load_model(dataset,arch,seed,folded=True)
    cal=tuple(a[:512].cuda() for a in data['cal']);stats=thresholds(base,cal[0])
    baseline,bloss,bcor=predict_metrics(base,data['test'])
    arrays={'baseline_loss':bloss,'baseline_correct':bcor};rows=[]
    configs=[('tensor',32,'max'),('channel',32,'max'),('clip99',32,'max'),
             ('channel',8,'max'),('channel',4,'max'),('channel',4,'p999')]
    def record(m,label,abits,clip):
        err={};hs=activation_hooks(m,stats,abits,clip,errors=err)
        with torch.no_grad():m(cal[0])
        calibration_errors=copy.deepcopy(err)
        # Stop collecting test error statistics; thresholds remain calibration-only.
        for h in hs:h.remove()
        hs=activation_hooks(m,stats,abits,clip)
        met,loss,cor=predict_metrics(m,data['test'])
        for h in hs:h.remove()
        arrays[label+'_loss']=loss;arrays[label+'_correct']=cor
        rows.append({'label':label,'test':met,'delta_ce':met['loss']-baseline['loss'],
                     'accuracy_change_pp':100*(met['acc']-baseline['acc']),'activation_error_cal':calibration_errors})
    for wm,ab,cl in configs:
        model=quant_model(base,wscales(base,wm));record(model,f'{wm}_A{ab}_{cl}',ab,cl);del model
    scales=wscales(base,'channel')
    # Sequential per-output bias correction; same calibration inputs, no labels.
    corrected=quant_model(base,scales)
    for name in LAYERS:
        teacher=[];student=[]
        ht=getattr(base,name).register_forward_hook(lambda m,a,o:teacher.append(o.detach()))
        hs0=getattr(corrected,name).register_forward_hook(lambda m,a,o:student.append(o.detach()))
        hs=activation_hooks(corrected,stats,4,'p999')
        with torch.no_grad():
            base(cal[0]);corrected(cal[0]);d=teacher[0]-student[0]
            axes=(0,2,3) if d.ndim==4 else (0,)
            getattr(corrected,name).bias.add_(d.mean(axes))
        ht.remove();hs0.remove()
        for h in hs:h.remove()
    record(corrected,'bias_correction',4,'p999');del corrected
    # Fixed 200 minibatches, identical order and Adam settings for both arms.
    xtr,ytr=data['train'];gen=torch.Generator().manual_seed(500+seed)
    indices=torch.randperm(len(ytr),generator=gen)[:200*128].reshape(200,128)
    for arm in ['float_finetune_requant','qat_ste']:
        model=copy.deepcopy(base).eval();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
        hs=activation_hooks(model,stats,4,'p999',ste=True) if arm=='qat_ste' else []
        firstloss=None;lastloss=None
        for ix in indices:
            x=xtr[ix].cuda();y=ytr[ix].cuda();opt.zero_grad(set_to_none=True)
            if arm=='qat_ste':
                pd=dict(model.named_parameters())
                pd={k:qw(v,scales[k.split('.')[0]],True) if k.endswith('.weight') else v for k,v in pd.items()}
                logits=functional_call(model,pd,(x,))
            else:logits=model(x)
            loss=F.cross_entropy(logits,y);loss.backward();opt.step()
            if firstloss is None:firstloss=float(loss.detach())
            lastloss=float(loss.detach())
        for h in hs:h.remove()
        qm=quant_model(model,scales);record(qm,arm,4,'p999')
        rows[-1].update({'steps':200,'batch_size':128,'lr':1e-4,'first_train_ce':firstloss,'last_train_ce':lastloss})
        del model,qm,opt
    rng=np.random.default_rng(801+seed);paired=[]
    ref='channel_A4_p999'
    for arm in ['bias_correction','float_finetune_requant','qat_ste']:
        dl=arrays[arm+'_loss']-arrays[ref+'_loss'];da=100*(arrays[arm+'_correct'].astype(float)-arrays[ref+'_correct'])
        sl=[];sa=[]
        for _ in range(500):
            idx=rng.integers(len(dl),size=len(dl));sl.append(dl[idx].mean());sa.append(da[idx].mean())
        paired.append({'arm':arm,'vs':ref,'mean_ce_difference':float(dl.mean()),'mean_acc_difference_pp':float(da.mean()),
                       'example_bootstrap_ce_ci95':np.quantile(sl,[.025,.975]).tolist(),
                       'example_bootstrap_acc_ci95_pp':np.quantile(sa,[.025,.975]).tolist()})
    # Prespecified covariate shift: darker images, no test-based range fitting.
    shifted_test=(data['test'][0]*.6,data['test'][1]); shifted_stats=thresholds(base,cal[0]*.6)
    shiftbase,_,_=predict_metrics(base,shifted_test);shift=[]
    for label,st in [('source_calibration',stats),('shifted_calibration',shifted_stats)]:
        m=quant_model(base,scales);hs=activation_hooks(m,st,4,'p999')
        met,_,_=predict_metrics(m,shifted_test)
        for h in hs:h.remove()
        shift.append({'label':label,'test':met,'delta_ce_vs_shifted_FP':met['loss']-shiftbase['loss']})
    result={'dataset':dataset,'arch':arch,'seed':seed,'baseline':baseline,'activation_stats_cal':stats,'rows':rows,'paired':paired,
            'shift':{'transformation':'input multiplied by 0.6, both calibration and heldout test; labels unchanged','FP_baseline':shiftbase,'rows':shift},
            'protocol':{'calibration_n':512,'test_n':10000,'bits':4,'recovery_steps':200,'batch':128,
                        'recovery':'latent FP checkpoint, identical initial deployed W4A4; fixed weight/activation scales, BN folded; Adam1e-4; identical training batches',
                        'bias_correction':'sequential calibration mean output error per layer; no labels; not OBS',
                        'execution':'fake quantization using FP kernels; no integer speedup claim'},'seconds':time.time()-begin}
    target.write_text(json.dumps(result,indent=2),encoding='utf8')
    np.savez_compressed(ROOT/f'robustness_samples_{dataset}_{arch}_{seed}.npz',**arrays)
    print('robustness done',dataset,arch,seed,round(time.time()-begin,1),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.add_argument('--dataset');p.add_argument('--arch');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.all:
        for d in ['mnist','fashion']:
            for ar in ['plain','residual']:
                for s in range(5):run(d,ar,s)
    else:run(a.dataset,a.arch,a.seed)

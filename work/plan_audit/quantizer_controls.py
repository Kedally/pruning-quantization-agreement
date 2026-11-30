"""Real-model controls beyond symmetric RTN, with explicit objective boundaries.

One layer (folded conv2), fixed FP input calibration, no fine-tuning. Sequential
OBS compensation is for the damped linear reconstruction objective. This is not
a full GPTQ/AWQ implementation or a claim of integer-kernel execution.
"""
from pathlib import Path
import sys,time
R=Path(__file__).parent;REV=R.parent/'revision';sys.path.insert(0,str(REV))
import numpy as np
import torch
import torch.nn.functional as F
from common import load_model,get_data
from budget import predict_metrics
from metrics import stats,dump
torch.set_num_threads(2)

def rtn(w,b=4):
    q=2**(b-1)-1;s=w.abs().max().clamp_min(1e-20)/q
    return (w/s).round().clamp(-q,q)*s

def lloyd(w):
    flat=w.flatten();cent=torch.quantile(flat,torch.linspace(0,1,16,dtype=w.dtype))
    for _ in range(40):
        idx=(flat[:,None]-cent[None,:]).abs().argmin(1);new=cent.clone()
        for j in range(16):
            if (idx==j).any():new[j]=flat[idx==j].mean()
        if torch.equal(new,cent):break
        cent=new
    return cent[(flat[:,None]-cent[None,:]).abs().argmin(1)].reshape(w.shape),cent

def sequential_obs(w,H):
    hi=torch.linalg.inv(H);v=w.clone();qmax=7;s=w.abs().max()/qmax
    for j in range(w.shape[1]):
        target=(v[:,j]/s).round().clamp(-qmax,qmax)*s
        error=(v[:,j]-target)/hi[j,j]
        v[:,j:]-=error[:,None]*hi[j,j:][None,:];v[:,j]=target
        if j+1<w.shape[1]:hi[j+1:,j+1:]-=hi[j+1:,j,None]*hi[None,j,j+1:]/hi[j,j]
    return v

def main(dataset,arch,seed):
    dest=R/f'quantizer_{dataset}_{arch}_{seed}.json'
    if dest.exists():return
    start=time.time();m=load_model(dataset,arch,seed).cpu();data=get_data(dataset);cal=tuple(x[:256] for x in data['cal']);test=tuple(x[:512] for x in data['test'])
    seen=[]
    hook=m.conv2.register_forward_pre_hook(lambda mod,args:seen.append(args[0].detach().clone()))
    basec,bc,_=predict_metrics(m,cal);hook.remove();baset,bt,_=predict_metrics(m,test)
    x=seen[0];X=F.unfold(x,kernel_size=3,padding=1).transpose(1,2).reshape(-1,72).double();H=X.T@X/len(X)
    damp=.01*float(torch.diag(H).mean());Hd=H+torch.eye(72,dtype=H.dtype)*damp
    original=m.conv2.weight.detach().clone();w=original.reshape(8,72).double()
    options={'RTN4_tensor':rtn(w),'RTN4_per_output':torch.stack([rtn(a) for a in w]),'OBS4_fixed_column_order':sequential_obs(w,Hd)}
    options['nonuniform16_Lloyd'],centroids=lloyd(w)
    meanabs=X.abs().mean(0).clamp_min(1e-8);scales=[]
    for alpha in np.linspace(0,1,11):
        s=meanabs**float(alpha);s/=torch.sqrt(s.min()*s.max());qw=rtn(w*s[None,:])/s[None,:];d=qw-w
        rec=float(.5*((d@H)*d).sum());scales.append((rec,float(alpha),qw))
    best=min(scales,key=lambda x:(x[0],x[1]));options['activation_scaling_grid_search']=best[2]
    rows=[];raw={'baseline_cal':bc,'baseline_test':bt}
    for name,v in options.items():
        with torch.no_grad():m.conv2.weight.copy_(v.float().reshape_as(original))
        mc,cc,_=predict_metrics(m,cal);mt,tt,_=predict_metrics(m,test);d=v-w
        rows.append({'method':name,'cal_delta_CE':mc['loss']-basec['loss'],'test_delta_CE':mt['loss']-baset['loss'],
                     'test_accuracy':mt['acc'],'exact_local_reconstruction':float(.5*((d@H)*d).sum()),
                     'damped_local_reconstruction':float(.5*((d@Hd)*d).sum()),'weight_MSE':float(d.square().mean())})
        raw[name+'_cal']=cc-bc;raw[name+'_test']=tt-bt
    with torch.no_grad():m.conv2.weight.copy_(original)
    # Full off-diagonal reconstruction curvature and constrained optimum identity.
    # Same32 fixed coordinates, varying output row. Full loss changes measured.
    hi=torch.linalg.inv(Hd);rng=np.random.default_rng(seed+811);indices=rng.choice(w.numel(),32,replace=False);scalar=[]
    for flat in indices:
        out,inp=divmod(int(flat),72);pr=-float(w[out,inp]);qr=float(rtn(w)[out,inp]-w[out,inp]);rr={'flat_index':int(flat),'actions':{}}
        for a,delta in [('P',pr),('Q4',qr)]:
            for recovery in [False,True]:
                d=torch.zeros_like(w)
                if recovery:d[out]=delta*hi[:,inp]/hi[inp,inp]
                else:d[out,inp]=delta
                with torch.no_grad():m.conv2.weight.copy_((w+d).float().reshape_as(original))
                mc,cc,_=predict_metrics(m,cal);name=a+('_OBS' if recovery else '_fixed')
                exact=float(.5*((d@Hd)*d).sum());formula=delta*delta/(2*float(hi[inp,inp])) if recovery else .5*float(Hd[inp,inp])*delta*delta
                assert abs(exact-formula)<1e-8
                rr['actions'][name]={'cal_delta_CE':mc['loss']-basec['loss'],'damped_reconstruction':exact,'constrained_formula':formula}
        scalar.append(rr)
    with torch.no_grad():m.conv2.weight.copy_(original)
    fixed=stats([r['actions']['P_fixed']['cal_delta_CE'] for r in scalar],[r['actions']['Q4_fixed']['cal_delta_CE'] for r in scalar])
    recovered=stats([r['actions']['P_OBS']['cal_delta_CE'] for r in scalar],[r['actions']['Q4_OBS']['cal_delta_CE'] for r in scalar])
    result={'dataset':dataset,'arch':arch,'seed':seed,'rows':rows,'scalar_compensation':scalar,'fixed_rank':fixed,'compensated_rank':recovered,
            'damping':damp,'H_reconstruction_shape':[72,72],'off_diagonal_energy_fraction':float((H-torch.diag(torch.diag(H))).square().sum()/H.square().sum()),
            'scaling_alpha':best[1],'scaling_cal_reconstruction_candidates':[{'alpha':a,'error':e} for e,a,v in scales],
            'nonuniform_centroids':centroids.tolist(),'cal_n':256,'test_n':512,'seconds':time.time()-start,
            'scope':'Single real conv2 layer, no matched storage/runtime claim for different scale/codebook metadata; activation scaling is AWQ-inspired local search, not full AWQ. OBS objective uses full damped reconstruction covariance, distinct from loss Hessian.'}
    dump(dest,result);np.savez_compressed(R/f'quantizer_samples_{dataset}_{arch}_{seed}.npz',**raw)
    print('QUANTIZER COMPLETE',dataset,arch,seed,round(time.time()-start,1),flush=True)

if __name__=='__main__':
    for ds in ['mnist','fashion']:
        for ar in ['plain','residual']:
            for s in range(5):main(ds,ar,s)

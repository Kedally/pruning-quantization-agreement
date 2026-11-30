"""Expanded bit sweep, actual scalar Hessians, normalization and gauge controls."""
from pathlib import Path
import sys,json,time,copy
R=Path(__file__).parent; REV=R.parent/'revision';sys.path.insert(0,str(REV))
import numpy as np
import torch
import torch.nn.functional as F
from common import get_data,load_model
from importance import losses,quant,candidates
from metrics import stats,partial_rank,paired_bootstrap,dump,rank
torch.set_num_threads(2)

def main(dataset,arch,seed):
    dest=R/f'cnn_{dataset}_{arch}_{seed}.json'
    if dest.exists():return
    start=time.time();m=load_model(dataset,arch,seed);data=get_data(dataset)
    cal=tuple(v[:256].cuda() for v in data['cal']);test=tuple(v[:512].cuda() for v in data['test'])
    old=json.loads((REV/'results'/f'importance_{dataset}_{arch}_{seed}.json').read_text());oldarr=np.load(REV/'results'/f'importance_samples_{dataset}_{arch}_{seed}.npz')
    named=dict(m.named_parameters());saved={k:v.detach().clone() for k,v in named.items()};basec=losses(m,cal);baset=losses(m,test)
    groups=candidates(m,seed)[:32];arrays={};rows=[]
    for i,grp in enumerate(groups):
        k=next(iter(grp['masks']));mask=grp['masks'][k];ix=int(torch.where(mask.flatten())[0][0]);w=float(saved[k].flatten()[ix])
        loss=F.cross_entropy(m(cal[0]),cal[1]);g=torch.autograd.grad(loss,named[k],create_graph=True)[0];gv=g.flatten()[ix]
        h=torch.autograd.grad(gv,named[k])[0].flatten()[ix]
        row={'id':grp['id'],'layer':grp['layer'],'w':w,'g':float(gv.detach()),'Hii':float(h.detach()),'OBD':float(.5*h.detach()*w*w),'bits':{}}
        for action in ['prune','q2','q3','q4','q6','q8']:
            if action in ['q3','q6']:
                b=int(action[1:]);new=quant(saved[k],b)
                with torch.no_grad():named[k][mask]=new[mask]
                dc=losses(m,cal)-basec;dt=losses(m,test)-baset
                with torch.no_grad():named[k].copy_(saved[k])
            else:dc=oldarr[f'{i}_{action}_cal'];dt=oldarr[f'{i}_{action}_test']
            arrays[f'{i}_{action}_cal']=dc;arrays[f'{i}_{action}_test']=dt
            if action=='prune':row['P']=float(dc.mean());row['P_test']=float(dt.mean());continue
            b=int(action[1:]);s=float(saved[k].abs().max())/(2**(b-1)-1);e=float((quant(saved[k],b)-saved[k]).flatten()[ix])
            row['bits'][str(b)]={'Q':float(dc.mean()),'Q_test':float(dt.mean()),'e':e,'deadzone':bool(abs(w)<s/2),
                                'second_order':.5*row['Hii']*e*e,'first_plus_second':row['g']*e+.5*row['Hii']*e*e}
        rows.append(row)
    summaries=[]
    for layer in ['all']+m.layer_names:
        ids=[i for i,r in enumerate(rows) if layer=='all' or r['layer']==layer];rs=[rows[i] for i in ids]
        p=np.array([r['P'] for r in rs]);h=np.array([r['Hii'] for r in rs]);w=np.array([r['w'] for r in rs])
        for b in [2,3,4,6,8]:
            q=np.array([r['bits'][str(b)]['Q'] for r in rs]);po=np.array([r['OBD'] for r in rs]);qo=.5*h*np.array([r['bits'][str(b)]['e']**2 for r in rs])
            pa=np.stack([arrays[f'{i}_prune_test'] for i in ids]);qa=np.stack([arrays[f'{i}_q{b}_test'] for i in ids])
            r={'layer':layer,'bits':b,'actual':stats(p,q),'OBD_predicted':stats(po,qo),'H_identity':stats(w*w,np.array([r['bits'][str(b)]['e']**2 for r in rs])),
               'partial_actual_controlling_Hii':partial_rank(p,q,h),'deadzone_fraction':float(np.mean([r['bits'][str(b)]['deadzone'] for r in rs])),
               'negative_Hii':int(np.sum(h<0)),**paired_bootstrap(pa,qa,seed=330+b+seed,reps=200)}
            if layer=='all':
                pn=p.copy();qn=q.copy();pq=p.copy();qq=q.copy();energy=w*w
                for ln in m.layer_names:
                    jj=[j for j,z in enumerate(rs) if z['layer']==ln]
                    pn[jj]/=max(np.mean(abs(p[jj])),1e-30);qn[jj]/=max(np.mean(abs(q[jj])),1e-30)
                    pq[jj]=rank(p[jj])/len(jj);qq[jj]=rank(q[jj])/len(jj)
                r['both_layer_mean_abs_normalized']=stats(pn,qn);r['both_layer_quantile_normalized']=stats(pq,qq)
                r['relative_damage_normalized_by_weight_energy']=stats(p/np.maximum(energy,1e-30),q/np.maximum(energy,1e-30))
                r['note']='Relative true CE is not SQNR; actual SQNR uses unweighted reconstruction error, computed separately.'
                r['magnitude_vs_relative_rounding_MSE']=stats(energy,np.array([z['bits'][str(b)]['e']**2 for z in rs])/np.maximum(energy,1e-30))
            summaries.append(r)
    retro=[]
    for kind in ['weight','channel','layer','nested2','nested4','nested8']:
        ids=[i for i,r in enumerate(old['rows']) if r['kind']==kind]
        for action in ['relative','q2','q4','q8']:
            p=np.stack([oldarr[f'{i}_prune_test'] for i in ids]);q=np.stack([oldarr[f'{i}_{action}_test'] for i in ids])
            retro.append({'kind':kind,'action':action,**stats(p.mean(1),q.mean(1)),**paired_bootstrap(p,q,seed+99,200)})
    # ReLU internal pair: (conv2 weight,bias)*alpha, conv3 weight/alpha.
    # Residual addition is downstream, so this does not rescale the identity path.
    gauge=[]
    with torch.no_grad():base_logits=m(cal[0]).detach().clone()
    original_mag=np.array([r['w']**2 for r in rows]);original_obd=np.array([r['OBD'] for r in rows])
    for alpha in [.125,1.,8.]:
        with torch.no_grad():
            for k in named:named[k].copy_(saved[k])
            m.conv2.weight.mul_(alpha);m.conv2.bias.mul_(alpha);m.conv3.weight.div_(alpha)
            logerr=float((m(cal[0])-base_logits).abs().max())
        # Independent autograd verification for 8 preselected coordinates, not
        # merely substituting the claimed analytic transformation.
        checks=[];newmag=[]
        for i,r in enumerate(rows):
            key=r['layer']+'.weight';ix=int(r['id'].split(':')[1]);ww=float(named[key].flatten()[ix].detach());newmag.append(ww*ww)
            if i not in [0,1,8,9,16,17,24,25]:continue
            g=torch.autograd.grad(F.cross_entropy(m(cal[0]),cal[1]),named[key],create_graph=True)[0]
            hh=float(torch.autograd.grad(g.flatten()[ix],named[key])[0].flatten()[ix])
            checks.append({'id':r['id'],'OBD_original':r['OBD'],'OBD_rescaled':.5*hh*ww*ww,'Hii_rescaled':hh})
        # Complete W4 intervention: grid recomputed homogeneously, biases FP.
        with torch.no_grad():
            for ln in m.layer_names:getattr(m,ln).weight.copy_(quant(getattr(m,ln).weight,4))
            qloss=losses(m,cal)
        gauge.append({'alpha':alpha,'FP_logit_max_abs_difference':logerr,'magnitude_rank_vs_original':stats(original_mag,newmag),
                      'OBD_autograd_checks':checks,'W4_cal_delta':float((qloss-basec).mean())})
    with torch.no_grad():
        for k in named:named[k].copy_(saved[k])
    # Tenfold outlier injection, with both literal and function-preserving arms.
    # Any literal arm is evaluated relative to its OWN new FP baseline.
    outliers=[]
    for arm in ['original','literal_x10','compensated_x10']:
        with torch.no_grad():
            for k in named:named[k].copy_(saved[k])
            if arm!='original':m.conv2.weight[seed%8].mul_(10);m.conv2.bias[seed%8].mul_(10)
            if arm=='compensated_x10':m.conv3.weight[:,seed%8].div_(10)
            oc=losses(m,cal);logerr=float((m(cal[0])-base_logits).abs().max())
        os={k:v.detach().clone() for k,v in named.items()};qs={k:quant(v,4) for k,v in os.items()};pp=[];qq=[]
        for ch in range(8):
            for action in ['P','Q']:
                with torch.no_grad():
                    for key,axis in [('conv2.weight',0),('conv2.bias',0),('conv3.weight',1)]:
                        src=torch.zeros_like(os[key]) if action=='P' else qs[key]
                        if axis==0:named[key][ch]=src[ch]
                        else:named[key][:,ch]=src[:,ch]
                val=float((losses(m,cal)-oc).mean());(pp if action=='P' else qq).append(val)
                with torch.no_grad():
                    for k in named:named[k].copy_(os[k])
        outliers.append({'arm':arm,'channel':seed%8,'FP_logit_max_abs_difference':logerr,'baseline_ce':float(oc.mean()),'P':pp,'Q4':qq,**stats(pp,qq)})
    result={'dataset':dataset,'arch':arch,'seed':seed,'rows':rows,'bit_sweep':summaries,'retrospective_tau_b':retro,'ReLU_gauge':gauge,
            'outlier_controls':outliers,'cal_n':256,'test_rank_n':512,'seconds':time.time()-start,
            'scope':'Exact scalar Hessian of calibration CE; no assumption of PSD. Negative curvature retained. Rank sample is 8 coordinates/layer.'}
    dump(dest,result);np.savez_compressed(R/f'cnn_samples_{dataset}_{arch}_{seed}.npz',**arrays)
    print('CNN COMPLETE',dataset,arch,seed,round(time.time()-start,2),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.add_argument('--dataset',default='mnist');p.add_argument('--arch',default='plain');p.add_argument('--seed',type=int,default=0);a=p.parse_args()
    if a.all:
        for ds in ['mnist','fashion']:
            for ar in ['plain','residual']:
                for ss in range(5):main(ds,ar,ss)
    else:main(a.dataset,a.arch,a.seed)

"""Paired item inference. NumPy only; all replicates retain ties explicitly."""
import math
import numpy as np

METRICS=('tau_b','spearman','top20_jaccard')

def ranks(x):
    x=np.asarray(x,float);order=np.argsort(x,axis=1,kind='stable');v=np.take_along_axis(x,order,axis=1)
    n=x.shape[1];i=np.arange(n)[None,:]
    first=np.maximum.accumulate(np.where(np.concatenate([np.ones((len(x),1),bool),v[:,1:]!=v[:,:-1]],1),i,0),axis=1)
    last=np.minimum.accumulate(np.where(np.concatenate([v[:,:-1]!=v[:,1:],np.ones((len(x),1),bool)],1),i,n-1)[:,::-1],axis=1)[:,::-1]
    out=np.empty_like(x);np.put_along_axis(out,order,(first+last)/2,axis=1);return out

def metrics_batch(a,b):
    a=np.atleast_2d(np.asarray(a,float));b=np.atleast_2d(np.asarray(b,float));assert a.shape==b.shape
    n=a.shape[1];i,j=np.triu_indices(n,1)
    da=np.sign(a[:,i]-a[:,j]);db=np.sign(b[:,i]-b[:,j]);den=np.sqrt((da!=0).sum(1)*(db!=0).sum(1))
    tau=np.divide((da*db).sum(1),den,out=np.full(len(a),np.nan),where=den>0)
    ra=ranks(a);rb=ranks(b);ra-=ra.mean(1,keepdims=True);rb-=rb.mean(1,keepdims=True)
    den=np.sqrt((ra*ra).sum(1)*(rb*rb).sum(1));rho=np.divide((ra*rb).sum(1),den,out=np.full(len(a),np.nan),where=den>0)
    k=math.ceil(.2*n);ma=np.zeros(a.shape,bool);mb=ma.copy()
    np.put_along_axis(ma,np.argsort(-a,axis=1,kind='stable')[:,:k],True,1)
    np.put_along_axis(mb,np.argsort(-b,axis=1,kind='stable')[:,:k],True,1)
    overlap=(ma&mb).sum(1);jac=overlap/(2*k-overlap)
    return np.stack([tau,rho,jac],1)

def sampled_metrics(a,b,indices,permutation=False,chunk=64):
    a=np.atleast_2d(a);b=np.atleast_2d(b);result=np.empty((len(a),len(indices),3))
    for d in range(len(a)):
        for i in range(0,len(indices),chunk):
            ix=indices[i:i+chunk]
            aa=np.broadcast_to(a[d],ix.shape) if permutation else a[d,ix]
            result[d,i:i+len(ix)]=metrics_batch(aa,b[d,ix])
    return result

def bootstrap_indices(labels,reps,rng):
    labels=np.asarray(labels);groups=[np.flatnonzero(labels==v) for v in dict.fromkeys(labels.tolist())]
    return np.concatenate([rng.choice(g,(reps,len(g)),replace=True) for g in groups],1)

def finite(x):return float(x) if np.isfinite(x) else None
def ci(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else None

def bh(p):
    p=np.asarray(p,float);assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    order=np.argsort(p,kind='stable');q=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    out=np.empty_like(p);out[order]=np.minimum(1,q);return out

def item_inference(a,b,labels,seed,reps=3000,permutations=10000):
    a=np.asarray(a);b=np.asarray(b);assert a.shape==b.shape and a.ndim==2
    rng=np.random.default_rng(seed);ix=bootstrap_indices(labels,reps,rng)
    point=metrics_batch(a,b);boot=sampled_metrics(a,b,ix);pooled=boot.mean(0);obs=point.mean(0)
    result={'n_items':a.shape[1],'draws':len(a),'bootstrap_replicates':reps,'seed':seed,
            'stratum_sizes':[int(sum(np.asarray(labels)==v)) for v in dict.fromkeys(list(labels))],
            'per_draw':[],'pooled':{}}
    for d in range(len(a)):
        result['per_draw'].append({name:{'estimate':finite(point[d,m]),'ci95':ci(boot[d,:,m]),
            'valid_replicates':int(np.isfinite(boot[d,:,m]).sum())} for m,name in enumerate(METRICS)})
    for m,name in enumerate(METRICS):
        result['pooled'][name]={'estimate':finite(obs[m]),'ci95':ci(pooled[:,m]),'bootstrap_se':finite(np.nanstd(pooled[:,m],ddof=1)),
            'valid_replicates':int(np.isfinite(pooled[:,m]).sum())}
    arrays={'item_bootstrap':boot,'point_by_draw':point}
    if permutations:
        # One shared permutation per replicate preserves dependence between draws.
        perm=np.argsort(rng.random((permutations,a.shape[1])),axis=1)
        null=sampled_metrics(a,b,perm,permutation=True).mean(0);arrays['permutation_null']=null
        result['permutations']=permutations
        for m,name in enumerate(METRICS):
            v=null[:,m];valid=np.isfinite(v);v=v[valid];o=obs[m]
            result['pooled'][name].update({'null_mean':finite(v.mean()),'SE_null':finite(v.std(ddof=1)),
                'null_ci95':ci(v),'permutation_p_two_sided':float((1+sum(abs(v)>=abs(o)))/(1+len(v))),
                'permutation_p_upper':float((1+sum(v>=o))/(1+len(v))),
                'permutation_p_lower':float((1+sum(v<=o))/(1+len(v)))})
        t,r,j=(result['pooled'][m] for m in METRICS);bounds=t['ci95']
        excludes=bounds is not None and (bounds[0]>0 or bounds[1]<0)
        sign=np.sign(obs[0]);same=bool(sign!=0 and sign==np.sign(obs[1]))
        aligned=bool(sign*(obs[2]-j['null_mean'])>0)
        result['flags']={'tau_item_ci_excludes_zero':bool(excludes),'tau_rho_same_sign':same,'jaccard_direction_aligned':aligned,
            'triple_consistency':bool(excludes and same and aligned),
            'abs_tau_ge_2_SE_null':bool(t['SE_null']>0 and abs(obs[0])>=2*t['SE_null']),
            'jaccard_directional_permutation_p':j['permutation_p_upper'] if sign>0 else j['permutation_p_lower'],
            'rho_item_ci_also_excludes_zero':bool(r['ci95'] is not None and (r['ci95'][0]>0 or r['ci95'][1]<0))}
    return result,arrays

def hierarchical(a,b,labels,seed=48101,reps=3000):
    """Rows=models, columns=matched candidates. Independent nested items for CI;
    shared item resamples for covariance-aware model heterogeneity testing."""
    a=np.asarray(a);b=np.asarray(b);s,n=a.shape;rng=np.random.default_rng(seed)
    point=metrics_batch(a,b)
    shared=sampled_metrics(a,b,bootstrap_indices(labels,reps,rng))
    independent=np.stack([sampled_metrics(a[i:i+1],b[i:i+1],bootstrap_indices(labels,reps,rng))[0] for i in range(s)])
    model_draws=rng.integers(s,size=(reps,s));hier=independent[model_draws,np.arange(reps)[:,None],:].mean(1)
    # Center each model at its own bootstrap mean: a common-effect sampling null.
    errors=shared-np.nanmean(shared,axis=1,keepdims=True)
    null_variance=np.nanvar(errors,axis=0,ddof=1)
    result={'models':s,'items_per_model':n,'replicates':reps,'seed':seed,
        'tie_free_iid_tau_null_se_reference':math.sqrt(2*(2*n+5)/(9*n*(n-1))),
        'protocol':'Hierarchical CI resamples model clusters then independent stratified items. Heterogeneity null uses centered shared-item bootstrap errors, preserving covariance from the same item identities across models. Conditional on calibration examples; not a calibration-image bootstrap.',
        'metrics':{}}
    for m,name in enumerate(METRICS):
        v=float(np.var(point[:,m],ddof=1));nv=null_variance[:,m]
        within=np.nanvar(shared[:,:,m],axis=1,ddof=1)
        result['metrics'][name]={'per_seed':point[:,m].tolist(),'mean':finite(point[:,m].mean()),'hierarchical_ci95':ci(hier[:,m]),
            'observed_between_seed_variance':v,'within_seed_item_sampling_variances':within.tolist(),
            'mean_within_seed_sampling_variance':float(within.mean()),
            'expected_between_seed_variance_under_shared_sampling_null':float(nv.mean()),
            'sampling_null_variance_ci95':ci(nv),'estimated_excess_between_seed_variance':max(0.,v-float(nv.mean())),
            'heterogeneity_p':float((1+sum(nv>=v))/(reps+1)),
            'heterogeneity_distinguishable_at_0_05':bool((1+sum(nv>=v))/(reps+1)<.05)}
    return result,{'point':point,'hierarchical_draws':hier,'matched_item_bootstrap':shared,'heterogeneity_null_variance':null_variance}

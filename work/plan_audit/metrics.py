"""Small, dependency-light statistics. No scipy/OpenMP interaction with torch."""
import numpy as np

def rank(a):
    a=np.asarray(a); order=np.argsort(a,kind='stable'); r=np.empty(len(a),float)
    _,starts,counts=np.unique(a[order],return_index=True,return_counts=True)
    for s,c in zip(starts,counts): r[order[s:s+c]]=s+(c-1)/2
    return r

def pearson(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);a=a-a.mean();b=b-b.mean()
    den=np.sqrt(np.sum(a*a)*np.sum(b*b))
    return float(np.sum(a*b)/den) if den>1e-30 else None

def rho(a,b): return pearson(rank(a),rank(b))

def tau(a,b):
    a=np.asarray(a);b=np.asarray(b);i,j=np.triu_indices(len(a),1)
    da=np.sign(a[i]-a[j]);db=np.sign(b[i]-b[j]);den=np.sqrt(np.count_nonzero(da)*np.count_nonzero(db))
    return float(np.sum(da*db)/den) if den else None

def stats(a,b):
    a=np.asarray(a);b=np.asarray(b);pairs=len(a)*(len(a)-1)//2
    def ties(x):
        _,c=np.unique(x,return_counts=True);return int(np.sum(c*(c-1)//2))
    return {'tau_b':tau(a,b),'spearman':rho(a,b),'n':len(a),
            'tied_pairs_a':ties(a),'tied_pairs_b':ties(b),'pairs':pairs}

def partial_rank(a,b,c):
    a=rank(a);b=rank(b);c=rank(c);c=c-c.mean();ss=np.sum(c*c)
    if ss: a=a-c*np.sum(c*(a-a.mean()))/ss;b=b-c*np.sum(c*(b-b.mean()))/ss
    return pearson(a,b)

def paired_bootstrap(a,b,seed=0,reps=300):
    """Rows are candidates; columns are paired examples/sequence blocks."""
    a=np.asarray(a);b=np.asarray(b);rng=np.random.default_rng(seed);vv=[];rr=[]
    for _ in range(reps):
        ix=rng.integers(a.shape[1],size=a.shape[1]);x=a[:,ix].mean(1);y=b[:,ix].mean(1)
        t=tau(x,y);r=rho(x,y)
        if t is not None:vv.append(t)
        if r is not None:rr.append(r)
    return {'tau_b_ci95':np.quantile(vv,[.025,.975]).tolist() if vv else None,
            'spearman_ci95':np.quantile(rr,[.025,.975]).tolist() if rr else None,
            'valid_tau_replicates':len(vv),'replicates':reps,'unit':'paired examples/blocks, conditional on fitted model'}

def dump(path,obj):
    import json
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')

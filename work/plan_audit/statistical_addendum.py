"""Cluster-aware synthetic regression checks and paired text-block uncertainty."""
from pathlib import Path
import json
import numpy as np
from metrics import dump
R=Path(__file__).parent

def synthetic():
    d=json.loads((R/'theory_checks.json').read_text());rows=d['synthetic_rows'];seeds=np.array([r['seed'] for r in rows]);rng=np.random.default_rng(99101)
    x=np.array([[r['deadzone'],r['variance_ratio'],r['scale_variance'],np.log(r['size'])] for r in rows]);x=(x-x.mean(0))/x.std(0);x=np.column_stack([np.ones(len(x)),x]);y=np.array([r['actual']['spearman'] for r in rows]);co=[];groups=np.unique(seeds)
    for _ in range(500):
        sampled=rng.choice(groups,len(groups),replace=True);ix=np.concatenate([np.flatnonzero(seeds==s) for s in sampled]);co.append(np.linalg.lstsq(x[ix],y[ix],rcond=None)[0])
    # Formula calibration regresses the observed log correlation on each prediction;
    # each generator seed is an independent cluster; cells within seed are paired.
    formula=[]
    for field in ['independent_log_prediction','covariance_log_prediction']:
        xx=np.column_stack([np.ones(len(rows)),[r[field] for r in rows]]);yy=np.array([r['highres_log_pearson'] for r in rows]);v=[]
        for _ in range(500):
            ids=rng.choice(groups,len(groups),replace=True);ix=np.concatenate([np.flatnonzero(seeds==s) for s in ids]);v.append(np.linalg.lstsq(xx[ix],yy[ix],rcond=None)[0])
        formula.append({'prediction':field,'intercept_slope':np.linalg.lstsq(xx,yy,rcond=None)[0].tolist(),'cluster_bootstrap_CI95':np.quantile(v,[.025,.975],axis=0).tolist()})
    return {'features':['intercept','deadzone','variance_ratio','scale_variance','log_group_size'],'standardized_coefficients':np.linalg.lstsq(x,y,rcond=None)[0].tolist(),
            'generator_seed_cluster_bootstrap_CI95':np.quantile(co,[.025,.975],axis=0).tolist(),'clusters':20,'bootstrap_reps':500,'formula_calibration':formula,
            'warning':'Post-hoc explanatory analysis, not a public preregistration or causal identification; finite generator family.'}

def text_ci(arr,ref,seed=771):
    rng=np.random.default_rng(seed);n=len(arr);out=[]
    for block in [1,8,32]:
        vv=[]
        for _ in range(1000):
            starts=rng.integers(n,size=(n+block-1)//block);ix=((starts[:,None]+np.arange(block))%n).reshape(-1)[:n]
            delta=(arr-ref)[ix].mean();vv.append(delta)
        out.append({'block_length':block,'paired_NLL_delta':float((arr-ref).mean()),'CI95':np.quantile(vv,[.025,.975]).tolist(),
                    'interpretation':'Circular moving-block bootstrap over ordered test sequences, conditional on the checkpoint and chosen configuration.'})
    return out

def main():
    out={'synthetic_regression':synthetic()}
    if (R/'transformer_checks.json').exists():
        d=json.loads((R/'transformer_checks.json').read_text());a=np.load(R/'transformer_samples.npz');comparisons=[]
        for row in d['bit_decisions']:
            tag='bits_'+'_'.join(map(str,row['bits']));ref='bits_'+'_'.join([str(row['average_bit_cap'])]*24)
            comparisons.append({'kind':'bits','draw':row['calibration_draw'],'method':row['method'],'bit_cap':row['average_bit_cap'],'vs_uniform':text_ci(a[tag],a[ref])})
        for row in d['sparsity_decisions']:
            tag='sparse72_'+'_'.join(map(str,row['removed_quarter_units']));ref='sparse72_'+'_'.join(['2']*72)
            comparisons.append({'kind':'sparsity','draw':row['calibration_draw'],'method':row['method'],'vs_uniform':text_ci(a[tag],a[ref])})
        out['transformer_test_comparisons']=comparisons
    else:out['transformer_test_comparisons']='Pending completed transformer artifact'
    dump(R/'statistical_addendum.json',out);print('STATISTICS COMPLETE',list(out))

if __name__=='__main__':main()

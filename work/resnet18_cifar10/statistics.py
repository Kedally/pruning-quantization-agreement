"""Dependency-light ranks and paired uncertainty; no scipy/Torch runtime conflict."""
import math,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'plan_audit'))
from metrics import stats,rank

def comparison(a,b):
    a=np.asarray(a);b=np.asarray(b);r=stats(a,b);k=max(1,math.ceil(.2*len(a)))
    aa=set(np.argsort(-a,kind='stable')[:k]);bb=set(np.argsort(-b,kind='stable')[:k])
    return {**r,'top20_jaccard':len(aa&bb)/len(aa|bb),'top_k':k,'top_tie_rule':'stable fixed-coordinate order'}

def prediction(actual,predicted):
    a=np.asarray(actual);p=np.asarray(predicted)
    return {**comparison(a,p),'mae':float(np.abs(a-p).mean()),'rmse':float(np.sqrt(np.square(a-p).mean())),
        'mean_absolute_actual_delta':float(np.abs(a).mean()),'max_absolute_error':float(np.abs(a-p).max())}

def within_layer_percentile(values,layers):
    values=np.asarray(values);result=np.empty(len(values))
    for layer in sorted(set(layers)):
        ii=np.flatnonzero(np.asarray(layers)==layer);result[ii]=(rank(values[ii])+.5)/len(ii)
    return result

def paired_ci(delta,reps=1000,seed=9301):
    delta=np.asarray(delta);rng=np.random.default_rng(seed);means=[]
    for _ in range(reps):means.append(float(delta[rng.integers(len(delta),size=len(delta))].mean()))
    return {'delta_test_nll':float(delta.mean()),'ci95':np.quantile(means,[.025,.975]).tolist(),'replicates':reps,
        'unit':'paired held-out images, conditional on fitted model and selected configurations'}

def seed_summary(values,seed=70421):
    values=list(values)
    vals=np.asarray([v for v in values if v is not None],dtype=float)
    assert np.isfinite(vals).all(),'Nonfinite measured statistic'
    interval=None
    if len(vals):
        rng=np.random.default_rng(seed)
        draws=vals[rng.integers(len(vals),size=(2000,len(vals)))].mean(1)
        interval=np.quantile(draws,[.025,.975]).tolist()
    return {'values':values,'mean':float(vals.mean()) if len(vals) else None,
        'sample_sd':float(vals.std(ddof=1)) if len(vals)>1 else None,
        'seed_bootstrap_ci95':interval,'model_seeds':len(values),'defined_model_seeds':len(vals),
        'undefined_model_seeds':len(values)-len(vals),
        'caution':f'Only {len(values)} independent model seeds; seed-bootstrap intervals are exploratory. Undefined correlations are excluded and counted explicitly.'}

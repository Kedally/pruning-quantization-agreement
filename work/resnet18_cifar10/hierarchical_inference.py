import math
import numpy as np
from audit_inference import METRICS,metrics_batch,sampled_metrics,bootstrap_indices,ci,finite

def hierarchical(a,b,labels,seed=48101,reps=3000):
    """Rows=models, columns=matched candidates. Independent nested items for CI;
    shared item resamples for covariance-aware model heterogeneity testing."""
    a=np.asarray(a);b=np.asarray(b);s,n=a.shape;rng=np.random.default_rng(seed)
    point=metrics_batch(a,b)
    shared=sampled_metrics(a,b,bootstrap_indices(labels,reps,rng))
    model_draws=rng.integers(s,size=(reps,s))
    nested=np.empty((reps*s,3))
    for model in range(s):
        positions=np.flatnonzero(model_draws.ravel()==model)
        ix=bootstrap_indices(labels,len(positions),rng)
        nested[positions]=sampled_metrics(a[model:model+1],b[model:model+1],ix)[0]
    hier=nested.reshape(reps,s,3).mean(1)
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
    return result,{'point':point,'resampled_seed_indices':model_draws,'nested_occurrence_metrics':nested.reshape(reps,s,3),'hierarchical_draws':hier,'matched_item_bootstrap':shared,'heterogeneity_null_variance':null_variance}

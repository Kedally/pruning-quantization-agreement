import numpy as np

def p20_validation_check(cal,val,seed,reps=3000):
    cal=np.asarray(cal);val=np.asarray(val);rng=np.random.default_rng(seed)
    boot=np.empty((reps,3))
    for i in range(reps):
        c=cal[rng.integers(len(cal),size=len(cal))].mean();v=val[rng.integers(len(val),size=len(val))].mean()
        boot[i]=[c,v,v-c]
    bounds=np.quantile(boot,[.025,.975],axis=0)
    return {'calibration_mean_delta_ce':float(cal.mean()),'validation_mean_delta_ce':float(val.mean()),
        'validation_minus_calibration':float(val.mean()-cal.mean()),
        'calibration_ci95':bounds[:,0].tolist(),'validation_ci95':bounds[:,1].tolist(),
        'difference_ci95':bounds[:,2].tolist(),'calibration_n':len(cal),'validation_n':len(val),
        'calibration_negative':bool(cal.mean()<0),'validation_negative':bool(val.mean()<0),
        'validation_negative_ci_excludes_zero':bool(bounds[1,1]<0),
        'replicates':reps,'seed':seed,'per_image_calibration_delta':cal.tolist(),'per_image_validation_delta':val.tolist(),
        'scope':'Exploratory independent image bootstrap across the two disjoint sets. These 744 validation images selected the training checkpoint, so they are not an untouched confirmatory set. No validation-based allocation selection.'}

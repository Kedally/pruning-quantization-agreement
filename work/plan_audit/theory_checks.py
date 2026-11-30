"""Falsifiable tests of the supplied plan, including finite-grid counterexamples."""
from pathlib import Path
import numpy as np
from metrics import stats,pearson,rho,tau,dump
R=Path(__file__).parent

def q(w,b):
    s=np.max(np.abs(w),axis=-1,keepdims=True)/(2**(b-1)-1)
    return np.round(w/s)*s

def regression(rows):
    names=['deadzone','variance_ratio','scale_variance']
    x=np.array([[r[k] for k in names] for r in rows]); y=np.array([r['actual']['spearman'] for r in rows]);seeds=np.array([r['seed'] for r in rows])
    # Standardization determined independently inside each training fold.
    def fit_predict(a,b,c):
        mu=a.mean(0);sd=a.std(0);sd[sd==0]=1
        aa=np.column_stack([np.ones(len(a)),(a-mu)/sd]);cc=np.column_stack([np.ones(len(c)),(c-mu)/sd])
        beta=np.linalg.lstsq(aa,b,rcond=None)[0]
        return cc@beta,beta,float(np.linalg.cond(aa))
    result={}
    for tag,cols in [('all',[0,1,2]),('without_deadzone',[1,2]),('without_crest_ratio',[0,2]),('without_scale',[0,1]),('plus_log_group_size',[0,1,2,3])]:
        xx=np.column_stack([x,np.log([r['size'] for r in rows])])[:,cols]
        pred=np.empty_like(y)
        for s in np.unique(seeds):
            tr=seeds!=s;te=~tr;pred[te],_,_=fit_predict(xx[tr],y[tr],xx[te])
        p,b,condition=fit_predict(xx,y,xx)
        result[tag]={'in_sample_R2':float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)),
                     'leave_seed_out_R2':float(1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)),
                     'standardized_coefficients':b.tolist(),'design_condition_number':condition}
    result['features']=names;result['unit']='synthetic setting; repeated settings grouped by generator seed, descriptive prediction only'
    result['hypothesized_signs']=[1,-1,1]
    return result

def main():
    A=np.array([.9,.2,-.2,.15]);B=np.array([.6,.55,-.6,.58]);c1=[]
    for b in [2,3,4,6,8]:
        p=.5*np.array([np.sum(A*A),np.sum(B*B)]);w=np.stack([A,B]);qq=.5*np.sum((q(w,b)-w)**2,1)
        c1.append({'bits':b,'P':p.tolist(),'actual_Q':qq.tolist(),'reversal':bool((p[0]-p[1])*(qq[0]-qq[1])<0)})
    # First-order terms, off-diagonal curvature, recovery: exact counterexamples.
    H=np.array([[1.,.9],[.9,1.]]);wa=np.array([10/11,10/9]);wb=np.array([10/11,-10/9]);groups=[]
    for w in [wa,wb]:
        e=np.round(w)-w;groups.append({'w':w.tolist(),'P':float(.5*w@H@w),'Q':float(.5*e@H@e),'coordinate_error_ratio':(e**2/w**2).tolist()})
    # Stationarity is required for OBD, but zeroing==rounding in the dead zone
    # gives identical complete model actions even when stationarity fails.
    rng=np.random.default_rng(702);w=rng.uniform(-.49,.49,100);g=rng.normal(size=100);h=rng.uniform(.1,3,100)
    delta=-g*w+.5*h*w*w;deadzone_error=float(np.max(np.abs(delta-(g*(np.round(w)-w)+.5*h*(np.round(w)-w)**2))))
    # Wanda identity is only with a diagonal reconstruction Hessian: .5*H=w input second moment convention.
    w=np.array([1.,2.,3.]);x2=np.array([1.,4.,.25]);wand=np.abs(w)*np.sqrt(x2)
    obd_reconstruction=.5*x2*w*w;obd_loss=.5*np.array([100.,.01,.01])*w*w
    # Single-coordinate compensation: min .5*d'Hd with d_i fixed.
    h=np.array([[2.,.8],[.8,1.]]);hinv=np.linalg.inv(h);d=.7;i=0;ds=d*hinv[:,i]/hinv[i,i]
    compensation={'actual':float(.5*ds@h@ds),'formula':float(d*d/(2*hinv[i,i])),'no_recovery':float(.5*h[i,i]*d*d)}
    rows=[]
    for seed in range(20):
        rng=np.random.default_rng(11000+seed)
        for size in [16,64,256]:
            for df in [None,30,8,3]:
                base=rng.normal(size=(128,size)) if df is None else rng.standard_t(df,size=(128,size))/np.sqrt(df/(df-2))
                for hv in [0.,1.]:
                    h=np.ones_like(base) if hv==0 else np.exp(rng.normal(0,hv,base.shape))
                    for scale_sd in [0.,1.]:
                        ls=rng.normal(0,scale_sd,(128,1));w=base*np.exp(ls)
                        p=.5*np.sum(h*w*w,1);k=np.max(np.abs(w),1)/np.sqrt(np.sum(h*w*w,1)/np.sum(h,1))
                        X=np.log(p);Z=np.log(k);vx=np.var(X);vz=np.var(Z);cov=float(np.mean((X-X.mean())*(Z-Z.mean())))
                        ratio=float(vz/vx);simple=1/np.sqrt(1+4*ratio)
                        exact=(vx+2*cov)/np.sqrt(vx*(vx+4*vz+4*cov))
                        for b in [2,3,4,6,8]:
                            qw=q(w,b);e=qw-w;s=np.max(abs(w),1)/(2**(b-1)-1);qh=np.sum(h,1)*s*s/24;qa=.5*np.sum(h*e*e,1)
                            rows.append({'seed':seed,'size':size,'df':df,'curvature_log_sd':hv,'group_log_scale_sd':scale_sd,'bits':b,
                              'deadzone':float(np.mean(abs(w)<s[:,None]/2)),'variance_ratio':ratio,'scale_variance':float(np.var(ls)),
                              'cov_logP_logk':cov,'corr_logP_logk':pearson(X,Z),'actual':stats(p,qa),
                              'log_actual_pearson':pearson(X,np.log(qa)),
                              'highres_log_pearson':pearson(X,np.log(qh)),'independent_log_prediction':float(simple),
                              'covariance_log_prediction':float(exact),'normal_copula_spearman_prediction':float(6/np.pi*np.arcsin(simple/2)),
                              'highres_actual_spearman':rho(p,qh),'highres_relative_error_median':float(np.median(abs(qa-qh)/qh)),
                              'formula_ratio_max_abs_error':float(np.max(abs(qh/p-k*k/(12*(2**(b-1)-1)**2))))})
        print('synthetic seed',seed,flush=True)
    # Independent-shape permutation is a mechanism control, not a trained-network intervention.
    perms=[]
    for seed in range(20):
        rng=np.random.default_rng(800+seed);w=rng.normal(size=512);h=np.exp(rng.normal(0,2,512));p=.5*h*w*w
        for b in [2,3,4,6,8]:
            e=q(w[None,:],b)[0]-w;pr=rng.permutation(len(w))
            perms.append({'seed':seed,'bits':b,'original':stats(p,.5*h*e*e),
                         'permute_w_and_recompute_rounding':stats(.5*h*w[pr]**2,.5*h*e[pr]**2),
                         'H_identity':stats(.5*w*w,.5*e*e)})
    out={'C1_actual_rounding':c1,'constant_coordinate_error_ratio_does_not_imply_group_agreement':groups,
         'deadzone_nonstationary_identity_max_abs':deadzone_error,
         'Wanda_identity':{'with_diagonal_reconstruction':stats(wand,obd_reconstruction),'with_arbitrary_loss_Hessian':stats(wand,obd_loss)},
         'OBS_constraint':compensation,'synthetic_rows':rows,'synthetic_permutation_controls':perms,'pooled_regression':regression(rows),
         'notes':['High-resolution noise variance is an expectation/ensemble approximation, not a pointwise rounding identity.',
                  'Pearson-to-Spearman arcsine conversion requires a Gaussian copula, not merely lognormal marginal distributions.',
                  'Crest factor depends on group size and H-weighted RMS. Whole-group pruning support differs from lowest-20% pruning.',
                  'The supplied C1 is not a reversal at 6 bits; retain the failed case.','Positive dead-zone mass can create agreement, contrary to section 6 of the supplied plan.']}
    dump(R/'theory_checks.json',out)
    print('COMPLETE',len(rows),out['pooled_regression'],flush=True)

if __name__=='__main__':main()

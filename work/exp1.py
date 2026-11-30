"""Experiment 1: isolate perturbation type at fixed scalar granularity.
Hypothesis before execution: constant relative error preserves the pruning rank;
ordinary nearest rounding need not, even with identical exact curvature.
Only NumPy is required. The loss is exactly quadratic, not a trained network.
"""
import json
from pathlib import Path
import numpy as np

def ranks(x):
    order = np.argsort(x, kind='stable')
    r = np.empty(len(x), dtype=float)
    values, start, count = np.unique(x[order], return_index=True, return_counts=True)
    for s, c in zip(start, count):
        r[order[s:s+c]] = s + (c-1)/2
    return r

def rho(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0,1])

def metrics(p, q):
    k = len(p)//5
    a, b = np.argsort(p,kind='stable')[:k], np.argsort(q,kind='stable')[:k]
    return dict(rho=rho(p,q), overlap=len(set(a)&set(b))/k,
                transfer_ratio=float(q[a].sum()/q[b].sum()))

def summary(rows):
    ans = []
    for sigma in [0,1,3]:
        for mode in ['relative_control','round_2','round_3','round_4','round_8']:
            rr=[r for r in rows if r['sigma_h']==sigma and r['mode']==mode]
            z={'sigma_h':sigma,'mode':mode}
            for key in ['rho','overlap','transfer_ratio']:
                a=np.array([r[key] for r in rr]); ci=1.96*a.std(ddof=1)/np.sqrt(len(a))
                z[key]={'mean':float(a.mean()),'ci95_half':float(ci)}
            ans.append(z)
    return ans

def main():
    rows=[]; max_residual=0.
    for seed in range(30):
        rng=np.random.default_rng(seed)
        w=rng.uniform(-1,1,2048); z=rng.normal(size=2048)
        for sigma in [0,1,3]:
            h=np.exp(sigma*z); p=.5*h*w*w
            for mode in ['relative_control','round_2','round_3','round_4','round_8']:
                if mode=='relative_control': e=-.1*w
                else:
                    bit=int(mode.split('_')[1]); levels=2**(bit-1)-1
                    e=np.rint(w*levels)/levels-w
                q=.5*h*e*e
                # Independent direct output-loss check: f_i(theta)=sqrt(h_i)*theta_i.
                direct=.5*(np.sqrt(h)*(w+e)-np.sqrt(h)*w)**2
                max_residual=max(max_residual,float(np.max(np.abs(q-direct)/(1+q))))
                rows.append(dict(seed=seed,sigma_h=sigma,mode=mode,**metrics(p,q)))
    result={'experiment':1,'n_seeds':30,'n_weights':2048,'k':409,
            'loss':'0.5*sum_i h_i*(theta_i-w_i)^2',
            'distribution':'w~U(-1,1), z~N(0,1), h=exp(sigma_h*z)',
            'quantizer':'Q_b(w)=round(w*(2^(b-1)-1))/(2^(b-1)-1); no clipping; fixed range [-1,1]',
            'ci':'mean +/- 1.96*sample_sd/sqrt(30), independent seed unit',
            'max_relative_formula_residual':max_residual,'rows':rows,'summary':summary(rows)}
    Path(__file__).with_name('exp1_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for row in result['summary']: print(row)

if __name__=='__main__': main()

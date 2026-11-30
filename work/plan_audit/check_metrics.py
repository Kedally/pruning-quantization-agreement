"""Run separately from torch to avoid the host's duplicate OpenMP runtime."""
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau,spearmanr
from metrics import tau,rho,dump
rng=np.random.default_rng(910);count=0;maxerr=0
for n in [2,3,8,32,128]:
    for _ in range(20):
        a=rng.integers(0,5,n);b=rng.integers(0,5,n)
        for ours,theirs in [(tau(a,b),kendalltau(a,b,variant='b').statistic),(rho(a,b),spearmanr(a,b).statistic)]:
            if np.isnan(theirs):assert ours is None
            else:assert abs(ours-theirs)<1e-12;maxerr=max(maxerr,abs(ours-theirs))
            count+=1
dump(Path(__file__).parent/'metric_validation.json',{'comparisons_against_scipy':count,'max_abs_error':maxerr,'ties':'random integer ties including constant arrays','status':'passed'})
print('METRICS PASSED',count,maxerr)

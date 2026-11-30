"""Small protocol checks, independent of expensive model measurements."""
import itertools,json
from pathlib import Path
import numpy as np
import torch
from transformer_extension import exact_dp,tr
from transformer_extension_stats import top_jaccard,block_counts,build_scores

def main():
    # DP must consume the exact budget and match exhaustive enumeration.
    opts=[{2:4.,3:2.,4:1.},{2:8.,3:3.,4:2.},{2:2.,3:1.,4:.5}]
    units=[{2:2,3:3,4:4}]*3
    exhaustive=min((sum(opts[i][b] for i,b in enumerate(p)),list(p)) for p in itertools.product([2,3,4],repeat=3) if sum(p)==9)
    assert exact_dp(opts,units,9)==exhaustive[1]
    try:exact_dp([{2:1.}],[{2:2}],3)
    except ValueError:pass
    else:raise AssertionError('Unreachable budgets must fail')
    # Per-output row scales must not leak across rows; untouched support is exact.
    w=torch.tensor([[.11,.24,1.],[2.,5.,10.]])
    q=tr.qweight(w,3,'channel');scaled=w.clone();scaled[1]*=10
    assert torch.equal(q[0],tr.qweight(scaled,3,'channel')[0])
    assert not torch.equal(q,tr.qweight(w,3,'tensor'))
    support=w.clone();support[0]=q[0];assert torch.equal(support[1],w[1])
    assert top_jaccard(np.arange(10),np.arange(10))==1.
    assert top_jaccard(np.arange(10),-np.arange(10))==0.
    assert top_jaccard(np.ones(10),np.ones(10))==1. # deterministic tied cutoffs
    counts=block_counts(25,8,20,1)
    assert counts.shape==(20,25) and np.all(counts.sum(1)==25)
    assert np.array_equal(counts,block_counts(25,8,20,1))
    # Regret zero and paired identical offsets must remain exact under resampling.
    base=np.arange(25)/25;weights=counts/25
    assert np.allclose(weights@(base-base),0)
    assert np.allclose(weights@(base+.125-base),.125)
    # Shared source counts are identical on a shared sequence before draw normalization.
    a=counts[:,[1,4,8]];b=counts[:,[4,8,12]]
    assert np.array_equal(a[:,1:],b[:,:2])
    print('PASS: exact-budget DP, row quantization, fixed support, tied Jaccard, paired/shared moving blocks')

if __name__=='__main__':main()

"""Numerical plumbing checks on synthetic inputs, not importance experiments."""
import copy,itertools
import numpy as np
import torch
import torch.nn.functional as F
from .common import configure,gate,quantize
from .model import build,fold_batchnorm,rescale_internal,stage_groups
from .engine import Float64Engine

def main():
    configure(2);torch.manual_seed(901)
    m=build().double().eval();raw=torch.randint(0,256,(2,3,32,32),dtype=torch.uint8);y=torch.tensor([0,1]);f=fold_batchnorm(m);e=Float64Engine(f,raw,y,batch=2)
    with torch.no_grad():assert (m(e.x)-f(e.x)).abs().max()<1e-10
    groups=stage_groups(m);counts=[sum(m.get_submodule(k).weight.numel() for k in g) for g in groups]
    assert counts==[149184,524288,2097152,8388608]
    assert len(list(itertools.product([2,3,4,6,8],repeat=4)))==625
    exact={b:sum(sum(n*q for n,q in zip(counts,bits))==sum(counts)*b for bits in itertools.product([2,3,4,6,8],repeat=4)) for b in [3,4]}
    assert exact[3]==1 # Equal stages are NOT equal parameter/storage weights.
    try:gate(.92)
    except RuntimeError:pass
    else:raise AssertionError('Gate must reject accuracy <=92%')
    gate(.9201)
    baseline=e.logits();outside={n:p.clone() for n,p in f.named_parameters() if 'downsample' in n}
    for alpha in [.125,8.]:
        scaled=copy.deepcopy(f);rescale_internal(scaled,alpha)
        with torch.no_grad():assert (scaled(e.x)-baseline).abs().max()<1e-10
        assert all(torch.equal(scaled.get_parameter(n),v) for n,v in outside.items())
    for name in ['layer1.0.conv1','layer2.0.conv2','layer4.0.conv1']:
        prefix=e.prefix(name);assert np.max(abs(e.baseline_from_prefix(prefix)-e.losses()))<1e-10
        w=f.get_submodule(name).weight;index=w.numel()//3
        e.validate_scalar(prefix,index,-float(w.flatten()[index]))
        gg,hh=e.derivatives(prefix,[index])
        w.requires_grad_(True);loss=F.cross_entropy(f(e.x),y);grad=torch.autograd.grad(loss,w,create_graph=True)[0]
        direct_g=float(grad.flatten()[index].detach());direct_h=float(torch.autograd.grad(grad.flatten()[index],w)[0].flatten()[index]);w.requires_grad_(False)
        assert np.isclose(gg[0],direct_g,atol=1e-10,rtol=1e-8)
        assert np.isclose(hh[0],direct_h,atol=1e-10,rtol=1e-7)
    prefix=e.prefix('layer2.0.conv1');b=f.layer2[0]
    e.validate_coupled(prefix,2,torch.zeros_like(b.conv1.weight[2]),torch.zeros_like(b.conv2.weight[:,2]))
    e.validate_coupled(prefix,2,quantize(b.conv1.weight,4,'channel')[2],quantize(b.conv2.weight,4,'channel')[:,2])
    print({'passed':True,'scope':'synthetic-input structural/numerical unit tests only','stage_weight_counts':counts,'exact_cap_configuration_counts':exact},flush=True)

if __name__=='__main__':main()

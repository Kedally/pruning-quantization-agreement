"""Exact torchvision BasicBlock graph with the CIFAR stem and explicit stage map."""
import copy
import torch
from torch import nn
from torchvision.models import resnet18
from .common import set_parameters

def build():
    m=resnet18(weights=None,num_classes=10)
    m.conv1=nn.Conv2d(3,64,3,stride=1,padding=1,bias=False)
    nn.init.kaiming_normal_(m.conv1.weight,mode='fan_out',nonlinearity='relu')
    m.maxpool=nn.Identity()
    for module in m.modules():
        if isinstance(module,nn.ReLU):module.inplace=False
    assert len(convolution_names(m))==20
    return m

def blocks(model):
    return [(f'layer{s}.{j}',block) for s in range(1,5) for j,block in enumerate(getattr(model,f'layer{s}'))]

def convolution_names(model):
    return [name for name,module in model.named_modules() if isinstance(module,nn.Conv2d)]

def stage_groups(model):
    names=convolution_names(model)
    groups=[[n for n in names if (n=='conv1' and s==1) or n.startswith(f'layer{s}.')] for s in range(1,5)]
    assert [len(x) for x in groups]==[5]*4
    assert len(set(sum(groups,[])))==20
    return groups

def fold_batchnorm(model):
    """Fold on CPU float64, including downsample branches, before any rescaling."""
    m=copy.deepcopy(model).cpu().double().eval();set_parameters(m,False)
    def pair(conv,bn):
        return torch.nn.utils.fusion.fuse_conv_bn_eval(conv,bn)
    m.conv1=pair(m.conv1,m.bn1);m.bn1=nn.Identity()
    for _,b in blocks(m):
        b.conv1=pair(b.conv1,b.bn1);b.bn1=nn.Identity()
        b.conv2=pair(b.conv2,b.bn2);b.bn2=nn.Identity()
        if b.downsample is not None:
            b.downsample[0]=pair(b.downsample[0],b.downsample[1]);b.downsample[1]=nn.Identity()
    assert not any(isinstance(x,nn.BatchNorm2d) for x in m.modules())
    return m

@torch.no_grad()
def rescale_internal(model,alpha):
    assert alpha>0
    for _,b in blocks(model):
        assert isinstance(b.bn1,nn.Identity) and isinstance(b.bn2,nn.Identity)
        b.conv1.weight.mul_(alpha);b.conv1.bias.mul_(alpha)
        b.conv2.weight.div_(alpha)
    # Shortcut/downsample weights, conv2 biases, stem and classifier are untouched.

def target_layers():
    return [f'layer{s}.0.conv{c}' for s in range(1,5) for c in [1,2]]

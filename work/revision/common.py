"""Shared real-data backbone. All split selection excludes the official test set.

Exports: build_model(arch), get_data(dataset), load_model(dataset,arch,seed,
folded=True), evaluate(model,(X,y),batch_size=512), canonical_dataset(name).
Inputs are float tensors [N,1,28,28] in [0,1]; acc is a fraction.
"""
from pathlib import Path
from functools import lru_cache
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
CKPT = ROOT / 'checkpoints'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(2)


def canonical_dataset(name):
    key=name.lower().replace('-','').replace('_','')
    if key == 'mnist': return 'MNIST'
    if key in ('fashion','fashionmnist'): return 'FashionMNIST'
    raise ValueError(name)


class SmallCNN(nn.Module):
    layer_names = ['conv1','conv2','conv3','fc']
    def __init__(self,arch='plain'):
        super().__init__()
        assert arch in ('plain','residual')
        self.arch=arch
        self.conv1=nn.Conv2d(1,8,3,padding=1,bias=False)
        self.bn1=nn.BatchNorm2d(8)
        self.conv2=nn.Conv2d(8,8,3,padding=1,bias=False)
        self.bn2=nn.BatchNorm2d(8)
        self.conv3=nn.Conv2d(8,8,3,padding=1,bias=False)
        self.bn3=nn.BatchNorm2d(8)
        self.fc=nn.Linear(8*7*7,10)
    def forward(self,x):
        stem=F.max_pool2d(F.relu(self.bn1(self.conv1(x))),2)
        mid=F.relu(self.bn2(self.conv2(stem)))
        out=self.bn3(self.conv3(mid))
        if self.arch=='residual': out=out+stem
        out=F.max_pool2d(F.relu(out),2)
        return self.fc(out.flatten(1))


def build_model(arch):
    return SmallCNN(arch)


def reset_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


@lru_cache(maxsize=2)
def get_data(dataset):
    dataset=canonical_dataset(dataset)
    cls=getattr(datasets,dataset)
    if dataset=='FashionMNIST':
        # Official dataset author's repository; HTTPS avoids the retired HTTP mirror.
        cls.mirrors=['https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']
    train=cls(str(DATA),train=True,download=True)
    test=cls(str(DATA),train=False,download=True)
    x=train.data[:,None].float().div_(255)
    y=train.targets.long()
    # Dataset-specific, seed-independent split prevents model-seed leakage.
    split_seed=73001 if dataset=='MNIST' else 73002
    perm=torch.randperm(len(y),generator=torch.Generator().manual_seed(split_seed))
    splits={'train':perm[:54000], 'val':perm[54000:56000],
            'cal':perm[56000:58000], 'reserve':perm[58000:]}
    result={k:(x[v],y[v]) for k,v in splits.items()}
    result['test']=(test.data[:,None].float().div_(255),test.targets.long())
    result['metadata']={'dataset':dataset,'split_seed':split_seed,
        'counts':{k:len(v[1]) for k,v in result.items()}}
    # Split indices let other analyses reproduce exact memberships.
    ROOT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(ROOT/f'{dataset}_split_indices.npz',**{k:v.numpy() for k,v in splits.items()})
    return result


def fold_batchnorm(model):
    model.eval()
    for i in (1,2,3):
        conv,bn=getattr(model,f'conv{i}'),getattr(model,f'bn{i}')
        if isinstance(bn,nn.BatchNorm2d):
            setattr(model,f'conv{i}',torch.nn.utils.fuse_conv_bn_eval(conv,bn))
            setattr(model,f'bn{i}',nn.Identity())
    return model


def load_model(dataset,arch,seed,folded=True):
    # Disable TF32 for small loss differences and physical-pruning equivalence.
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    dataset=canonical_dataset(dataset)
    checkpoint=torch.load(CKPT/f'{dataset}_{arch}_{seed}.pt',map_location='cpu',weights_only=True)
    model=build_model(arch)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    if folded: fold_batchnorm(model)
    # Folding creates a bias with requires_grad=False when original conv had none.
    # Enable it for derivative diagnostics and both matched recovery arms.
    return model.to(DEVICE).requires_grad_(True)


@torch.no_grad()
def evaluate(model,xy,batch_size=512):
    model.eval()
    x,y=xy
    device=next(model.parameters()).device
    loss=0.; correct=0
    for start in range(0,len(y),batch_size):
        xb=x[start:start+batch_size].to(device); yb=y[start:start+batch_size].to(device)
        logits=model(xb)
        loss+=F.cross_entropy(logits,yb,reduction='sum').item()
        correct+=(logits.argmax(1)==yb).sum().item()
    return {'loss':loss/len(y),'acc':correct/len(y),'n':len(y)}

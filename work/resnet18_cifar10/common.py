from pathlib import Path
from cache_names import cache_path
import json, os, random
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'work'/'resnet18_cifar10_artifacts'
OUTPUT=ROOT/'outputs'/'resnet18_cifar10_audit.json'
BITS=(2,3,4,6,8)
MEAN=(.4914,.4822,.4465);STD=(.2023,.1994,.2010)

def configure(threads=4):
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8');os.replace(tmp,path)

def atomic_torch(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def event(stage,**data):
    row={'stage':stage,**data};print(json.dumps(row,allow_nan=False),flush=True)
    atomic_json(WORK/'progress.json',row)

def normalize(raw,dtype=torch.float32):
    x=raw.to(dtype)/255
    mean=torch.tensor(MEAN,device=x.device,dtype=dtype)[None,:,None,None]
    std=torch.tensor(STD,device=x.device,dtype=dtype)[None,:,None,None]
    return (x-mean)/std

def quantize(w,b,mode='channel'):
    qmax=2**(b-1)-1
    axes=tuple(range(1,w.ndim))
    maximum=w.abs().amax(axes,keepdim=True) if mode=='channel' else w.abs().max()
    scale=maximum.clamp_min(1e-30)/qmax
    return (w/scale).round().clamp(-qmax,qmax)*scale

def set_parameters(model,enabled=False):
    model.requires_grad_(enabled)
    for module in model.modules():
        if isinstance(module,torch.nn.ReLU):module.inplace=False

def gate(accuracy,threshold=.92):
    if not np.isfinite(accuracy) or not accuracy>threshold:
        raise RuntimeError(f'ACCURACY GATE FAILED: FP test accuracy {accuracy:.4%} must exceed {threshold:.0%}; importance diagnostics are prohibited.')

def cache_array(path,fn,shape=None):
    path=Path(path)
    if path.exists():arr=np.load(path)
    else:
        arr=np.asarray(fn());assert np.isfinite(arr).all()
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.save(f,arr)
        os.replace(tmp,path)
    assert np.isfinite(arr).all()
    if shape is not None:assert arr.shape==shape
    return arr

"""Verified official CIFAR-10; fixed disjoint train/validation/calibration split."""
import json
import numpy as np
import torch
from torchvision.datasets import CIFAR10
from .common import WORK, atomic_json, event

def prepare(download=False):
    root=WORK/'data';root.mkdir(parents=True,exist_ok=True)
    # The original host was measured at ~0.1 MB/s. This mirror publishes the
    # identical official archive hash, which torchvision verifies before use.
    CIFAR10.url='https://zenodo.org/records/10089977/files/cifar-10-python.tar.gz?download=1'
    train=CIFAR10(str(root),train=True,download=download)
    test=CIFAR10(str(root),train=False,download=False)
    x=torch.from_numpy(train.data.transpose(0,3,1,2).copy());y=torch.tensor(train.targets)
    xt=torch.from_numpy(test.data.transpose(0,3,1,2).copy());yt=torch.tensor(test.targets)
    rng=np.random.default_rng(271828);reserve=[]
    for label in range(10):reserve.extend(rng.choice(np.flatnonzero(y.numpy()==label),100,replace=False).tolist())
    reserve=np.asarray(reserve);rng.shuffle(reserve)
    calibration=np.sort(reserve[:256]);validation=np.sort(reserve[256:]);training=np.setdiff1d(np.arange(50000),reserve)
    assert len(set(training)&set(calibration))==0 and len(training)==49000
    assert len(set(validation)&set(calibration))==0 and len(validation)==744
    metadata={'dataset':'CIFAR-10','source':'https://www.cs.toronto.edu/~kriz/cifar.html',
        'download_url':CIFAR10.url,'archive_md5_expected':CIFAR10.tgz_md5,'split_seed':271828,'train_n':49000,'validation_n':744,'calibration_n':256,'test_n':10000,
        'calibration_indices':calibration.tolist(),'validation_indices':validation.tolist(),
        'test_usage':'FP sanity gate and final selected-model evaluation only; no diagnostic scores or allocation selection use test examples'}
    path=WORK/'data_manifest.json'
    if path.exists():assert json.loads(path.read_text())==metadata
    else:atomic_json(path,metadata)
    return {'raw_train':x,'labels_train':y,'train_indices':torch.tensor(training),
        'validation':(x[validation],y[validation]),'calibration':(x[calibration],y[calibration]),
        'test':(xt,yt),'metadata':metadata}

if __name__=='__main__':
    data=prepare(download=True);event('dataset ready',train=49000,calibration=256,test=10000)

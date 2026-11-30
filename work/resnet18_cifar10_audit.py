"""Entry point: smoke seed0 first, train/gate all seeds, then run diagnostics.

python work/resnet18_cifar10_audit.py --mode smoke --download
python work/resnet18_cifar10_audit.py --mode all --seeds 0 1 2
Expand without changing the trained seeds: --seeds 0 1 2 3 4
"""
import argparse,json,platform,time,traceback
import torch,torchvision
from resnet18_cifar10.common import WORK,OUTPUT,atomic_json,configure,event
from resnet18_cifar10.data import prepare
from resnet18_cifar10.training import train_seed,DEFAULT

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['download','smoke','train','audit','all'],default='all')
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--download',action='store_true');p.add_argument('--threads',type=int,default=4)
    p.add_argument('--p0-p1',action='store_true',help='Expanded five-seed audit; preserve the original three-seed results.')
    p.add_argument('--cpu-workers',type=int,default=2,help='Parallel CPU q6/q8 passes, with a RAM guard; GPU remains serial.')
    a=p.parse_args()
    if a.p0_p1:
        from resnet18_cifar10.expanded import run
        run(a)
        return
    if a.mode in ['all','audit'] and len(set(a.seeds))<3:p.error('The research audit requires at least three trained/gated seeds; use --mode smoke for training one seed without diagnostics.')
    configure(a.threads);WORK.mkdir(exist_ok=True)
    result=json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {'status':'initializing','metadata':{
        'dataset':'CIFAR-10','architecture':'CIFAR-adapted ResNet-18','architectural_proxy':True,
        'proxy_reason':'ImageNet is unavailable locally; CIFAR-10 ResNet-18 is an architectural proxy, not an ImageNet replication.',
        'stem':'3x3 convolution, stride1, padding1, 64 outputs; no maxpool','residual_blocks':8,'convolutions':20,
        'training':DEFAULT,'diagnostic_gate':'ALL requested seeds must exceed 92% official FP32 test accuracy before any importance diagnostics',
        'smoke':'train and gate the first seed before launching other seeds; no importance measurements during the smoke stage',
        'stage_map':'stem plus layer1 = stage1; each later stage includes its downsample conv; 5 convs per group',
        'precision':'TF32 disabled globally; scalar/Taylor/rescaling and coupled-channel diagnostics use CPU float64',
        'environment':{'python':platform.python_version(),'torch':torch.__version__,'torchvision':torchvision.__version__,'gpu':torch.cuda.get_device_name(0)}},'training':[],'runs':[]}
    result['metadata']['requested_seeds']=a.seeds;atomic_json(OUTPUT,result)
    try:
        data=prepare(download=a.download or a.mode=='download');result['metadata']['data']=data['metadata'];atomic_json(OUTPUT,result)
        if a.mode=='download':result['status']='data_ready';atomic_json(OUTPUT,result);return
        if a.mode in ['smoke','train','all']:
            targets=a.seeds[:1] if a.mode=='smoke' else a.seeds
            for i,seed in enumerate(targets):
                result['status']='smoke_training' if i==0 else 'training';atomic_json(OUTPUT,result)
                row=train_seed(seed,data)
                result['training']=[r for r in result['training'] if r['seed']!=seed]+[row]
                if i==0:result['smoke']={'seed':seed,'passed':True,'test_accuracy':row['test']['accuracy'],'scope':'full training and FP32 accuracy gate'}
                atomic_json(OUTPUT,result)
            if a.mode in ['smoke','train']:
                result['status']='smoke_passed' if a.mode=='smoke' else 'training_complete';atomic_json(OUTPUT,result);return
        # Deliberately import and run importance diagnostics only after all gates.
        from resnet18_cifar10.training import load_seed
        for seed in a.seeds:
            model,record=load_seed(seed);del model
            if not any(r['seed']==seed for r in result['training']):result['training'].append(record)
        assert result.get('smoke',{}).get('passed'), 'First-seed smoke gate has not passed'
        from resnet18_cifar10.pipeline import audit_seed,aggregate
        result['status']='diagnostics';atomic_json(OUTPUT,result)
        for seed in a.seeds:
            run=audit_seed(seed,data)
            result['runs']=[r for r in result['runs'] if r['seed']!=seed]+[run];atomic_json(OUTPUT,result)
        result['aggregate']=aggregate([r for r in result['runs'] if r['seed'] in a.seeds]);result['status']='complete';atomic_json(OUTPUT,result)
        event('CIFAR ResNet-18 audit complete',seeds=a.seeds,output=str(OUTPUT))
    except Exception as exc:
        result['status']='aborted';result['error']=str(exc);atomic_json(OUTPUT,result);raise

if __name__=='__main__':main()

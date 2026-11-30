"""One-seed smoke first, resumeable SGD/cosine training, mandatory FP32 test gate."""
import copy,json,time
import numpy as np
import torch
import torch.nn.functional as F
from .common import WORK, MEAN, STD, atomic_json, atomic_torch, event, gate, normalize, seed_all
from .model import build

DEFAULT={'epochs':120,'batch_size':128,'lr':.1,'momentum':.9,'weight_decay':5e-4,
    'schedule':'cosine_to_zero','augmentation':'per-image random crop32 with zero-padding4 and horizontal flip p=0.5',
    'normalization_mean':list(MEAN),'normalization_std':list(STD),'training_precision':'CUDA AMP float16; FP32 weights and SGD state',
    'evaluation_precision':'FP32, TF32 disabled','checkpoint_selection':'minimum held-out validation CE; test evaluated only after training',
    'accuracy_gate':'>0.92 on all 10000 official test images'}

def augment(raw):
    """Equivalent to standard CIFAR random crop/flip, vectorized on the GPU."""
    x=F.pad(raw.float()/255,(4,4,4,4));n=len(x);device=x.device
    dy=torch.randint(9,(n,),device=device);dx=torch.randint(9,(n,),device=device);r=torch.arange(32,device=device)
    x=x.permute(0,2,3,1)[torch.arange(n,device=device)[:,None,None],dy[:,None,None]+r[None,:,None],dx[:,None,None]+r[None,None,:]].permute(0,3,1,2)
    flip=torch.rand(n,device=device)<.5;x=torch.where(flip[:,None,None,None],x.flip(-1),x)
    mean=x.new_tensor(MEAN)[None,:,None,None];std=x.new_tensor(STD)[None,:,None,None]
    return ((x-mean)/std).contiguous(memory_format=torch.contiguous_format)

@torch.inference_mode()
def evaluate_fp32(model,xy,batch=128):
    model.eval();losses=[];correct=[];device=next(model.parameters()).device
    raw,y=xy
    for start in range(0,len(y),batch):
        xb=normalize(raw[start:start+batch].to(device)).contiguous(memory_format=torch.contiguous_format);yb=y[start:start+batch].to(device)
        z=model(xb);losses.append(F.cross_entropy(z,yb,reduction='none'));correct.append(z.argmax(1)==yb)
    a=torch.cat(losses).cpu().numpy();c=torch.cat(correct).cpu().numpy()
    return {'nll':float(a.mean(dtype=np.float64)),'accuracy':float(c.mean()),'n':len(c)},a,c

def train_seed(seed,data,config=None):
    config=dict(DEFAULT if config is None else config);folder=WORK/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    manifest={'seed':seed,'training':config}
    mp=folder/'training_manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'Training protocol changed; use a new run directory rather than silently reusing checkpoints.'
    else:atomic_json(mp,manifest)
    complete=folder/'training.json';best=folder/'best.pt';resume=folder/'last.pt'
    if complete.exists():
        row=json.loads(complete.read_text());gate(row['test']['accuracy']);return row
    seed_all(seed);m=build().cuda().to(memory_format=torch.contiguous_format)
    opt=torch.optim.SGD(m.parameters(),lr=config['lr'],momentum=config['momentum'],weight_decay=config['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=config['epochs'])
    scaler=torch.amp.GradScaler('cuda');start=0;history=[];best_val=float('inf');best_epoch=None
    if resume.exists():
        checkpoint=torch.load(resume,map_location='cpu',weights_only=False)
        m.load_state_dict(checkpoint['state_dict']);opt.load_state_dict(checkpoint['optimizer']);scheduler.load_state_dict(checkpoint['scheduler']);scaler.load_state_dict(checkpoint['scaler'])
        for state in opt.state.values():
            for k,v in state.items():
                if isinstance(v,torch.Tensor):state[k]=v.cuda()
        start=checkpoint['epoch'];history=checkpoint['history'];best_val=checkpoint['best_val'];best_epoch=checkpoint['best_epoch']
        torch.set_rng_state(checkpoint['cpu_rng']);torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        del checkpoint
    # UINT8 resident data keeps augmentation fast without filling the 4GB GPU.
    raw=data['raw_train'].cuda();labels=data['labels_train'].cuda();indices=data['train_indices'].cuda()
    began=time.perf_counter();event('training seed',seed=seed,start_epoch=start,epochs=config['epochs'])
    for epoch in range(start,config['epochs']):
        m.train();order=indices[torch.randperm(len(indices),device='cuda')];ls=torch.zeros((),device='cuda');ok=torch.zeros((),device='cuda')
        t=time.perf_counter()
        for off in range(0,len(order),config['batch_size']):
            ids=order[off:off+config['batch_size']];xb=augment(raw[ids]);yb=labels[ids]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):z=m(xb);loss=F.cross_entropy(z,yb)
            scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            ls+=loss.detach()*len(ids);ok+=(z.detach().argmax(1)==yb).sum()
        validation,_,_=evaluate_fp32(m,data['validation'])
        row={'epoch':epoch+1,'train_nll':float(ls)/len(indices),'train_accuracy':float(ok)/len(indices),'validation':validation,'lr':opt.param_groups[0]['lr'],'seconds':time.perf_counter()-t}
        history.append(row)
        if validation['nll']<best_val:
            best_val=validation['nll'];best_epoch=epoch+1
            atomic_torch(best,{'seed':seed,'epoch':best_epoch,'state_dict':{k:v.detach().cpu() for k,v in m.state_dict().items()},'manifest':manifest})
        scheduler.step()
        atomic_torch(resume,{'epoch':epoch+1,'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),
            'history':history,'best_val':best_val,'best_epoch':best_epoch,'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()})
        atomic_json(folder/'training_history.json',history)
        event('training epoch',seed=seed,**row)
    m.load_state_dict(torch.load(best,map_location='cpu',weights_only=False)['state_dict']);test,losses,correct=evaluate_fp32(m,data['test'])
    np.savez_compressed(folder/'fp_test_samples.npz',loss=losses,correct=correct)
    result={'seed':seed,'selected_epoch':best_epoch,'validation_nll':best_val,'test':test,'history':history,
        'checkpoint':str(best.relative_to(WORK)),'seconds_this_invocation':time.perf_counter()-began,
        'gate_passed':test['accuracy']>.92,'training_protocol':config}
    atomic_json(complete,result);event('FP accuracy gate',seed=seed,**test,passed=result['gate_passed'])
    gate(test['accuracy'])
    del m,opt,scaler,raw,labels,indices;torch.cuda.empty_cache()
    return result

def load_seed(seed):
    folder=WORK/f'seed_{seed}';record=json.loads((folder/'training.json').read_text());gate(record['test']['accuracy'])
    model=build();model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=False)['state_dict']);return model.eval(),record


"""Train all twelve real-data CNNs using the fixed predeclared protocol.

10 epochs Adam lr=.001, decay x.1 after epoch7; best validation CE checkpoint.
Train/validation/calibration/reserve/test are strictly disjoint.
Run: python train.py. Existing completed checkpoints/results are reused.
"""
import copy, json, time, platform
import torch
import torchvision
from torch.nn import functional as F
from common import ROOT,CKPT,DEVICE,get_data,build_model,reset_seed,evaluate,fold_batchnorm

DATASETS=['MNIST','FashionMNIST']
ARCHS=['plain','residual']
SEEDS=[0,1,2,3,4]
EPOCHS=10
BATCH_SIZE=256

def main():
    ROOT.mkdir(parents=True,exist_ok=True);CKPT.mkdir(exist_ok=True)
    path=ROOT/'training_results.json'
    results=json.loads(path.read_text()) if path.exists() else {
      'protocol':{'datasets':DATASETS,'architectures':ARCHS,'seeds':SEEDS,
                  'epochs':EPOCHS,'batch_size':BATCH_SIZE,'optimizer':'Adam',
                  'initial_lr':.001,'lr_decay':'x0.1 after epoch 7',
                  'checkpoint_selection':'minimum validation cross-entropy; test never used for selection',
                  'split':'54000 train / 2000 validation / 2000 calibration / 2000 reserve; official test10000',
                  'augmentation':'none','normalization':'pixel /255 only',
                  'channels':8,'BN':'after each conv; folded for compression evaluation'},
      'environment':{'torch':torch.__version__,'torchvision':torchvision.__version__,
                     'python':platform.python_version(),'device':str(DEVICE),
                     'gpu':torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else None},
      'runs':[],'data':{}}
    results['protocol']['seeds']=SEEDS
    completed={(r['dataset'],r['arch'],r['seed']) for r in results['runs']}
    for dataset in DATASETS:
        data=get_data(dataset)
        results['data'][dataset]=data['metadata']
        # Only one training dataset is resident on the GPU at a time.
        xtrain,ytrain=(v.to(DEVICE) for v in data['train'])
        val=tuple(v.to(DEVICE) for v in data['val'])
        for arch in ARCHS:
            for seed in SEEDS:
                if (dataset,arch,seed) in completed:continue
                reset_seed(seed)
                model=build_model(arch).to(DEVICE)
                opt=torch.optim.Adam(model.parameters(),lr=.001)
                sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[7],gamma=.1)
                best_loss=float('inf');best_state=None;best_epoch=None;history=[]
                started=time.perf_counter()
                print(f'START {dataset} {arch} seed={seed}',flush=True)
                for epoch in range(1,EPOCHS+1):
                    model.train(); loss_sum=0.;correct=0
                    order=torch.randperm(len(ytrain),device=DEVICE)
                    for start in range(0,len(order),BATCH_SIZE):
                        idx=order[start:start+BATCH_SIZE]
                        xb,yb=xtrain[idx],ytrain[idx]
                        opt.zero_grad(set_to_none=True)
                        logits=model(xb);loss=F.cross_entropy(logits,yb)
                        loss.backward();opt.step()
                        loss_sum+=loss.item()*len(yb)
                        correct+=(logits.argmax(1)==yb).sum().item()
                    validation=evaluate(model,val)
                    epoch_row={'epoch':epoch,'train_loss':loss_sum/len(ytrain),'train_acc':correct/len(ytrain),
                               'val':validation,'lr':opt.param_groups[0]['lr']}
                    history.append(epoch_row)
                    if validation['loss']<best_loss:
                        best_loss=validation['loss'];best_epoch=epoch
                        best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                    sched.step()
                    print(f'EPOCH {dataset} {arch} {seed} {epoch} train={epoch_row["train_loss"]:.4f} val={validation["loss"]:.4f} acc={validation["acc"]:.4f}',flush=True)
                model.load_state_dict(best_state);model.eval()
                test=evaluate(model,data['test'])
                train_final=evaluate(model,data['train'])
                checkpoint={'dataset':dataset,'arch':arch,'seed':seed,'selected_epoch':best_epoch,'state_dict':best_state}
                torch.save(checkpoint,CKPT/f'{dataset}_{arch}_{seed}.pt')
                xb=data['cal'][0][:64].to(DEVICE)
                with torch.no_grad():
                    before=model(xb);fold_batchnorm(model);after=model(xb)
                    fold_error=(after-before).abs().max().item()
                assert fold_error<2e-4,fold_error
                run={'dataset':dataset,'arch':arch,'seed':seed,'selected_epoch':best_epoch,
                     'validation_loss':best_loss,'train_final':train_final,'test':test,
                     'fold_bn_max_logit_difference':fold_error,'seconds':time.perf_counter()-started,
                     'history':history,'checkpoint':str((CKPT/f'{dataset}_{arch}_{seed}.pt').relative_to(ROOT))}
                results['runs'].append(run)
                path.write_text(json.dumps(results,indent=2),encoding='utf-8')
                print(f'DONE {dataset} {arch} {seed} test_acc={test["acc"]:.4f} test_ce={test["loss"]:.4f} seconds={run["seconds"]:.1f}',flush=True)
                del model,opt
                torch.cuda.empty_cache()
        del xtrain,ytrain,val
        torch.cuda.empty_cache()
    print('ALL TRAINING COMPLETE',flush=True)

if __name__=='__main__':main()

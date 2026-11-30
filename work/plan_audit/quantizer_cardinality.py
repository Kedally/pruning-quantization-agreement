"""Hold15 codewords fixed when comparing symmetric4-bit RTN to Lloyd levels."""
from pathlib import Path
import sys,json
R=Path(__file__).parent;sys.path.insert(0,str(R.parent/'revision'))
import torch
from common import load_model,get_data
from budget import predict_metrics
from metrics import dump
for path in sorted(R.glob('quantizer_*.json')):
    d=json.loads(path.read_text())
    if any(r['method']=='nonuniform15_Lloyd' for r in d['rows']):continue
    m=load_model(d['dataset'],d['arch'],d['seed']).cpu();data=get_data(d['dataset']);cal=tuple(v[:256] for v in data['cal']);test=tuple(v[:512] for v in data['test']);seen=[]
    hook=m.conv2.register_forward_pre_hook(lambda mod,args:seen.append(args[0].detach().clone()))
    bc,_,_=predict_metrics(m,cal);hook.remove();bt,_,_=predict_metrics(m,test)
    X=torch.nn.functional.unfold(seen[0],3,padding=1).transpose(1,2).reshape(-1,72).double();H=X.T@X/len(X);Hd=H+torch.eye(72,dtype=H.dtype)*d['damping']
    w=m.conv2.weight.detach().double().reshape(8,72);flat=w.flatten();cent=torch.quantile(flat,torch.linspace(0,1,15,dtype=w.dtype))
    for _ in range(40):
        ids=(flat[:,None]-cent[None,:]).abs().argmin(1);new=cent.clone()
        for j in range(15):
            if (ids==j).any():new[j]=flat[ids==j].mean()
        if torch.equal(new,cent):break
        cent=new
    v=cent[(flat[:,None]-cent[None,:]).abs().argmin(1)].reshape_as(w);delta=v-w
    with torch.no_grad():m.conv2.weight.copy_(v.float().reshape_as(m.conv2.weight))
    mc,cc,_=predict_metrics(m,cal);mt,tt,_=predict_metrics(m,test)
    d['rows'].append({'method':'nonuniform15_Lloyd','cal_delta_CE':mc['loss']-bc['loss'],'test_delta_CE':mt['loss']-bt['loss'],
                     'test_accuracy':mt['acc'],'exact_local_reconstruction':float(.5*((delta@H)*delta).sum()),
                     'damped_local_reconstruction':float(.5*((delta@Hd)*delta).sum()),'weight_MSE':float(delta.square().mean())})
    d['nonuniform15_centroids']=cent.tolist();d['cardinality_control']='Both symmetric RTN4 and Lloyd15 use15 codewords; Lloyd16 additionally uses the sixteenth available4-bit code. Metadata costs differ; no equal-byte claim.'
    dump(path,d)
print('CARDINALITY CONTROL COMPLETE')

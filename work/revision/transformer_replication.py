"""Pretrained OPT-125M/WikiText-2 replication. No fitting or test-set selection.
Uses explicit public snapshot paths; only task-local caches are writable.
Reports nonoverlapping 256-token context PPL, not literature-standard PPL.
"""
from pathlib import Path
import os, json, time, itertools, math
ROOT=Path(__file__).parent
os.environ['HF_HOME']=str(ROOT/'transformer_cache')
os.environ['TRANSFORMERS_CACHE']=str(ROOT/'transformer_cache'/'hub')
os.environ['HF_HUB_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import numpy as np
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from transformers import AutoModelForCausalLM,AutoTokenizer
CACHE=Path('C:/Users/gengxi/Documents/Codex/2026-11-14/https-chatgpt-com-s-t-6af83fc41a4c8191a5800cee2dab0ca4/work/hf-cache/hub')
MODEL=CACHE/'models--facebook--opt-125m/snapshots/27dcfa74d334bc871f3234de431e71c6eeba5dd6'
DATA=CACHE/'datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1'
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def rho(a,b):
    def rank(x):
        x=np.asarray(x);ix=np.argsort(x);r=np.empty(len(x));_,st,co=np.unique(x[ix],return_index=True,return_counts=True)
        for s,c in zip(st,co):r[ix[s:s+c]]=s+(c-1)/2
        return r-r.mean()
    a,b=rank(a),rank(b);den=np.sqrt((a*a).sum()*(b*b).sum())
    return float((a*b).sum()/den) if den>0 else None

def qweight(w,b,mode='tensor'):
    q=2**(b-1)-1
    s=(w.abs().amax(dim=1,keepdim=True) if mode=='channel' and w.ndim==2 else w.abs().max()).clamp_min(1e-12)/q
    return (w/s).round().clamp(-q,q)*s

def main():
    t=time.time();tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').cuda().eval().requires_grad_(False)
    tokens={};meta={}
    for split in ['validation','test']:
        path=DATA/(split+'-00000-of-00001.parquet');text='\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())
        ids=tok(text,return_tensors='pt',add_special_tokens=False)['input_ids'][0]
        n=len(ids)//256;tokens[split]=ids[:n*256].reshape(n,256)
        meta[split]={'tokens_total':len(ids),'complete_blocks':n,'scored_targets':n*255}
    cal=tokens['validation'][:4];test=tokens['test']
    @torch.inference_mode()
    def evaluate(x,batch=2):
        out=[]
        for v in x.split(batch):
            v=v.cuda();z=model(input_ids=v,use_cache=False).logits
            ce=F.cross_entropy(z[:,:-1].reshape(-1,z.shape[-1]),v[:,1:].reshape(-1),reduction='none').reshape(len(v),-1)
            out.extend(ce.mean(1).cpu().tolist())
        a=np.array(out);return {'nll':float(a.mean()),'ppl':float(np.exp(a.mean())),'blocks':len(a)},a
    baseline_cal,_=evaluate(cal);baseline_test,base_blocks=evaluate(test);print('baseline',baseline_test,flush=True)
    named=dict(model.named_parameters());layers=model.model.decoder.layers
    keys=[f'model.decoder.layers.{j}.{fc}.weight' for j in range(12) for fc in ['fc1','fc2']]
    originals={k:named[k].detach().clone() for k in keys}
    quant={b:{k:qweight(w,b) for k,w in originals.items()} for b in [4,8]}
    @torch.inference_mode()
    def restore():
        for k,v in originals.items():named[k].copy_(v)
    rows=[]
    # Real tensor-level perturbations across24 MLP matrices, common calibration.
    for k in keys:
        row={'tensor':k,'elements':named[k].numel(),'layer':int(k.split('.')[3])}
        for action in ['prune','q4','q8']:
            with torch.no_grad():named[k].copy_(torch.zeros_like(named[k]) if action=='prune' else quant[int(action[1:])][k])
            met,_=evaluate(cal);row[action]=met['nll']-baseline_cal['nll']
            with torch.no_grad():named[k].copy_(originals[k])
        rows.append(row);print('tensor',k,flush=True)
    # Coupled hidden channels, fixed indices before measurement; biases included in pruning.
    channels=[];rng=np.random.default_rng(610)
    for layer in [0,3,7,11]:
        block=layers[layer]
        for ch in rng.choice(3072,4,replace=False):
            w1=block.fc1.weight[ch].clone();bias=block.fc1.bias[ch].clone();w2=block.fc2.weight[:,ch].clone()
            r={'layer':layer,'channel':int(ch)}
            for action in ['prune','q4']:
                with torch.no_grad():
                    if action=='prune':block.fc1.weight[ch]=0;block.fc1.bias[ch]=0;block.fc2.weight[:,ch]=0
                    else:
                        block.fc1.weight[ch]=quant[4][f'model.decoder.layers.{layer}.fc1.weight'][ch]
                        block.fc2.weight[:,ch]=quant[4][f'model.decoder.layers.{layer}.fc2.weight'][:,ch]
                met,_=evaluate(cal);r[action]=met['nll']-baseline_cal['nll']
                with torch.no_grad():block.fc1.weight[ch]=w1;block.fc1.bias[ch]=bias;block.fc2.weight[:,ch]=w2
            channels.append(r)
    global_rows=[];samples={'FP':base_blocks}
    for mode,b in [('tensor',8),('tensor',4),('channel',4)]:
        with torch.no_grad():
            for k in keys:named[k].copy_(qweight(originals[k],b,mode))
        met,arr=evaluate(test);label=f'MLP_W{b}_{mode}';global_rows.append({'label':label,**met});samples[label]=arr;print(label,met,flush=True)
    # Equal-size MLP blocks: all4bit plus exactly three8bit blocks. 220 assignments.
    # Frozen grids and biased/non-MLP params FP. No activation quantization here.
    block_scores={}
    for j in range(12):
        a=[r for r in rows if r['layer']==j]
        block_scores[j]={'P':sum(r['prune'] for r in a),'Qbenefit':sum(r['q4']-r['q8'] for r in a)}
    pset=tuple(sorted(sorted(range(12),key=lambda j:block_scores[j]['P'],reverse=True)[:3]))
    qset=tuple(sorted(sorted(range(12),key=lambda j:block_scores[j]['Qbenefit'],reverse=True)[:3]))
    alloc=[]
    with torch.no_grad():
        for high in itertools.combinations(range(12),3):
            for k in keys:named[k].copy_(quant[8 if int(k.split('.')[3]) in high else 4][k])
            met,arr=evaluate(cal[:4]);alloc.append({'high8_blocks':list(high),'cal_nll':met['nll']})
            if len(alloc)%50==0:print('allocation',len(alloc),flush=True)
    winner=tuple(min(alloc,key=lambda r:r['cal_nll'])['high8_blocks']);selected=[]
    for label,high in [('joint_calibration_optimum',winner),('pruning_reuse',pset),('quantization_benefit',qset)]:
        with torch.no_grad():
            for k in keys:named[k].copy_(quant[8 if int(k.split('.')[3]) in high else 4][k])
        met,arr=evaluate(test);selected.append({'method':label,'high8_blocks':list(high),**met});samples[label]=arr;print(label,met,flush=True)
    restore()
    out={'model':'facebook/opt-125m','model_revision':MODEL.name,'dataset':'Salesforce/wikitext/wikitext-2-raw-v1','data_revision':DATA.parent.name,'data':meta,
         'baseline_cal':baseline_cal,'baseline_test':baseline_test,'tensors':rows,'channels':channels,'global_quantization':global_rows,
         'tensor_rho_P_Q4':rho([r['prune'] for r in rows],[r['q4'] for r in rows]),
         'channel_rho_P_Q4':rho([r['prune'] for r in channels],[r['q4'] for r in channels]),
         'allocations':alloc,'selected':selected,'protocol':{'context':256,'stride':256,'tokenizer_add_special_tokens':False,'targets_per_block':255,
          'ranking_cal_blocks':4,'allocation_cal_blocks':4,'test':'all complete official test blocks','precision':'FP32;TF32 off',
          'pruning_channel_bias':'zeroed for pruning,FP retained for quantization; operator support differs and is explicit',
          'scope':'one pretrained model, no training-seed replication; only MLP weights quantized; otherweights andbiasesFP; equal-size bit assignments'},'seconds':time.time()-t}
    (ROOT/'transformer_replication.json').write_text(json.dumps(out,indent=2));np.savez_compressed(ROOT/'transformer_token_blocks.npz',validation_cal=cal.numpy(),test=test.numpy())
    np.savez_compressed(ROOT/'transformer_test_block_losses.npz',**samples)
    print('COMPLETE',out['tensor_rho_P_Q4'],out['channel_rho_P_Q4'],out['seconds'],flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--model-path',default=str(MODEL))
    parser.add_argument('--data-path',default=str(DATA))
    args=parser.parse_args();MODEL=Path(args.model_path);DATA=Path(args.data_path)
    main()

"""Missing OPT controls: measured W5 allocation and exact rounded 30% quota transfer."""
import sys, json, time, os
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'revision'))
sys.path.insert(0,str(R.parent))
from cache_names import cache_key, cache_path as named_cache_path
import transformer_replication as tr
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from transformers import AutoTokenizer,AutoModelForCausalLM
from transformer_extension import exact_dp, METHODS, atomic_json
from transformer_extension_stats import block_counts
C=R/'transformer_completion_cache';BITS=[3,4,5,6,8]
def main():
 start=time.perf_counter();C.mkdir(exist_ok=True)
 source=R/'transformer_checks.json';prior=json.loads(source.read_text());old=prior['per_output_channel_extension'];archive=json.loads((R/'transformer_checks_tensor_wide_archive.json').read_text())
 tok=AutoTokenizer.from_pretrained(tr.MODEL,local_files_only=True)
 def tokens(split):
  text='\n\n'.join(pq.read_table(tr.DATA/(split+'-00000-of-00001.parquet'),columns=['text']).column('text').to_pylist());v=tok(text,return_tensors='pt',add_special_tokens=False)['input_ids'][0];return v[:len(v)//256*256].reshape(-1,256)
 test=tokens('test');cal=torch.from_numpy(np.load(R/'transformer_calibration.npz')['union_blocks']);local=[np.searchsorted(archive['calibration_union_indices'],d) for d in archive['calibration_indices']]
 manifest={'version':1,'bits':BITS,'cap':5,'sparsity':.3}
 if (C/'manifest.json').exists():assert json.loads((C/'manifest.json').read_text())==manifest
 else:atomic_json(C/'manifest.json',manifest)
 m=AutoModelForCausalLM.from_pretrained(tr.MODEL,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').cuda().eval().requires_grad_(False)
 named=dict(m.named_parameters());keys=old['mlp_matrix_order'];allkeys=old['matrix_order'];saved={k:named[k].detach().cpu().clone() for k in allkeys}
 batch=json.loads((R/'transformer_completion_timing.json').read_text())['chosen']['decoder_batch']
 gpu={id(t):t.cuda() for t in [test,cal]}
 @torch.inference_mode()
 def evaluate(t):
  out=[]
  for v in gpu[id(t)].split(batch):
   h=m.model.decoder(input_ids=v,use_cache=False).last_hidden_state
   for hh,y in zip(h.split(2),v.split(2)):
    z=m.lm_head(hh[:,:-1]);out.append(F.cross_entropy(z.reshape(-1,z.shape[-1]),y[:,1:].reshape(-1),reduction='none').reshape(len(y),-1).mean(1))
  return torch.cat(out).cpu().numpy().astype(np.float64)
 def cached(tag,t):
  p=named_cache_path(C,tag)
  if p.exists():v=np.load(p)
  else:
   v=evaluate(t)
   with p.with_suffix('.tmp').open('wb') as f:np.save(f,v)
   os.replace(p.with_suffix('.tmp'),p)
  assert v.shape==(len(t),) and np.isfinite(v).all();return v
 @torch.no_grad()
 def restore():
  for k in allkeys:named[k].copy_(saved[k])
 def event(stage,**kw):print(json.dumps({'stage':stage,'seconds':time.perf_counter()-start,**kw}),flush=True)
 arrays=dict(np.load(R/'transformer_extension_samples.npz'));base=arrays['baseline_cal'];fp=arrays['baseline_test'];check=evaluate(cal)
 assert abs(check-base).max()<2e-6
 quant_errors={};rows_by_key={r['tensor']:r for r in old['matrices']}
 for i,k in enumerate(keys):
  q=tr.qweight(saved[k],5,'channel');quant_errors[k]=float((q.double()-saved[k].double()).square().sum())
  with torch.no_grad():named[k].copy_(q)
  try:arrays[f'matrix{allkeys.index(k)}_q5']=cached('isolated5:'+k,cal)-base
  finally:restore()
  event('isolated W5',completed=i+1,total=24)
 trace={r['tensor']:r for r in archive['loss_Hessian_trace']};bit_rows=[];new_arrays={}
 for draw,ix in enumerate(local):
  for method in METHODS+['native_quantization','uniform']:
   opts=[]
   for k in keys:
    row=rows_by_key[k]
    if method=='native_quantization':opts.append({b:float(arrays[f'matrix{allkeys.index(k)}_q{b}'][ix].mean()) for b in BITS})
    elif method=='HAWQ_loss_trace':opts.append({b:.5*max(0,trace[k]['per_draw_mean_diagonal'][draw])*(quant_errors[k] if b==5 else row['quantization_error_energy'][str(b)]) for b in BITS})
    elif method!='uniform':opts.append({b:max(0,row['scores_by_draw'][draw][method])*2.**(-2*b) for b in BITS})
   bits=[5]*24 if method=='uniform' else exact_dp(opts,[{b:b for b in BITS}]*24,120)
   tag='precision:'+','.join(map(str,bits));key='precision_'+cache_key(tag)
   if key not in new_arrays:
    with torch.no_grad():
     for k,b in zip(keys,bits):named[k].copy_(tr.qweight(saved[k],b,'channel'))
    try:new_arrays[key]=cached(tag,test)
    finally:restore()
   v=new_arrays[key];nper=saved[keys[0]].numel();scale=4*sum(saved[k].shape[0] for k in keys)
   bit_rows.append({'method':method,'calibration_draw':draw,'average_bit_cap':5,'bits':bits,'samples_key':key,'nll':float(v.mean()),'ppl':float(np.exp(v.mean())),'weight_payload_bytes':nper*sum(bits)//8,'scale_bytes':scale})
   event('W5 allocation',draw=draw,method=method,nll=float(v.mean()))
 orders={k:torch.argsort(w.abs().flatten(),stable=True) for k,w in saved.items()};sizes=np.array([saved[k].numel() for k in allkeys],dtype=np.int64);unit=int(sizes.min());factors=sizes//unit;total=int(sizes.sum());target=round(total*.3);native=[]
 for k,n in zip(allkeys,sizes):
  c=saved[k].double().flatten()[orders[k]].square().cumsum(0);native.append({u:0. if u==0 else float(c[int(n)*u//10-1]) for u in range(11)})
 sparse=[]
 for draw in range(3):
  for method in METHODS+['native_pruning','uniform']:
   opts=native if method=='native_pruning' else [{u:max(0,rows_by_key[k]['scores_by_draw'][draw][method])*(u/10)**2 for u in range(11)} for k in allkeys] if method!='uniform' else None
   quotas=[3]*72 if method=='uniform' else exact_dp(opts,[{u:int(f)*u for u in range(11)} for f in factors],int(factors.sum())*3)
   numer=sizes*np.array(quotas);counts=numer//10;left=target-int(counts.sum());order=np.argsort(-(numer%10),kind='stable');counts[order[:left]]+=1
   assert counts.sum()==target and np.all(counts<=sizes)
   tag='sparsity30:'+','.join(map(str,counts));key='sparsity30_'+cache_key(tag)
   if key not in new_arrays:
    with torch.no_grad():
     for k,n in zip(allkeys,counts):named[k].flatten()[orders[k][:int(n)].cuda()]=0
    try:new_arrays[key]=cached(tag,test)
    finally:restore()
   v=new_arrays[key];sparse.append({'method':method,'calibration_draw':draw,'nominal_tenth_quotas':quotas,'removed_per_matrix':counts.tolist(),'removed_weights':target,'total_eligible_weights':total,'eligible_linear_sparsity':target/total,'samples_key':key,'nll':float(v.mean()),'ppl':float(np.exp(v.mean()))})
   event('30 percent reverse transfer',draw=draw,method=method,nll=float(v.mean()))
 assert all(torch.equal(named[k].detach().cpu(),saved[k]) for k in allkeys)
 weights=block_counts(len(test),8,3000,771008)/len(test);summaries=[]
 for family,rows,ref in [('precision',bit_rows,'native_quantization'),('sparsity',sparse,'native_pruning')]:
  for method in METHODS+[ref,'uniform']:
   chosen=[next(r for r in rows if r['method']==method and r['calibration_draw']==d) for d in range(3)]
   vals=np.stack([new_arrays[r['samples_key']] for r in chosen]);row={'family':family,'budget':5 if family=='precision' else .3,'method':method,'mean_test_nll':float(vals.mean()),'ppl_from_mean_nll':float(np.exp(vals.mean()))}
   for reference,field in [('uniform','delta_nll_vs_uniform'),(ref,'decision_regret')]:
    refs=np.stack([new_arrays[next(r['samples_key'] for r in rows if r['method']==reference and r['calibration_draw']==d)] for d in range(3)]);delta=(vals-refs).mean(0)
    row[field]={'estimate':float(delta.mean()),'ci95':np.quantile(weights@delta,[.025,.975]).tolist()}
   summaries.append(row)
 uniform=next(r for r in bit_rows if r['method']=='uniform');result={'status':'complete','manifest':manifest,'baseline_test':old['baseline_test'],'protocol':{'quantizer':'per-output-channel symmetric RTN; TF32 off','bit_options':BITS,'calibration_draws':3,'item_selection':'unchanged 24 MLP matrices and 72 eligible linear matrices','test_selection':False,'CI':'3000 shared paired circular moving-block replicates, length 8; mean of three fixed calibration draws','sparsity_rounding':'Exact nearest-integer 30% global count. DP uses nominal tenth quotas, then largest-remainder integer rounding; native DP minimizes floor-count energy before <=1-weight per-matrix rounding. Existing 50% results use quarter quotas and remain separately labeled.'},'uniform5_usable':uniform['ppl']<=1.3*old['baseline_test']['ppl'],'usability_threshold':1.3*old['baseline_test']['ppl'],'bit_decisions':bit_rows,'sparsity_decisions':sparse,'decision_summary':summaries,'measurement_seconds_this_invocation':time.perf_counter()-start}
 np.savez_compressed(R/'transformer_completion_samples.npz',**new_arrays,**{f'matrix{allkeys.index(k)}_q5':arrays[f'matrix{allkeys.index(k)}_q5'] for k in keys})
 atomic_json(R/'transformer_completion.json',result);event('OPT missing controls complete',uniform5_ppl=uniform['ppl'],usable=result['uniform5_usable'])
if __name__=='__main__':main()

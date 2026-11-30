"""Read-only decision enumeration for a conservative count of new OPT test passes."""
import sys,json,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'revision'))
import transformer_replication as tr
import torch
from transformers import AutoModelForCausalLM
from transformer_extension import exact_dp,METHODS,atomic_json

def main():
 started=time.perf_counter();old=json.loads((R/'transformer_checks.json').read_text())['per_output_channel_extension'];arc=json.loads((R/'transformer_checks_tensor_wide_archive.json').read_text());traces={r['tensor']:r for r in arc['loss_Hessian_trace']};rows={r['tensor']:r for r in old['matrices']};keys=old['mlp_matrix_order'];allkeys=old['matrix_order'];bits=[3,4,5,6,8]
 m=AutoModelForCausalLM.from_pretrained(tr.MODEL,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').eval().requires_grad_(False);saved=dict(m.named_parameters())
 energy={k:float((tr.qweight(saved[k],5,'channel').double()-saved[k].double()).square().sum()) for k in keys};precision=set()
 for draw in range(3):
  for method in METHODS+['uniform']:
   if method=='uniform':choice=[5]*24
   else:
    opts=[]
    for k in keys:
     if method=='HAWQ_loss_trace':opts.append({b:.5*max(0,traces[k]['per_draw_mean_diagonal'][draw])*(energy[k] if b==5 else rows[k]['quantization_error_energy'][str(b)]) for b in bits})
     else:opts.append({b:max(0,rows[k]['scores_by_draw'][draw][method])*2.**(-2*b) for b in bits})
    choice=exact_dp(opts,[{b:b for b in bits}]*24,120)
   precision.add(tuple(choice))
 sizes=np.array([saved[k].numel() for k in allkeys]);factors=sizes//sizes.min();native=[]
 for k,n in zip(allkeys,sizes):
  w=saved[k].flatten();order=torch.argsort(w.abs(),stable=True);c=w[order].double().square().cumsum(0);native.append({u:0. if u==0 else float(c[int(n)*u//10-1]) for u in range(11)})
 sparse=set()
 for draw in range(3):
  for method in METHODS+['native_pruning','uniform']:
   opts=native if method=='native_pruning' else [{u:max(0,rows[k]['scores_by_draw'][draw][method])*(u/10)**2 for u in range(11)} for k in allkeys] if method!='uniform' else None
   quotas=[3]*72 if method=='uniform' else exact_dp(opts,[{u:int(f)*u for u in range(11)} for f in factors],int(factors.sum())*3)
   numer=sizes*np.array(quotas);counts=numer//10;left=round(int(sizes.sum())*.3)-int(counts.sum());counts[np.argsort(-(numer%10),kind='stable')[:left]]+=1;sparse.add(tuple(map(int,counts)))
 result={'status':'complete','known_unique_precision_assignments':len(precision),'unknown_native_precision_upper_bound':3,'unique_sparsity_assignments':len(sparse),'total_test_passes_upper_bound':len(precision)+3+len(sparse),'isolated_calibration_passes':24,'elapsed_seconds':time.perf_counter()-started,'precision_choices':[list(x) for x in sorted(precision)],'sparsity_choices':[list(x) for x in sorted(sparse)]}
 atomic_json(R/'transformer_completion_plan.json',result);print(json.dumps({k:v for k,v in result.items() if not k.endswith('_choices')}),flush=True)
if __name__=='__main__':main()

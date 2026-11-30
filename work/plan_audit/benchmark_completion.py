"""Offline timing control for the missing OPT decisions; no model fitting."""
import sys,time,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent/'revision'))
import transformer_replication as tr
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

def main():
 began=time.perf_counter();m=AutoModelForCausalLM.from_pretrained(tr.MODEL,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').cuda().eval().requires_grad_(False)
 tokens=torch.from_numpy(np.load(R/'transformer_calibration.npz')['union_blocks'][:48]).cuda()
 @torch.inference_mode()
 def evaluate(batch):
  out=[]
  for x in tokens.split(batch):
   hidden=m.model.decoder(input_ids=x,use_cache=False).last_hidden_state
   for h,y in zip(hidden.split(2),x.split(2)):
    z=m.lm_head(h[:,:-1]);out.append(F.cross_entropy(z.reshape(-1,z.shape[-1]),y[:,1:].reshape(-1),reduction='none').reshape(len(y),-1).mean(1))
  return torch.cat(out).cpu().numpy().astype(np.float64)
 reference=evaluate(2);rows=[]
 for batch in [2,4,8,12,16]:
  evaluate(batch);torch.cuda.synchronize();start=time.perf_counter();values=evaluate(batch);torch.cuda.synchronize()
  row={'decoder_batch':batch,'head_batch':2,'sequences':48,'seconds':time.perf_counter()-start,'max_loss_difference':float(abs(values-reference).max()),'GPU_peak_bytes':torch.cuda.max_memory_allocated()};rows.append(row);print(json.dumps(row),flush=True)
 choice=min((r for r in rows if r['max_loss_difference']<2e-6),key=lambda r:r['seconds'])
 result={'status':'complete','rows':rows,'chosen':choice,'TF32':False,'elapsed_seconds':time.perf_counter()-began,'test_sequences':1123,'projected_test_pass_seconds':choice['seconds']*1123/48}
 (R/'transformer_completion_timing.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()

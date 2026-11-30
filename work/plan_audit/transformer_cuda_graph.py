"""Replay the unchanged FP32 inference kernels with static batch size two."""
import torch
import torch.nn.functional as F

def install_capture_safe_attention(model):
    """Preallocate the unchanged FP32 attention floor instead of H2D each call.

    transformers 4.48 eager OPT creates this scalar via torch.tensor inside
    every attention forward, which synchronizes and is not graph-capturable.
    The same torch.max operation and identical scalar value are retained.
    No installed package files are modified.
    """
    import inspect,textwrap,types
    attention=model.model.decoder.layers[0].self_attn
    original=type(attention).forward
    source=textwrap.dedent(inspect.getsource(original))
    needle='torch.tensor(torch.finfo(attn_weights.dtype).min, device=attn_weights.device)'
    assert source.count(needle)==1
    namespace=dict(original.__globals__)
    exec(source.replace(needle,'self._audit_attention_floor'),namespace)
    for block in model.model.decoder.layers:
        attn=block.self_attn;w=attn.q_proj.weight
        attn.register_buffer('_audit_attention_floor',torch.tensor(torch.finfo(w.dtype).min,device=w.device),persistent=False)
        attn.forward=types.MethodType(namespace['forward'],attn)

class LossGraph:
    def __init__(self,model,tail,tokens,hidden=None,start=None):
        self.tokens=tokens.clone();self.hidden=None if hidden is None else hidden.clone()
        def forward():
            h=model.model.decoder(input_ids=self.tokens,use_cache=False).last_hidden_state if self.hidden is None else tail(self.hidden,start)
            z=model.lm_head(h[:,:-1])
            return F.cross_entropy(z.reshape(-1,z.shape[-1]),self.tokens[:,1:].reshape(-1),reduction='none').reshape(len(self.tokens),-1).mean(1)
        for _ in range(3):forward()
        torch.cuda.synchronize();self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.output=forward()
    def __call__(self,tokens,hidden=None):
        self.tokens.copy_(tokens)
        if self.hidden is not None:self.hidden.copy_(hidden)
        self.graph.replay()
        return self.output

def benchmark():
    import sys,time,json,gc
    from pathlib import Path
    root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent/'revision'))
    import transformer_replication as tr
    import numpy as np
    from transformers import AutoModelForCausalLM
    m=AutoModelForCausalLM.from_pretrained(tr.MODEL,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').cuda().eval().requires_grad_(False)
    cal=torch.from_numpy(np.load(root/'transformer_calibration.npz')['union_blocks'][:24]).cuda()
    def tail(h,start):
        dec=m.model.decoder;cm,_=dec._update_causal_mask(h,h.shape[:2],0);pos=torch.arange(h.shape[1],device=h.device).expand(h.shape[0],-1)
        for b in dec.layers[start:]:h=b(h,attention_mask=cm,position_ids=pos,use_cache=False)[0]
        if dec.final_layer_norm is not None:h=dec.final_layer_norm(h)
        if dec.project_out is not None:h=dec.project_out(h)
        return h
    rows=[]
    with torch.inference_mode():
        for start in [None,0,6,11]:
            hidden=None if start is None else torch.from_numpy(np.array(np.load(root/'transformer_cache'/f'prefix{start}.npy',mmap_mode='r')[:24])).cuda()
            def eager(i):
                v=cal[i:i+2];h=m.model.decoder(input_ids=v,use_cache=False).last_hidden_state if hidden is None else tail(hidden[i:i+2],start)
                z=m.lm_head(h[:,:-1]);return F.cross_entropy(z.reshape(-1,z.shape[-1]),v[:,1:].reshape(-1),reduction='none').reshape(2,-1).mean(1)
            refs=[eager(i).clone() for i in range(0,24,2)];torch.cuda.synchronize();t=time.perf_counter()
            for i in range(0,24,2):eager(i)
            torch.cuda.synchronize();eager_s=time.perf_counter()-t
            if start is None:install_capture_safe_attention(m)
            graph=LossGraph(m,tail,cal[:2],None if hidden is None else hidden[:2],start)
            actual=[graph(cal[i:i+2],None if hidden is None else hidden[i:i+2]).clone() for i in range(0,24,2)]
            error=float((torch.stack(actual)-torch.stack(refs)).abs().max());assert error<2e-6
            torch.cuda.synchronize();t=time.perf_counter()
            for i in range(0,24,2):graph(cal[i:i+2],None if hidden is None else hidden[i:i+2])
            torch.cuda.synchronize();graph_s=time.perf_counter()-t
            layer=0 if start is None else start;w=m.model.decoder.layers[layer].fc2.weight;saved=w[:,0].clone();w[:,0]=0
            changed_error=float((eager(0)-graph(cal[:2],None if hidden is None else hidden[:2])).abs().max());w[:,0].copy_(saved)
            assert changed_error<2e-6
            row={'start_layer':start,'eager_seconds':eager_s,'graph_seconds':graph_s,'max_loss_difference':error,'changed_weight_max_loss_difference':changed_error,'peak_MB':torch.cuda.max_memory_allocated()/2**20}
            print(json.dumps(row),flush=True);rows.append(row)
            del graph,refs,actual,hidden;gc.collect();torch.cuda.empty_cache()
    (root/'transformer_extension_cache'/'cuda_graph_validation.json').write_text(json.dumps(rows,indent=2),encoding='utf8')

if __name__=='__main__':benchmark()

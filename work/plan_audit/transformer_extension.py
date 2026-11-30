"""Offline extension; legacy observations remain immutable and separately archived.

All interventions use floating-point kernels with simulated quantized weights.
No test observations enter scores, DP objectives, or quantizer scales.
"""
from pathlib import Path
import sys, json, time, os
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'revision'))
sys.path.insert(0,str(R.parent))
from cache_names import cache_key, cache_path as named_cache_path
import transformer_replication as tr
import numpy as np
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from transformers import AutoTokenizer,AutoModelForCausalLM
from metrics import dump

METHODS=['magnitude','reconstruction_OBD','HAWQ_loss_trace','P20_actual','Wanda','AWQ_style']
BITS=[2,3,4,6,8]
CACHE=R/'transformer_extension_cache'


def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp');dump(tmp,obj);os.replace(tmp,path)

def exact_dp(options,costs,target):
    """Exact used budget, deterministic lexicographic tie breaking."""
    state={0:(0.,[])}
    for opts,units in zip(options,costs):
        nxt={}
        for used,(value,path) in state.items():
            for action,price in sorted(units.items()):
                u=used+price
                if u>target:continue
                candidate=(value+float(opts[action]),path+[action])
                if u not in nxt or candidate<nxt[u]:nxt[u]=candidate
        state=nxt
    if target not in state:raise ValueError('Unreachable exact budget')
    return state[target][1]

def main(model_path,data_path):
    started=time.time();CACHE.mkdir(exist_ok=True)
    legacy_path=R/'transformer_checks.json'
    archive=R/'transformer_checks_tensor_wide_archive.json'
    if not archive.exists():
        old=json.loads(legacy_path.read_text(encoding='utf8'))
        if 'per_output_channel_extension' in old:raise RuntimeError('Archive must predate extension')
        with archive.open('xb') as f:f.write(legacy_path.read_bytes())
    old=json.loads(archive.read_text(encoding='utf8'))
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    def tokenize(split):
        text='\n\n'.join(pq.read_table(Path(data_path)/(split+'-00000-of-00001.parquet'),columns=['text']).column('text').to_pylist())
        ids=tok(text,return_tensors='pt',add_special_tokens=False)['input_ids'][0]
        return ids[:len(ids)//256*256].reshape(-1,256)
    val,test=tokenize('validation'),tokenize('test')
    draws=[np.asarray(x) for x in old['calibration_indices']]
    union=np.asarray(old['calibration_union_indices']);local=[np.searchsorted(union,x) for x in draws];cal=val[union]
    prior_cal=np.load(R/'transformer_calibration.npz')
    assert np.array_equal(cal.numpy(),prior_cal['union_blocks'])
    fingerprint={'version':1,'context':256,'dtype':'float32_tf32off','channel_seed':772601,'channels_per_block':11,
        'quantizer':'symmetric_RTN_per_output_row_original_weight_max','bits':BITS,
        'bias_policy':'unchanged','sparsity':'72_linear_weights_exact_half'}
    fp=CACHE/'fingerprint.json'
    if fp.exists():assert json.loads(fp.read_text())==fingerprint
    else:atomic_json(fp,fingerprint)
    m=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').cuda().eval().requires_grad_(False)
    named=dict(m.named_parameters())
    keys=[f'model.decoder.layers.{j}.{fc}.weight' for j in range(12) for fc in ['fc1','fc2']]
    allkeys=[n+'.weight' for n,mod in m.named_modules() if n.startswith('model.decoder.layers.') and isinstance(mod,torch.nn.Linear)]
    assert len(keys)==24 and len(allkeys)==72
    saved={k:named[k].detach().cpu().clone() for k in allkeys}
    prefixes={j:np.load(R/'transformer_cache'/f'prefix{j}.npy',mmap_mode='r') for j in range(12)}
    token_gpu={id(cal):cal.cuda(),id(test):test.cuda()}
    gpu_prefix={'layer':None,'hidden':None}
    def progress(stage,**kw):
        obj={'stage':stage,'elapsed_seconds':round(time.time()-started,1),**kw}
        print(json.dumps(obj),flush=True);atomic_json(CACHE/'progress.json',obj)
    def tail(hidden,start):
        dec=m.model.decoder;shape=hidden.shape[:2];cm,_=dec._update_causal_mask(hidden,shape,0)
        pos=torch.arange(shape[1],device=hidden.device).expand(shape[0],-1)
        for block in dec.layers[start:]:hidden=block(hidden,attention_mask=cm,position_ids=pos,use_cache=False)[0]
        if dec.final_layer_norm is not None:hidden=dec.final_layer_norm(hidden)
        if dec.project_out is not None:hidden=dec.project_out(hidden)
        return hidden
    @torch.inference_mode()
    def evaluate(tokens,start=None):
        result=[]
        gpu_tokens=token_gpu.get(id(tokens))
        if gpu_tokens is None:gpu_tokens=tokens.cuda()
        if tokens is cal and start is not None and gpu_prefix['layer']!=start:
            gpu_prefix['hidden']=None;torch.cuda.empty_cache()
            gpu_prefix['hidden']=torch.from_numpy(np.array(prefixes[start])).cuda()
            gpu_prefix['layer']=start
        for offset in range(0,len(tokens),2):
            v=gpu_tokens[offset:offset+2]
            if tokens is cal and start is not None:
                h=tail(gpu_prefix['hidden'][offset:offset+len(v)],start)
            else:h=m.model.decoder(input_ids=v,use_cache=False).last_hidden_state
            z=m.lm_head(h[:,:-1]);loss=F.cross_entropy(z.reshape(-1,z.shape[-1]),v[:,1:].reshape(-1),reduction='none').reshape(len(v),-1)
            result.append(loss.mean(1))
        return torch.cat(result).cpu().numpy().astype(np.float64)
    def cache_path(tag):return named_cache_path(CACHE,tag,prefix='loss')
    def cached(tag,tokens,start=None):
        path=cache_path(tag)
        if path.exists():
            out=np.load(path);assert out.shape==(len(tokens),) and np.isfinite(out).all();return out
        torch.cuda.empty_cache();out=evaluate(tokens,start)
        assert np.isfinite(out).all()
        with path.with_suffix('.tmp').open('wb') as f:np.save(f,out)
        os.replace(path.with_suffix('.tmp'),path)
        return out
    @torch.no_grad()
    def restore(ks=allkeys):
        for k in ks:named[k].copy_(saved[k])
    # Verify cached-prefix identity against this exact checkpoint before reuse.
    checks=[]
    with torch.inference_mode():
        full=m.model.decoder(input_ids=cal[:2].cuda(),use_cache=False).last_hidden_state
        for j in range(12):
            error=float((full-tail(torch.from_numpy(np.array(prefixes[j][:2])).cuda(),j)).abs().max())
            assert error<2e-5;checks.append(error)
        direct=m(cal[:2].cuda(),use_cache=False).logits
        reference=F.cross_entropy(direct[:,:-1].reshape(-1,direct.shape[-1]),cal[:2,1:].cuda().reshape(-1),reduction='none').reshape(2,-1).mean(1).cpu().numpy()
    assert np.max(abs(reference-evaluate(cal[:2])))<2e-6
    del full,direct,reference;torch.cuda.empty_cache()
    base=cached('baseline_cal',cal);base_test=cached('baseline_test',test)
    assert np.max(abs(base-np.load(R/'transformer_cache'/'baseline_cal.npy')))<2e-5
    transfer_check=CACHE/'transfer_optimization_validation.json'
    if not transfer_check.exists():
        tic=time.perf_counter();trial=evaluate(cal,0);elapsed=time.perf_counter()-tic
        error=float(np.max(abs(trial-base)));assert error<2e-6
        atomic_json(transfer_check,{'sequences':len(cal),'max_loss_difference':error,'seconds':elapsed,'optimization':'GPU resident inputs and one final loss transfer; unchanged FP32 kernels'})
    arrays={'baseline_cal':base,'baseline_test':base_test}
    progress('verified baseline',test_nll=float(base_test.mean()),test_ppl=float(np.exp(base_test.mean())))
    # Actual mean absolute activations are required for AWQ-style scores.
    abs_path=CACHE/'input_mean_abs.npz'
    if not abs_path.exists():
        acc={k:[] for k in allkeys};hooks=[]
        def hook(k):
            def collect(module,args):
                x=args[0].detach().reshape(-1,256,args[0].shape[-1]);acc[k].append(x.abs().mean(1).cpu().numpy())
            return collect
        for k in allkeys:hooks.append(m.get_submodule(k.rsplit('.',1)[0]).register_forward_pre_hook(hook(k)))
        try:evaluate(cal)
        finally:
            for h in hooks:h.remove()
        np.savez_compressed(abs_path,**{k:np.concatenate(v) for k,v in acc.items()})
    abs_inputs=dict(np.load(abs_path));second=dict(np.load(R/'transformer_input_second_moments.npz'))
    traces={r['tensor']:r for r in old['loss_Hessian_trace']}
    orders={};tensor_rows=[]
    for ki,k in enumerate(allkeys):
        w=saved[k];orders[k]=torch.argsort(w.abs().flatten(),stable=True)
        quant_errors={}
        for b in BITS:
            q=tr.qweight(w,b,'channel');quant_errors[str(b)]=float((q-w).square().sum())
            if k in keys:
                tag=f'matrix:{k}:q{b}:channel'
                if not cache_path(tag).exists():
                    with torch.no_grad():named[k].copy_(q)
                try:arrays[f'matrix{ki}_q{b}']=cached(tag,cal,int(k.split('.')[3]))-base
                finally:restore([k])
        # Legacy P20 has exactly the same within-matrix magnitude mask.
        if k in keys:
            p20=np.load(R/'transformer_cache'/f'tensor{keys.index(k)}_P20.npy')-base
        else:
            tag=f'matrix:{k}:P20'
            if not cache_path(tag).exists():
                with torch.no_grad():named[k].flatten()[orders[k][:w.numel()//5].cuda()]=0
            try:p20=cached(tag,cal,int(k.split('.')[3]))-base
            finally:restore([k])
        arrays[f'matrix{ki}_P20']=p20
        e=w.double().square().sum(0).numpy();a=w.double().abs().sum(0).numpy()
        scores=[]
        for di,ix in enumerate(local):
            h=second[k][ix].mean(0,dtype=np.float64);act=abs_inputs[k][ix].mean(0,dtype=np.float64)
            scores.append({'magnitude':float(e.sum()),'reconstruction_OBD':float(.5*np.dot(e,h)),
                'Wanda':float(np.dot(a,np.sqrt(128*256*h))),'AWQ_style':float(w.shape[0]*act.sum()),
                'HAWQ_loss_trace':float(.5*traces[k]['per_draw_mean_diagonal'][di]*quant_errors['4']),
                'P20_actual':float(p20[ix].mean())})
        tensor_rows.append({'tensor':k,'n':w.numel(),'shape':list(w.shape),'quantization_error_energy':quant_errors,'scores_by_draw':scores})
        progress('matrix interventions',completed=ki+1,total=72)
    # 11 channels per block; a coupled support never crosses a residual addition.
    rng=np.random.default_rng(772601);candidates=[]
    prior_channels={(row['layer'],row['channel']):i for i,row in enumerate(old['channels'])}
    for j in range(12):
        retained=[ch for layer,ch in prior_channels if layer==j]
        available=np.setdiff1d(np.arange(3072),retained)
        chosen=retained+rng.choice(available,11-len(retained),replace=False).tolist()
        candidates.extend((j,int(ch)) for ch in sorted(chosen))
    assert set(prior_channels).issubset(candidates) and len(candidates)==132
    candidate_path=CACHE/'channel_candidates.json'
    manifest={'seed':772601,'retained_original_channels':16,'channels':[list(x) for x in candidates]}
    if candidate_path.exists():assert json.loads(candidate_path.read_text())==manifest
    else:atomic_json(candidate_path,manifest)
    channel_rows=[]
    for ci,(j,ch) in enumerate(candidates):
        k1=f'model.decoder.layers.{j}.fc1.weight';k2=f'model.decoder.layers.{j}.fc2.weight'
        w1,w2=saved[k1],saved[k2];v=torch.cat([w1[ch],w2[:,ch]])
        p20_order=torch.argsort(v.abs(),stable=True)[:v.numel()//5]
        err={};reused_actions=[]
        for action in ['P_weights','P20','Q4_tensor','Q4_channel']:
            tag=f'channel:{j}:{ch}:{action}'
            if action.startswith('Q'):
                mode=action.split('_')[1]
                # Full original matrices define fixed scales; only selected support changes.
                q1=tr.qweight(w1,4,mode)[ch];q2=tr.qweight(w2,4,mode)[:,ch]
                err[mode]=[float((q1-w1[ch]).square().sum()),float((q2-w2[:,ch]).square().sum())]
            legacy_action=(j,ch) in prior_channels and action!='P20'
            if legacy_action and action.startswith('Q'):
                # The old evaluator formed RTN weights on CUDA; this extension
                # forms them on CPU. Reuse only bitwise-identical grid values.
                legacy_action=torch.equal(q1,tr.qweight(w1.cuda(),4,mode)[ch].cpu()) and torch.equal(q2,tr.qweight(w2.cuda(),4,mode)[:,ch].cpu())
            if not cache_path(tag).exists() and not legacy_action:
                with torch.no_grad():
                    if action=='P_weights':named[k1][ch]=0;named[k2][:,ch]=0
                    elif action=='P20':
                        p=v.clone();p[p20_order]=0;named[k1][ch].copy_(p[:768]);named[k2][:,ch].copy_(p[768:])
                    else:named[k1][ch].copy_(q1);named[k2][:,ch].copy_(q2)
            try:
                if legacy_action:
                    arrays[f'channel{ci}_{action}']=np.load(R/'transformer_cache'/f'channel{prior_channels[(j,ch)]}_{action}.npy')-base
                    reused_actions.append(action)
                else:arrays[f'channel{ci}_{action}']=cached(tag,cal,j)-base
            finally:restore([k1,k2])
        channel_rows.append({'layer':j,'channel':ch,'support_weights':v.numel(),'P20_removed':len(p20_order),'Q4_error_energies':err,'reused_legacy_actions':reused_actions})
        progress('coupled channel interventions',completed=ci+1,total=len(candidates))
    # Exact payload budgets: all 24 matrices have the same number of weights.
    matrix_map={row['tensor']:row for row in tensor_rows};nper=saved[keys[0]].numel()
    assert all(saved[k].numel()==nper for k in keys)
    scale_bytes=4*sum(saved[k].shape[0] for k in keys)
    bits_rows=[]
    for di,ix in enumerate(local):
        for avg in [3,4]:
            rules={name:[] for name in METHODS+['native_quantization']}
            for k in keys:
                row=matrix_map[k];ki=allkeys.index(k)
                for name in rules:
                    if name=='native_quantization':cost={b:float(arrays[f'matrix{ki}_q{b}'][ix].mean()) for b in BITS}
                    elif name=='HAWQ_loss_trace':cost={b:.5*max(0,traces[k]['per_draw_mean_diagonal'][di])*row['quantization_error_energy'][str(b)] for b in BITS}
                    else:cost={b:max(0,row['scores_by_draw'][di][name])*2.**(-2*b) for b in BITS}
                    rules[name].append(cost)
            choices={name:exact_dp(cost,[{b:b for b in BITS}]*24,24*avg) for name,cost in rules.items()}
            choices['uniform']=[avg]*24
            for name,bits in choices.items():
                assert sum(bits)==24*avg
                tag='precision:'+','.join(map(str,bits));sample_key='precision_'+cache_key(tag)
                if sample_key not in arrays:
                    if not cache_path(tag).exists():
                        with torch.no_grad():
                            for k,b in zip(keys,bits):named[k].copy_(tr.qweight(saved[k],b,'channel'))
                    try:arrays[sample_key]=cached(tag,test)
                    finally:restore(keys)
                arr=arrays[sample_key]
                bits_rows.append({'calibration_draw':di,'method':name,'average_bit_cap':avg,'bits':bits,'used_bit_units':sum(bits),
                    'weight_payload_bytes':nper*sum(bits)//8,'scale_bytes':scale_bytes,'MLP_payload_plus_scales_bytes':nper*sum(bits)//8+scale_bytes,
                    'samples_key':sample_key,'nll':float(arr.mean()),'ppl':float(np.exp(arr.mean()))})
                progress('precision test',draw=di,average_bit_cap=avg,method=name,nll=float(arr.mean()))
    # Exact half sparsity, identical within-matrix magnitude ordering for every rule.
    total=sum(w.numel() for w in saved.values());unit=min(w.numel() for w in saved.values())//4
    factors=[saved[k].numel()//4//unit for k in allkeys];target=total//2//unit
    native_cost=[]
    for k in allkeys:
        cumulative=saved[k].double().flatten()[orders[k]].square().cumsum(0)
        native_cost.append({u:0. if u==0 else float(cumulative[saved[k].numel()*u//4-1]) for u in range(5)})
    sparse_rows=[]
    for di in range(3):
        for name in METHODS+['native_pruning','uniform']:
            if name=='uniform':quotas=[2]*72
            else:
                opts=native_cost if name=='native_pruning' else [{u:max(0,row['scores_by_draw'][di][name])*(u/4)**2 for u in range(5)} for row in tensor_rows]
                quotas=exact_dp(opts,[{u:u*f for u in range(5)} for f in factors],target)
            assert sum(u*f for u,f in zip(quotas,factors))==target
            tag='sparsity:'+','.join(map(str,quotas));sample_key='sparsity_'+cache_key(tag)
            if sample_key not in arrays:
                if not cache_path(tag).exists():
                    with torch.no_grad():
                        for k,u in zip(allkeys,quotas):named[k].flatten()[orders[k][:saved[k].numel()*u//4].cuda()]=0
                try:arrays[sample_key]=cached(tag,test)
                finally:restore()
            arr=arrays[sample_key]
            sparse_rows.append({'calibration_draw':di,'method':name,'removed_quarter_units':quotas,'removed_weights':total//2,
                'total_eligible_linear_weights':total,'eligible_linear_sparsity':.5,
                'removed_fraction_of_all_model_parameters':(total//2)/sum(p.numel() for p in m.parameters()),
                'samples_key':sample_key,'nll':float(arr.mean()),'ppl':float(np.exp(arr.mean()))})
            progress('sparsity test',draw=di,method=name,nll=float(arr.mean()))
    assert all(torch.equal(named[k].detach().cpu(),saved[k]) for k in allkeys)
    np.savez_compressed(R/'transformer_extension_samples.npz',**arrays)
    # Small sufficient weight coefficients for exact activation-score bootstrap.
    coeff={}
    for k in keys:
        coeff[k+'_abs_sum']=saved[k].double().abs().sum(0).numpy()
        coeff[k+'_sq_sum']=saved[k].double().square().sum(0).numpy()
    for ci,(j,ch) in enumerate(candidates):
        w1=saved[f'model.decoder.layers.{j}.fc1.weight'][ch].double()
        w2=saved[f'model.decoder.layers.{j}.fc2.weight'][:,ch].double()
        coeff[f'c{ci}_abs1']=w1.abs().numpy();coeff[f'c{ci}_sq1']=w1.square().numpy()
        coeff[f'c{ci}_abs2']=np.asarray(float(w2.abs().sum()));coeff[f'c{ci}_sq2']=np.asarray(float(w2.square().sum()))
    np.savez_compressed(CACHE/'score_coefficients.npz',**coeff)
    result={'fingerprint':fingerprint,'baseline_test':{'nll':float(base_test.mean()),'ppl':float(np.exp(base_test.mean()))},
        'protocol':{'validation_sequences':len(val),'calibration_draws':3,'calibration_sequences_per_draw':128,'calibration_union':len(union),
            'test_sequences':len(test),'prefix_hidden_max_errors':checks,'coupled_channels':132,'channels_per_block':11,
            'candidate_selection':'retain all 16 original channels, then sample without replacement within each block up to 11; seed 772601; reuse identical legacy P_weights/Q4 actions for those 16 only',
            'channel_support':'fc1 row and matching fc2 column only; biases unchanged in every intervention; original matrix scales frozen',
            'quantization':'signed symmetric nearest rounding, per output row; qmax=2^(b-1)-1; FP32 scales; no clipping search',
            'Wanda':'sum_ij |W_ij| sqrt(sum_over_128x256_calibration_tokens X_j^2); coupled supports use associated input activations',
            'AWQ_style':'sum_over_support E_token |X_input_column|; activation-only channel sensitivity, NOT full AWQ scaling/search',
            'magnitude':'sum of squared weights (legacy energy criterion)',
            'P20_actual':'signed calibration CE increase after zeroing floor(0.2*support_size) smallest absolute weights',
            'HAWQ_loss_trace':'reused grouped Hutchinson mean diagonal times measured quantization error energy / 2; not exact curvature',
            'precision_transfer':'magnitude/reconstruction/Wanda/AWQ/P20 scalar times 2^(-2b); native uses measured isolated Q losses; HAWQ uses actual error energy',
            'negative_scores':'retained for correlations; negative transfer scores and HAWQ traces clipped to zero ONLY in allocation objectives',
            'native_quantization':'exact DP on additive isolated calibration quantization CE; not a joint/test oracle',
            'native_pruning':'exact DP on cumulative squared magnitude removed, same five quotas and within-matrix magnitude masks; not a loss oracle',
            'sparsity_transfer':'sum score_l*(removed_fraction_l)^2; same magnitude masks for every method, including Wanda and AWQ; only quotas transferred',
            'storage_scope':'24 MLP weight payload plus 46080 FP32 output scales; same unmodified parameters excluded from every comparison; simulated quantization',
            'model_replicates':1,'test_selection':False},
        'matrix_order':allkeys,'mlp_matrix_order':keys,'channels':channel_rows,'matrices':tensor_rows,
        'bit_decisions':bits_rows,'sparsity_decisions':sparse_rows,'measurement_seconds_this_invocation':time.time()-started}
    atomic_json(CACHE/'measurements.json',result)
    # Statistics can resume independently without loading the model on the GPU.
    del m,named,saved;torch.cuda.empty_cache()
    from transformer_extension_stats import finish
    finish()
    progress('complete')

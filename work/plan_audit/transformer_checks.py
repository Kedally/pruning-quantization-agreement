"""128-sequence calibration resamples and bidirectional transfer on OPT-125M.

Offline only. One checkpoint; seeds specify calibration sampling, not training.
Precision budgets refer to 24 MLP matrices; sparsity quotas cover all 72
decoder linear weight matrices. --extension runs the expanded audit separately.
"""
from pathlib import Path
import sys, os, time, json, itertools
R=Path(__file__).parent;REV=R.parent/'revision';sys.path.insert(0,str(REV))
sys.path.insert(0,str(R.parent))
from cache_names import cache_key, cache_path as named_cache_path
import transformer_replication as tr
import numpy as np
import torch
import torch.nn.functional as F
import pyarrow.parquet as pq
from transformers import AutoTokenizer,AutoModelForCausalLM
from metrics import stats,paired_bootstrap,dump

def main(model_path,data_path):
    started=time.time();torch.set_num_threads(2)
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').cuda().eval().requires_grad_(False)
    def tokenize(split):
        path=Path(data_path)/(split+'-00000-of-00001.parquet');text='\n\n'.join(pq.read_table(path,columns=['text']).column('text').to_pylist())
        ids=tok(text,return_tensors='pt',add_special_tokens=False)['input_ids'][0];return ids[:len(ids)//256*256].reshape(-1,256)
    val=tokenize('validation');test=tokenize('test');draws=[np.sort(np.random.default_rng(s).choice(len(val),128,replace=False)) for s in [4701,4702,4703]]
    union=np.unique(np.concatenate(draws));local=[np.searchsorted(union,x) for x in draws];cal=val[union]
    cache=R/'transformer_cache';cache.mkdir(exist_ok=True)
    fingerprint={'version':2,'model_revision':Path(model_path).name,'bits':[2,3,4,6,8],'dtype':'float32_tf32off'}
    if (cache/'fingerprint.json').exists():assert json.loads((cache/'fingerprint.json').read_text())==fingerprint
    else:dump(cache/'fingerprint.json',fingerprint)
    prefixes={};active_layer=None;head_chunk=2;forward_checks=[];decoder_batch=2
    def tail(hidden,start_layer):
        dec=m.model.decoder;shape=hidden.shape[:2]
        cm,am=dec._update_causal_mask(hidden,shape,0)
        pos=torch.arange(shape[1],device=hidden.device).expand(shape[0],-1)
        for block in dec.layers[start_layer:]:hidden=block(hidden,attention_mask=cm,position_ids=pos,use_cache=False)[0]
        if dec.final_layer_norm is not None:hidden=dec.final_layer_norm(hidden)
        if dec.project_out is not None:hidden=dec.project_out(hidden)
        return hidden
    @torch.inference_mode()
    def evaluate(tokens,batch=None):
        out=[]
        if batch is None:batch=decoder_batch
        # Decoder then chunked LM head avoids keeping all vocabulary logits at once.
        offset=0
        for v in tokens.split(batch):
            v=v.cuda()
            if tokens is cal and active_layer is not None and active_layer in prefixes:
                hidden=tail(torch.from_numpy(np.array(prefixes[active_layer][offset:offset+len(v)])).cuda(),active_layer)
            else:hidden=m.model.decoder(input_ids=v,use_cache=False).last_hidden_state
            for h,y in zip(hidden.split(head_chunk),v.split(head_chunk)):
                z=m.lm_head(h[:,:-1]);ce=F.cross_entropy(z.reshape(-1,z.shape[-1]),y[:,1:].reshape(-1),reduction='none').reshape(len(y),-1)
                out.extend(ce.mean(1).cpu().tolist())
            offset+=len(v)
        return np.asarray(out,dtype=np.float64)
    def cached_evaluate(tag,tokens):
        path=cache/(tag+'.npy') if len(tag)<100 else named_cache_path(cache,tag)
        if path.exists():return np.load(path)
        torch.cuda.empty_cache()
        if tokens is test:print('LM TEST START',tag,'GPU_MB',round(torch.cuda.memory_allocated()/2**20),flush=True)
        arr=evaluate(tokens);np.save(path,arr);return arr
    base=cached_evaluate('baseline_cal',cal)
    # Prior exact same checkpoint, tokenization, context and FP32 protocol.
    base_test=np.load(REV/'transformer_test_block_losses.npz')['FP']
    assert len(base_test)==len(test)
    print('LM BASELINE',len(union),float(base_test.mean()),time.time()-started,flush=True)
    # Verify split decoder implementation against the original forward on fixed inputs.
    with torch.no_grad():
        v=val[:2].cuda();z=m(v,use_cache=False).logits;ref=F.cross_entropy(z[:,:-1].reshape(-1,z.shape[-1]),v[:,1:].reshape(-1),reduction='none').reshape(2,-1).mean(1).cpu().numpy()
    assert np.max(abs(ref-evaluate(val[:2])))<1e-6
    del z,v
    timings=[];reference=evaluate(val[:24])
    for batch in [1,2,4,6,12]:
        head_chunk=min(batch,3);torch.cuda.empty_cache();torch.cuda.synchronize();tic=time.time();trial=evaluate(val[:24],batch=batch);torch.cuda.synchronize()
        timings.append({'decoder_batch':batch,'head_chunk':head_chunk,'seconds':time.time()-tic,'max_loss_difference':float(np.max(abs(trial-reference)))})
    valid=[x for x in timings if x['max_loss_difference']<2e-6];choice=min(valid,key=lambda x:x['seconds']);head_chunk=choice['head_chunk'];decoder_batch=choice['decoder_batch']
    print('LM BATCH BENCHMARK',timings,'chosen',choice,flush=True)
    named=dict(m.named_parameters());keys=[f'model.decoder.layers.{j}.{fc}.weight' for j in range(12) for fc in ['fc1','fc2']]
    allkeys=[n+'.weight' for n,mod in m.named_modules() if n.startswith('model.decoder.layers.') and isinstance(mod,torch.nn.Linear)]
    assert len(allkeys)==72
    extras={k:named[k].detach().cpu().clone() for k in allkeys if k not in keys}
    saved={k:named[k].detach().clone() for k in keys};qs={}
    # Transfer each individual tensor immediately; never construct five whole
    # GPU banks simultaneously on a4GB device.
    for b in [2,3,4,6,8]:
        qs[b]={k:tr.qweight(saved[k],b).cpu() for k in keys}
        torch.cuda.empty_cache()
        print('LM QUANT BANK',b,'GPU_MB',round(torch.cuda.memory_allocated()/2**20),flush=True)
    @torch.no_grad()
    def restore():
        for k in keys:named[k].copy_(saved[k])
    tensors=[];arrays={'baseline_cal':base,'baseline_test':base_test};recon={};hooks=[]
    # Exact local linear reconstruction H diagonal = E[x_j^2], not loss Hessian.
    accum={k:[] for k in allkeys}
    def makehook(k):
        def hook(module,args):
            x=args[0].detach().reshape(-1,256,args[0].shape[-1]);accum[k].append(x.square().mean(1).cpu().numpy())
        return hook
    for k in allkeys:hooks.append(m.get_submodule(k.rsplit('.',1)[0]).register_forward_pre_hook(makehook(k)))
    # Cache unchanged prefixes on disk; only layers affected by an intervention
    # and their downstream layers need to be rerun. Fixed FP32 activations.
    prefix_positions=[0]*12
    def prefix_hook(j):
        def hook(module,args):
            x=args[0].detach().cpu().numpy();a=prefix_positions[j];prefixes[j][a:a+len(x)]=x;prefix_positions[j]+=len(x)
        return hook
    for j,block in enumerate(m.model.decoder.layers):
        path=cache/f'prefix{j}.npy'
        prefixes[j]=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(cal),256,768))
        hooks.append(block.register_forward_pre_hook(prefix_hook(j)))
    evaluate(cal)
    for h in hooks:h.remove()
    for p in prefixes.values():p.flush()
    with torch.no_grad():
        full=m.model.decoder(input_ids=cal[:2].cuda(),use_cache=False).last_hidden_state
        for j in [0,3,7,11]:
            hh=tail(torch.from_numpy(np.array(prefixes[j][:2])).cuda(),j);err=float((full-hh).abs().max());assert err<2e-5
            forward_checks.append({'start_layer':j,'max_hidden_difference':err})
    for k in allkeys:
        recon[k]=np.concatenate(accum[k],axis=0)
        assert recon[k].shape==(len(cal),named[k].shape[1])
    orders={k:torch.argsort(saved[k].abs().flatten(),stable=True).cpu() for k in keys}
    torch.cuda.empty_cache();print('LM ORDERS READY',round(time.time()-started,1),flush=True)
    for ki,k in enumerate(keys):
        active_layer=int(k.split('.')[3])
        row={'tensor':k,'n':saved[k].numel(),'layer':int(k.split('.')[3]),'actions':{},'magnitude_energy':float(saved[k].square().sum())}
        for action in ['P_all','P20','q2','q3','q4','q6','q8']:
            with torch.no_grad():
                if action=='P_all':named[k].zero_()
                elif action=='P20':named[k].flatten()[orders[k][:saved[k].numel()//5].cuda()]=0
                else:named[k].copy_(qs[int(action[1:])][k])
            arr=cached_evaluate(f'tensor{ki}_{action}',cal)-base;arrays[f'tensor{ki}_{action}']=arr;row['actions'][action]=[float(arr[ix].mean()) for ix in local]
            with torch.no_grad():named[k].copy_(saved[k])
        row['reconstruction_OBD_energy']=[];row['input_second_moment_mean']=[]
        for ix in local:
            h=torch.from_numpy(recon[k][ix].mean(0)).cuda();row['reconstruction_OBD_energy'].append(float(.5*(saved[k].square()*h[None,:]).sum()));row['input_second_moment_mean'].append(float(h.mean()))
        row['input_abs_mean_proxy_note']='Second moment is curvature-only reconstruction baseline, not the AWQ algorithm.'
        row['error_energies']={str(b):float((qs[b][k].cuda()-saved[k]).square().sum()) for b in qs}
        tensors.append(row);print('LM TENSOR',ki,k,round(time.time()-started,1),flush=True)
        dump(R/'transformer_progress.json',{'stage':'tensor actions','completed_tensors':len(tensors),'total_tensors':24,'seconds':time.time()-started})
    channels=[];prior=json.loads((REV/'transformer_replication.json').read_text())['channels']
    for ci,old in enumerate(prior):
        j,ch=old['layer'],old['channel'];block=m.model.decoder.layers[j];k1=f'model.decoder.layers.{j}.fc1.weight';k2=f'model.decoder.layers.{j}.fc2.weight';bias=block.fc1.bias[ch].clone()
        active_layer=j
        row={'layer':j,'channel':ch,'actions':{}}
        for action in ['P_weights','P_with_bias','Q4_tensor','Q4_channel']:
            with torch.no_grad():
                if action.startswith('P'):
                    block.fc1.weight[ch]=0;block.fc2.weight[:,ch]=0
                    if action=='P_with_bias':block.fc1.bias[ch]=0
                else:
                    mode=action.split('_')[1];block.fc1.weight[ch]=tr.qweight(saved[k1],4,mode)[ch];block.fc2.weight[:,ch]=tr.qweight(saved[k2],4,mode)[:,ch]
            arr=cached_evaluate(f'channel{ci}_{action}',cal)-base;arrays[f'channel{ci}_{action}']=arr;row['actions'][action]=[float(arr[ix].mean()) for ix in local]
            with torch.no_grad():block.fc1.weight.copy_(saved[k1]);block.fc2.weight.copy_(saved[k2]);block.fc1.bias[ch]=bias
        channels.append(row);print('LM CHANNEL',ci,round(time.time()-started,1),flush=True)
    # Grouped HVPs estimate all72 diagonal-block traces. E[z_i'(Hz)_i]=tr(H_ii)
    # with independent directions inside each group and zeros outside it.
    # Within-group cross terms add MC variance, which is exposed.
    active_layer=None;ps=[named[k] for k in allkeys]
    probe_path=cache/'grouped_trace72.json';values=json.loads(probe_path.read_text()) if probe_path.exists() else []
    gen=torch.Generator(device='cuda')
    for start in range(len(values),len(cal)):
        row=[]
        # Three disjoint groups of four decoder blocks bound HVP memory. Zero
        # directions outside the active group preserve each block-trace target.
        for group in range(3):
            subset=ps[group*24:(group+1)*24]
            for p in subset:p.requires_grad_(True)
            gen.manual_seed(86001+start*3+group)
            directions=[torch.empty_like(p).bernoulli_(.5,generator=gen).mul_(2).sub_(1) for p in subset]
            v=cal[start:start+1].cuda();hh=torch.from_numpy(np.array(prefixes[group*4][start:start+1])).cuda();z=m.lm_head(tail(hh,group*4))
            loss=F.cross_entropy(z[:,:-1].reshape(-1,z.shape[-1]),v[:,1:].reshape(-1))
            gs=torch.autograd.grad(loss,subset,create_graph=True)
            linear=sum((g*d).sum() for g,d in zip(gs,directions));hvs=torch.autograd.grad(linear,subset)
            row.extend(float((d*hv).sum()) for d,hv in zip(directions,hvs))
            del z,loss,gs,linear,hvs,directions,hh
            for p in subset:p.requires_grad_(False)
        values.append(row)
        if len(values)%8==0:
            dump(probe_path,values);print('LM JOINT HESSIAN',len(values),'/',len(cal),round(time.time()-started,1),flush=True)
    dump(probe_path,values)
    for p in ps:p.requires_grad_(False)
    values=np.asarray(values);trace_map={}
    torch.cuda.empty_cache()
    for i,k in enumerate(allkeys):
        va=values[:,i];n=named[k].numel()
        trace_map[k]={'tensor':k,'trace':float(va.mean()),'mean_diagonal':float(va.mean()/n),'probe_values':va.tolist(),
                      'per_draw_trace':[float(va[ix].mean()) for ix in local],
                      'per_draw_mean_diagonal':[float(va[ix].mean()/n) for ix in local],
                      'per_draw_joint_example_probe_SE':[float(va[ix].std(ddof=1)/np.sqrt(len(ix))) for ix in local],
                      'calibration':'Three disjoint24-matrix HVP groups per sequence, zero directions outside each group; unbiased diagonal-block trace estimates. Each selector uses its same128-sequence sample. SE includes example, probe and within-group cross-block estimator variance.'}
    traces=[trace_map[k] for k in keys]
    # Budget: all24 matrices have equal element counts. Assign 2/3/4/6/8 bits
    # with an exact total bit-unit cap via dynamic programming; scales same count.
    def dp(costs,cap):
        state={0:(0.,[])}
        for opts in costs:
            nxt={}
            for used,(val,path) in state.items():
                for b,c in opts.items():
                    if used+b>cap:continue
                    cand=(val+c,path+[b]);prev=nxt.get(used+b)
                    if prev is None or (cand[0],cand[1])<(prev[0],prev[1]):nxt[used+b]=cand
            state=nxt
        used,(val,path)=min(state.items(),key=lambda item:(item[1][0],item[0],item[1][1]));return path,val,used
    decisions=[];testcache={};nper=saved[keys[0]].numel();assert all(saved[k].numel()==nper for k in keys)
    active_layer=None
    def test_bits(bits):
        tag='bits_'+'_'.join(map(str,bits))
        if tag not in testcache:
            with torch.no_grad():
                for k,b in zip(keys,bits):named[k].copy_(qs[b][k])
            arr=cached_evaluate(tag,test);arrays[tag]=arr;testcache[tag]={'nll':float(arr.mean()),'ppl':float(np.exp(arr.mean()))}
            restore()
        return testcache[tag]
    for seed in range(3):
        for avg in [3,4]:
            rules={name:[] for name in ['magnitude','reconstruction_OBD','HAWQ_loss_trace','isolated_Q','P20_actual']}
            for i,row in enumerate(tensors):
                for name in rules:
                    opts={}
                    for b in [2,3,4,6,8]:
                        if name=='isolated_Q':c=row['actions'][f'q{b}'][seed]
                        elif name=='HAWQ_loss_trace':c=.5*traces[i]['per_draw_mean_diagonal'][seed]*row['error_energies'][str(b)]
                        else:
                            energy=row['magnitude_energy'] if name=='magnitude' else row['reconstruction_OBD_energy'][seed] if name=='reconstruction_OBD' else max(0,row['actions']['P20'][seed])
                            c=energy*2.**(-2*b)
                        opts[b]=c
                    rules[name].append(opts)
            choices={name:dp(costs,24*avg)[0] for name,costs in rules.items()};choices['uniform']=[avg]*24
            # Action-aware greedy sequential update evaluates full-network losses
            # for promotions from the all2-bit point. To keep budget semantics
            # exact, use adjacent levels with cost and recompute after each choice.
            # This expensive full joint search is not claimed: isolated_Q is an
            # additive calibration selector, not a globally optimal loss oracle.
            for name,bits in choices.items():
                decisions.append({'calibration_draw':seed,'method':name,'average_bit_cap':avg,'bits':bits,'used_bit_units':sum(bits),
                                  'MLP_payload_plus_scales_bytes':(nper*sum(bits)+7)//8+24*4,**test_bits(bits)})
        print('LM BIT DECISIONS',seed,round(time.time()-started,1),flush=True)
    # Reverse transfer: exactly half of ALL72 attention+MLP linear weights removed.
    # Embeddings, biases and normalization parameters are excluded explicitly.
    # ordering within every matrix is fixed for all methods; only quotas differ.
    # Five allowed per-matrix quotas: 0,25,50,75,100%, equal matrix sizes.
    sparse=[];sparse_cache={};sparse_scores=[]
    for k in allkeys:
        w=named[k].detach();h=[torch.from_numpy(recon[k][ix].mean(0)).cuda() for ix in local]
        sparse_scores.append({'tensor':k,'n':w.numel(),'magnitude':float(w.square().sum()),
                              'reconstruction_OBD':[float(.5*(w.square()*a[None,:]).sum()) for a in h],
                              'Q4_error_energy':float((tr.qweight(w,4)-w).square().sum())})
        if k not in orders:orders[k]=torch.argsort(w.abs().flatten(),stable=True).cpu()
    total_linear=sum(r['n'] for r in sparse_scores);quarter_unit=min(r['n'] for r in sparse_scores)//4;target=total_linear//2//quarter_unit
    factors=[r['n']//4//quarter_unit for r in sparse_scores]
    for seed in range(3):
        for method in ['uniform','magnitude','reconstruction_OBD','HAWQ_loss_trace']:
            if method=='uniform':units=[2]*len(allkeys)
            else:
                energies=[]
                for row in sparse_scores:
                    if method=='magnitude':en=row['magnitude']
                    elif method=='reconstruction_OBD':en=row['reconstruction_OBD'][seed]
                    else:en=max(0,trace_map[row['tensor']]['per_draw_mean_diagonal'][seed])*row['Q4_error_energy']
                    energies.append(en)
                # Shared quadratic retention utility: maximize sum s_l*(1-r_l^2)
                # under exactly48 removed quarter-units. Explicit heuristic transfer.
                state={0:(0.,[])}
                for en,factor in zip(energies,factors):
                    nxt={}
                    for u,(v,path) in state.items():
                        for a in range(5):
                            used=u+a*factor
                            if used>target:continue
                            cand=(v+en*(a/4)**2,path+[a]);old=nxt.get(used)
                            if old is None or cand<old:nxt[used]=cand
                    state=nxt
                units=state[target][1]
            assert sum(u*f for u,f in zip(units,factors))==target;tag='sparse72_'+'_'.join(map(str,units))
            if tag not in sparse_cache:
                with torch.no_grad():
                    for k,u in zip(allkeys,units):named[k].flatten()[orders[k][:named[k].numel()*u//4].cuda()]=0
                arr=cached_evaluate(tag,test);arrays[tag]=arr;sparse_cache[tag]={'nll':float(arr.mean()),'ppl':float(np.exp(arr.mean()))};restore()
                with torch.no_grad():
                    for k,w in extras.items():named[k].copy_(w)
            sparse.append({'calibration_draw':seed,'method':method,'removed_quarter_units':units,'removed_weights':total_linear//2,
                           'total_eligible_linear_weights':total_linear,'eligible_linear_sparsity':.5,'removed_fraction_of_all_model_parameters':(total_linear//2)/sum(p.numel() for p in m.parameters()),**sparse_cache[tag]})
        print('LM SPARSITY DECISIONS',seed,round(time.time()-started,1),flush=True)
    correlations=[]
    for si,ix in enumerate(local):
        for b in [2,3,4,6,8]:
            for pa in ['P_all','P20']:
                p=np.stack([arrays[f'tensor{i}_{pa}'][ix] for i in range(24)]);q=np.stack([arrays[f'tensor{i}_q{b}'][ix] for i in range(24)])
                correlations.append({'draw':si,'kind':'tensor','P':pa,'Q':f'q{b}',**stats(p.mean(1),q.mean(1)),**paired_bootstrap(p,q,si+91,300)})
        for pa in ['P_weights','P_with_bias']:
            for qa in ['Q4_tensor','Q4_channel']:
                p=np.stack([arrays[f'channel{i}_{pa}'][ix] for i in range(16)]);q=np.stack([arrays[f'channel{i}_{qa}'][ix] for i in range(16)])
                correlations.append({'draw':si,'kind':'channel','P':pa,'Q':qa,**stats(p.mean(1),q.mean(1)),**paired_bootstrap(p,q,si+91,300)})
    result={'model':'facebook/opt-125m','model_revision':Path(model_path).name,'calibration_draw_seeds':[4701,4702,4703],'calibration_indices':[x.tolist() for x in draws],'calibration_union_indices':union.tolist(),
            'protocol':{'context':256,'stride':256,'scored_targets_per_sequence':255,'cal_sequences_per_draw':128,'cal_union_size':len(cal),
                        'model_replicates':1,'test_sequences':len(test),'test_selection':False,'Hessian_trace':'actual end-to-end CE, per-draw128 sequences with one independent probe per sequence; all data-aware methods use identical memberships',
                        'sparsity_denominator':'All72 decoder attention and MLP linear weight matrices. Embeddings, biases and normalization remain dense; whole-model fraction separately recorded.',
                        'native_HAWQ_scope':'Trace-error objective, no published activation search/retraining pipeline; reverse transfer is explicitly a quota heuristic',
                        'Wanda_OBD':'Reconstruction diagonal identity only. No equivalence claimed with end-to-end loss-Hessian OBD.',
                        'precision':'FP32; TF32 disabled. Dequantized weights use floating-point kernels.',
                        'allocation_oracle':'No global end-to-end optimum claimed. DP is exact only for the listed additive objectives.',
                        'decoder_forward_max_abs_loss_difference':float(np.max(abs(ref-evaluate(val[:2]))))},
            'baseline_test':{'nll':float(base_test.mean()),'ppl':float(np.exp(base_test.mean()))},'tensors':tensors,'channels':channels,'loss_Hessian_trace':list(trace_map.values()),'sparsity_layer_scores':sparse_scores,
            'correlations':correlations,'bit_decisions':decisions,'sparsity_decisions':sparse,'seconds':time.time()-started}
    result['protocol']['prefix_forward_checks']=forward_checks;result['protocol']['head_benchmarks']=timings
    dump(R/'transformer_checks.json',result);np.savez_compressed(R/'transformer_samples.npz',**arrays)
    np.savez_compressed(R/'transformer_calibration.npz',union_blocks=cal.numpy(),union_indices=union,**{f'draw{i}':x for i,x in enumerate(draws)})
    np.savez_compressed(R/'transformer_input_second_moments.npz',**recon)
    print('LM COMPLETE',time.time()-started,flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--model-path',default=str(tr.MODEL));p.add_argument('--data-path',default=str(tr.DATA))
    p.add_argument('--extension',action='store_true',help='Run the separately archived 132-channel/per-output-channel audit extension')
    a=p.parse_args()
    if a.extension:
        from transformer_extension import main as extension_main
        extension_main(a.model_path,a.data_path)
    else:main(a.model_path,a.data_path)

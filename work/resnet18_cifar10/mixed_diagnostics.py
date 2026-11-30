"""96 fixed items; CUDA FP32 except 6/8-bit scalar CE on CPU FP64.

GPU and CPU caches are deliberately separate. Exact-zero and dead-zone
interventions bypass forward evaluation before cache lookup.
"""
import copy, json, time
from pathlib import Path
import numpy as np
import torch
from .common import cache_path, BITS,atomic_json,cache_array,configure,event,quantize
from .model import rescale_internal,convolution_names
from .mixed_engine import InterventionEngine
from .expanded_diagnostics import fixed_candidates
from .statistics import comparison,prediction,within_layer_percentile

ALPHAS=(1.,.125,8.)

def displacement_kind(delta,w):
    if abs(delta)<1e-15:return 'zero'
    if abs(delta-(-w))<1e-15:return 'pruning_reuse'
    return 'measured'

def path_for(folder,tag):
    return cache_path(folder,tag,prefix='mixed')

def cpu64_pass(seed,xy,folder,candidates,threads=2,folded_model=None):
    """Spawn-safe CPU-only worker, across seeds; never creates a CUDA context."""
    from .training import load_seed
    from .model import fold_batchnorm
    started=time.perf_counter()
    if folded_model is None:
        configure(threads);m,_=load_seed(seed);folded=fold_batchnorm(m);del m
    else:
        # Prepared on the coordinator before training begins: no concurrent RNG
        # consumption by randomly initialized model constructors in CPU threads.
        folded=folded_model
        assert next(folded.parameters()).device.type=='cpu'
    folder=Path(folder);counts={'measured':0,'zero':0,'pruning_reuse':0,'cached':0}
    for alpha in ALPHAS:
        m=copy.deepcopy(folded);rescale_internal(m,alpha);engine=InterventionEngine(m,*xy,batch=16)
        for name,indices in candidates['coordinates'].items():
            w=m.get_submodule(name).weight;prefix=None;base=None
            for bit in (6,8):
                q=quantize(w,bit,'tensor').flatten()
                for index in indices:
                    original=float(w.flatten()[index]);delta=float(q[index])-original
                    kind=displacement_kind(delta,original);counts[kind]+=1
                    if kind!='measured':continue
                    path=path_for(folder,f'CPU64:{alpha:g}:{name}:{index}:q{bit}')
                    if path.exists():counts['cached']+=1;continue
                    if prefix is None:
                        prefix=engine.prefix(name);base=engine.baseline_from_prefix(prefix)
                    cache_array(path,lambda:engine.scalar(prefix,index,delta)-base,shape=(256,))
            del prefix,base
        del engine,m
    result={'seed':seed,'seconds':time.perf_counter()-started,'threads':threads,'counts':counts,
            'precision':'CPU float64, 6/8-bit scalar interventions only',
            'dead_zone_policy':'No CPU forward; main process reuses GPU FP32 pruning delta with explicit provenance.'}
    atomic_json(folder/'cpu64_worker.json',result);return result

def scalar_measurements(model,xy,folder,candidates,alpha=1.,seed=0):
    gpu_model=copy.deepcopy(model).float().cuda();engine=InterventionEngine(gpu_model,*xy,batch=8)
    rows=[];checks=[];counts={'zero':0,'pruning_reuse':0,'measured':0,'duplicate_reuse':0}
    for name,indices in candidates['coordinates'].items():
        prefix=engine.prefix(name);base=engine.baseline_from_prefix(prefix)
        w=gpu_model.get_submodule(name).weight.detach();w64=model.get_submodule(name).weight.detach()
        deriv=Path(folder)/f'GPU32_deriv_{alpha:g}_{name.replace(".","_")}.json'
        if deriv.exists():
            d=json.loads(deriv.read_text());assert d['indices']==indices;g,h=np.asarray(d['g']),np.asarray(d['Hii'])
        else:
            g,h=engine.derivatives(prefix,indices)
            atomic_json(deriv,{'indices':indices,'g':g.tolist(),'Hii':h.tolist(),'device':'cuda','dtype':'float32'})
        qs={b:quantize(w if b<6 else w64,b,'tensor').flatten() for b in BITS}
        check=engine.validate_scalar(prefix,indices[0],-float(w.flatten()[indices[0]]))
        checks.append({'layer':name,'direct_edit_max_loss_error':check,'tolerance':engine.tolerance})
        for j,index in enumerate(indices):
            original=float(w.flatten()[index]);original64=float(w64.flatten()[index])
            row={'id':f'{name}:{index}','layer':name,'index':index,'w':original,'w_float64':original64,
                 'g':float(g[j]),'Hii':float(h[j]),'magnitude':abs(original),'OBD':float(.5*h[j]*original**2),'actions':{}}
            measured=[]
            for action in ['P']+[f'q{b}' for b in BITS]:
                bit=None if action=='P' else int(action[1:]);cpu=bit in (6,8)
                original_here=original64 if cpu else original
                delta=-original_here if action=='P' else float(qs[bit][index])-original_here
                kind=displacement_kind(delta,original_here)
                if action=='P' and kind=='pruning_reuse':kind='measured'
                precision='CPU float64' if cpu else 'CUDA float32'
                if kind=='zero':change=np.zeros(256,dtype=np.float64);precision='exact zero; no forward'
                elif kind=='pruning_reuse':
                    change=np.asarray(row['actions']['P']['per_image_delta_ce']);precision='reused CUDA float32 pruning'
                elif not cpu and any(abs(delta-d)<1e-15 for d,_ in measured):
                    change=next(v for d,v in measured if abs(delta-d)<1e-15);kind='duplicate_reuse'
                elif cpu:
                    path=path_for(folder,f'CPU64:{alpha:g}:{name}:{index}:{action}')
                    assert path.exists(),f'CPU worker has not measured {path}'
                    change=np.load(path)
                else:
                    path=path_for(folder,f'GPU32:{alpha:g}:{name}:{index}:{action}')
                    change=cache_array(path,lambda:engine.scalar(prefix,index,delta).astype(np.float64)-base.astype(np.float64),shape=(256,))
                    measured.append((delta,change))
                counts[kind]+=1
                row['actions'][action]={'delta_weight':delta,'delta_ce':float(change.mean()),'per_image_delta_ce':change.tolist(),
                    'first_order':float(g[j]*delta),'curvature_only':float(.5*h[j]*delta**2),
                    'second_order':float(g[j]*delta+.5*h[j]*delta**2),'precision':precision,'evaluation':kind,
                    'derivative_precision':'CUDA float32; same derivatives used for all bit widths'}
            rows.append(row)
        del prefix,base,qs
        event('mixed scalar diagnostics',seed=seed,alpha=alpha,completed_layers=len(checks),total_layers=8)
    summary=[]
    for action in ['P']+[f'q{b}' for b in BITS]:
        actual=[r['actions'][action]['delta_ce'] for r in rows]
        summary.append({'action':action,'first_order':prediction(actual,[r['actions'][action]['first_order'] for r in rows]),
            'second_order':prediction(actual,[r['actions'][action]['second_order'] for r in rows]),
            'pruning_vs_rounding':comparison([r['actions']['P']['delta_ce'] for r in rows],actual) if action!='P' else None})
    del engine,gpu_model;torch.cuda.empty_cache()
    return {'alpha':alpha,'rows':rows,'summary':summary,'checks':checks,'short_circuit_counts':counts,'calibration_images':256,
        'precision':'P and q2/q3/q4: CUDA FP32, TF32 off; q6/q8: CPU FP64, except explicitly marked zero/pruning reuse; derivatives CUDA FP32.',
        'reference':'Each intervention uses a same-device, same-dtype baseline. Newly measured arrays use cached-prefix baselines; source-verified legacy q6/q8 arrays may use full-model baselines with measured prefix agreement <1e-10, recorded in reuse_manifest.json.',
        'rounding_control':'The FP64 folded weights and quantizer define q6/q8; FP32 folded weights define GPU interventions. Both originals are retained.',
        'upstream_cache':'Detached target input/preactivation plus residual identity; no crossing shortcut junctions.'}

def granularity(model,xy,folder,candidates,seed):
    m=copy.deepcopy(model).float().cuda();engine=InterventionEngine(m,*xy,batch=8);rows=[];checks=[]
    for name,indices in candidates['channels'].items():
        block=m.get_submodule(name);prefix=engine.prefix(name+'.conv1');base=engine.baseline_from_prefix(prefix)
        quant={mode:(quantize(block.conv1.weight,4,mode),quantize(block.conv2.weight,4,mode)) for mode in ['tensor','channel']}
        for ch in indices:
            row={'block':name,'channel':ch,'support_weights':block.conv1.weight[ch].numel()+block.conv2.weight[:,ch].numel(),'actions':{}}
            for action in ['P','Q4_tensor','Q4_channel']:
                if action=='P':w1=torch.zeros_like(block.conv1.weight[ch]);w2=torch.zeros_like(block.conv2.weight[:,ch])
                else:q1,q2=quant[action.split('_')[1]];w1,w2=q1[ch],q2[:,ch]
                if ch==indices[0]:checks.append({'block':name,'action':action,'direct_edit_max_loss_error':engine.validate_coupled(prefix,ch,w1,w2),'tolerance':engine.tolerance})
                path=path_for(folder,f'GPU32:coupled:{name}:{ch}:{action}')
                change=cache_array(path,lambda:engine.coupled(prefix,ch,w1,w2).astype(np.float64)-base.astype(np.float64),shape=(256,))
                row['actions'][action]={'delta_ce':float(change.mean()),'per_image_delta_ce':change.tolist(),'precision':'CUDA float32'}
            rows.append(row)
        del prefix,base,quant
        event('coupled channel GPU32 diagnostics',seed=seed,completed_blocks=len(rows)//12,total_blocks=8)
    p=[r['actions']['P']['delta_ce'] for r in rows];del engine,m;torch.cuda.empty_cache()
    return {'channels':rows,'checks':checks,'comparisons':[{'quantizer':mode,**comparison(p,[r['actions']['Q4_'+mode]['delta_ce'] for r in rows])} for mode in ['tensor','channel']],
        'support':'Fixed conv1 output filter and conv2 input column within one BasicBlock; folded biases unchanged; no shortcut crossing.',
        'precision':'CUDA float32, TF32 disabled; same-dtype prefix baseline for every comparison.'}

def normalization(model,xy,folder,candidates,baseline,seed):
    # These are unperturbed function-equivalence checks, not CPU low-bit interventions.
    fp=InterventionEngine(model,*xy,batch=16).logits();experiments=[];ref=baseline['rows']
    layers=[r['layer'] for r in ref];mag0=np.array([r['magnitude'] for r in ref]);obd0=np.array([r['OBD'] for r in ref])
    for alpha in [.125,1.,8.]:
        scaled=copy.deepcopy(model);rescale_internal(scaled,alpha)
        fp_error=float((InterventionEngine(scaled,*xy,batch=16).logits()-fp).abs().max());assert fp_error<1e-5
        for name,p in model.named_parameters():
            internal=name.startswith('layer') and name.endswith(('.conv1.weight','.conv1.bias','.conv2.weight'))
            if not internal:assert torch.equal(p,scaled.get_parameter(name)),name
        measured=baseline if alpha==1 else scalar_measurements(scaled,xy,folder,candidates,alpha,seed)
        mag=np.array([r['magnitude'] for r in measured['rows']]);obd=np.array([r['OBD'] for r in measured['rows']])
        q_comparisons=[]
        for bit in BITS:
            action=f'q{bit}';before=np.array([r['actions'][action]['delta_ce'] for r in ref]);after=np.array([r['actions'][action]['delta_ce'] for r in measured['rows']])
            # Record observed discrepancies and ranks; do not force noisy FP32 ranks to agree.
            q_comparisons.append({'bits':bit,'max_delta_ce_error':float(abs(before-after).max()),'raw_rank':comparison(before,after),
                'recomputed_prediction_invariance':{key:{'max_score_error':float(max(abs(x['actions'][action][key]-y['actions'][action][key]) for x,y in zip(ref,measured['rows']))),
                    'ranks':comparison([r['actions'][action][key] for r in ref],[r['actions'][action][key] for r in measured['rows']])} for key in ['curvature_only','second_order']}})
        raw=comparison(mag0,mag);norm=comparison(within_layer_percentile(mag0,layers),within_layer_percentile(mag,layers))
        assert norm['tau_b']==1 and norm['spearman']==1
        if alpha!=1:assert not np.array_equal(np.argsort(mag0,kind='stable'),np.argsort(mag,kind='stable'))
        experiments.append({'alpha':alpha,'max_FP_logit_error':fp_error,'raw_magnitude_global_ranks':raw,
            'within_layer_percentile_magnitude_ranks':norm,'recomputed_OBD_ranks':comparison(obd0,obd),'max_OBD_error':float(abs(obd0-obd).max()),
            'OBD_numerically_invariant':bool(np.allclose(obd0,obd,rtol=1e-4,atol=1e-9)),
            'quantization_rank_invariance':q_comparisons,'recomputed_measurements':measured if alpha!=1 else 'factor1 baseline'})
        del scaled
    return {'experiments':experiments,'scope':'BN-folded internal conv1 W/bias times alpha, conv2 W divided by alpha; shortcuts untouched.',
        'precision_note':'Unperturbed function equivalence checked in CPU FP64 at <1e-5. OBD derivatives recomputed on GPU FP32; numerical/rank discrepancies are reported, not coerced to invariant.'}

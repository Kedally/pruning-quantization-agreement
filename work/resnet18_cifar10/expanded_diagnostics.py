"""Three controlled factors; every loss and derivative here is CPU float64."""
import copy, json, time
import numpy as np
import torch
from .common import cache_path, BITS,atomic_json,cache_array,event,quantize
from .model import blocks,target_layers,rescale_internal,convolution_names
from .engine import Float64Engine
from .statistics import comparison,prediction,within_layer_percentile

class LossCache:
    def __init__(self,folder):self.folder=folder;folder.mkdir(parents=True,exist_ok=True)
    def get(self,tag,fn,n=256):
        path=cache_path(self.folder,tag,prefix='l')
        return cache_array(path,fn,shape=(n,))

def legacy_fixed_candidates(model):
    rng=np.random.default_rng(10017)
    coordinates={name:sorted(map(int,rng.choice(model.get_submodule(name).weight.numel(),4,replace=False))) for name in target_layers()}
    rng=np.random.default_rng(10018)
    channels={name:sorted(map(int,rng.choice(block.conv1.out_channels,4,replace=False))) for name,block in blocks(model)}
    return {'coordinate_seed':10017,'coordinates':coordinates,'channel_seed':10018,'channels':channels}

def fixed_candidates(model):
    old=legacy_fixed_candidates(model)
    rng=np.random.default_rng(100117)
    for name,indices in old['coordinates'].items():
        rest=np.setdiff1d(np.arange(model.get_submodule(name).weight.numel()),indices)
        indices.extend(sorted(map(int,rng.choice(rest,8,replace=False))))
    rng=np.random.default_rng(100118)
    for name,indices in old['channels'].items():
        rest=np.setdiff1d(np.arange(model.get_submodule(name).conv1.out_channels),indices)
        indices.extend(sorted(map(int,rng.choice(rest,8,replace=False))))
    old['expansion_coordinate_seed']=100117;old['expansion_channel_seed']=100118
    old['retained_original_items_per_group']=4
    return old

def scalar_measurements(model,xy,folder,candidates,alpha=1.,seed=0):
    engine=Float64Engine(model,*xy);cache=LossCache(folder);prefix=f'alpha={alpha:g}'
    base=cache.get(prefix+':baseline',engine.losses);rows=[];checks=[]
    reuse_file=folder/'reused_scalar_rows.json'
    reused={r['id']:r for r in json.loads(reuse_file.read_text()).get(str(float(alpha)),[])} if reuse_file.exists() else {}
    for name,indices in candidates['coordinates'].items():
        cached=engine.prefix(name);error=float(np.max(abs(engine.baseline_from_prefix(cached)-base)));assert error<1e-10
        conv=model.get_submodule(name);w=conv.weight.detach()
        dp=folder/f'deriv_{alpha:g}_{name.replace(".","_")}.json'
        if dp.exists():
            d=json.loads(dp.read_text());assert d['indices']==indices;g,h=np.asarray(d['g']),np.asarray(d['Hii'])
        else:
            fresh=[i for i in indices if f'{name}:{i}' not in reused]
            newg,newh=engine.derivatives(cached,fresh) if fresh else ([],[])
            derived={i:(newg[j],newh[j]) for j,i in enumerate(fresh)}
            for i in indices:
                if i not in derived:
                    r=reused[f'{name}:{i}'];assert r['w']==float(w.flatten()[i])
                    derived[i]=(r['g'],r['Hii'])
            g=np.asarray([derived[i][0] for i in indices]);h=np.asarray([derived[i][1] for i in indices])
            atomic_json(dp,{'g':g.tolist(),'Hii':h.tolist(),'indices':indices,'dtype':'float64','device':'cpu','newly_measured_indices':fresh,'reused_verified_indices':[i for i in indices if i not in fresh]})
        assert len(g)==len(indices)
        direct_error=engine.validate_scalar(cached,indices[0],-float(w.flatten()[indices[0]]))
        quant={b:quantize(w,b,'tensor').flatten()[indices].numpy().copy() for b in BITS}
        for j,index in enumerate(indices):
            original=float(w.flatten()[index]);entry={'id':f'{name}:{index}','layer':name,'index':index,'w':original,'g':float(g[j]),'Hii':float(h[j]),
                'magnitude':abs(original),'OBD':float(.5*h[j]*original**2),'actions':{}}
            measured_deltas={0.:base}
            for action in ['P']+[f'q{b}' for b in BITS]:
                new=0. if action=='P' else float(quant[int(action[1:])][j]);delta=new-original
                # Identical floating-point edits are identical experiments. This
                # often avoids repeating pruning when low-bit RTN also gives 0.
                loss=cache.get(f'{prefix}:{name}:{index}:{action}',
                    lambda c=cached,i=index,d=delta:measured_deltas[d] if d in measured_deltas else engine.scalar(c,i,d))
                measured_deltas[delta]=loss
                change=loss-base
                entry['actions'][action]={'delta_weight':delta,'delta_ce':float(change.mean()),'per_image_delta_ce':change.tolist(),
                    'first_order':float(g[j]*delta),'curvature_only':float(.5*h[j]*delta**2),
                    'second_order':float(g[j]*delta+.5*h[j]*delta**2)}
            rows.append(entry)
        checks.append({'layer':name,'prefix_baseline_max_loss_error':error,'direct_edit_max_loss_error':direct_error})
        event('scalar CPU64 diagnostics',seed=seed,alpha=alpha,completed_layers=len(checks),total_layers=8)
        del cached
    summary=[]
    for action in ['P']+[f'q{b}' for b in BITS]:
        actual=[r['actions'][action]['delta_ce'] for r in rows]
        summary.append({'action':action,'first_order':prediction(actual,[r['actions'][action]['first_order'] for r in rows]),
            'second_order':prediction(actual,[r['actions'][action]['second_order'] for r in rows]),
            'pruning_vs_rounding':comparison([r['actions']['P']['delta_ce'] for r in rows],actual) if action!='P' else None,
            'zero_delta_fraction':float(np.mean([r['actions'][action]['delta_weight']==0 for r in rows]))})
    return {'alpha':alpha,'rows':rows,'summary':summary,'checks':checks,'calibration_images':256,
        'precision':'CPU float64 model, quantizer, CE, first derivative and exact coordinate Hessian diagonal; TF32 disabled',
        'upstream_cache':'target convolution input/preactivation and its residual identity are detached and cached for all 256 images',
        'duplicate_actions':'exactly equal scalar weight deltas share their measured per-image losses; a zero delta uses the measured baseline',
        'actual_forward':'exact linear convolution-output replacement, independently checked against direct weight edits; not a Taylor estimate'}

def granularity(model,xy,folder,candidates,seed):
    engine=Float64Engine(model,*xy);cache=LossCache(folder);base=cache.get('alpha=1:baseline',engine.losses);rows=[];checks=[]
    for name,indices in candidates['channels'].items():
        block=model.get_submodule(name);cached=engine.prefix(name+'.conv1')
        quant={mode:(quantize(block.conv1.weight,4,mode),quantize(block.conv2.weight,4,mode)) for mode in ['tensor','channel']}
        for ch in indices:
            row={'block':name,'channel':ch,'support_weights':block.conv1.weight[ch].numel()+block.conv2.weight[:,ch].numel(),'actions':{}}
            for action in ['P','Q4_tensor','Q4_channel']:
                if action=='P':w1=torch.zeros_like(block.conv1.weight[ch]);w2=torch.zeros_like(block.conv2.weight[:,ch])
                else:q1,q2=quant[action.split('_')[1]];w1,w2=q1[ch],q2[:,ch]
                if ch==indices[0]:checks.append({'block':name,'action':action,'direct_edit_max_loss_error':engine.validate_coupled(cached,ch,w1,w2)})
                losses=cache.get(f'coupled:{name}:{ch}:{action}',lambda c=cached,i=ch,a=w1,b=w2:engine.coupled(c,i,a,b));change=losses-base
                row['actions'][action]={'delta_ce':float(change.mean()),'per_image_delta_ce':change.tolist()}
            rows.append(row)
        event('coupled channel CPU64 diagnostics',seed=seed,completed_blocks=len(rows)//16,total_blocks=8)
        del cached,quant
    p=[r['actions']['P']['delta_ce'] for r in rows]
    return {'channels':rows,'checks':checks,'comparisons':[{ 'quantizer':mode,**comparison(p,[r['actions']['Q4_'+mode]['delta_ce'] for r in rows])} for mode in ['tensor','channel']],
        'support':'same conv1 output filter and conv2 input-kernel column inside one BasicBlock; no shortcut or residual-addition coupling; all folded biases stay fixed',
        'quantizers':'4-bit signed symmetric RTN; scales computed from unchanged full tensors or output filters, then only the selected support is replaced',
        'precision':'CPU float64 for both grids and pruning'}

@torch.no_grad()
def full_quantized_logits(model,xy):
    weights={n:model.get_submodule(n).weight.detach().clone() for n in convolution_names(model)}
    try:
        for n,w in weights.items():model.get_submodule(n).weight.copy_(quantize(w,4,'channel'))
        return Float64Engine(model,*xy).logits().clone()
    finally:
        for n,w in weights.items():model.get_submodule(n).weight.copy_(w)

def normalization(model,xy,folder,candidates,baseline,seed):
    engine=Float64Engine(model,*xy);fp=engine.logits();qfp=full_quantized_logits(model,xy)
    base_rows=baseline['rows'];layers=[r['layer'] for r in base_rows];reference_obd=np.asarray([r['OBD'] for r in base_rows])
    reference_mag=np.asarray([r['magnitude'] for r in base_rows]);experiments=[]
    for alpha in [.125,1.,8.]:
        scaled=copy.deepcopy(model);rescale_internal(scaled,alpha)
        current=Float64Engine(scaled,*xy);fp_error=float((current.logits()-fp).abs().max());assert fp_error<1e-5
        # Explicitly check the shortcut and all parameters outside the legal pair.
        for name,p in model.named_parameters():
            internal=(name.endswith('.conv1.weight') or name.endswith('.conv1.bias') or name.endswith('.conv2.weight')) and name.startswith('layer')
            if not internal:assert torch.equal(p,scaled.get_parameter(name)),name
        q_error=float((full_quantized_logits(scaled,xy)-qfp).abs().max());assert q_error<1e-5
        measured=baseline if alpha==1 else scalar_measurements(scaled,xy,folder,candidates,alpha,seed)
        obd=np.asarray([r['OBD'] for r in measured['rows']]);mag=np.asarray([r['magnitude'] for r in measured['rows']])
        assert np.allclose(obd,reference_obd,rtol=1e-7,atol=1e-12),'Recomputed OBD is not invariant'
        if alpha!=1:assert not np.array_equal(np.argsort(mag,kind='stable'),np.argsort(reference_mag,kind='stable')),'Raw global magnitude did not change on the sampled support'
        q_comparisons=[]
        for b in BITS:
            old=np.asarray([r['actions'][f'q{b}']['delta_ce'] for r in base_rows]);new=np.asarray([r['actions'][f'q{b}']['delta_ce'] for r in measured['rows']])
            error=float(np.max(abs(old-new)));assert error<1e-10
            predicted_invariance={}
            for criterion in ['curvature_only','second_order']:
                before=np.asarray([r['actions'][f'q{b}'][criterion] for r in base_rows])
                after=np.asarray([r['actions'][f'q{b}'][criterion] for r in measured['rows']])
                assert np.allclose(before,after,rtol=1e-7,atol=1e-12),(b,criterion,'Recomputed quantization score is not invariant')
                ranks=comparison(before,after)
                assert ranks['tau_b'] is None or ranks['tau_b']>.999999
                predicted_invariance[criterion]={'max_score_error':float(np.max(abs(before-after))),'ranks':ranks}
            q_comparisons.append({'bits':b,'max_delta_ce_error':error,'raw_rank':comparison(old,new),
                'recomputed_prediction_invariance':predicted_invariance,
                'rank_at_1e_10_resolution':comparison(np.round(old,10),np.round(new,10))})
        mag_global=comparison(reference_mag,mag);mag_normalized=comparison(within_layer_percentile(reference_mag,layers),within_layer_percentile(mag,layers))
        obd_rank=comparison(reference_obd,obd)
        assert mag_normalized['tau_b']==1 and mag_normalized['spearman']==1
        assert obd_rank['tau_b']>.999999 and obd_rank['spearman']>.999999
        for q in q_comparisons:
            rr=q['rank_at_1e_10_resolution'];assert rr['tau_b'] is None or rr['tau_b']>.999999
        experiments.append({'alpha':alpha,'max_FP_logit_error':fp_error,'max_full_W4_logit_error':q_error,
            'raw_magnitude_global_ranks':mag_global,'within_layer_percentile_magnitude_ranks':mag_normalized,
            'recomputed_OBD_ranks':obd_rank,'max_OBD_error':float(np.max(abs(reference_obd-obd))),
            'quantization_rank_invariance':q_comparisons,'recomputed_measurements':measured if alpha!=1 else 'factor1 baseline'})
        event('function-preserving rescaling passed',seed=seed,alpha=alpha,max_FP_logit_error=fp_error,max_full_W4_logit_error=q_error)
        del current,scaled
    return {'experiments':experiments,'scope':'all eight BN-folded internal conv1 -> ReLU -> conv2 pairs; conv1 W/bias times alpha, conv2 W divided by alpha; conv2 bias, shortcuts, stem and classifier unchanged',
        'normalization':'global scores versus per-layer empirical percentile ranks on the same fixed coordinates',
        'OBD':'0.5 * exact end-to-end calibration CE Hessian diagonal * weight^2; independently recomputed by autograd after each rescaling',
        'rank_resolution_note':'Raw quantization-rank statistics are retained; invariance assertions also treat changes below 1e-10 CE as numerical ties. Maximum unrounded differences are reported.'}

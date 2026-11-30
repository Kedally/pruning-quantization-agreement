"""Exhaustive 625 configurations, parameter-weighted storage, paired regret."""
import copy, itertools, json
import numpy as np
import torch
import torch.nn.functional as F
from .common import cache_path, BITS,normalize,quantize,cache_array,atomic_json,event
from .model import stage_groups,convolution_names
from .statistics import paired_ci,rank
from .fairness_statistics import p20_validation_check

def run_budget(folded, data, folder, seed):
    destination=folder/'budget.json'
    if destination.exists():return json.loads(destination.read_text())
    m=copy.deepcopy(folded).float().cuda().eval().requires_grad_(False)
    groups=stage_groups(m);names=sum(groups,[])
    base={k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
    weights={n:base[n+'.weight'] for n in names}
    counts=[sum(weights[n].numel() for n in group) for group in groups]
    scale_bytes=4*sum(weights[n].shape[0] for n in names)
    fixed_bytes=4*sum(v.numel() for k,v in base.items() if not any(k==n+'.weight' for n in names))
    overhead=scale_bytes+fixed_bytes+4 # four uint8 stage-bit fields
    def cost(bits):return sum(n*b//8 for n,b in zip(counts,bits))+overhead
    gpu={split:(normalize(data[split][0].cuda()),data[split][1].cuda()) for split in ['calibration','test','validation']}
    @torch.inference_mode()
    def evaluate(split):
        x,y=gpu[split];loss=[];correct=[]
        for i in range(0,len(y),64):
            z=m(x[i:i+64]);loss.append(F.cross_entropy(z,y[i:i+64],reduction='none'));correct.append(z.argmax(1)==y[i:i+64])
        return np.stack([torch.cat(loss).cpu().numpy(),torch.cat(correct).cpu().numpy()]).astype(np.float64)
    def cached(tag,split):
        path=cache_path(folder,tag+':'+split,prefix='b')
        return cache_array(path,lambda:evaluate(split),shape=(2,len(data[split][1])))
    @torch.no_grad()
    def restore():m.load_state_dict(base)
    bank={b:{n:quantize(w,b,'channel') for n,w in weights.items()} for b in BITS}
    @torch.no_grad()
    def apply(bits):
        for group,b in zip(groups,bits):
            for name in group:m.get_submodule(name).weight.copy_(bank[b][name])
    baseline=cached('FP','calibration');fp_test=cached('FP','test');fp_validation=cached('FP','validation')
    # Reconstruction diagonal, explicitly distinct from end-to-end loss Hessian.
    accum={n:torch.zeros(weights[n][0].numel(),dtype=torch.float64) for n in names};seen={n:0 for n in names};hooks=[]
    def hook(name):
        def collect(module,args):
            x=args[0].detach();patch=F.unfold(x,module.kernel_size,dilation=module.dilation,padding=module.padding,stride=module.stride)
            accum[name].add_(patch.square().mean((0,2)).double().cpu()*len(x));seen[name]+=len(x)
        return collect
    for n in names:hooks.append(m.get_submodule(n).register_forward_pre_hook(hook(n)))
    try:evaluate('calibration')
    finally:
        for h in hooks:h.remove()
    stage_scores=[]
    for j,group in enumerate(groups):
        mag=sum(float(weights[n].double().square().sum()) for n in group)
        recon=sum(float(.5*(weights[n].double().flatten(1).square()*((accum[n]/seen[n])[None])).sum()) for n in group)
        with torch.no_grad():
            for n in group:
                w=m.get_submodule(n).weight;idx=torch.argsort(weights[n].abs().flatten(),stable=True)[:w.numel()//5]
                w.flatten()[idx.cuda()]=0
        pcal=cached(f'P20_stage{j}','calibration')[0]-baseline[0]
        pval=cached(f'P20_stage{j}','validation')[0]-fp_validation[0]
        p20=float(pcal.mean());validation_check=p20_validation_check(pcal,pval,seed=91000+100*seed+j);restore()
        isolated={}
        for b in BITS:
            with torch.no_grad():
                for n in group:m.get_submodule(n).weight.copy_(bank[b][n])
            isolated[str(b)]=float((cached(f'isolated_{j}_{b}','calibration')[0]-baseline[0]).mean());restore()
        stage_scores.append({'stage':j+1,'convolutions':group,'weights':counts[j],'magnitude':mag,'reconstruction_OBD':recon,'P20_actual':p20,'P20_validation':validation_check,'isolated_Q':isolated})
    rank_scores=rank([s['P20_actual'] for s in stage_scores])+1
    for j,s in enumerate(stage_scores):
        s['P20_absolute']=abs(s['P20_actual']);s['P20_rank']=float(rank_scores[j])
    allocations=[]
    for i,bits in enumerate(itertools.product(BITS,repeat=4)):
        apply(bits);arr=cached('bits_'+''.join(map(str,bits)),'calibration')
        row={'bits':list(bits),'bytes':cost(bits),'cal_nll':float(arr[0].mean()),'cal_accuracy':float(arr[1].mean()),
            'additive_Q':sum(s['isolated_Q'][str(b)] for s,b in zip(stage_scores,bits))}
        for name in ['magnitude','reconstruction_OBD','P20_actual','P20_absolute','P20_rank']:
            row[name]=sum(max(0,s[name])*2.**(-2*b) for s,b in zip(stage_scores,bits))
        allocations.append(row)
        if (i+1)%25==0:event('stage allocation grid',seed=seed,completed=i+1,total=625)
    assert len(allocations)==625;restore()
    methods=['native_joint_calibration','additive_Q','magnitude','reconstruction_OBD','P20_actual','P20_absolute','P20_rank','uniform']
    selected=[];test_arrays={};cap_info=[]
    def test(row):
        tag='bits_'+''.join(map(str,row['bits']))
        if tag not in test_arrays:
            apply(row['bits']);test_arrays[tag]=cached(tag,'test');restore()
        return test_arrays[tag],tag
    for avg in [3,4]:
        cap=cost([avg]*4);feasible=[r for r in allocations if r['bytes']<=cap]
        native=min(feasible,key=lambda r:(r['cal_nll'],r['bytes'],r['bits']));reference,_=test(native)
        exact_cap=[r for r in feasible if r['bytes']==cap]
        uniform_reference,_=test(next(r for r in feasible if r['bits']==[avg]*4))
        cap_info.append({'average_weight_bit_cap':avg,'cap_bytes':cap,'feasible_configs':len(feasible),
            'exact_cap_configs':len(exact_cap),'native_joint_bits':native['bits'],'native_used_bytes':native['bytes']})
        for method in methods:
            if method=='native_joint_calibration':choice=native
            elif method=='uniform':choice=next(r for r in feasible if r['bits']==[avg]*4)
            else:choice=min(feasible,key=lambda r:(r[method],r['bytes'],r['bits']))
            arr,key=test(choice)
            matched=[r for r in feasible if r['bytes']==choice['bytes']]
            matched_native=min(matched,key=lambda r:(r['cal_nll'],r['bits']));matched_arr,matched_key=test(matched_native)
            selected.append({'cap_average_bits':avg,'method':method,'bits':choice['bits'],'used_bytes':choice['bytes'],'cap_bytes':cap,
                'unused_bytes':cap-choice['bytes'],'test_nll':float(arr[0].mean()),'test_accuracy':float(arr[1].mean()),'samples_key':key,
                'common_cap_regret':paired_ci(arr[0]-reference[0]),'delta_nll_vs_uniform':paired_ci(arr[0]-uniform_reference[0]),'exploratory_variant':method in ['P20_absolute','P20_rank'],'exact_storage_regret':paired_ci(arr[0]-matched_arr[0]),
                'exact_storage_reference_bits':matched_native['bits'],'exact_storage_reference_samples_key':matched_key,
                'exact_storage_candidates':len(matched),'exact_storage_comparison_degenerate':len(matched)==1})
            event('budget test decision',seed=seed,cap=avg,method=method,nll=float(arr[0].mean()),accuracy=float(arr[1].mean()))
    np.savez_compressed(folder/'budget_test_samples.npz',FP=fp_test,**test_arrays)
    result={'stage_groups':groups,'stage_weight_counts':counts,'scale_bytes':scale_bytes,'common_fixed_bytes':fixed_bytes+4,
        'bit_options':list(BITS),'calibration_images':256,'baseline_calibration':{'nll':float(baseline[0].mean()),'accuracy':float(baseline[1].mean())},
        'baseline_test':{'nll':float(fp_test[0].mean()),'accuracy':float(fp_test[1].mean())},'stage_scores':stage_scores,
        'allocations':allocations,'caps':cap_info,'selected':selected,'protocol':{
            'quantizer':'per-output-channel symmetric RTN for all 20 BN-folded convolutions; FP32 scales; biases and classifier stay FP32',
            'cost':'analytical packed weight payload + FP32 row scales + FP32 biases/classifier + 4 uint8 stage-bit fields; not measured hardware memory',
            'cap':'same parameter-weighted storage cap for every rule; unweighted average over stages is NOT used',
            'regret':'test NLL difference against minimum joint calibration CE among 625 candidates within the common cap; also against minimum calibration CE at exactly matching consumed bytes',
            'degeneracy':'A singleton exact-storage class has zero regret by construction, not evidence of importance equivalence. Exactly saturating the 3-bit cap permits only uniform3.',
            'selection':'all 625 configurations evaluated on calibration only; test evaluated only after choices are fixed',
            'precision':'GPU FP32, TF32 disabled; tiny scalar 6/8-bit experiments are separately CPU float64',
            'transfer':'nonnegative stage scalar score times 2^(-2b); reconstruction_OBD is local linear reconstruction curvature, not the exact loss Hessian',
            'P20_exploratory':'Absolute variant uses abs(signed calibration delta); rank variant uses average ascending signed-score ranks 1..4 as weights in sum(rank * 2^(-2b)), optimized over the same 625 configurations. Validation scores are diagnostic only, not used for allocation.',
            'native_reference':'joint calibration optimum in the enumerated search space, not a test-loss oracle'}}
    atomic_json(destination,result);del m,bank,gpu;torch.cuda.empty_cache();return result

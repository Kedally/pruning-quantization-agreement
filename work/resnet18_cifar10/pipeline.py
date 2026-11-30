"""Gated, resumable three-factor measurement and model-seed aggregation."""
import json
from pathlib import Path
import numpy as np
import torch
from .common import WORK, atomic_json, event, normalize
from .training import load_seed
from .model import fold_batchnorm
from .diagnostics import fixed_candidates,scalar_measurements,granularity,normalization
from .budget import run_budget
from .statistics import seed_summary

def audit_seed(seed,data):
    original,trained=load_seed(seed)
    folder=WORK/f'seed_{seed}'/'audit_v2';folder.mkdir(parents=True,exist_ok=True)
    manifest={'version':1,'calibration_images':256,'coordinates_per_layer':4,'coupled_channels_per_block':4,'bits':[2,3,4,6,8],
        'alphas':[.125,1.,8.],'diagnostic_dtype':'CPU float64','stage_allocation_count':625}
    fp=folder/'manifest.json'
    if fp.exists():assert json.loads(fp.read_text())==manifest
    else:atomic_json(fp,manifest)
    destination=folder/'result.json'
    if destination.exists():return json.loads(destination.read_text())
    folded=fold_batchnorm(original);original=original.double().eval().requires_grad_(False)
    raw,y=data['calibration'];x=normalize(raw,torch.float64);fold_error=0.
    with torch.no_grad():
        for batch in x.split(16):fold_error=max(fold_error,float((original(batch)-folded(batch)).abs().max()))
    assert fold_error<1e-5;del original
    candidates=fixed_candidates(folded);atomic_json(folder/'fixed_candidates.json',candidates)
    def stage(name,fn):
        path=folder/(name+'.json')
        if path.exists():return json.loads(path.read_text())
        value=fn();atomic_json(path,value);return value
    factor1=stage('factor1',lambda:scalar_measurements(folded,data['calibration'],folder,candidates,1.,seed))
    factor2=stage('factor2',lambda:granularity(folded,data['calibration'],folder,candidates,seed))
    factor3=stage('factor3',lambda:normalization(folded,data['calibration'],folder,candidates,factor1,seed))
    budget=run_budget(folded,data,folder,seed)
    result={'seed':seed,'FP_test':trained['test'],'gate_passed':True,
        'BN_fold_max_float64_logit_error':fold_error,'fixed_candidates':candidates,'factor1':factor1,'factor2':factor2,'factor3':factor3,'budget':budget,
        'artifact_directory':str(folder)}
    atomic_json(destination,result);event('seed audit complete',seed=seed);return result

def aggregate(runs):
    assert len(runs)>=3 and all(r['FP_test']['accuracy']>.92 for r in runs)
    for run in runs:
        assert len(run['factor1']['rows'])==32 and len(run['factor2']['channels'])==32
        assert len(run['budget']['allocations'])==625
        assert [len(g) for g in run['budget']['stage_groups']]==[5,5,5,5]
        for choice in run['budget']['selected']:
            assert choice['used_bytes']<=choice['cap_bytes']
            ref=next(a for a in run['budget']['allocations'] if a['bits']==choice['exact_storage_reference_bits'])
            assert ref['bytes']==choice['used_bytes']
        for scale in run['factor3']['experiments']:
            assert scale['max_FP_logit_error']<1e-5 and scale['max_full_W4_logit_error']<1e-5
    output={'seeds':[r['seed'] for r in runs],'training_accuracy':seed_summary([r['FP_test']['accuracy'] for r in runs]),
        'perturbation':[],'granularity':[],'normalization':[], 'precision_transfer':[]}
    for action in ['P','q2','q3','q4','q6','q8']:
        measured=[next(s for s in r['factor1']['summary'] if s['action']==action) for r in runs]
        row={'action':action}
        for order in ['first_order','second_order']:
            row[order]={metric:seed_summary([s[order][metric] for s in measured])
                for metric in ['tau_b','spearman','top20_jaccard','mae','rmse','mean_absolute_actual_delta']}
        if action!='P':
            row['pruning_vs_rounding']={metric:seed_summary([s['pruning_vs_rounding'][metric] for s in measured])
                for metric in ['tau_b','spearman','top20_jaccard']}
        output['perturbation'].append(row)
    for mode in ['tensor','channel']:
        row={'quantizer':mode}
        for metric in ['tau_b','spearman','top20_jaccard']:
            row[metric]=seed_summary([next(c for c in r['factor2']['comparisons'] if c['quantizer']==mode)[metric] for r in runs])
        output['granularity'].append(row)
    for alpha in [.125,1.,8.]:
        measured=[next(s for s in r['factor3']['experiments'] if s['alpha']==alpha) for r in runs]
        row={'alpha':alpha,'max_FP_logit_error':max(s['max_FP_logit_error'] for s in measured),
            'max_full_W4_logit_error':max(s['max_full_W4_logit_error'] for s in measured),
            'max_OBD_error':max(s['max_OBD_error'] for s in measured)}
        for rule in ['raw_magnitude_global_ranks','within_layer_percentile_magnitude_ranks','recomputed_OBD_ranks']:
            row[rule]={metric:seed_summary([s[rule][metric] for s in measured])
                for metric in ['tau_b','spearman','top20_jaccard']}
        output['normalization'].append(row)
    methods=[x['method'] for x in runs[0]['budget']['selected'] if x['cap_average_bits']==3]
    for cap in [3,4]:
        for method in methods:
            selected=[next(x for x in r['budget']['selected'] if x['method']==method and x['cap_average_bits']==cap) for r in runs]
            output['precision_transfer'].append({'cap':cap,'method':method,'test_nll':seed_summary([x['test_nll'] for x in selected]),
                'test_accuracy':seed_summary([x['test_accuracy'] for x in selected]),
                'common_cap_regret':seed_summary([x['common_cap_regret']['delta_test_nll'] for x in selected]),
                'exact_storage_regret':seed_summary([x['exact_storage_regret']['delta_test_nll'] for x in selected])})
    output['interpretation_scope']=f'{len(runs)} independently trained CIFAR-10 architectural proxies; not ImageNet results. All scalar coordinates and channel supports are fixed across model seeds.'
    return output

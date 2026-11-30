"""Expanded P0/P1 measurements and matched-item hierarchical inference."""
import json, time
from pathlib import Path
import numpy as np
import torch
from .common import ROOT, WORK, atomic_json, event, normalize
from .training import load_seed
from .model import fold_batchnorm
from .mixed_diagnostics import fixed_candidates,scalar_measurements,granularity,normalization,cpu64_pass
from .expanded_budget import run_budget
from .statistics import seed_summary
from audit_inference import bh,bootstrap_indices,sampled_metrics,metrics_batch
from .hierarchical_inference import hierarchical

def prepare_expanded(seed,data):
    m,trained=load_seed(seed)
    folder=WORK/f'seed_{seed}'/'p0p1_v3';folder.mkdir(parents=True,exist_ok=True)
    manifest={'version':3,'coordinates_per_layer':12,'coupled_channels_per_block':12,
        'calibration_images':256,'validation_images':744,
        'dtype':'CPU float64 for q6/q8 scalar only; CUDA float32 elsewhere; TF32 disabled'}
    atomic_json(folder/'manifest.json',manifest)
    folded=fold_batchnorm(m)
    reuse={}
    fold_record=folder/'BN_fold_validation.json'
    if fold_record.exists():
        fold_error=json.loads(fold_record.read_text())['max_error']
    else:
        m=m.double().eval().requires_grad_(False);x=normalize(data['calibration'][0],torch.float64)
        with torch.no_grad():fold_error=max(float((m(v)-folded(v)).abs().max()) for v in x.split(16))
        atomic_json(fold_record,{'max_error':fold_error,'scope':'All 256 calibration images; BN folding checked against the loaded model.'})
    assert fold_error<1e-5;del m
    candidates=fixed_candidates(folded);atomic_json(folder/'fixed_candidates.json',candidates)
    return folded,trained,folder,candidates,fold_error,reuse


def audit_expanded(seed,data,cpu_ready=False):
    started=time.perf_counter()
    folded,trained,folder,candidates,fold_error,reuse=prepare_expanded(seed,data)
    if (folder/'result.json').exists():return json.loads((folder/'result.json').read_text())
    if not cpu_ready:cpu64_pass(seed,data['calibration'],folder,candidates)
    timings={}
    def stage(name,fn):
        p=folder/(name+'.json');t=time.perf_counter()
        if p.exists():return json.loads(p.read_text())
        value=fn();timings[name]=time.perf_counter()-t;atomic_json(p,value)
        atomic_json(folder/'timing_this_invocation.json',timings);return value
    f1=stage('factor1',lambda:scalar_measurements(folded,data['calibration'],folder,candidates,1.,seed))
    f2=stage('factor2',lambda:granularity(folded,data['calibration'],folder,candidates,seed))
    f3=stage('factor3',lambda:normalization(folded,data['calibration'],folder,candidates,f1,seed))
    budget=stage('budget',lambda:run_budget(folded,data,folder,seed))
    result={'seed':seed,'FP_test':trained['test'],'gate_passed':True,
        'BN_fold_max_float64_logit_error':fold_error,'fixed_candidates':candidates,'factor1':f1,'factor2':f2,'factor3':f3,'budget':budget,
        'artifact_directory':str(folder),'reuse':reuse,'timing_this_invocation':timings,'cpu64_worker':json.loads((folder/'cpu64_worker.json').read_text()),'elapsed_seconds_this_invocation':time.perf_counter()-started}
    assert len(f1['rows'])==96 and len(f2['channels'])==96
    atomic_json(folder/'result.json',result);event('expanded seed audit complete',seed=seed,elapsed_seconds=result['elapsed_seconds_this_invocation']);return result

def aggregate_expanded(runs):
    assert len(runs)>=5 and len({r['seed'] for r in runs})==len(runs)
    assert all(r['gate_passed'] and r['FP_test']['accuracy']>.92 for r in runs)
    assert all(r['fixed_candidates']==runs[0]['fixed_candidates'] for r in runs)
    inference_manifest={'seed_artifacts':[r['artifact_directory'] for r in runs],
        'replicates':3000}
    inference_id='seeds_'+'_'.join(str(r['seed']) for r in runs)+'_v3'
    folder=ROOT/'work/p0_p1/cifar_inference'/inference_id;folder.mkdir(parents=True,exist_ok=True)
    atomic_json(folder/'manifest.json',inference_manifest)
    result={'seeds':[r['seed'] for r in runs],'training_accuracy':seed_summary([r['FP_test']['accuracy'] for r in runs]),'item_hierarchy':[],'precision_transfer':[]}
    cases=[]
    for action in ['q2','q3','q4','q6','q8']:
        p=np.asarray([[x['actions']['P']['delta_ce'] for x in r['factor1']['rows']] for r in runs])
        q=np.asarray([[x['actions'][action]['delta_ce'] for x in r['factor1']['rows']] for r in runs])
        cases.append((f'scalar_{action}',p,q,[x['layer'] for x in runs[0]['factor1']['rows']]))
    for mode in ['tensor','channel']:
        p=np.asarray([[x['actions']['P']['delta_ce'] for x in r['factor2']['channels']] for r in runs])
        q=np.asarray([[x['actions']['Q4_'+mode]['delta_ce'] for x in r['factor2']['channels']] for r in runs])
        cases.append((f'coupled_{mode}',p,q,[x['block'] for x in runs[0]['factor2']['channels']]))
    for i,(name,p,q,labels) in enumerate(cases):
        stats,draws=hierarchical(p,q,labels,seed=48101+i,reps=3000);stats['comparison']=name
        np.savez_compressed(folder/(name+'.npz'),scores=p,sensitivities=q,**draws);result['item_hierarchy'].append(stats)
        event('hierarchical inference',comparison=name)
    # Identical within-block item resamples for both quantizer modes.
    paired=[];paired_draws=[]
    for run in runs:
        rows=run['factor2']['channels'];labels=[r['block'] for r in rows]
        p=np.array([[r['actions']['P']['delta_ce'] for r in rows]])
        q=[np.array([[r['actions']['Q4_'+mode]['delta_ce'] for r in rows]]) for mode in ['tensor','channel']]
        ix=bootstrap_indices(labels,3000,np.random.default_rng(80700+run['seed']))
        draws=[sampled_metrics(p,v,ix)[0] for v in q];delta=draws[1]-draws[0]
        point=metrics_batch(p,q[1])[0]-metrics_batch(p,q[0])[0]
        paired.append({'seed':run['seed'],'n':len(rows),'bootstrap_replicates':3000,'paired_shift':{name:{'estimate':float(point[j]),'ci95':np.quantile(delta[:,j],[.025,.975]).tolist()} for j,name in enumerate(['tau_b','spearman','top20_jaccard'])}})
        paired_draws.append(delta)
    result['paired_granularity']=paired
    np.savez_compressed(folder/'paired_granularity.npz',draws=np.asarray(paired_draws))
    qs=bh([r['metrics']['tau_b']['heterogeneity_p'] for r in result['item_hierarchy']])
    for r,q in zip(result['item_hierarchy'],qs):r['heterogeneity_BH_q_across_7_comparisons']=float(q)
    for cap in [3,4]:
        for method in [s['method'] for s in runs[0]['budget']['selected'] if s['cap_average_bits']==cap]:
            chosen=[next(s for s in r['budget']['selected'] if s['method']==method and s['cap_average_bits']==cap) for r in runs]
            result['precision_transfer'].append({'cap':cap,'method':method,'exploratory_variant':chosen[0]['exploratory_variant'],
                'test_accuracy':seed_summary([s['test_accuracy'] for s in chosen]),'test_nll':seed_summary([s['test_nll'] for s in chosen]),
                **{k:seed_summary([s[k]['delta_test_nll'] for s in chosen]) for k in ['common_cap_regret','exact_storage_regret','delta_nll_vs_uniform']}})
    return result

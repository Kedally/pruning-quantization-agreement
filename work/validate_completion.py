"""Read-only completion audit; rejects partial outputs and inconsistent figures."""
import json, sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads((R/p).read_text(encoding='utf-8-sig'))
def main():
 c=read('outputs/resnet18_cifar10_p0_p1.json');assert c['status']=='complete'
 runs=sorted(c['runs'],key=lambda r:r['seed']);assert [r['seed'] for r in runs]==list(range(5))
 for run in runs:
  assert run['FP_test']['accuracy']>.92 and run['gate_passed']
  assert len(run['factor1']['rows'])==len(run['factor2']['channels'])==96
  assert all(len(v)==12 for v in run['fixed_candidates']['coordinates'].values())
  assert all(len(v)==12 for v in run['fixed_candidates']['channels'].values())
  assert run['BN_fold_max_float64_logit_error']<1e-5
  for f in [run['factor1']]+[e['recomputed_measurements'] for e in run['factor3']['experiments'] if e['alpha']!=1]:
   assert len(f['rows'])==96
   for row in f['rows']:
    for action,v in row['actions'].items():
     a=np.asarray(v['per_image_delta_ce']);assert a.shape==(256,) and np.isfinite(a).all();assert np.isclose(a.mean(),v['delta_ce'],rtol=0,atol=1e-14)
     if v['evaluation']=='zero':assert np.all(a==0)
     if v['evaluation']=='pruning_reuse':assert v['per_image_delta_ce']==row['actions']['P']['per_image_delta_ce']
     if action in ['q6','q8'] and v['evaluation']=='measured':assert v['precision']=='CPU float64'
     if action in ['P','q2','q3','q4'] and v['evaluation']=='measured':assert v['precision']=='CUDA float32'
  for e in run['factor3']['experiments']:assert e['max_FP_logit_error']<1e-5
  budget=run['budget'];assert len(budget['allocations'])==625
  assert {'P20_absolute','P20_rank'}.issubset({x['method'] for x in budget['selected']})
  samples=np.load(Path(run['artifact_directory'])/'budget_test_samples.npz')
  for row in budget['selected']:
   assert row['used_bytes']<=row['cap_bytes'];v=samples[row['samples_key']][0];assert np.isclose(v.mean(),row['test_nll'])
   unif=next(x for x in budget['selected'] if x['cap_average_bits']==row['cap_average_bits'] and x['method']=='uniform');delta=v-samples[unif['samples_key']][0]
   assert np.isclose(delta.mean(),row['delta_nll_vs_uniform']['delta_test_nll'])
  for stage in budget['stage_scores']:
   assert stage['P20_absolute']==abs(stage['P20_actual'])
   v=stage['P20_validation'];assert v['calibration_n']==256 and v['validation_n']==744
   aa=np.asarray(v['per_image_calibration_delta']);bb=np.asarray(v['per_image_validation_delta'])
   assert len(aa)==256 and len(bb)==744
   assert np.isclose(aa.mean(),stage['P20_actual'],rtol=0,atol=1e-14)
   assert np.isclose(bb.mean(),v['validation_mean_delta_ce'],rtol=0,atol=1e-14)
   assert v['validation_negative']==(bb.mean()<0)
   assert v['validation_negative_ci_excludes_zero']==(v['validation_ci95'][1]<0)
   from resnet18_cifar10.fairness_statistics import p20_validation_check
   assert p20_validation_check(aa,bb,v['seed'])==v
  from resnet18_cifar10.statistics import rank
  ranks=rank([s['P20_actual'] for s in budget['stage_scores']])+1
  assert np.array_equal(ranks,[s['P20_rank'] for s in budget['stage_scores']])
  for choice in budget['allocations']:
   for method in ['P20_actual','P20_absolute','P20_rank']:
    expected=sum(max(0,s[method])*2.**(-2*b) for s,b in zip(budget['stage_scores'],choice['bits']))
    assert choice[method]==expected
  for choice in budget['selected']:
   if choice['method'] in ['P20_actual','P20_absolute','P20_rank']:
    best=min([x for x in budget['allocations'] if x['bytes']<=choice['cap_bytes']],key=lambda x:(x[choice['method']],x['bytes'],x['bits']))
    assert choice['bits']==best['bits']
 for row in c['aggregate']['item_hierarchy']:assert row['models']==5 and row['items_per_model']==96 and row['replicates']==3000
 assert len(c['aggregate']['paired_granularity'])==5
 o=read('work/plan_audit/transformer_completion.json');assert o['status']=='complete';a=np.load(R/'work/plan_audit/transformer_completion_samples.npz')
 assert len(o['bit_decisions'])==len(o['sparsity_decisions'])==24
 for row in o['bit_decisions']:
  assert len(row['bits'])==24 and sum(row['bits'])==120 and set(row['bits']).issubset({3,4,5,6,8})
  v=a[row['samples_key']];assert len(v)==1123 and np.isclose(v.mean(),row['nll']) and np.isclose(np.exp(v.mean()),row['ppl'])
 for row in o['sparsity_decisions']:
  assert sum(row['removed_per_matrix'])==row['removed_weights']==round(.3*row['total_eligible_weights'])
  assert np.isclose(row['nll'],a[row['samples_key']].mean())
 unif=next(r for r in o['bit_decisions'] if r['method']=='uniform');assert o['uniform5_usable']==(unif['ppl']<=1.3*o['baseline_test']['ppl'])
 for group,rows,ref in [('precision',o['bit_decisions'],'native_quantization'),('sparsity',o['sparsity_decisions'],'native_pruning')]:
  for item in [x for x in o['decision_summary'] if x['family']==group]:
   chosen=[next(r for r in rows if r['calibration_draw']==d and r['method']==item['method']) for d in range(3)]
   assert np.isclose(item['mean_test_nll'],np.mean([a[x['samples_key']].mean() for x in chosen]))
   if item['method']=='uniform':assert item['delta_nll_vs_uniform']['estimate']==0
   if item['method']==ref:assert item['decision_regret']['estimate']==0
   from plan_audit.transformer_extension_stats import block_counts
   weights=block_counts(1123,8,3000,771008)/1123
   for reference,field in [('uniform','delta_nll_vs_uniform'),(ref,'decision_regret')]:
    delta=np.mean([a[x['samples_key']]-a[next(r['samples_key'] for r in rows if r['method']==reference and r['calibration_draw']==x['calibration_draw'])] for x in chosen],axis=0)
    assert np.isclose(delta.mean(),item[field]['estimate'],rtol=0,atol=1e-14)
    assert np.allclose(np.quantile(weights@delta,[.025,.975]),item[field]['ci95'],rtol=0,atol=1e-12)
 print(json.dumps({'status':'pass','CIFAR_seeds':5,'scalar_items_per_seed':96,'coupled_channels_per_seed':96,'CIFAR_decisions':sum(len(r['budget']['selected']) for r in runs),'OPT_W5_decisions':24,'OPT_30percent_decisions':24,'writes':False},indent=2))
if __name__=='__main__':main()

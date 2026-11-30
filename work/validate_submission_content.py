"""Read-only numerical and completeness checks for the generated submission."""
import json, sys, re
from pathlib import Path
import numpy as np
from build_current_research_report import clean,SOURCES
R=Path(__file__).resolve().parents[1];S=R/'submission'
sys.path.insert(0,str(R/'work/plan_audit'))
from transformer_extension_stats import block_counts
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def main():
 for target,source in SOURCES.items():assert clean(read(R/source))==read(S/'evidence'/target),target
 c=read(S/'evidence/cifar.json');o=read(S/'evidence/opt_completion.json');old=read(S/'evidence/opt.json')['per_output_channel_extension'];items=read(S/'evidence/opt_items.json');d=read(S/'evidence/figure_data.json')
 assert c['status']==o['status']=='complete' and len(c['runs'])==5
 for row in d['bit_sweep']:
  if row['model']=='CIFAR':
   source=next(x for x in c['aggregate']['item_hierarchy'] if x['comparison']==f"scalar_q{row['bit']}")['metrics']['tau_b'];expected=source['mean'];ci=source['hierarchical_ci95']
  else:
   source=next(x for x in items['rows'] if x['kind']=='MLP_matrix' and x['method']==row['method'] and x['quantizer']==row['bit'])['pooled']['tau_b'];expected=source['estimate'];ci=source['ci95']
  assert expected==row['estimate'] and ci==row['ci95']
 for row in d['paired_granularity']:
  x=next(x for x in c['aggregate']['paired_granularity'] if x['seed']==row['seed'])['paired_shift']['tau_b']
  assert row['shift']==x['estimate'] and row['paired_item_ci95']==x['ci95']
 for row in d['normalization']:
  expected=np.mean([next(e for e in run['factor3']['experiments'] if e['alpha']==row['alpha'])[row['field']]['tau_b'] for run in c['runs']]);assert expected==row['mean_tau_b']
 olda=np.load(R/'work/plan_audit/transformer_extension_samples.npz');newa=np.load(R/'work/plan_audit/transformer_completion_samples.npz');weights=block_counts(1123,8,3000,771008)/1123
 for row in d['uniform_regret']:
  if row['model']=='CIFAR':
   vals=[]
   for run in c['runs']:
    choices=[x for x in run['budget']['selected'] if x['cap_average_bits']==row['cap']]
    vals.append(next(x['test_nll'] for x in choices if x['method']==row['method'])-next(x['test_nll'] for x in choices if x['method']=='uniform'))
   vals=np.asarray(vals);rng=np.random.default_rng(70421);ci=np.quantile(vals[rng.integers(5,size=(3000,5))].mean(1),[.025,.975]);estimate=vals.mean()
  else:
   source,arrays=(old,olda) if row['cap']==4 else (o,newa);vals=[]
   for draw in range(3):
    choices=[x for x in source['bit_decisions'] if x['average_bit_cap']==row['cap'] and x['calibration_draw']==draw]
    vals.append(arrays[next(x['samples_key'] for x in choices if x['method']==row['method'])]-arrays[next(x['samples_key'] for x in choices if x['method']=='uniform')])
   delta=np.mean(vals,axis=0);estimate=delta.mean();ci=np.quantile(weights@delta,[.025,.975])
  assert np.isclose(estimate,row['estimate'],atol=1e-14,rtol=0) and np.allclose(ci,row['ci95'],atol=1e-12,rtol=0)
 print(json.dumps({'status':'pass','writes':False,'packaged_evidence_numerically_unchanged':len(SOURCES),'bit_sweep_points':len(d['bit_sweep']),'paired_granularity_seeds':len(d['paired_granularity']),'rescaling_points':len(d['normalization']),'decision_points_and_CIs':len(d['uniform_regret'])},indent=2))
if __name__=='__main__':main()

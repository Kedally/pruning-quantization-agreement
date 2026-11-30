"""Tables assembled directly from validated completion artifacts."""
import json,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'work/plan_audit'))
from transformer_extension_stats import block_counts

def load(p):return json.loads((R/p).read_text(encoding='utf-8-sig'))
def table(headers,rows):
 return '\n\n| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)+'\n'
def f(x):return f'{x:.6f}'
def ci(v,b):return f'{v:.6f} [{b[0]:.6f}, {b[1]:.6f}]'
def cluster(v):
 v=np.asarray(v);rng=np.random.default_rng(70421)
 return ci(v.mean(),np.quantile(v[rng.integers(len(v),size=(3000,len(v)))].mean(1),[.025,.975]))

def build():
 c=load('outputs/resnet18_cifar10_p0_p1.json');o=load('work/plan_audit/transformer_completion.json')
 assert c['status']==o['status']=='complete' and len(c['runs'])==5
 old=load('work/plan_audit/transformer_checks.json')['per_output_channel_extension']
 runs=sorted(c['runs'],key=lambda r:r['seed']);s='\n## A.1 Completed model and item inference\n'
 s+=table(['Seed','FP accuracy (%)','Scalar items','Coupled channels','Fold logit error'],[[r['seed'],f"{r['FP_test']['accuracy']*100:.2f}",len(r['factor1']['rows']),len(r['factor2']['channels']),f"{r['BN_fold_max_float64_logit_error']:.3g}"] for r in runs])
 s+='Hierarchical intervals use 3,000 model-cluster and nested-item replicates. Heterogeneity tests preserve covariance from shared candidate identities. The seven-comparison BH correction below applies to heterogeneity tests, separately from the 30-test OPT matrix family.\n'
 s+=table(['Comparison','Mean tau [hierarchical 95% CI]','Observed seed variance','Sampling-null variance','p','BH q'],[[x['comparison'],ci(x['metrics']['tau_b']['mean'],x['metrics']['tau_b']['hierarchical_ci95']),f(x['metrics']['tau_b']['observed_between_seed_variance']),f(x['metrics']['tau_b']['expected_between_seed_variance_under_shared_sampling_null']),f(x['metrics']['tau_b']['heterogeneity_p']),f(x['heterogeneity_BH_q_across_7_comparisons'])] for x in c['aggregate']['item_hierarchy']])
 s+=table(['Seed','Channel minus tensor tau [paired 95% CI]','Spearman shift [95% CI]','Jaccard shift [95% CI]'],[[x['seed']]+[ci(x['paired_shift'][m]['estimate'],x['paired_shift'][m]['ci95']) for m in ['tau_b','spearman','top20_jaccard']] for x in c['aggregate']['paired_granularity']])
 s+='\n## A.2 Complete CIFAR allocation and P20 controls\n\nNLL values average five independently trained models. Intervals in this table resample those five model-level paired differences (3,000 replicates); image-conditional intervals for each model are also stored in the evidence. Common-cap regret subtracts the native joint calibration rule. Exact-storage regret subtracts the native rule at the same consumed bytes.\n'
 out=[]
 for cap in [3,4]:
  for method in [x['method'] for x in runs[0]['budget']['selected'] if x['cap_average_bits']==cap]:
   rows=[next(x for x in r['budget']['selected'] if x['cap_average_bits']==cap and x['method']==method) for r in runs]
   out.append([cap,method,f(np.mean([x['test_nll'] for x in rows]))]+[cluster([x[k]['delta_test_nll'] for x in rows]) for k in ['delta_nll_vs_uniform','common_cap_regret','exact_storage_regret']])
 s+=table(['Cap','Rule','Test NLL','Delta vs uniform [95% CI]','Common-cap regret [95% CI]','Exact-storage regret [95% CI]'],out)
 s+='Exact stage choices and consumed storage follow. Cap bytes include common metadata and unchanged floating-point parameters. No average over unweighted stage bits is used.\n'
 s+=table(['Seed','Cap','Rule','Stage bits','Bytes / cap','Exact-cost candidates'],[[r['seed'],x['cap_average_bits'],x['method'],'/'.join(map(str,x['bits'])),f"{x['used_bytes']} / {x['cap_bytes']}",x['exact_storage_candidates']] for r in runs for x in r['budget']['selected']])
 s+='P20 validation is diagnostic: its 744 images selected the training checkpoint. The clipped score is prespecified; absolute and ascending-rank weights are exploratory and use calibration only.\n'
 s+=table(['Seed','Stage','Cal P20 [95% CI]','Validation P20 [95% CI]','Absolute weight','Rank weight'],[[r['seed'],x['stage'],ci(x['P20_actual'],x['P20_validation']['calibration_ci95']),ci(x['P20_validation']['validation_mean_delta_ce'],x['P20_validation']['validation_ci95']),f(x['P20_absolute']),f(x['P20_rank'])] for r in runs for x in r['budget']['stage_scores']])
 s+='\n## A.3 Complete OPT allocation and reverse pruning\n\nIntervals below use 3,000 paired circular moving-block replicates of length eight, shared across rules and the three fixed calibration draws. They condition on the selected decisions and one checkpoint; DP is not refit within each replicate. All methods in each regime have identical payload or global removed-weight count. Four-bit search uses {2,3,4,6,8}; five-bit search uses {3,4,5,6,8}. Fifty-percent pruning uses quarter quotas, while thirty-percent pruning uses tenth quotas with largest-remainder integer rounding.\n'
 for label,source,file,family,budget,ref in [('3-bit',old,'transformer_extension_samples.npz','precision',3,'native_quantization'),('4-bit',old,'transformer_extension_samples.npz','precision',4,'native_quantization'),('5-bit',o,'transformer_completion_samples.npz','precision',5,'native_quantization'),('50% sparse',old,'transformer_extension_samples.npz','sparsity',.5,'native_pruning'),('30% sparse',o,'transformer_completion_samples.npz','sparsity',.3,'native_pruning')]:
  arrays=np.load(R/'work/plan_audit'/file);rows=source['bit_decisions' if family=='precision' else 'sparsity_decisions']
  if family=='precision':rows=[x for x in rows if x['average_bit_cap']==budget]
  methods=list(dict.fromkeys(x['method'] for x in rows));values={m:np.mean([arrays[next(x['samples_key'] for x in rows if x['method']==m and x['calibration_draw']==d)] for d in range(3)],axis=0) for m in methods}
  n=len(values['uniform']);weights=block_counts(n,8,3000,771008)/n
  out=[]
  for method,v in values.items():
   du=v-values['uniform'];dr=v-values[ref]
   out.append([method,f(v.mean()),f(np.exp(v.mean())),ci(du.mean(),np.quantile(weights@du,[.025,.975])),ci(dr.mean(),np.quantile(weights@dr,[.025,.975]))])
  s+='\n### '+label+'\n'+table(['Rule','Test NLL','PPL from mean NLL','Delta vs uniform [95% CI]','Native regret [95% CI]'],out)
 s+='\n## A.4 Matrix multiple testing and channel inference\n'
 items=load('work/plan_audit/transformer_p0_items.json')
 # Preserve every field in linked JSON; printed table uses explicitly named keys.
 s+='The complete 30-test family, permutation-null standard errors, all three rank statistics and decision flags are in [OPT item inference](evidence/opt_items.json). The paired 132-channel estimates and bootstrap intervals are in [OPT channel inference](evidence/opt_channels.json). Four BH discoveries and two all-flag discoveries are listed in the main text. No post-hoc test family was substituted.\n'
 s+='\n## A.5 Actual completion compute\n'
 timing=load('work/p0_p1/completion_actual_timing.json')
 s+=f"The completion coordinator recorded {timing['phase1_wall_seconds']:.2f} seconds ({timing['phase1_wall_seconds']/3600:.3f} hours) elapsed for Phase 1. Its measured scheduling projection was {timing['schedule']['projected_total_seconds']:.2f} seconds. CPU workers overlap GPU training and are not added again to elapsed time. Earlier completed training and reused source-matched diagnostic caches are excluded from this incremental completion time. Report construction and rendering are timed separately in the build manifest.\n"
 s+=table(['Component','Seconds','Accounting'],[[f'Training invocation, seed {k}',f(v),'Includes resume/reuse as logged'] for k,v in timing['training'].items()]+[[f'GPU diagnostics, seed {k}',f(v),'Includes cache reads and CPU postprocessing'] for k,v in timing['GPU_diagnostics'].items()]+[['OPT controls',f(timing['OPT_seconds']),'Serialized GPU subprocess'],['Phase 1 elapsed',f(timing['phase1_wall_seconds']),'Wall time; overlapping workers counted once']])
 return s

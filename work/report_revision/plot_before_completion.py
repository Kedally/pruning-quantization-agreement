"""Four publication figures; no new model evaluations or invented missing panels."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from audit_inference import bootstrap_indices,sampled_metrics
sys.path.insert(0,str(Path(__file__).parent/'plan_audit'))
from transformer_extension_stats import block_counts
R=Path(__file__).resolve().parents[1];S=R/'submission';F=S/'figures'
COL=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#000000']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'pdf.fonttype':42})
def read(p):return json.loads((R/p).read_text(encoding='utf-8-sig'))
def save(fig,name):
 fig.savefig(F/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(F/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def summary(v):
 v=np.asarray(v);rng=np.random.default_rng(70421);rep=v[rng.integers(len(v),size=(3000,len(v)))].mean(1)
 return float(v.mean()),np.quantile(rep,[.025,.975]).tolist()
def main():
 F.mkdir(parents=True,exist_ok=True);c=read('outputs/resnet18_cifar10_audit.json');o=read('work/plan_audit/transformer_checks.json')['per_output_channel_extension'];items=read('work/plan_audit/transformer_p0_items.json')
 data={'scope':'CIFAR: completed 3 seeds, 32 items per seed; OPT: 1 checkpoint, 3 calibration draws. Five-seed expansion and OPT 5-bit allocation not measured.','paired_granularity':[],'uniform_regret':[]}
 bits=[2,3,4,6,8];fig,ax=plt.subplots(1,2,figsize=(9.2,3.1),layout='constrained')
 rows=[r for r in c['aggregate']['perturbation'] if r['action']!='P'];means=[r['pruning_vs_rounding']['tau_b']['mean'] for r in rows];ci=np.array([r['pruning_vs_rounding']['tau_b']['seed_bootstrap_ci95'] for r in rows])
 ax[0].plot(bits,means,'o-',color=COL[0]);ax[0].fill_between(bits,ci[:,0],ci[:,1],alpha=.18,color=COL[0]);ax[0].set_title('CIFAR ResNet-18: 3 seeds, 32 coordinates')
 methods=['magnitude','reconstruction_OBD','HAWQ_loss_trace','P20_actual','Wanda','AWQ_style'];labels=['Magnitude','Reconstruction OBD','HAWQ loss trace','P20 actual','Wanda','AWQ-style']
 for k,(method,label) in enumerate(zip(methods,labels)):
  rr=[next(r for r in items['rows'] if r['kind']=='MLP_matrix' and r['quantizer']==b and r['method']==method)['pooled']['tau_b'] for b in bits]
  x=np.array(bits)+(k-2.5)*.045;y=np.array([r['estimate'] for r in rr]);lo=np.array([r['ci95'][0] for r in rr]);hi=np.array([r['ci95'][1] for r in rr]);ax[1].errorbar(x,y,yerr=[y-lo,hi-y],color=COL[k],marker='o',ms=3,lw=1,capsize=2,label=label)
 ax[1].set_title('OPT-125M: 24 matrices, item-level 95% CIs');ax[1].legend(ncol=2,loc='lower right')
 for a in ax:a.set(xlabel='Bit width',ylabel="Kendall's tau-b",xticks=bits,ylim=(-1.05,1.05));a.axhline(0,color='.7',lw=.7)
 save(fig,'fig1_bit_sweep')
 fig,ax=plt.subplots(1,2,figsize=(9.2,2.8),layout='constrained')
 for j,run in enumerate(c['runs']):
  rows=run['factor2']['channels'];p=np.array([[r['actions']['P']['delta_ce'] for r in rows]]);q=[np.array([[r['actions']['Q4_'+m]['delta_ce'] for r in rows]]) for m in ['tensor','channel']]
  ix=bootstrap_indices([r['block'] for r in rows],3000,np.random.default_rng(501+j));boot=[sampled_metrics(p,v,ix)[0,:,0] for v in q];delta=boot[1]-boot[0]
  vals=[run['factor2']['comparisons'][i]['tau_b'] for i in range(2)];bounds=np.quantile(delta,[.025,.975]);d=vals[1]-vals[0]
  ax[0].plot([0,1],vals,'o-',color=COL[j],label=f'Seed {run["seed"]}');ax[1].errorbar(d,j,xerr=[[max(0,d-bounds[0])],[max(0,bounds[1]-d)]],fmt='o',color=COL[j],capsize=4)
  data['paired_granularity'].append({'seed':run['seed'],'tau':vals,'shift':d,'paired_item_ci95':bounds.tolist(),'strata':8,'items':32,'B':3000})
 ax[0].set(xticks=[0,1],xticklabels=['Tensor-wide','Per-output-channel'],ylabel="Kendall's tau-b",title='Fixed internal channel support');ax[0].legend()
 ax[1].axvline(0,color='.5',lw=.8);ax[1].set(yticks=range(3),yticklabels=['Seed 0','Seed 1','Seed 2'],xlabel='Channel minus tensor tau-b',title='Paired within-block item bootstrap, 95% CI');save(fig,'fig2_granularity_paired')
 fig,ax=plt.subplots(figsize=(7.6,2.6),layout='constrained')
 for k,(field,label,style) in enumerate([('raw_magnitude_global_ranks','Raw magnitude','o-'),('recomputed_OBD_ranks','Recomputed OBD','s--'),('within_layer_percentile_magnitude_ranks','Within-layer percentile','^:')]):
  vals=[r[field]['tau_b']['mean'] for r in c['aggregate']['normalization']];ax.plot(range(3),vals,style,color=COL[k],label=label,ms=6-k)
 ax.set(xticks=range(3),xticklabels=['1/8','1','8'],xlabel='Function-preserving scale alpha',ylabel='Tau-b against alpha = 1',ylim=(.55,1.05));ax.legend(ncol=3,loc='lower center');save(fig,'fig3_normalization_rescaling')
 fig,axes=plt.subplots(1,4,figsize=(9.2,3.5),layout='constrained')
 cm=['native_joint_calibration','additive_Q','magnitude','reconstruction_OBD','P20_actual','uniform'];cl=['Native joint','Additive Q','Magnitude','Recon. OBD','P20','Uniform']
 for ai,cap in enumerate([3,4]):
  for j,(method,label) in enumerate(zip(cm,cl)):
   values=[]
   for run in c['runs']:
    rr=[r for r in run['budget']['selected'] if r['cap_average_bits']==cap];u=next(r['test_nll'] for r in rr if r['method']=='uniform');values.append(next(r['test_nll'] for r in rr if r['method']==method)-u)
   mean,ci=summary(values);axes[ai].errorbar(mean,j,xerr=[[max(0,mean-ci[0])],[max(0,ci[1]-mean)]],fmt='o',color=COL[j%7],capsize=3)
   data['uniform_regret'].append({'model':'CIFAR','cap':cap,'method':method,'estimate':mean,'ci95':ci,'unit':'3 model clusters','values':values})
  axes[ai].set(yticks=range(len(cm)),yticklabels=cl,title=f'CIFAR {cap}-bit cap')
 arr=np.load(R/'work/plan_audit/transformer_extension_samples.npz');om=methods+['native_quantization','uniform'];ol=labels+['Native Q','Uniform'];weights=None
 for j,(method,label) in enumerate(zip(om,ol)):
  diffs=[]
  for draw in range(3):
   rr=[r for r in o['bit_decisions'] if r['average_bit_cap']==4 and r['calibration_draw']==draw];m=next(r for r in rr if r['method']==method);u=next(r for r in rr if r['method']=='uniform');diffs.append(arr[m['samples_key']]-arr[u['samples_key']])
  d=np.mean(diffs,axis=0);n=len(d)
  if weights is None:weights=block_counts(n,8,3000,507)/n
  mean=float(d.mean());ci=np.quantile(weights@d,[.025,.975]);axes[2].errorbar(mean,j,xerr=[[max(0,mean-ci[0])],[max(0,ci[1]-mean)]],fmt='o',color=COL[j%7],capsize=3)
  data['uniform_regret'].append({'model':'OPT','cap':4,'method':method,'estimate':mean,'ci95':ci.tolist(),'unit':'paired circular text blocks, length 8; mean of 3 fixed draws','B':3000})
 axes[2].set(yticks=range(len(om)),yticklabels=ol,title='OPT 4-bit cap')
 for a in axes[:3]:a.axvline(0,color='.5',lw=.7);a.set_xscale('symlog',linthresh=.02);a.set_xlabel('Test NLL minus uniform');a.invert_yaxis()
 axes[3].axis('off');axes[3].text(.5,.5,'OPT 5-bit cap\n\nNot measured\nNo values imputed',ha='center',va='center',transform=axes[3].transAxes,color='.35');save(fig,'fig4_decision_regret')
 (S/'evidence').mkdir(exist_ok=True);(S/'evidence/figure_data.json').write_text(json.dumps(data,indent=2,allow_nan=False))
 print(json.dumps({'figures':4,'formats':['300 DPI PNG','vector PDF'],'missing':'OPT 5-bit; five-seed CIFAR expansion'}))
if __name__=='__main__':main()

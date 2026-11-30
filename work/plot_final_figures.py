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
 F.mkdir(parents=True,exist_ok=True);c=read('outputs/resnet18_cifar10_p0_p1.json');assert c['status']=='complete' and len(c['runs'])==5;completion=read('work/plan_audit/transformer_completion.json');assert completion['status']=='complete';o=read('work/plan_audit/transformer_checks.json')['per_output_channel_extension'];items=read('work/plan_audit/transformer_p0_items.json')
 data={'scope':'CIFAR: 5 seeds, 96 scalar coordinates and 96 coupled channels per seed. OPT: 1 checkpoint, 3 fixed calibration draws; 24 matrices, 132 channels.','bit_sweep':[],'normalization':[],'paired_granularity':[],'uniform_regret':[]}
 bits=[2,3,4,6,8];fig,ax=plt.subplots(1,2,figsize=(9.2,3.1),layout='constrained')
 rows=[next(r for r in c['aggregate']['item_hierarchy'] if r['comparison']==f'scalar_q{bit}')['metrics']['tau_b'] for bit in bits]
 means=[r['mean'] for r in rows];ci=np.array([r['hierarchical_ci95'] for r in rows])
 data['bit_sweep'].extend({'model':'CIFAR','bit':b,'estimate':r['mean'],'ci95':r['hierarchical_ci95'],'unit':'5 model clusters and nested items'} for b,r in zip(bits,rows))
 ax[0].plot(bits,means,'o-',color=COL[0]);ax[0].fill_between(bits,ci[:,0],ci[:,1],alpha=.18,color=COL[0]);ax[0].set_title('CIFAR ResNet-18: 5 seeds, 96 coordinates')
 methods=['magnitude','reconstruction_OBD','HAWQ_loss_trace','P20_actual','Wanda','AWQ_style'];labels=['Magnitude','Reconstruction OBD','HAWQ loss trace','P20 actual','Wanda','AWQ-style']
 for k,(method,label) in enumerate(zip(methods,labels)):
  rr=[next(r for r in items['rows'] if r['kind']=='MLP_matrix' and r['quantizer']==b and r['method']==method)['pooled']['tau_b'] for b in bits]
  data['bit_sweep'].extend({'model':'OPT','bit':b,'method':method,'estimate':r['estimate'],'ci95':r['ci95'],'unit':'24 matrix items; mean of 3 fixed calibration draws'} for b,r in zip(bits,rr))
  x=np.array(bits)+(k-2.5)*.045;y=np.array([r['estimate'] for r in rr]);lo=np.array([r['ci95'][0] for r in rr]);hi=np.array([r['ci95'][1] for r in rr]);ax[1].errorbar(x,y,yerr=[y-lo,hi-y],color=COL[k],marker='o',ms=3,lw=1,capsize=2,label=label)
 ax[1].set_title('OPT-125M: 24 matrices, item-level 95% CIs');ax[1].legend(ncol=2,loc='lower right',handletextpad=.8,handlelength=2)
 for a in ax:a.set(xlabel='Bit width',ylabel="Kendall's tau-b",xticks=bits,ylim=(-1.05,1.05));a.axhline(0,color='.7',lw=.7)
 save(fig,'fig1_bit_sweep')
 fig,ax=plt.subplots(1,2,figsize=(9.2,2.8),layout='constrained')
 for j,run in enumerate(c['runs']):
  rows=run['factor2']['channels'];p=np.array([[r['actions']['P']['delta_ce'] for r in rows]]);q=[np.array([[r['actions']['Q4_'+m]['delta_ce'] for r in rows]]) for m in ['tensor','channel']]
  paired=next(r for r in c['aggregate']['paired_granularity'] if r['seed']==run['seed'])['paired_shift']['tau_b']
  vals=[run['factor2']['comparisons'][i]['tau_b'] for i in range(2)];bounds=np.asarray(paired['ci95']);d=paired['estimate']
  ax[0].plot([0,1],vals,'o-',color=COL[j],label=f'Seed {run["seed"]}');ax[1].errorbar(d,j,xerr=[[max(0,d-bounds[0])],[max(0,bounds[1]-d)]],fmt='o',color=COL[j],capsize=4)
  data['paired_granularity'].append({'seed':run['seed'],'tau':vals,'shift':d,'paired_item_ci95':bounds.tolist(),'strata':8,'items':96,'B':3000})
 ax[0].set(xticks=[0,1],xticklabels=['Tensor-wide','Per-output-channel'],ylabel="Kendall's tau-b",title='Fixed internal channel support');ax[0].legend()
 ax[1].axvline(0,color='.5',lw=.8);ax[1].set(yticks=range(5),yticklabels=[f'Seed {i}' for i in range(5)],xlabel='Channel minus tensor tau-b',title='Paired within-block item bootstrap, 95% CI');save(fig,'fig2_granularity_paired')
 fig,ax=plt.subplots(figsize=(7.6,2.6),layout='constrained')
 for k,(field,label,style) in enumerate([('raw_magnitude_global_ranks','Raw magnitude','o-'),('recomputed_OBD_ranks','Recomputed OBD','s--'),('within_layer_percentile_magnitude_ranks','Within-layer percentile','^:')]):
  vals=[float(np.mean([next(e for e in run['factor3']['experiments'] if e['alpha']==alpha)[field]['tau_b'] for run in c['runs']])) for alpha in [.125,1.,8.]];ax.plot(range(3),vals,style,color=COL[k],label=label,ms=6-k)
  data['normalization'].extend({'field':field,'alpha':alpha,'mean_tau_b':v} for alpha,v in zip([.125,1.,8.],vals))
 ax.set(xticks=range(3),xticklabels=['1/8','1','8'],xlabel='Function-preserving scale alpha',ylabel='Tau-b against alpha = 1',ylim=(.4,1.05));ax.legend(ncol=3,loc='lower center');save(fig,'fig3_normalization_rescaling')
 fig,axes=plt.subplots(1,4,figsize=(9.2,3.5),layout='constrained')
 cm=['native_joint_calibration','additive_Q','magnitude','reconstruction_OBD','P20_actual','P20_absolute','P20_rank','uniform'];cl=['Native joint','Additive Q','Magnitude','Recon. OBD','P20 clipped','P20 absolute','P20 rank','Uniform']
 rule_colors=dict(zip(methods,COL[:6]));rule_colors.update(native_joint_calibration='#000000',native_quantization='#000000',uniform='#777777',additive_Q=COL[2],P20_absolute=COL[4],P20_rank=COL[5])
 for ai,cap in enumerate([3,4]):
  for j,(method,label) in enumerate(zip(cm,cl)):
   values=[]
   for run in c['runs']:
    rr=[r for r in run['budget']['selected'] if r['cap_average_bits']==cap];u=next(r['test_nll'] for r in rr if r['method']=='uniform');values.append(next(r['test_nll'] for r in rr if r['method']==method)-u)
   mean,ci=summary(values);axes[ai].errorbar(mean,j,xerr=[[max(0,mean-ci[0])],[max(0,ci[1]-mean)]],fmt='o',color=rule_colors[method],capsize=3)
   data['uniform_regret'].append({'model':'CIFAR','cap':cap,'method':method,'estimate':mean,'ci95':ci,'unit':'5 model clusters','values':values})
  axes[ai].set(yticks=range(len(cm)),yticklabels=cl,title=f'CIFAR {cap}-bit cap')
 om=methods+['native_quantization','uniform'];ol=['Magnitude','Recon. OBD','HAWQ trace','P20 clipped','Wanda','AWQ-style','Native Q','Uniform']
 for panel,cap,source,samplefile in [(2,4,o,'transformer_extension_samples.npz'),(3,5,completion,'transformer_completion_samples.npz')]:
  arr=np.load(R/'work/plan_audit'/samplefile);weights=None
  for j,(method,label) in enumerate(zip(om,ol)):
   diffs=[]
   for draw in range(3):
    rr=[r for r in source['bit_decisions'] if r['average_bit_cap']==cap and r['calibration_draw']==draw];m=next(r for r in rr if r['method']==method);u=next(r for r in rr if r['method']=='uniform');diffs.append(arr[m['samples_key']]-arr[u['samples_key']])
   d=np.mean(diffs,axis=0);n=len(d)
   if weights is None:weights=block_counts(n,8,3000,771008)/n
   mean=float(d.mean());ci=np.quantile(weights@d,[.025,.975]);axes[panel].errorbar(mean,j,xerr=[[max(0,mean-ci[0])],[max(0,ci[1]-mean)]],fmt='o',color=rule_colors[method],capsize=3)
   data['uniform_regret'].append({'model':'OPT','cap':cap,'method':method,'estimate':mean,'ci95':ci.tolist(),'unit':'paired circular text blocks, length 8; mean of 3 fixed draws','B':3000})
  axes[panel].set(yticks=range(len(om)),yticklabels=ol,title=f'OPT {cap}-bit cap')
 from matplotlib.ticker import LogFormatterSciNotation,NullLocator
 for panel,a in enumerate(axes):
  a.axvline(0,color='.5',lw=.7);a.set_xscale('symlog',linthresh=.02);a.set_xlabel('Delta NLL vs. uniform');a.invert_yaxis()
  subset=data['uniform_regret'][panel*8:(panel+1)*8]
  lo=min(x['ci95'][0] for x in subset);hi=max(x['ci95'][1] for x in subset)
  a.set_xlim(min(-.006,lo*1.6),max(.04,hi*1.8))
  a.set_xticks([0,1,10] if panel<2 else [0,.1,1] if panel==2 else [0,.1])
  a.xaxis.set_major_formatter(LogFormatterSciNotation(base=10,linthresh=.02));a.xaxis.set_minor_locator(NullLocator());a.tick_params(axis='x',labelsize=8)
 save(fig,'fig4_decision_regret')
 (S/'evidence').mkdir(exist_ok=True);(S/'evidence/figure_data.json').write_text(json.dumps(data,indent=2,allow_nan=False))
 print(json.dumps({'figures':4,'formats':['300 DPI PNG','vector PDF'],'completed':'5-seed CIFAR and OPT 5-bit' }))
if __name__=='__main__':main()

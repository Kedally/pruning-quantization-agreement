"""Machine-readable audit and standalone figures; does not update the paper."""
from pathlib import Path
import json, itertools, zipfile
import numpy as np
from metrics import stats,dump
R=Path(__file__).parent;OUT=R.parents[1]/'outputs';OUT.mkdir(exist_ok=True)

def loadglob(pattern):return [json.loads(p.read_text()) for p in sorted(R.glob(pattern))]
def mean_ci(values):
    a=np.asarray([x for x in values if x is not None],float);n=len(a)
    return {'mean':float(a.mean()) if n else None,'model_seed_CI95':(a.mean()+np.array([-1,1])*2.7764451051977987*a.std(ddof=1)/np.sqrt(n)).tolist() if n==5 else None,'n':n}

def main():
    cnn=loadglob('cnn_*.json');budget=loadglob('budget_*.json');quant=loadglob('quantizer_*.json');fixed=loadglob('fixed_*.json');theory=json.loads((R/'theory_checks.json').read_text())
    counts={'expanded_CNN_models':len(cnn),'storage_CNN_models':len(budget),'storage_assignments':sum(len(d['allocations']) for d in budget),
            'quantizer_control_models':len(quant),'fixed_coordinate_float64_models':len(fixed),'synthetic_settings':len(theory['synthetic_rows'])}
    result={'counts':counts,'primary_statistic':'Kendall tau-b; Spearman secondary. Undefined/tied correlations remain null.',
            'report_status':'On hold. This batch does not alter PDF or HTML paper drafts.',
            'C1_rounding':theory['C1_actual_rounding'],'synthetic_regression':theory['pooled_regression']}
    rows=theory['synthetic_rows'];result['correlation_formula_checks']={
        'max_crest_ratio_identity_error':max(x['formula_ratio_max_abs_error'] for x in rows),
        'independence_log_formula_RMSE':float(np.mean([(x['independent_log_prediction']-x['highres_log_pearson'])**2 for x in rows])**.5),
        'covariance_formula_max_error':max(abs(x['covariance_log_prediction']-x['highres_log_pearson']) for x in rows),
        'normal_copula_mapping_RMSE':float(np.mean([(x['normal_copula_spearman_prediction']-x['highres_actual_spearman'])**2 for x in rows])**.5)}
    result['H1_checks']={'nonmonotone_spearman_global_count':sum(any(np.diff([z['actual']['spearman'] for z in d['bit_sweep'] if z['layer']=='all'])>0) for d in cnn),
      'global_total':len(cnn),'nonmonotone_spearman_layer_count':sum(any(np.diff([z['actual']['spearman'] for z in d['bit_sweep'] if z['layer']==l])>0) for d in cnn for l in ['conv1','conv2','conv3','fc']),
      'layer_total':len(cnn)*4,'warning':'Failure of strict observed monotonicity is not itself a statistically significant population trend reversal; paired bootstrap intervals are in raw files.'}
    if fixed:
        result['H1_checks']['fixed_coordinate_float64_nonmonotone_layer_count']=sum(any(np.diff([z['cal']['spearman'] for z in d['summary'] if z['layer']==l])>0) for d in fixed for l in ['conv1','conv2','conv3','fc'])
        result['H1_checks']['fixed_coordinate_layer_total']=len(fixed)*4
        lists=[[r['id'] for r in d['rows']] for d in fixed];assert all(x==lists[0] for x in lists)
    result['gauge_checks']={'max_FP_logit_change':max(g['FP_logit_max_abs_difference'] for d in cnn for g in d['ReLU_gauge']),
      'max_OBD_absolute_change':max(abs(x['OBD_original']-x['OBD_rescaled']) for d in cnn for g in d['ReLU_gauge'] for x in g['OBD_autograd_checks']),
      'max_W4_loss_change_across_alpha':max(np.ptp([g['W4_cal_delta'] for g in d['ReLU_gauge']]) for d in cnn),
      'max_compensated_x10_FP_logit_change':max(x['FP_logit_max_abs_difference'] for d in cnn for x in d['outlier_controls'] if x['arm']=='compensated_x10')}
    result['budget_groups']=[];result['quantizer_groups']=[];result['ranking_groups']=[];result['normalization_groups']=[];result['outlier_groups']=[];result['granularity_groups']=[]
    for ds,ar in itertools.product(['mnist','fashion'],['plain','residual']):
        b=[d for d in budget if d['dataset']==ds and d['arch']==ar];q=[d for d in quant if d['dataset']==ds and d['arch']==ar];c=[d for d in cnn if d['dataset']==ds and d['arch']==ar]
        for cap,method in itertools.product([3,4],['cal_loss','isolated_Q','HAWQ_trace','magnitude','OBD_positive_diagonal_20pct','P20_actual','uniform']):
            chosen=[z for d in b for z in d['selected'] if z['cap_average_bits']==cap and z['method']==method]
            diffs=[]
            for d in b:
                r=next(z for z in d['selected'] if z['cap_average_bits']==cap and z['method']==method)
                oracle=next(z for z in d['selected'] if z['cap_average_bits']==cap and z['method']=='cal_loss')
                diffs.append(r['test']['loss']-oracle['test']['loss'])
            result['budget_groups'].append({'dataset':ds,'arch':ar,'bit_cap':cap,'method':method,'test_accuracy':mean_ci([z['test']['acc'] for z in chosen]),
                                           'test_NLL':mean_ci([z['test']['loss'] for z in chosen]),'paired_NLL_difference_vs_cal_optimum':mean_ci(diffs)})
        for method in ['RTN4_tensor','RTN4_per_output','OBS4_fixed_column_order','nonuniform15_Lloyd','nonuniform16_Lloyd','activation_scaling_grid_search']:
            z=[r for d in q for r in d['rows'] if r['method']==method]
            result['quantizer_groups'].append({'dataset':ds,'arch':ar,'method':method,'cal_delta_CE':mean_ci([r['cal_delta_CE'] for r in z]),
                                              'test_delta_CE':mean_ci([r['test_delta_CE'] for r in z]),'exact_local_reconstruction':mean_ci([r['exact_local_reconstruction'] for r in z])})
        for layer,bits in itertools.product(['all','conv1','conv2','conv3','fc'],[2,3,4,6,8]):
            z=[r for d in c for r in d['bit_sweep'] if r['layer']==layer and r['bits']==bits]
            result['ranking_groups'].append({'dataset':ds,'arch':ar,'layer':layer,'bits':bits,'tau_b':mean_ci([r['actual']['tau_b'] for r in z]),'spearman':mean_ci([r['actual']['spearman'] for r in z]),'deadzone':mean_ci([r['deadzone_fraction'] for r in z])})
        for mode in ['actual','both_layer_mean_abs_normalized','both_layer_quantile_normalized','relative_damage_normalized_by_weight_energy']:
            rr=[r for d in c for r in d['bit_sweep'] if r['layer']=='all' and r['bits']==4]
            result['normalization_groups'].append({'dataset':ds,'arch':ar,'mode':mode,'tau_b':mean_ci([r[mode]['tau_b'] for r in rr])})
        for arm in ['original','literal_x10','compensated_x10']:
            result['outlier_groups'].append({'dataset':ds,'arch':ar,'arm':arm,'tau_b':mean_ci([r['tau_b'] for d in c for r in d['outlier_controls'] if r['arm']==arm])})
        for kind in ['weight','nested2','nested4','nested8','channel','layer']:
            result['granularity_groups'].append({'dataset':ds,'arch':ar,'kind':kind,'tau_b':mean_ci([r['tau_b'] for d in c for r in d['retrospective_tau_b'] if r['kind']==kind and r['action']=='q4'])})
    result['quantizer_objective_checks']={'mean_offdiagonal_energy_fraction':float(np.mean([d['off_diagonal_energy_fraction'] for d in quant])),
       'max_OBS_identity_error':max(abs(x['damped_reconstruction']-x['constrained_formula']) for d in quant for r in d['scalar_compensation'] for x in r['actions'].values()),
       'scope':'exact local quadratic reconstruction objective and separately measured actual network CE; objective improvements need not agree'}
    # True inverse-SQNR for full group zeroing is identically1. This is NOT the
    # signed loss divided by weight energy, which was separately recorded.
    sqnr=[]
    for p in sorted((R.parent/'revision'/'results').glob('importance_*.json')):
        d=json.loads(p.read_text())
        for kind in ['weight','channel','layer']:
            rr=[r for r in d['rows'] if r['kind']==kind];ps=[r['prune']['delta_norm2']/r['magnitude'] for r in rr];qs=[r['q4']['delta_norm2']/r['magnitude'] for r in rr]
            sqnr.append({'dataset':d['dataset'],'arch':d['arch'],'seed':d['seed'],'kind':kind,'P_inverse_SQNR':ps,'Q_inverse_SQNR':qs,**stats(ps,qs)})
    result['SQNR_full_group_pruning']=sqnr
    lmfile=R/'transformer_checks.json'
    if lmfile.exists():
        lm=json.loads(lmfile.read_text());result['transformer']={k:lm[k] for k in ['protocol','baseline_test','correlations','bit_decisions','sparsity_decisions']};counts['transformer_calibration_draws']=3
    else:result['transformer']={'status':'RUNNING / final result not yet available'}
    result['remaining_dependencies']=[{'item':'ResNet-18 on ImageNet-1k','status':'UNRUN','reason':'User confirmed ImageNet is not downloaded. Existing datasets do not substitute for it.',
                                     'source':'https://www.image-net.org/download'},
      {'item':'Modern multi-billion-parameter models','status':'OUTSIDE EXECUTED SCOPE','reason':'One125M transformer and small CNNs do not establish scale generality.'},
      {'item':'Exact published AWQ/HAWQ/GPTQ end-to-end pipelines','status':'NOT CLAIMED','reason':'Mechanism controls and HAWQ trace sensitivity objective are implemented; full published pipelines with their original training/search are not.'}]
    result['inference_limits']=['Exploratory t intervals over5 model seeds; no multiplicity-adjusted significance or universal equivalence claim.',
       'Original sampled-coordinate CNN results vary both model seed and coordinate draw; fixed-coordinate float64 replication isolates the former conditional on its32-coordinate sample.',
       'Hutchinson diagonal/trace uncertainty is reported; clipping noisy negative diagonal entries defines a separate heuristic.',
       'A failed high-resolution approximation is diagnosed with actual loss, not repaired by deleting its assumptions.',
       'Finite calibration/test sets and finite model families always leave sampling and external-validity uncertainty.']
    dump(OUT/'plan_audit_results.json',result)
    # Three standalone scientific figures. Never update an existing paper.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    fig,axes=plt.subplots(1,4,figsize=(13,3.6),constrained_layout=True)
    for ax,(ds,ar) in zip(axes,itertools.product(['mnist','fashion'],['plain','residual'])):
        arr=np.array([[next(r['tau_b']['mean'] for r in result['ranking_groups'] if r['dataset']==ds and r['arch']==ar and r['layer']==l and r['bits']==b) for b in [2,3,4,6,8]] for l in ['conv1','conv2','conv3','fc']])
        im=ax.imshow(arr,vmin=-1,vmax=1,cmap='RdBu_r');ax.set_xticks(range(5),[2,3,4,6,8]);ax.set_yticks(range(4),['conv1','conv2','conv3','fc']);ax.set_title(ds+' / '+ar);ax.set_xlabel('Bits')
        for i,j in itertools.product(range(4),range(5)):ax.text(j,i,f'{arr[i,j]:.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=axes,label='Mean Kendall tau-b over 5 model/candidate seeds',shrink=.8);fig.savefig(OUT/'audit_bit_sweep.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),constrained_layout=True)
    sample=rows[::5]
    for ax,key,title in zip(axes,['independent_log_prediction','covariance_log_prediction'],['Independence formula','Covariance-corrected identity']):
        ax.scatter([x[key] for x in sample],[x['highres_log_pearson'] for x in sample],s=6,alpha=.3);ax.plot([0,1],[0,1],color='black',lw=1);ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted log-domain Pearson',ylabel='Observed high-resolution-model Pearson',title=title)
    fig.savefig(OUT/'audit_correlation_formula.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True);methods=['uniform','magnitude','OBD_positive_diagonal_20pct','HAWQ_trace','isolated_Q','cal_loss'];labels=['Uniform','Magnitude reuse','OBD proxy reuse','Trace × error','Isolated loss','Joint cal optimum']
    for ax,cap in zip(axes,[3,4]):
        for ds,ar in itertools.product(['mnist','fashion'],['plain','residual']):
            vals=[next(r['test_accuracy']['mean'] for r in result['budget_groups'] if r['dataset']==ds and r['arch']==ar and r['bit_cap']==cap and r['method']==method)*100 for method in methods]
            ax.plot(range(len(methods)),vals,'o-',ms=3,label=ds+'/'+ar)
        ax.set_xticks(range(len(methods)),labels,rotation=25,ha='right');ax.set_ylabel('Test accuracy (%)');ax.set_title(f'Same actual storage cap as uniform {cap}-bit')
    axes[1].legend(fontsize=7);fig.savefig(OUT/'audit_budget_transfer.png');plt.close(fig)
    print(json.dumps({'counts':counts,'H1':result['H1_checks'],'gauge':result['gauge_checks']}))

if __name__=='__main__':main()

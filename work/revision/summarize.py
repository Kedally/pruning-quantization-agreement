from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).parent
def read(p):return json.loads(p.read_text())
def summary(a):
    a=np.asarray(a,float);return {'mean':float(a.mean()),'ci95_half':float(2.776445105*a.std(ddof=1)/np.sqrt(len(a))) if len(a)>1 else 0,'min':float(a.min()),'max':float(a.max()),'n':len(a)}
def main():
    output={'groups':[],'evidence':{},'counts':{}}
    allb=[];alli=[];allr=[]
    for d in ['mnist','fashion']:
        for ar in ['plain','residual']:
            bs=[read(ROOT/f'budget_results_{d}_{ar}_{s}.json') for s in range(5)]
            ii=[read(ROOT/f'results/importance_{d}_{ar}_{s}.json') for s in range(5)]
            rr=[read(ROOT/f'robustness_{d}_{ar}_{s}.json') for s in range(5)]
            allb+=bs;alli+=ii;allr+=rr
            g={'dataset':d,'arch':ar,'baseline_acc':summary([100*b['baseline_test']['acc'] for b in bs]),'baseline_ce':summary([b['baseline_test']['loss'] for b in bs]),'importance':{},'robustness':{},'budget':{}}
            for kind in ['weight','channel','layer','nested2','nested4','nested8']:
                for action in ['relative','q2','q4','q8']:
                    rows=[next(x for x in i['summary'] if x['kind']==kind and x['action']==action) for i in ii]
                    g['importance'][kind+'_'+action]={k:summary([x[k] for x in rows]) for k in ['rho_P_Q','rho_magnitude_Q','rho_taylor_Q','negative_P','negative_Q','absolute_test_excess']}
                    if kind=='weight':g['importance'][kind+'_'+action]['rho_normP_Q']=summary([x['rho_normP_Q'] for x in rows])
            for label in [x['label'] for x in rr[0]['rows']]:
                row=[next(x for x in r['rows'] if x['label']==label) for r in rr]
                g['robustness'][label]={'acc':summary([100*x['test']['acc'] for x in row]),'ce':summary([x['test']['loss'] for x in row])}
            for budget in ['weight_equivalent_4bit','weight_equivalent_6bit']:
                g['budget'][budget]={}
                for method in [x['method'] for x in bs[0]['selected'] if x['budget_label']==budget]:
                    row=[next(x for x in b['selected'] if x['budget_label']==budget and x['method']==method) for b in bs]
                    g['budget'][budget][method]={k:summary([x[k]*(100 if k=='test_acc' else 1) for x in row]) for k in ['test_acc','test_loss','cal_excess_vs_joint_optimum','test_loss_difference_vs_cal_optimum','cost_bytes']}
            for meth in ['joint_calibration_optimum','additive_channel']:
                row=[next(x for x in b['structured_selected'] if x['method']==meth) for b in bs]
                g['budget']['pruning_'+meth]={'acc':summary([100*x['test_acc'] for x in row]),'ce':summary([x['test_loss'] for x in row])}
            g['shift']={label:summary([100*next(x for x in r['shift']['rows'] if x['label']==label)['test']['acc'] for r in rr]) for label in ['source_calibration','shifted_calibration']}
            g['shift']['FP']=summary([100*r['shift']['FP_baseline']['acc'] for r in rr])
            ds=[read(ROOT/f'decision_recovery_{d}_{ar}_{s}.json') for s in range(5)]
            g['decision_recovery']={}
            for ty,method in [('quantization','joint_calibration_optimum'),('quantization','additive_action_aware'),('quantization','pruning_raw_reuse'),('pruning','joint_calibration_optimum'),('pruning','additive_channel')]:
                row=[next(x for x in z['rows'] if x['type']==ty and x['method']==method) for z in ds]
                g['decision_recovery'][ty+'_'+method]={'acc_before':summary([100*x['before_acc'] for x in row]),'acc_after':summary([100*x['after']['acc'] for x in row]),'paired_acc_gain_pp':summary([100*(x['after']['acc']-x['before_acc']) for x in row])}
            output['groups'].append(g)
    output['counts']={'trained_models':20,'importance_runs':len(alli),'budget_runs':len(allb),'robustness_runs':len(allr),'bit_assignments_evaluated':sum(len(b['allocations']) for b in allb),'channel_masks_evaluated':sum(len(b['structured_masks']) for b in allb)}
    ev=output['evidence']
    ev['physical_pruning_max_logit_error']=max(b['physical_pruning']['cal_logits_max_abs_difference'] for b in allb)
    ev['packed_max_logit_error']=max(b['packed_artifact']['decoded_logits_max_abs_difference'] for b in allb)
    ev['packed_bytes_range']=[min(b['packed_artifact']['bytes'] for b in allb),max(b['packed_artifact']['bytes'] for b in allb)]
    ev['dense_parameters']=allb[0]['physical_pruning']['dense_parameters'];ev['pruned_parameters']=allb[0]['physical_pruning']['pruned_parameters']
    ev['dense_state_bytes']=allb[0]['physical_pruning']['dense_tensor_state_bytes'];ev['pruned_state_bytes']=allb[0]['physical_pruning']['pruned_tensor_state_bytes']
    ev['max_activation_tail_ratio']=max(x['max_over_p999'] for r in allr for x in r['activation_stats_cal'].values())
    ev['max_float32_float64_q8_delta_gap']=max(abs(x['float32_delta']-x['float64_delta']) for i in alli for x in i['numeric_spotchecks'])
    ev['max_noop_ce']=max(i['noop_max_abs_ce'] for i in alli)
    ev['taylor']={}
    for kind in ['weight','channel','layer']:
        for action in ['prune','q4']:
            rows=[x for i in alli for x in i['directional_taylor'] if x['kind']==kind and x['action']==action]
            ev['taylor'][kind+'_'+action]={'mean_abs_error':float(np.mean([x['abs_error'] for x in rows])),
                'first_order_mean_abs_error':float(np.mean([abs(x['first']-x['actual']) for x in rows])),'n':len(rows)}
    ev['additive_4bit_same_bits_as_oracle']=sum(next(x for x in b['selected'] if x['method']=='additive_action_aware' and x['budget_label']=='weight_equivalent_4bit')['bits']==next(x for x in b['selected'] if x['method']=='joint_calibration_optimum' and x['budget_label']=='weight_equivalent_4bit')['bits'] for b in allb)
    (ROOT/'summary.json').write_text(json.dumps(output,indent=2))
    for g in output['groups']:
        print(g['dataset'],g['arch'],'FP',g['baseline_acc']['mean'],'rho',[g['importance'][k+'_q4']['rho_P_Q']['mean'] for k in ['weight','channel','layer']],flush=True)
        print('robust acc',{k:round(v['acc']['mean'],3) for k,v in g['robustness'].items()})
        print('budget4 acc',{k:round(v['test_acc']['mean'],3) for k,v in g['budget']['weight_equivalent_4bit'].items()})
    print('evidence',ev)

if __name__=='__main__':main()

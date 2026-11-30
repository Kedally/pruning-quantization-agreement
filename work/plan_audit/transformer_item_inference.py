"""P0.1: item uncertainty, permutation nulls and one 30-test BH family."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import sys, json, time
import numpy as np
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent))
from audit_inference import item_inference,bh
from transformer_extension_stats import build_scores,METHODS
def atomic_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));os.replace(tmp,path)

def main():
    start=time.perf_counter();dest=R/'transformer_item_inference';dest.mkdir(exist_ok=True)
    source=R/'transformer_checks.json';old=json.loads((R/'transformer_checks_tensor_wide_archive.json').read_text())
    result=json.loads(source.read_text())['per_output_channel_extension']
    manifest={'B':3000,'matrix_shuffles':10000}
    fp=dest/'manifest.json'
    if fp.exists():assert json.loads(fp.read_text())==manifest
    else:atomic_json(fp,manifest)
    arrays=dict(np.load(R/'transformer_extension_samples.npz'));coef=dict(np.load(R/'transformer_extension_cache/score_coefficients.npz'))
    second=dict(np.load(R/'transformer_input_second_moments.npz'));absolute=dict(np.load(R/'transformer_extension_cache/input_mean_abs.npz'))
    traces={r['tensor']:r for r in old['loss_Hessian_trace']};union=np.asarray(old['calibration_union_indices'])
    local=[np.searchsorted(union,x) for x in old['calibration_indices']]
    cs=[];hs=[];ms=[]
    for ix in local:
        weights=np.zeros((1,len(union)));weights[0,ix]=1/len(ix)
        c,h,m=build_scores(result,arrays,weights,second,absolute,coef,traces);cs.append(c);hs.append(h);ms.append(m)
    rows=[];identity=0
    for kind,quantizers,methods in [('coupled_channel',['tensor','channel'],METHODS+['P_weights_actual']),('MLP_matrix',[2,3,4,6,8],METHODS)]:
        labels=[x['layer'] for x in result['channels']] if kind=='coupled_channel' else [0]*24
        for quant in quantizers:
            q=np.stack([np.asarray([arrays[f'channel{i}_Q4_{quant}'][ix].mean() for i in range(132)]) if kind=='coupled_channel' else
                np.asarray([arrays[f'matrix{result["matrix_order"].index(k)}_q{quant}'][ix].mean() for k in result['mlp_matrix_order']]) for ix in local])
            for method in methods:
                if kind=='coupled_channel':p=np.stack([(h[quant] if method=='HAWQ_loss_trace' else c[method])[0] for c,h in zip(cs,hs)])
                else:
                    p=np.stack([m[method][0] for m in ms])
                    if method=='HAWQ_loss_trace':
                        p=p*np.asarray([result['matrices'][result['matrix_order'].index(k)]['quantization_error_energy'][str(quant)]/result['matrices'][result['matrix_order'].index(k)]['quantization_error_energy']['4'] for k in result['mlp_matrix_order']])
                tag=f'{kind}_{quant}_{method}';path=dest/(tag+'.json');seed=71000+identity;identity+=1
                if path.exists():row=json.loads(path.read_text())
                else:
                    row,draws=item_inference(p,q,labels,seed,reps=3000,permutations=10000 if kind=='MLP_matrix' else 0)
                    row.update(kind=kind,quantizer=quant,method=method)
                    np.savez_compressed(dest/(tag+'.npz'),scores=p,sensitivities=q,**draws);atomic_json(path,row)
                rows.append(row);print(json.dumps({'stage':'OPT item inference','completed':len(rows),'total':44,'identity':tag}),flush=True)
    matrices=[r for r in rows if r['kind']=='MLP_matrix'];assert len(matrices)==30
    qs=bh([r['pooled']['tau_b']['permutation_p_two_sided'] for r in matrices])
    for r,q in zip(matrices,qs):
        r['BH_q_tau']=float(q);r['BH_reject_0_05']=bool(q<=.05)
        r['all_evidence_flags_pass']=bool(q<=.05 and r['flags']['triple_consistency'] and r['flags']['abs_tau_ge_2_SE_null'])
    output={'status':'complete','manifest':manifest,'rows':rows,'elapsed_seconds':time.perf_counter()-start,
        'protocol':{'estimand':'Mean of three fixed calibration-draw rank statistics; shared paired item resampling across draws.',
        'channels':'11 replacement draws within each of 12 blocks; 132 item occurrences, not unique IDs, in each bootstrap replicate.',
        'matrices':'24 paired matrices resampled with replacement. Sensitivity labels permuted across the 24 matrices, jointly across calibration draws.',
        'BH_family':'30 pooled two-sided Kendall tau permutation p-values: 6 criteria x 5 bit widths; q<=0.05. Spearman p-values are secondary, not an additional BH family.',
        'triple_rule':'tau item CI excludes zero; tau and rho point signs agree; Jaccard is above permutation-null mean for positive association or below for negative. Directional Jaccard p and rho CI exclusion are also reported separately.',
        'uncertainty_scope':'Items conditional on checkpoint and calibration draws; complements, does not replace, previous text moving-block bootstrap.',
        'null_effect_flag':'abs(tau)>=2*empirical permutation SD, requiring nondegenerate null.',
        'ties':'Average rank for Spearman; tau-b ties; stable occurrence-order top-k ties; undefined correlations remain null.'}}
    atomic_json(R/'transformer_p0_items.json',output)
    print(json.dumps({'stage':'OPT P0 complete','BH_rejections':sum(r['BH_reject_0_05'] for r in matrices),'all_flags':sum(r['all_evidence_flags_pass'] for r in matrices)}),flush=True)

if __name__=='__main__':main()

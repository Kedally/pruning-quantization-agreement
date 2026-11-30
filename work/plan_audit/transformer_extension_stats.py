"""Paired circular moving-block intervals; shared blocks preserve draw overlap.

The primary pooled estimand is the arithmetic mean over the three fixed
calibration draws. A three-draw resampling sensitivity interval is also saved.
Neither interval represents training-seed or candidate-sampling uncertainty.
"""
from pathlib import Path
import os
# This script also runs standalone; avoid oversubscribing BLAS on a laptop.
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import json, math
import numpy as np
from metrics import stats,dump
R=Path(__file__).resolve().parent;C=R/'transformer_extension_cache'
METHODS=['magnitude','reconstruction_OBD','HAWQ_loss_trace','P20_actual','Wanda','AWQ_style']
REPS=1000;BLOCKS=[8,1,32]

def top_jaccard(a,b,fraction=.2):
    """Highest-importance sets; stable candidate-index tie breaking."""
    a=np.asarray(a);b=np.asarray(b);assert a.shape==b.shape and a.ndim==1
    k=max(1,int(math.ceil(fraction*len(a))))
    aa=set(np.argsort(-a,kind='stable')[:k]);bb=set(np.argsort(-b,kind='stable')[:k])
    return len(aa&bb)/len(aa|bb)

def metric(a,b):
    s=stats(a,b)
    return [np.nan if s['tau_b'] is None else s['tau_b'],np.nan if s['spearman'] is None else s['spearman'],top_jaccard(a,b)]

def block_counts(n,length,reps,seed):
    rng=np.random.default_rng(seed);out=np.empty((reps,n),dtype=np.float64)
    for i in range(reps):
        starts=rng.integers(n,size=math.ceil(n/length))
        ix=((starts[:,None]+np.arange(length))%n).ravel()[:n]
        out[i]=np.bincount(ix,minlength=n)
    return out

def ci(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else None

def finite(x):return float(x) if np.isfinite(x) else None

def pooled_metric_rows(values,identity,length):
    """values=(3,1+reps,3); same replicate index uses same text blocks."""
    rows=[];names=['tau_b','spearman','top20_jaccard']
    for di in range(3):
        row={**identity,'calibration_draw':di,'block_length':length}
        for mi,name in enumerate(names):
            row[name]=finite(values[di,0,mi]);row[name+'_ci95']=ci(values[di,1:,mi])
            row[name+'_valid_replicates']=int(np.isfinite(values[di,1:,mi]).sum())
        rows.append(row)
    mean=values.mean(0);row={**identity,'calibration_draw':'mean_of_three','block_length':length}
    rng=np.random.default_rng(880013);selected=rng.integers(3,size=(REPS,3))
    sensitivity=values[selected,np.arange(1,REPS+1)[:,None]].mean(1)
    for mi,name in enumerate(names):
        row[name]=finite(mean[0,mi]);row[name+'_ci95']=ci(mean[1:,mi])
        row[name+'_draw_resampling_sensitivity_ci95']=ci(sensitivity[:,mi])
        row[name+'_valid_replicates']=int(np.isfinite(mean[1:,mi]).sum())
    rows.append(row);return rows

def build_scores(result,arrays,weights,second,absolute,coef,traces):
    """Recompute the nonlinear Wanda score exactly for each sequence resample."""
    channels=result['channels'];allkeys=result['matrix_order'];mlp=result['mlp_matrix_order']
    count=weights.shape[0];nc=len(channels)
    ch={name:np.empty((count,nc)) for name in METHODS+['P_weights_actual']}
    ch_hawq={mode:np.empty((count,nc)) for mode in ['tensor','channel']}
    mat={name:np.empty((count,24)) for name in METHODS}
    rows={r['tensor']:r for r in result['matrices']}
    for j in range(12):
        k1=f'model.decoder.layers.{j}.fc1.weight';k2=f'model.decoder.layers.{j}.fc2.weight'
        h1=weights@second[k1];h2=weights@second[k2]
        a1=weights@absolute[k1];a2=weights@absolute[k2]
        t1=(weights@np.asarray(traces[k1]['probe_values']))/rows[k1]['n']
        t2=(weights@np.asarray(traces[k2]['probe_values']))/rows[k2]['n']
        sw1=np.sqrt(np.maximum(0,h1)*128*256);sw2=np.sqrt(np.maximum(0,h2)*128*256)
        for k,h,a,sw,t in [(k1,h1,a1,sw1,t1),(k2,h2,a2,sw2,t2)]:
            mi=mlp.index(k);ki=allkeys.index(k);s=coef[k+'_sq_sum'];v=coef[k+'_abs_sum']
            mat['magnitude'][:,mi]=s.sum();mat['reconstruction_OBD'][:,mi]=.5*(h@s)
            mat['Wanda'][:,mi]=sw@v;mat['AWQ_style'][:,mi]=rows[k]['shape'][0]*a.sum(1)
            mat['HAWQ_loss_trace'][:,mi]=.5*t*rows[k]['quantization_error_energy']['4']
            mat['P20_actual'][:,mi]=weights@arrays[f'matrix{ki}_P20']
        ci_list=[i for i,row in enumerate(channels) if row['layer']==j]
        cids=np.asarray([channels[i]['channel'] for i in ci_list]);sq1=np.stack([coef[f'c{i}_sq1'] for i in ci_list]);ab1=np.stack([coef[f'c{i}_abs1'] for i in ci_list])
        sq2=np.asarray([coef[f'c{i}_sq2'] for i in ci_list]);ab2=np.asarray([coef[f'c{i}_abs2'] for i in ci_list])
        ch['magnitude'][:,ci_list]=sq1.sum(1)+sq2
        ch['reconstruction_OBD'][:,ci_list]=.5*(h1@sq1.T+h2[:,cids]*sq2)
        ch['Wanda'][:,ci_list]=sw1@ab1.T+sw2[:,cids]*ab2
        ch['AWQ_style'][:,ci_list]=a1.sum(1)[:,None]+768*a2[:,cids]
        for mode in ch_hawq:
            ee=np.asarray([channels[i]['Q4_error_energies'][mode] for i in ci_list])
            ch_hawq[mode][:,ci_list]=.5*(t1[:,None]*ee[:,0]+t2[:,None]*ee[:,1])
        for name,action in [('P20_actual','P20'),('P_weights_actual','P_weights')]:
            ch[name][:,ci_list]=weights@np.stack([arrays[f'channel{i}_{action}'] for i in ci_list]).T
    return ch,ch_hawq,mat

def finish():
    result=json.loads((C/'measurements.json').read_text(encoding='utf8'))
    old=json.loads((R/'transformer_checks_tensor_wide_archive.json').read_text(encoding='utf8'))
    arrays=dict(np.load(R/'transformer_extension_samples.npz'));coef=dict(np.load(C/'score_coefficients.npz'))
    second=dict(np.load(R/'transformer_input_second_moments.npz'));absolute=dict(np.load(C/'input_mean_abs.npz'))
    traces={r['tensor']:r for r in old['loss_Hessian_trace']}
    union=np.asarray(old['calibration_union_indices']);local=[np.searchsorted(union,x) for x in old['calibration_indices']]
    correlations=[];mlp=result['mlp_matrix_order'];allkeys=result['matrix_order'];nc=len(result['channels'])
    for length in BLOCKS:
        part=C/f'correlations_block{length}.json'
        if part.exists():correlations.extend(json.loads(part.read_text()));continue
        counts=block_counts(result['protocol']['validation_sequences'],length,REPS,99000+length)[:,union]
        collected={}
        for di,ix in enumerate(local):
            mask=np.zeros(len(union));mask[ix]=1
            w=np.vstack([mask,counts*mask]);den=w.sum(1)
            assert np.all(den>0);w/=den[:,None]
            ch,ch_hawq,mat=build_scores(result,arrays,w,second,absolute,coef,traces)
            for mi,k in enumerate(mlp):
                stored=result['matrices'][allkeys.index(k)]['scores_by_draw'][di]
                for name in METHODS:
                    assert np.isclose(mat[name][0,mi],stored[name],rtol=1e-6,atol=1e-10),(k,name,mat[name][0,mi],stored[name])
            for mode in ['tensor','channel']:
                q=w@np.stack([arrays[f'channel{i}_Q4_{mode}'] for i in range(nc)]).T
                for name in METHODS+['P_weights_actual']:
                    p=ch_hawq[mode] if name=='HAWQ_loss_trace' else ch[name]
                    identity=('coupled_channel',mode,name)
                    collected.setdefault(identity,[]).append(np.asarray([metric(x,y) for x,y in zip(p,q)]))
            for b in [2,3,4,6,8]:
                q=w@np.stack([arrays[f'matrix{allkeys.index(k)}_q{b}'] for k in mlp]).T
                for name in METHODS:
                    # HAWQ ranking is action-specific; Q4 is the common stored proxy.
                    p=mat[name]
                    if name=='HAWQ_loss_trace' and b!=4:
                        ratio=np.asarray([result['matrices'][allkeys.index(k)]['quantization_error_energy'][str(b)]/result['matrices'][allkeys.index(k)]['quantization_error_energy']['4'] for k in mlp])
                        p=p*ratio
                    collected.setdefault(('MLP_matrix',f'channel_q{b}',name),[]).append(np.asarray([metric(x,y) for x,y in zip(p,q)]))
            # Save point estimates so all six criteria are reviewable for all candidates.
            if length==8:
                for i,row in enumerate(result['channels']):
                    row.setdefault('scores_by_draw',[]).append({name:float(ch_hawq['channel'][0,i] if name=='HAWQ_loss_trace' else ch[name][0,i]) for name in METHODS+['P_weights_actual']})
            print(f'STATS correlations block={length} draw={di} complete',flush=True)
        rows=[]
        for (kind,quantizer,name),values in collected.items():
            rows.extend(pooled_metric_rows(np.stack(values),{'kind':kind,'quantizer':quantizer,'method':name,'n':nc if kind=='coupled_channel' else 24,'top_k':math.ceil(.2*(nc if kind=='coupled_channel' else 24))},length))
        dump(part,rows);correlations.extend(rows)
    # On a statistics-only resume point scores must still be populated.
    if 'scores_by_draw' not in result['channels'][0]:
        for ix in local:
            w=np.zeros((1,len(union)));w[0,ix]=1/len(ix)
            ch,hq,_=build_scores(result,arrays,w,second,absolute,coef,traces)
            for i,row in enumerate(result['channels']):row.setdefault('scores_by_draw',[]).append({name:float(hq['channel'][0,i] if name=='HAWQ_loss_trace' else ch[name][0,i]) for name in METHODS+['P_weights_actual']})
    decision_summary=[]
    for family,rows,native in [('precision',result['bit_decisions'],'native_quantization'),('sparsity',result['sparsity_decisions'],'native_pruning')]:
        budgets=[3,4] if family=='precision' else [.5]
        for budget in budgets:
            subset=[r for r in rows if family=='sparsity' or r['average_bit_cap']==budget]
            refs={r['calibration_draw']:arrays[r['samples_key']] for r in subset if r['method']==native}
            for length in BLOCKS:
                wt=block_counts(len(arrays['baseline_test']),length,REPS,771+length)/len(arrays['baseline_test'])
                for name in METHODS+[native,'uniform']:
                    selected=sorted([r for r in subset if r['method']==name],key=lambda r:r['calibration_draw'])
                    losses=np.stack([arrays[r['samples_key']] for r in selected]);delta=losses-np.stack([refs[r['calibration_draw']] for r in selected])
                    boot=wt@delta.T;boot_loss=wt@losses.T
                    for di,row in enumerate(selected):
                        row.setdefault('decision_regret',{})[str(length)]={'reference':native,'delta_test_nll':float(delta[di].mean()),'ci95':ci(boot[:,di])}
                    rng=np.random.default_rng(880013);draw_ix=rng.integers(3,size=(REPS,3))
                    hierarchical=boot[np.arange(REPS)[:,None],draw_ix].mean(1)
                    decision_summary.append({'family':family,'budget':budget,'method':name,'native_reference':native,'calibration_draw':'mean_of_three','block_length':length,
                        'mean_test_nll':float(losses.mean()),'mean_test_nll_ci95':ci(boot_loss.mean(1)),
                        'ppl_from_mean_nll':float(np.exp(losses.mean())),
                        'decision_regret':float(delta.mean()),'decision_regret_ci95':ci(boot.mean(1)),
                        'decision_regret_draw_resampling_sensitivity_ci95':ci(hierarchical),
                        'draw_nlls':[float(x.mean()) for x in losses]})
    result['correlations']=correlations;result['decision_summary']=decision_summary
    result['protocol']['confidence_intervals']={'method':'paired circular moving-block percentile bootstrap','replicates':REPS,'primary_block_length':8,'sensitivity_block_lengths':[1,32],
        'calibration_seed_rule':'99000 + block_length','test_seed_rule':'771 + block_length','draw_resampling_seed':880013,
        'calibration_resampling':'resample original ordered validation sequence indices, restrict counts to each draw, renormalize; shared counts preserve overlapping draws; recompute activation-derived scores',
        'test_resampling':'same ordered test-block indices for all methods and draws; paired NLL differences to native reference; conditional on selected configurations, DP is not refit per bootstrap replicate',
        'pooled_estimand':'arithmetic mean over three fixed calibration draws; block bootstrap CI conditional on these draws, checkpoint, candidate set, and existing trace probes',
        'multiplicity':'descriptive pointwise 95% intervals; no familywise multiple-comparison correction',
        'draw_resampling_sensitivity':'also resample three calibration-draw labels within each shared text-block replicate; only three overlapping draws, not independent model replicates',
        'top20':'highest-importance ceil(0.2*n) candidates; stable candidate-order tie break; Jaccard intersection/union; random fixed-size expected overlap is not zero',
        'regret_sign':'signed transferred NLL minus named native-rule NLL; negative is allowed; references are proxy selectors, not test-optimal oracles'}
    path=R/'transformer_checks.json';current=json.loads(path.read_text(encoding='utf8'))
    before={k:v for k,v in current.items() if k!='per_output_channel_extension'}
    assert before==old,'Legacy observations were modified; refusing overwrite'
    current['per_output_channel_extension']=result
    tmp=path.with_suffix('.tmp');dump(tmp,current);os.replace(tmp,path)
    dump(C/'completed_results.json',result)
    write_summary(result)
    print('STATS COMPLETE: transformer_checks.json + transformer_extension_summary.md',flush=True)

def fmt(x):return 'undefined' if x is None else f'{x:.4f}'
def with_ci(x,interval):return fmt(x)+(f' [{fmt(interval[0])}, {fmt(interval[1])}]' if interval else '')

def write_summary(result):
    lines=['# OPT-125M extension: newly measured results','',
        'Three calibration draws of 128 sequences; 132 coupled channels (11 in each of 12 MLP blocks, retaining the original 16); WikiText-2 test, nonoverlapping 256-token contexts. One pretrained checkpoint, FP32 inference with dequantized weights. PPL is specific to this evaluation protocol.',
        '',f"FP baseline: NLL **{result['baseline_test']['nll']:.6f}**, PPL **{result['baseline_test']['ppl']:.4f}**.",'',
        'Brackets show paired moving-block 95% confidence intervals (1,000 replicates; block length 8). Point estimates average the three calibration draws. Intervals condition on these draws, the fixed channel sample, and the checkpoint; block lengths 1/32 and draw-resampling sensitivity intervals are saved in JSON.','',
        '## Fixed-support granularity comparison','',
        'Pruning and quantization touch exactly the same fc1 row and matching fc2 column; biases remain unchanged. The quantizer grid alone changes. HAWQ uses the error energy for the corresponding grid. Top-20% uses the highest 27 of 132 scores, with deterministic ties.','',
        '| Quantizer | Criterion | Kendall τ-b [95% CI] | Spearman ρ [95% CI] | Top-20% Jaccard [95% CI] |','|---|---|---:|---:|---:|']
    for row in result['correlations']:
        if row['kind']=='coupled_channel' and row['calibration_draw']=='mean_of_three' and row['block_length']==8:
            lines.append('| '+ ' | '.join([row['quantizer'],row['method']]+[with_ci(row[k],row[k+'_ci95']) for k in ['tau_b','spearman','top20_jaccard']])+' |')
    lines+=['','## Matrix-level correlation at four bits','','Top-20% selects five of the 24 MLP matrices.','','| Criterion | Kendall τ-b [95% CI] | Spearman ρ [95% CI] | Top-20% Jaccard [95% CI] |','|---|---:|---:|---:|']
    for row in result['correlations']:
        if row['kind']=='MLP_matrix' and row['quantizer']=='channel_q4' and row['calibration_draw']=='mean_of_three' and row['block_length']==8:
            lines.append('| '+' | '.join([row['method']]+[with_ci(row[k],row[k+'_ci95']) for k in ['tau_b','spearman','top20_jaccard']])+' |')
    for family,title in [('precision','Per-output-channel precision allocation'),('sparsity','Exact 50% sparsity quota transfer')]:
        lines+=['',f'## {title}','','| Budget | Criterion | Mean test NLL | PPL from mean NLL | Decision regret [95% CI] |','|---|---|---:|---:|---:|']
        for row in result['decision_summary']:
            if row['family']==family and row['block_length']==8:
                lines.append(f"| {row['budget']} | {row['method']} | {row['mean_test_nll']:.6f} | {row['ppl_from_mean_nll']:.4f} | {with_ci(row['decision_regret'],row['decision_regret_ci95'])} |")
    lines+=['','## Definitions and interpretation','',
        '- Wanda is the sum of weightwise `abs(W_ij) * norm(X_j, 2)` over the candidate support. AWQ_style sums mean absolute input activations over that support. It measures activation-based channel sensitivity; it does not implement AWQ’s scaling search.',
        '- Magnitude retains the legacy squared-weight energy. Reconstruction_OBD uses input second moments, not the end-to-end loss Hessian. HAWQ uses the existing stochastic trace estimates. Negative scores remain signed in ranking checks and are clipped only where an allocation cost requires a nonnegative score.',
        '- Precision transfer uses the same scalar-score decay objective for magnitude, reconstruction_OBD, P20_actual, Wanda and AWQ_style. HAWQ uses actual quantization error energy; native_quantization minimizes isolated calibration quantization loss. These are score-transfer comparisons, not full implementations of the published compression pipelines.',
        '- Every precision rule uses exactly the same payload at each cap, plus 184,320 bytes of FP32 row scales. The average cap refers to weight bits; scale overhead is additional and equal. All remaining model parameters are unchanged.',
        '- Sparsity covers all 72 decoder attention and MLP linear weight matrices. Every method removes exactly half of these weights using the same within-matrix magnitude order; only matrix quotas differ. Native_pruning minimizes the cumulative squared weight magnitude removed over the same quota grid.',
        '- Regret is signed test NLL minus the corresponding native rule under the identical budget. The native references are explicit calibration/proxy selectors, not global test-loss oracles; negative regret is meaningful.',
        '- Confidence intervals quantify text-resampling uncertainty conditional on one checkpoint and this fixed candidate set; decision intervals also condition on the selected configurations. They are pointwise intervals without multiple-comparison correction. Three overlapping calibration draws do not establish across-model generalization. No ImageNet or new training-seed results are claimed.',
        '', '## Evidence files','',
        '- `transformer_checks.json`: new `per_output_channel_extension` section, with per-draw observations and all intervals.',
        '- `transformer_checks_tensor_wide_archive.json`: original results preserved separately.',
        '- `transformer_extension_samples.npz`: per-sequence intervention and test losses.',
        '- `transformer_extension_cache/fingerprint.json`: quantizer and calibration protocol settings.',
        '- `transformer_extension.py` and `transformer_extension_stats.py`: measurement and inference code.','']
    (R/'transformer_extension_summary.md').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__':finish()

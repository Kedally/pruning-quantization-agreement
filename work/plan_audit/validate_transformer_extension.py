"""Validate completed observations, equal budgets, archive preservation and CIs."""
from pathlib import Path
import json
import numpy as np
from metrics import stats
R=Path(__file__).resolve().parent

def main():
    current=json.loads((R/'transformer_checks.json').read_text(encoding='utf8'))
    old=json.loads((R/'transformer_checks_tensor_wide_archive.json').read_text(encoding='utf8'))
    result=current.pop('per_output_channel_extension');assert current==old
    channels=result['channels'];assert len(channels)==132 and len({(r['layer'],r['channel']) for r in channels})==132
    assert {(r['layer'],r['channel']) for r in old['channels']}.issubset({(r['layer'],r['channel']) for r in channels})
    assert all(sum(r['layer']==j for r in channels)==11 for j in range(12))
    arrays=dict(np.load(R/'transformer_extension_samples.npz'))
    union=np.asarray(old['calibration_union_indices']);local=[np.searchsorted(union,x) for x in old['calibration_indices']]
    for original in old['tensors']:
        ki=result['matrix_order'].index(original['tensor']);arr=arrays[f'matrix{ki}_P20']
        assert np.allclose([arr[ix].mean() for ix in local],original['actions']['P20'],rtol=0,atol=2e-6)
    legacy_channels={(r['layer'],r['channel']):r for r in old['channels']}
    for i,row in enumerate(channels):
        for action in row['reused_legacy_actions']:
            arr=arrays[f'channel{i}_{action}'];prior=legacy_channels[(row['layer'],row['channel'])]
            assert np.allclose([arr[ix].mean() for ix in local],prior['actions'][action],rtol=0,atol=2e-6)
    assert len(result['bit_decisions'])==48 and len(result['sparsity_decisions'])==24
    for row in result['bit_decisions']:
        avg=row['average_bit_cap'];assert sum(row['bits'])==24*avg
        assert row['MLP_payload_plus_scales_bytes']==2359296*24*avg//8+184320
    for row in result['sparsity_decisions']:
        sizes=[r['n'] for r in result['matrices']]
        removed=sum(n*u//4 for n,u in zip(sizes,row['removed_quarter_units']))
        assert removed==row['removed_weights']==sum(sizes)//2
    for rows in [result['bit_decisions'],result['sparsity_decisions']]:
        for row in rows:
            loss=arrays[row['samples_key']]
            assert len(loss)==1123 and np.isfinite(loss).all()
            assert np.isclose(loss.mean(),row['nll'],rtol=0,atol=1e-12)
            assert np.isclose(np.exp(loss.mean()),row['ppl'],rtol=1e-12)
            for reg in row['decision_regret'].values():
                assert len(reg['ci95'])==2 and reg['ci95'][0]<=reg['ci95'][1]
                if row['method'] in ['native_pruning','native_quantization']:assert reg['delta_test_nll']==0 and reg['ci95']==[0,0]
    for row in result['correlations']:
        for name in ['tau_b','spearman','top20_jaccard']:
            if row[name] is not None:
                assert -1<=row[name]<=1
                assert len(row[name+'_ci95'])==2 and row[name+'_valid_replicates']>950
        assert 0<=row['top20_jaccard']<=1
    pruning=np.stack([arrays[f'channel{i}_P_weights'] for i in range(132)])
    for mode in ['tensor','channel']:
        quantization=np.stack([arrays[f'channel{i}_Q4_{mode}'] for i in range(132)]);estimates=[]
        for ix in local:
            a,b=pruning[:,ix].mean(1),quantization[:,ix].mean(1);s=stats(a,b)
            aa=set(np.argsort(-a,kind='stable')[:27]);bb=set(np.argsort(-b,kind='stable')[:27])
            estimates.append([s['tau_b'],s['spearman'],len(aa&bb)/len(aa|bb)])
        row=next(x for x in result['correlations'] if x['kind']=='coupled_channel' and x['method']=='P_weights_actual' and x['quantizer']==mode and x['calibration_draw']=='mean_of_three' and x['block_length']==8)
        assert np.allclose([row[k] for k in ['tau_b','spearman','top20_jaccard']],np.mean(estimates,axis=0),rtol=0,atol=1e-12)
    record={'passed':True,'legacy_unchanged':True,'coupled_channels':132,'blocks':12,'precision_rows':48,'sparsity_rows':24,
            'correlation_rows':len(result['correlations']),'decision_summary_rows':len(result['decision_summary']),
            'checks':['equal storage and sparsity budgets','per-sequence NLL/PPL consistency','paired native regret zero','valid confidence intervals','independent 132-channel point-estimate crosscheck']}
    (R/'transformer_extension_validation.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    print(json.dumps(record,indent=2))

if __name__=='__main__':main()

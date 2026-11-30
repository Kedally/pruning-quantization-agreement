"""Read-only audit of saved item bootstrap and permutation summaries."""
import json, sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent))
from audit_inference import bh,metrics_batch,METRICS,ci

def main():
    result=json.loads((R/'transformer_p0_items.json').read_text());assert result['status']=='complete'
    manifest=result['manifest'];assert manifest['B']==3000 and manifest['matrix_shuffles']==10000
    matrix=[];channels=[]
    for row in result['rows']:
        tag=f"{row['kind']}_{row['quantizer']}_{row['method']}"
        with np.load(R/'transformer_item_inference'/(tag+'.npz')) as z:
            points=metrics_batch(z['scores'],z['sensitivities']);boot=z['item_bootstrap']
            assert boot.shape==(3,3000,3)
            assert np.allclose(points,z['point_by_draw'],equal_nan=True)
            for j,name in enumerate(METRICS):
                pooled=row['pooled'][name]
                assert np.isclose(points[:,j].mean(),pooled['estimate'])
                assert np.allclose(ci(boot.mean(0)[:,j]),pooled['ci95'])
            if row['kind']=='MLP_matrix':
                matrix.append(row);null=z['permutation_null'];assert null.shape==(10000,3)
                assert row['n_items']==24 and row['stratum_sizes']==[24]
                for j,name in enumerate(METRICS):
                    p=row['pooled'][name];v=null[:,j]
                    assert np.isclose(np.std(v,ddof=1),p['SE_null'])
                    expected=(1+sum(abs(v)>=abs(p['estimate'])))/10001
                    assert np.isclose(expected,p['permutation_p_two_sided'])
                t,r,j=(row['pooled'][name] for name in METRICS);f=row['flags']
                excludes=t['ci95'][0]>0 or t['ci95'][1]<0
                same=np.sign(t['estimate'])==np.sign(r['estimate']) and t['estimate']!=0
                aligned=np.sign(t['estimate'])*(j['estimate']-j['null_mean'])>0
                assert f['triple_consistency']==bool(excludes and same and aligned)
                assert f['abs_tau_ge_2_SE_null']==bool(t['SE_null']>0 and abs(t['estimate'])>=2*t['SE_null'])
            else:
                channels.append(row);assert row['n_items']==132 and row['stratum_sizes']==[11]*12
    assert len(matrix)==30 and len(channels)==14
    qs=bh([r['pooled']['tau_b']['permutation_p_two_sided'] for r in matrix])
    for row,q in zip(matrix,qs):
        assert np.isclose(q,row['BH_q_tau'])
        assert row['BH_reject_0_05']==bool(q<=.05)
        assert row['all_evidence_flags_pass']==bool(q<=.05 and row['flags']['triple_consistency'] and row['flags']['abs_tau_ge_2_SE_null'])
    print(json.dumps({'status':'pass','cases':44,'matrix_BH_family':30,'BH_rejections':sum(r['BH_reject_0_05'] for r in matrix),
        'all_evidence_flags_pass':sum(r['all_evidence_flags_pass'] for r in matrix),'writes':False},indent=2))

if __name__=='__main__':main()

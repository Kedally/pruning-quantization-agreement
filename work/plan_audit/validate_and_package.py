"""Require complete evidence before packaging; never changes the paper files."""
from pathlib import Path
import json, zipfile, itertools, shutil
import numpy as np
from metrics import dump
R=Path(__file__).parent;REV=R.parent/'revision';OUT=R.parents[1]/'outputs'

def main():
    expected=set(itertools.product(['mnist','fashion'],['plain','residual'],range(5)));checks={}
    for pattern in ['cnn_*.json','fixed_*.json','budget_*.json','quantizer_*.json']:
        ds=[json.loads(p.read_text()) for p in R.glob(pattern)]
        assert {(d['dataset'],d['arch'],d['seed']) for d in ds}==expected
        checks[pattern]=len(ds)
    fixed=[json.loads(p.read_text()) for p in sorted(R.glob('fixed_*.json'))];ids=[[r['id'] for r in d['rows']] for d in fixed];assert all(x==ids[0] for x in ids)
    rows=[]
    for action in ['P','q2','q3','q4','q6','q8']:
        first=[];second=[];fractions=[]
        for d in fixed:
            for row in d['rows']:
                v=row['actions'][action];e=v['delta'];a=row['g']*e;b=.5*row['Hii']*e*e;y=v['cal_delta'];first.append(abs(y-a));second.append(abs(y-a-b));den=abs(a)+abs(b)
                if den:fractions.append(abs(a)/den)
        rows.append({'action':action,'first_order_MAE':float(np.mean(first)),'first_plus_second_MAE':float(np.mean(second)),
                     'median_first_order_absolute_share':float(np.median(fractions)),'n_scalar_actions':len(first)})
    checks['float64_Taylor_diagnostics']=rows
    packed=0
    for p in R.glob('budget_*.json'):
        d=json.loads(p.read_text());assert len(d['allocations'])==625
        for row in d['selected']:
            fp=R/row['packet'];assert fp.stat().st_size==row['bytes'];assert row['bytes']<=row['cap_bytes'];assert row['decode_max_abs_logit_difference']==0;packed+=1
    checks['validated_packets']=packed
    lm=json.loads((R/'transformer_checks.json').read_text());a=np.load(R/'transformer_samples.npz');prior=json.loads((REV/'transformer_replication.json').read_text())
    assert lm['baseline_test']['nll']==float(a['baseline_test'].mean())
    assert all(len(v)==128 for v in lm['calibration_indices']);assert len(lm['loss_Hessian_trace'])==72
    assert len(lm['bit_decisions'])==36;assert len(lm['sparsity_decisions'])==12
    for r in lm['bit_decisions']:assert sum(r['bits'])<=24*r['average_bit_cap'];assert len(r['bits'])==24
    for r in lm['sparsity_decisions']:
        assert len(r['removed_quarter_units'])==72;assert r['eligible_linear_sparsity']==.5;assert r['removed_weights']*2==r['total_eligible_linear_weights']
    checks['transformer_cal_draws']=len(lm['calibration_indices']);checks['transformer_test_blocks']=len(a['baseline_test'])
    checks['actual_ImageNet_results']=0;checks['ImageNet_status']='Unavailable data, explicitly unrun; user confirmed dataset not downloaded.'
    checks['status']='All executed-evidence consistency checks passed. Unrun data dependency retained.'
    dump(R/'validation.json',checks)
    # Copy audit notes and the source plan as provenance, not instructions.
    plan=Path('C:/Users/gengxi/Desktop/方案.txt')
    if plan.exists():shutil.copyfile(plan,R/'source_plan.txt')
    files=[]
    for p in sorted(R.rglob('*')):
        if not p.is_file():continue
        if any(x in p.parts for x in ['transformer_cache','__pycache__']):continue
        if p.suffix in ['.log','.pyc'] or p.name=='transformer_progress.json':continue
        files.append((p,'work/plan_audit/'+str(p.relative_to(R)).replace('\\','/')))
    for pat in ['checkpoints/*.pt','results/importance_*.json','results/importance_samples_*.npz','*_split_indices.npz']:
        files.extend((p,'work/revision/'+str(p.relative_to(REV)).replace('\\','/')) for p in sorted(REV.glob(pat)))
    for name in ['plan_audit_results.json','audit_bit_sweep.png','audit_correlation_formula.png','audit_budget_transfer.png']:
        p=OUT/name;files.append((p,'outputs/'+name))
    manifest={name:{'bytes':p.stat().st_size} for p,name in files}
    with zipfile.ZipFile(OUT/'plan_audit_evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p,name in files:z.write(p,name)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(OUT/'plan_audit_evidence.zip') as z:assert z.testzip() is None
    print(json.dumps({'files':len(files),'archive_bytes':(OUT/'plan_audit_evidence.zip').stat().st_size,'checks':checks}))

if __name__=='__main__':main()

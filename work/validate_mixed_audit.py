"""Read-only engineering validation; does not claim an unrun five-seed result."""
import ast, json, math
from pathlib import Path
import numpy as np
import torch
from resnet18_cifar10.common import ROOT, configure
from resnet18_cifar10.model import build
from resnet18_cifar10.expanded_diagnostics import legacy_fixed_candidates
from resnet18_cifar10.mixed_diagnostics import fixed_candidates,displacement_kind
from resnet18_cifar10.hierarchical_inference import hierarchical

def main():
    configure(2);checks=[]
    for p in (ROOT/'work/resnet18_cifar10').glob('*.py'):ast.parse(p.read_text())
    checks.append('all package sources parse')
    m=build();old=legacy_fixed_candidates(m);new=fixed_candidates(m)
    for family in ['coordinates','channels']:
        assert len(new[family])==8
        for group,indices in new[family].items():
            assert len(indices)==len(set(indices))==12
            assert indices[:4]==old[family][group]
        assert sum(map(len,new[family].values()))==96
    checks.append('96 unique items per family; original 32 retained; eight strata')
    assert new==fixed_candidates(m)
    assert displacement_kind(0.,2.)=='zero'
    assert displacement_kind(5e-16,2.)=='zero'
    assert displacement_kind(-2.+5e-16,2.)=='pruning_reuse'
    assert displacement_kind(-1.9,2.)=='measured'
    checks.append('zero and dead-zone epsilon classification')
    labels=np.repeat(np.arange(8),12);a=np.tile(np.arange(96.),(5,1));b=a.copy()
    out,raw=hierarchical(a,b,labels,seed=42,reps=40)
    assert np.allclose(raw['hierarchical_draws'],raw['nested_occurrence_metrics'].mean(1))
    assert out['metrics']['tau_b']['hierarchical_ci95']==[1.,1.]
    assert out['metrics']['tau_b']['heterogeneity_p']==1.
    checks.append('hierarchical occurrence-level nesting and zero-heterogeneity control')
    for name in ['mixed_timing.json','mixed_controls_timing.json','mixed_controls_uncontended_timing.json']:
        p=ROOT/'work/p0_p1'/name
        if not p.exists():continue
        timing=json.loads(p.read_text());assert timing['seed']==0 and timing['calibration_images']==256
        for r in timing.get('layers',[]):assert r['GPU_direct_edit_error']<2e-5
        for r in timing.get('scalar',[]):
            assert r['GPU_direct_edit_error']<2e-5
            assert all(v<1e-10 for v in r['CPU_direct_edit_errors'].values())
            assert sum(r['GPU_action_counts'].values())==48
            for counts in r['CPU_action_counts'].values():assert sum(counts.values())==12
        for r in timing.get('channels',[]):assert all(v<2e-5 for v in r['direct_edit_errors'].values())
    checks.append('available measured direct-edit controls and item/action counts')
    schedule=json.loads((ROOT/'work/p0_p1/mixed_schedule.json').read_text())
    assert schedule['launch_allowed']==(schedule['conservative_total_seconds']<10800)
    checks.append('three-hour launch gate and measured timings')
    print(json.dumps({'status':'pass','checks':checks,'scope':'Read-only code/provenance/timing controls; expanded five-seed scientific results not yet validated.'},indent=2))

if __name__=='__main__':main()

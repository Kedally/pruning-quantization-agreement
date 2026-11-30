"""Read-only verification of measured audit artifacts; never generates results."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from resnet18_cifar10.common import cache_path, OUTPUT, WORK
from resnet18_cifar10.statistics import comparison, paired_ci


def close(actual, expected, label, atol=1e-12):
    assert np.allclose(actual, expected, rtol=1e-10, atol=atol), label


def check_comparison(stored, a, b):
    expected = comparison(a, b)
    for key in ('tau_b', 'spearman', 'top20_jaccard'):
        if expected[key] is None:
            assert stored[key] is None, key
        else:
            close(stored[key], expected[key], key)


def validate_run(run, bootstrap=False):
    folder = Path(run['artifact_directory'])
    manifest = json.loads((folder / 'manifest.json').read_text())
    assert manifest['calibration_images'] == 256
    scalar = run['factor1']['rows']
    assert len(scalar) == 32
    assert set(run['fixed_candidates']['coordinates']) == {
        f'layer{stage}.0.conv{conv}' for stage in range(1, 5) for conv in (1, 2)
    }
    for experiment in [run['factor1']] + [
        x['recomputed_measurements'] for x in run['factor3']['experiments'] if x['alpha'] != 1
    ]:
        assert len(experiment['rows']) == 32
        for row in experiment['rows']:
            close(row['OBD'], .5 * row['Hii'] * row['w'] ** 2, 'OBD')
            assert row['actions']['P']['delta_weight'] == -row['w']
            for action in row['actions'].values():
                values = np.asarray(action['per_image_delta_ce'])
                assert values.shape == (256,) and np.isfinite(values).all()
                close(action['delta_ce'], values.mean(), 'scalar loss mean')
                delta = action['delta_weight']
                close(action['first_order'], row['g'] * delta, 'first-order prediction')
                close(action['curvature_only'], .5 * row['Hii'] * delta ** 2, 'curvature')
                close(action['second_order'], action['first_order'] + action['curvature_only'], 'second-order prediction')

    for scale in run['factor3']['experiments']:
        assert scale['max_FP_logit_error'] < 1e-5
        assert scale['max_full_W4_logit_error'] < 1e-5
        assert scale['within_layer_percentile_magnitude_ranks']['tau_b'] == 1
        assert scale['recomputed_OBD_ranks']['tau_b'] > .999999
        if scale['alpha'] != 1:
            assert scale['raw_magnitude_global_ranks']['tau_b'] < 1
        for q in scale['quantization_rank_invariance']:
            assert q['max_delta_ce_error'] < 1e-10
            for pred in q['recomputed_prediction_invariance'].values():
                assert pred['ranks']['tau_b'] is None or pred['ranks']['tau_b'] > .999999

    channels = run['factor2']['channels']
    assert len(channels) == 32
    assert {r['block'] for r in channels} == {f'layer{s}.{b}' for s in range(1, 5) for b in (0, 1)}
    for row in channels:
        for action in row['actions'].values():
            values = np.asarray(action['per_image_delta_ce'])
            assert values.shape == (256,) and np.isfinite(values).all()
            close(action['delta_ce'], values.mean(), 'coupled loss mean')
    for row in run['factor2']['comparisons']:
        check_comparison(row, [r['actions']['P']['delta_ce'] for r in channels],
                         [r['actions']['Q4_' + row['quantizer']]['delta_ce'] for r in channels])

    budget = run['budget']
    counts = budget['stage_weight_counts']
    assert counts == [149184, 524288, 2097152, 8388608]
    assert [len(g) for g in budget['stage_groups']] == [5, 5, 5, 5]
    assert len(set(sum(budget['stage_groups'], []))) == 20
    assignments = budget['allocations']
    options = (2, 3, 4, 6, 8)
    assert len(assignments) == 625
    assert {tuple(r['bits']) for r in assignments} == set(itertools.product(options, repeat=4))
    overhead = budget['scale_bytes'] + budget['common_fixed_bytes']
    assert overhead == 58924
    for row in assignments:
        assert row['bytes'] == sum(n * b for n, b in zip(counts, row['bits'])) // 8 + overhead
        tag = 'bits_' + ''.join(map(str, row['bits'])) + ':calibration'
        cache = cache_path(folder,tag,prefix='b',create=False)
        arr = np.load(cache)
        assert arr.shape == (2, 256) and np.isfinite(arr).all()
        close(row['cal_nll'], arr[0].mean(), 'configuration calibration NLL')
        close(row['cal_accuracy'], arr[1].mean(), 'configuration calibration accuracy')

    with np.load(folder / 'budget_test_samples.npz') as samples:
        for cap in (3, 4):
            cap_bytes = sum(counts) * cap // 8 + overhead
            feasible = [r for r in assignments if r['bytes'] <= cap_bytes]
            assert sum(r['bytes'] == cap_bytes for r in feasible) == {3: 1, 4: 3}[cap]
            native = min(feasible, key=lambda r: (r['cal_nll'], r['bytes'], r['bits']))
            native_key = 'bits_' + ''.join(map(str, native['bits']))
            for choice in [r for r in budget['selected'] if r['cap_average_bits'] == cap]:
                assert choice['cap_bytes'] == cap_bytes
                actual = next(r for r in feasible if r['bits'] == choice['bits'])
                assert actual['bytes'] == choice['used_bytes']
                assert choice['unused_bytes'] == cap_bytes - choice['used_bytes']
                method = choice['method']
                if method == 'native_joint_calibration':
                    expected = native
                elif method == 'uniform':
                    expected = next(r for r in feasible if r['bits'] == [cap] * 4)
                else:
                    expected = min(feasible, key=lambda r: (r[method], r['bytes'], r['bits']))
                assert expected['bits'] == choice['bits'], ('allocation selection', method)
                matched = [r for r in feasible if r['bytes'] == choice['used_bytes']]
                exact = min(matched, key=lambda r: (r['cal_nll'], r['bits']))
                assert exact['bits'] == choice['exact_storage_reference_bits']
                assert choice['exact_storage_candidates'] == len(matched)
                assert choice['exact_storage_comparison_degenerate'] == (len(matched) == 1)
                arr = samples[choice['samples_key']]
                assert arr.shape == (2, 10000) and np.isfinite(arr).all()
                assert np.isin(arr[1], [0, 1]).all()
                close(choice['test_nll'], arr[0].mean(), 'test NLL')
                close(choice['test_accuracy'], arr[1].mean(), 'test accuracy')
                references = {'common_cap_regret': native_key,
                              'exact_storage_regret': choice['exact_storage_reference_samples_key']}
                for key, reference in references.items():
                    delta = arr[0] - samples[reference][0]
                    close(choice[key]['delta_test_nll'], delta.mean(), key)
                    if bootstrap:
                        close(choice[key]['ci95'], paired_ci(delta)['ci95'], key + ' bootstrap')
    return {'seed': run['seed'], 'scalar_coordinates': 32, 'coupled_channels': 32,
            'verified_allocations': 625, 'verified_decisions': len(budget['selected'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true', help='Check only completed model audits; does not certify completion.')
    parser.add_argument('--bootstrap', action='store_true', help='Reproduce every paired regret confidence interval from saved samples.')
    args = parser.parse_args()
    data = json.loads(OUTPUT.read_text())
    assert data['metadata']['architectural_proxy'] is True
    assert 'ImageNet is unavailable locally' in data['metadata']['proxy_reason']
    assert len(data['training']) >= 3
    for row in data['training']:
        assert row['gate_passed'] and row['test']['accuracy'] > .92
        assert row['test']['n'] == 10000 and len(row['history']) == 120
        with np.load(WORK / f"seed_{row['seed']}" / 'fp_test_samples.npz') as fp:
            assert fp['loss'].shape == (10000,) and fp['correct'].shape == (10000,)
            close(row['test']['nll'], fp['loss'].mean(dtype=np.float64), 'FP test NLL')
            close(row['test']['accuracy'], fp['correct'].mean(), 'FP test accuracy')
    requested = data['metadata']['requested_seeds']
    if not args.partial:
        assert data['status'] == 'complete'
        assert {r['seed'] for r in data['runs']} >= set(requested)
    runs = [r for r in data['runs'] if r['seed'] in requested]
    assert runs, 'No completed model audits to validate'
    assert all(r['fixed_candidates'] == runs[0]['fixed_candidates'] for r in runs)
    result = {'scope': 'partial completed seeds only' if args.partial else 'complete requested audit',
              'bootstrap_intervals_reproduced': args.bootstrap,
              'verified': [validate_run(r, args.bootstrap) for r in runs]}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

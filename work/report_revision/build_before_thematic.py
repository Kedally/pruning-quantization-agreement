"""Consolidate measured results into Markdown without rerunning experiments."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/pruning_quantization_research_report.md'
ARCHIVE = ROOT / 'outputs/pruning_quantization_research_report_2026-11-26.md'
sources = []


def read(path):
    p = ROOT / path
    raw = p.read_bytes()
    sources.append(path)
    return json.loads(raw.decode('utf-8-sig'))


def link(path, label=None):
    return f'[{label or path}]({(ROOT / path).as_posix()})'


def num(value, places=4):
    return 'undefined' if value is None else f'{value:.{places}f}'


def sci(value):
    return f'{value:.3e}'


def interval(mean, bounds, places=4, multiplier=1):
    if mean is None:
        return 'undefined'
    return f'{mean*multiplier:.{places}f} [{bounds[0]*multiplier:.{places}f}, {bounds[1]*multiplier:.{places}f}]'


def seed_cell(value, places=4, multiplier=1):
    return interval(value['mean'], value['seed_bootstrap_ci95'], places, multiplier)


def table(headers, rows):
    def cell(v):
        return str(v).replace('|', r'\|').replace('\n', ' ')
    return '\n\n' + '\n'.join(['| ' + ' | '.join(headers) + ' |',
                                '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                               ['| ' + ' | '.join(map(cell, row)) + ' |' for row in rows]) + '\n\n'


def main():
    if not ARCHIVE.exists():
        ARCHIVE.write_bytes(OUT.read_bytes())
    old = ARCHIVE.read_text(encoding='utf-8')
    sources.append(ARCHIVE.relative_to(ROOT).as_posix())
    audit = read('outputs/plan_audit_results.json')
    revision = read('work/revision/summary.json')
    additional = read('outputs/additional_experiment_results.json')
    opt = read('work/plan_audit/transformer_checks.json')['per_output_channel_extension']
    opt_validation = read('work/plan_audit/transformer_extension_validation.json')
    cifar = read('outputs/resnet18_cifar10_audit.json')
    validation = read('work/resnet18_cifar10_validation.log')
    read('work/plan_audit/validation.json')
    read('work/plan_audit/theory_checks.json')
    read('work/plan_audit/statistical_addendum.json')
    assert opt_validation['passed'] and opt_validation['legacy_unchanged']
    assert cifar['status'] == 'complete' and len(cifar['runs']) == 3
    assert validation['scope'] == 'complete requested audit' and validation['bootstrap_intervals_reproduced']
    assert all(r['FP_test']['accuracy'] > .92 for r in cifar['runs'])
    a = cifar['aggregate']
    parts = [r'''# When Do Pruning and Quantization Importance Criteria Agree?

## Consolidated theory, experiments, counterexamples, and decision-level audit

**Updated: 27 November 2026 (Asia/Shanghai). Language: English.**

This report consolidates all completed experiment families currently available in the workspace. It replaces the 26 November report as the current narrative; the earlier report is preserved separately. Numerical tables added in this revision are generated directly from saved measurements. Historical pilot results, archived quantizers, and current controlled replications are distinguished throughout. The main discussion is followed by detailed appendices and evidence links so completed experiment families remain accessible in one document.

### Abstract

Pruning and quantization share a perturbation-based objective but do not generally share an importance ordering. Agreement depends on the displacement being applied, its support and quantizer grid, the relevant objective and curvature, and the normalization and resource constraint. The completed evidence includes exact counterexamples, three initial 30-seed synthetic pilots, a subsequent 4,800-setting synthetic audit, 20 trained small CNN checkpoints, a 132-channel OPT-125M extension, and three independently trained CIFAR-adapted ResNet-18 models. The CIFAR models achieve 95.13%, 94.56%, and 95.04% FP test accuracy before any research diagnostics. Their mean pruning–rounding Kendall correlation changes from 1.000 at 2 bits to 0.0417 at 8 bits. Switching only quantizer granularity gives mean correlation 0.2366 for tensor-wide and 0.0175 for per-output-channel rounding, but one seed exhibits the opposite direction. Function-preserving rescaling changes raw magnitude ranks while preserving recomputed OBD and quantization scores. Exhaustive CIFAR stage allocation evaluates 1,875 assignments; P20-based transfer can fail severely despite satisfying storage caps. The expanded OPT experiment similarly separates rank agreement from decision regret. Per-channel OPT RTN improves the four-bit uniform baseline to PPL 68.7167, but three-bit performance remains severely degraded; that limitation has not been solved. The evidence supports a shared action-dependent framework, not a universal transferable ranking.

### Reading the evidence

The same 20 small-CNN checkpoints recur in several audits; they must not be counted as new independently trained models each time. There are **23 trained CNN checkpoints in total** across those small-CNN and CIFAR experiments, plus **one pretrained OPT checkpoint**. The OPT calibration draws are overlapping resamples, not three trained transformers. CIFAR-10 ResNet-18 is explicitly an **architectural proxy because ImageNet is unavailable locally**; no ImageNet result is claimed.
''']
    parts.append(table(['Experiment family', 'Completed scope', 'Role / boundary'], [
        ['Initial synthetic pilots', '30 seeds per pilot; perturbation, grouped curvature, two-layer rescaling', 'Exact quadratic / teacher reconstruction objectives; not task-trained networks'],
        ['Synthetic plan audit', '4,800 settings; 128 groups per setting', 'Known curvature, tails, scale and group-size controls'],
        ['Small CNNs', 'MNIST/Fashion-MNIST × plain/residual × 5 seeds = 20 checkpoints', 'Fixed-coordinate CPU float64 control and extended quantizer/recovery tests'],
        ['Small-CNN packet budget audit', '625 assignments/model; 12,500 total', 'Actual packet costs; separate from the earlier 1,620-assignment study'],
        ['OPT extension', '132 coupled MLP channels in 12 blocks; 24 MLP matrices; 72 sparsity matrices', '3 overlapping calibration draws; one checkpoint'],
        ['CIFAR-10 ResNet-18', '3 trained seeds; 32 fixed coordinates and 32 coupled channels per seed', 'All three test-accuracy gates passed before diagnostics'],
        ['CIFAR stage budgets', '625 assignments/seed; 1,875 total; 36 selected decisions', 'Four unequal-size stage groups; analytic storage including common overhead'],
        ['ImageNet', 'Not run', 'Data unavailable; CIFAR is not an ImageNet replication'],
    ]))
    parts.append('**Evidence versions.** Sections 1–7 retain the earlier theoretical and small-CNN study, with its old OPT results explicitly marked historical. Section 8 contains the expanded OPT results; Section 9 contains the completed CIFAR replication. Sections 10–11 reconcile the findings and remaining limitations. Appendices include additional numerical tables rather than treating every raw observation as a separate experiment.\n\n')

    # Preserve the earlier measured study, but prevent obsolete OPT settings
    # from being mistaken for the enlarged current experiment.
    core = old[old.index('## 1. Research question'):old.index('## 8. Limitations')]
    core = core.replace('The transformer study uses one pretrained OPT-125M checkpoint',
                        'The original transformer study (expanded in Section 8) uses one pretrained OPT-125M checkpoint')
    core = core.replace('### 5.2 Full curvature and matched real channels',
                        '### 5.2 Full curvature and historical 16-channel control')
    core = core.replace('A common positive ratio rᵢ is sufficient for identical rankings.',
                        'The ratio is defined for nonzero weights; zero-valued coordinates are handled directly through their perturbation costs. A common positive ratio rᵢ is sufficient for identical rankings.')
    core = core.replace('In OPT, the stronger control holds the same 16 coupled channels fixed',
                        'The historical OPT control holds the same 16 coupled channels fixed')
    core = core.replace('The distinction persists with larger calibration samples than the original four-sequence pilot.',
                        'These are historical 16-channel results; the current 132-channel estimates in Section 8 are the primary OPT granularity comparison. The distinction persists with larger calibration samples than the original four-sequence pilot.')
    core = core.replace('For OPT, precision allocation concerns the 24 equal-size MLP matrices;',
                        '**Archived tensor-wide OPT stress test (not the current primary quantizer).** Precision allocation concerns the 24 equal-size MLP matrices;')
    core = core.replace('### 6.3 Quantization scores transferred to sparsity quotas',
                        '### 6.3 Historical reverse-transfer experiment')
    core = core.replace('Reverse transfer removes exactly 50%',
                        'The historical reverse-transfer experiment, expanded with additional criteria and native-rule regret in Section 8, removes exactly 50%')
    # Make primary-source links local to their supporting background claims.
    citations = {'[1]':'[1](https://arxiv.org/abs/2208.11580)', '[2]':'[2](https://arxiv.org/abs/2306.11695)',
                 '[3]':'[3](https://arxiv.org/abs/2306.00978)', '[4]':'[4](https://arxiv.org/abs/1911.03852)',
                 '[5]':'[5](https://arxiv.org/abs/2210.17323)'}
    for key, value in citations.items():
        core = core.replace(key, value)
    parts.append(core)

    parts.append(r'''## 8. Expanded OPT-125M audit: current primary transformer results

### 8.1 Protocol and interpretation

The candidate set now contains **132 coupled channels: 11 in every one of 12 MLP blocks**, retaining the original 16. Interventions affect the same `fc1` output row and matching `fc2` input column inside the MLP pair; biases remain fixed and no support crosses a residual addition. Only the quantizer grid changes in the fixed-support tensor-versus-channel comparison. The original tensor-wide measurements remain separately archived.

Three draws each contain 128 validation sequences, with a union of 342 distinct sequences. Test evaluation uses 1,123 nonoverlapping 256-token contexts and 286,365 scored targets. FP test NLL is **3.902163**, PPL **49.5094**. Precision allocation uses per-output-channel symmetric RTN on all 24 MLP matrices; other model parameters remain unchanged. This is simulated quantization with dequantized FP32 inference, not a low-bit kernel benchmark.

OPT intervals below are paired circular moving-block bootstrap intervals with 1,000 replicates and primary block length 8. They condition on the checkpoint, fixed channel sample, three overlapping draws, trace estimates, and selected configurations. Selection is not rerun within each test bootstrap replicate. Block-length 1/32 and draw-resampling sensitivity results remain in the JSON. These intervals do not quantify variation across trained LLMs.

Wanda aggregates `abs(W_ij) * ||X_j||_2` over the support. `AWQ_style` aggregates mean absolute input activations and **does not implement AWQ's scaling search**. Magnitude here is squared weight energy; reconstruction OBD uses input second moments; HAWQ uses stochastic loss-trace estimates and actual quantization error energy. The comparison is of explicitly defined scores and transfers, not complete published algorithms.

### 8.2 Fixed-support channel correlations

Each entry averages the three calibration draws. Top-20% selects the highest 27 of 132 candidates, using deterministic ties. `P_weights_actual` is complete zeroing of the fixed coupled weight support, while `P20_actual` prunes only the smallest 20% of that support; they are different interventions.
''')
    corr = [r for r in opt['correlations'] if r['calibration_draw'] == 'mean_of_three' and r['block_length'] == 8]
    assert len([r for r in corr if r['kind'] == 'coupled_channel']) == 14
    for kind in ['coupled_channel', 'MLP_matrix']:
        if kind == 'MLP_matrix':
            parts.append('### 8.3 Matrix-level correlations across bit widths\n\nThe matrix comparison ranks the 24 MLP matrices at 2/3/4/6/8 bits; the grid label identifies the bit width (for example, `channel_q4`). Top-20% selects five. It does not share the support granularity of the channel table.\n')
        rows = []
        for r in corr:
            if r['kind'] != kind:
                continue
            rows.append([r['quantizer'], r['method']] +
                        [interval(r[m], r[m+'_ci95']) for m in ['tau_b', 'spearman', 'top20_jaccard']])
        assert len(rows) == (14 if kind == 'coupled_channel' else 30)
        parts.append(table(['Grid / bits', 'Criterion', 'τ-b [95% CI]', 'ρ [95% CI]', 'Top-20% Jaccard [95% CI]'], rows))
    parts.append('Full-support pruning versus quantization gives τ-b **0.3700** under the tensor grid and **−0.0003** under the channel grid. The corresponding 16-channel estimates were substantially larger for the tensor grid; enlarging the fixed sample therefore matters. In contrast, partial P20 pruning is more correlated with the channel-grid sensitivity than full-support pruning is. The chosen pruning action is part of the estimand.\n\n')
    for family, title in [('precision', '8.4 Precision allocation under exact common payloads'), ('sparsity', '8.5 Reverse transfer at exactly 50% eligible sparsity')]:
        parts.append('### '+title+'\n\n')
        if family == 'precision':
            parts.append('Dynamic programming minimizes each additive objective. Every rule uses the same weight payload at its average-bit cap, plus **184,320 bytes of FP32 output-row scales**. The native rule minimizes isolated calibration quantization losses; it is not a joint network-loss optimum. PPL below is the exponential of the mean NLL, not the arithmetic mean of per-draw perplexities.\n')
        else:
            parts.append('All 72 decoder attention/MLP weight matrices share the same within-matrix magnitude order. Only sparsity quotas change, and exactly half of eligible weights are removed. This is not an elementwise Wanda or AWQ pruning implementation. The native reference minimizes cumulative removed squared magnitude over the same quota grid; uniform quotas can outperform it on test loss.\n')
        selected = [r for r in opt['decision_summary'] if r['family'] == family and r['block_length'] == 8]
        assert len(selected) == (16 if family == 'precision' else 8)
        parts.append(table(['Cap / sparsity', 'Criterion', 'Mean test NLL', 'PPL from mean NLL', 'Native-rule regret [95% CI]'],
                           [[r['budget'], r['method'], num(r['mean_test_nll'],6), num(r['ppl_from_mean_nll']),
                             interval(r['decision_regret'],r['decision_regret_ci95'])] for r in selected]))
    parts.append(r'''**What improved, and what did not.** Uniform per-channel four-bit RTN reaches PPL 68.7167, much better than the archived tensor-wide stress test. However, uniform three-bit PPL is 1,568.2942 and the native three-bit selection is 760.2909, versus FP 49.5094. Thus the requested quantizer upgrade is implemented, but it did **not** make the three-bit experiment a successful practical compression result. These failures remain reported. Four-bit native regret can be negative because the native additive calibration rule is not a test oracle; this is not a sign error. Poor transferred scores do not establish failure of the full Wanda, AWQ, HAWQ, or GPTQ methods.

The extension validator confirms 132 channels across 12 blocks, 48 per-draw precision decisions, 24 sparsity decisions, 528 correlation records, and 72 decision-summary records, including interval sensitivity variants. The legacy archive is unchanged.

''')
    parts.append('Sources: '+link('work/plan_audit/transformer_checks.json','OPT measurements')+'; '+link('work/plan_audit/transformer_extension_validation.json','extension validation')+'; '+link('work/plan_audit/transformer_checks_tensor_wide_archive.json','tensor-wide archive')+'.\n\n')

    parts.append(r'''## 9. CIFAR-10 ResNet-18 minimal viable replication

### 9.1 Architecture, training, and mandatory gate

This is a **CIFAR-10 architectural proxy because ImageNet is unavailable locally**. The torchvision ResNet-18 stem is replaced with a 3×3, stride-1, padding-1 convolution and no maxpool. Eight BasicBlocks and twenty convolutions remain, including three projection shortcuts. Training uses 49,000 images; 256 separate training-set images supply calibration and 744 supply validation. All 10,000 official test images are held out from training and allocation selection.

Three seeds use 120 epochs of SGD (initial LR 0.1, momentum 0.9, weight decay 5×10⁻⁴), cosine decay, zero-padded random crop and horizontal flip. Checkpoints minimize validation CE, not test loss. Training uses FP16 AMP with FP32 weights; the test gate uses FP32 with TF32 disabled. Seed 0 is trained and gated before seeds 1 and 2; **all three test accuracies must exceed 92% before importance diagnostics begin**. Seed 0's first epoch used channels-last layout; later training used NCHW following throughput checks, with checkpoint/optimizer/RNG resumption. This runtime adjustment was not selected using test accuracy.
''')
    parts.append(table(['Seed', 'Selected epoch', 'FP test accuracy (%)', 'FP test NLL', '>92% gate'],
                       [[r['seed'],r['selected_epoch'],num(100*r['test']['accuracy'],2),num(r['test']['nll'],6),'PASS'] for r in cifar['training']]))
    parts.append('The FP mean is **'+num(100*a['training_accuracy']['mean'],2)+'%**. This passing gate addresses the concern that importance measurements might merely reflect an inadequately trained model. It does not turn the dataset proxy into an ImageNet experiment.\n\n')
    parts.append(r'''### 9.2 Perturbation type: fixed coordinates and numerical precision

Four fixed coordinates are sampled in each of eight representative convolutions (`layer1`–`layer4`, first block, `conv1`/`conv2`): **32 coordinates per model**, identical across model seeds. Each coordinate is zeroed or rounded using the original full-tensor symmetric RTN grid at 2/3/4/6/8 bits. All measurements—including the mandatory 6/8-bit controls—use CPU float64 on the same 256 calibration images, with TF32 disabled. Upstream convolution inputs, preactivations, and residual identities are cached. Exact convolution-output updates are checked against direct weight edits; actual loss is not replaced by a Taylor approximation. Exactly equal weight changes may reuse the same measured forward pass and remain separately recorded.

For each coordinate the script independently computes the gradient and exact CE Hessian diagonal. It compares measured signed ΔCE against `gδ` and `gδ + Hii δ²/2`. The table reports means over the three trained models; intervals are 2,000-replicate model-seed bootstrap intervals and are exploratory with only three seeds.
''')
    parts.append(table(['Action', 'Pruning–rounding τ-b [seed 95% CI]', 'Pruning–rounding ρ', 'Top-20% Jaccard', 'First-order MAE', 'First + second MAE'],
                       [[r['action'],seed_cell(r['pruning_vs_rounding']['tau_b']) if 'pruning_vs_rounding' in r else 'reference',
                         num(r['pruning_vs_rounding']['spearman']['mean']) if 'pruning_vs_rounding' in r else '—',
                         num(r['pruning_vs_rounding']['top20_jaccard']['mean']) if 'pruning_vs_rounding' in r else '—',
                         sci(r['first_order']['mae']['mean']),sci(r['second_order']['mae']['mean'])] for r in a['perturbation']]))
    q2_identical = all(x['actions']['P']['delta_weight'] == x['actions']['q2']['delta_weight'] for r in cifar['runs'] for x in r['factor1']['rows'])
    assert q2_identical
    parts.append('All sampled two-bit edits equal zeroing, so τ-b=1 is an **identical-action control**, not evidence for a universal importance metric. At six and eight bits, mean rank agreement is close to zero and intervals are wide. Deterministic rounding residuals—not bit width alone—determine the displacement. The second-order correction does not uniformly improve MAE: in this replication it is slightly worse at 4/6/8 bits. An exact local Hessian does not guarantee a better finite-step approximation across ReLU-region changes. That is a plausible mechanism, not a separately measured count of activation-boundary crossings.\n\n')
    parts.append('### 9.3 Granularity: fixed internal channels\n\nFour channels are sampled inside each of eight residual blocks: **32 coupled channels per seed**. Every intervention uses the same `conv1` output filter and matching `conv2` input column. Biases stay fixed; no channel spans a shortcut junction or residual addition. Only four-bit tensor-wide versus per-output-channel grids change. Top-20% selects seven of 32 candidates.\n')
    parts.append(table(['Seed','Tensor τ-b','Channel τ-b','Tensor ρ','Channel ρ','Tensor Jaccard','Channel Jaccard'],
                       [[r['seed']]+[num(next(x for x in r['factor2']['comparisons'] if x['quantizer']==mode)[metric]) for metric in ['tau_b','spearman','top20_jaccard'] for mode in ['tensor','channel']] for r in cifar['runs']]))
    parts.append(table(['Grid','Mean τ-b [seed 95% CI]','Mean ρ [seed 95% CI]','Mean Jaccard [seed 95% CI]'],
                       [[r['quantizer']]+[seed_cell(r[m]) for m in ['tau_b','spearman','top20_jaccard']] for r in a['granularity']]))
    parts.append('The average falls from 0.2366 to 0.0175, but seed 1 reverses direction (0.0444→0.1976). These results reject a universal claim that per-channel quantization must always increase or always decrease agreement. They demonstrate an intervention-dependent shift while holding support fixed; three models do not establish a population-wide direction.\n\n')
    parts.append(r'''### 9.4 Normalization and function-preserving rescaling

All BatchNorm layers are folded into preceding convolutions in CPU float64, including shortcut projections. Within each residual block's `conv1 → ReLU → conv2` pair, producer weights **and bias** are multiplied by α and consumer weights divided by α, for α∈{1/8,1,8}. Consumer bias, stem, projections, classifier, and residual junctions are unchanged. FP logits must match within 10⁻⁵. The script recomputes gradients, Hessian diagonals, actual quantization losses, curvature-only quantization scores, and full second-order predictions after each nontrivial rescaling.
''')
    parts.append(table(['α','Raw global magnitude τ-b [seed 95% CI]','Layer-percentile magnitude τ-b','Recomputed OBD τ-b','Max FP logit error','Max complete W4 logit error'],
                       [[r['alpha'],seed_cell(r['raw_magnitude_global_ranks']['tau_b']),num(r['within_layer_percentile_magnitude_ranks']['tau_b']['mean']),num(r['recomputed_OBD_ranks']['tau_b']['mean']),sci(r['max_FP_logit_error']),sci(r['max_full_W4_logit_error'])] for r in a['normalization']]))
    max_q = max(q['max_delta_ce_error'] for r in cifar['runs'] for s in r['factor3']['experiments'] for q in s['quantization_rank_invariance'])
    max_pred = max(v['max_score_error'] for r in cifar['runs'] for s in r['factor3']['experiments'] for q in s['quantization_rank_invariance'] for v in q['recomputed_prediction_invariance'].values())
    parts.append(f'The largest measured change in quantization ΔCE is **{sci(max_q)}**; the largest change in recomputed quantization curvature/full-Taylor scores is **{sci(max_pred)}**. Raw global magnitudes are parameterization dependent, whereas the matched loss-based quantities and within-layer percentile ranks remain invariant here. Raw and resolution-aware quantization-rank checks are both retained. The tested α values are powers of two; no claim of bitwise identity for every possible floating-point rescaling is made.\n\n')
    parts.append(r'''### 9.5 Four-stage allocation and decision regret

The stem belongs to stage 1, and projection shortcuts belong to their destination stages. Each group contains five convolutions, but stage weight counts are **149,184; 524,288; 2,097,152; 8,388,608**. An unweighted average of four stage bit widths would therefore be the wrong budget. All 625 assignments from {2,3,4,6,8}⁴ are measured on calibration data for every seed. Test data evaluate selected configurations only.

Storage is analytic packed convolution payload plus 19,200 bytes of FP32 row scales and 39,724 common bytes for folded biases, classifier, and stage-bit fields. It is not measured device memory. Caps are **4,243,636 bytes** and **5,638,540 bytes**, matching uniform three/four-bit storage. There are 119 and 297 feasible configurations. Only one configuration exactly saturates the three-bit cap and three saturate the four-bit cap.

The native rule minimizes joint calibration CE within this finite space. Additive_Q minimizes isolated stage quantization losses. Magnitude transfers squared folded-weight energy; reconstruction_OBD transfers input-patch second moments, not the exact task Hessian used in the scalar experiment. P20_actual measures pruning the smallest 20% within each convolution of a stage. Transfer costs use `max(0, stage_score) * 2^(-2b)`. These are explicit heuristics, not complete published algorithms.

The following table uses **common-cap regret**: test NLL minus the calibration-selected native rule under the same storage cap. Different rules may consume different bytes below that cap. Intervals here resample the three model seeds; per-model paired-image bootstrap intervals are separately stored and have been reproduced from the raw samples.
''')
    parts.append(table(['Cap','Rule','Test accuracy (%) [seed 95% CI]','Mean test NLL','Common-cap ΔNLL [seed 95% CI]'],
                       [[r['cap'],r['method'],seed_cell(r['test_accuracy'],2,100),num(r['test_nll']['mean'],6),seed_cell(r['common_cap_regret'],6)] for r in a['precision_transfer']]))
    parts.append('**Exactly matched storage is a separate comparison.** Each selected model is also compared with the minimum-calibration-CE configuration at precisely its consumed byte count. Singleton classes are flagged; zero regret in such a class is automatic and is not evidence of interchangeable importance criteria.\n')
    parts.append(table(['Cap','Rule','Exactly matched-storage ΔNLL [seed 95% CI]','Matched-class sizes (seeds 0/1/2)'],
                       [[r['cap'],r['method'],seed_cell(r['exact_storage_regret'],6),'/'.join(str(next(s for s in run['budget']['selected'] if s['method']==r['method'] and s['cap_average_bits']==r['cap'])['exact_storage_candidates']) for run in cifar['runs'])] for r in a['precision_transfer']]))
    parts.append(r'''The native selections retain mean test accuracy 90.85% at the three-bit cap and 94.43% at the four-bit cap. P20 transfer achieves only 16.04% and 44.18%, respectively. In seed 0, pruning the smallest weights slightly lowers calibration CE in stages 1–3; clipping their scores to zero makes the transfer heuristic allocate two bits there. Joint quantization then severely degrades both calibration and test loss. This is a failure of that transfer mapping, not a reason to replace its measured result after seeing test performance. Reconstruction OBD also performs poorly at the three-bit cap, but has lower test NLL than the native calibration selector at four bits. Negative test regret is possible because calibration selection is not test optimization.

### 9.6 Completion and validation

The experiment JSON has `status: complete`. An independent read-only validator checked saved FP test samples, scalar/Taylor arithmetic, channel statistics, all 1,875 storage calculations and calibration losses, all 36 selected decisions, exact-storage reference classes, and every reported paired regret confidence interval. All checks passed. The training/measurement code and cached raw samples remain available, and the CLI supports extending to seeds 0–4 without silently retraining the existing checkpoints.

''')
    parts.append('Sources: '+link('outputs/resnet18_cifar10_audit.json','complete CIFAR measurements')+'; '+link('work/resnet18_cifar10_validation.log','validation record')+'; '+link('work/resnet18_cifar10_audit.py','entry point')+'; '+link('work/resnet18_cifar10/README.md','protocol and commands')+'.\n\n')
    parts.append(r'''## 10. What determines agreement or divergence?

The experiments support conditional predictions rather than a binary “same/different” answer.

1. **Match the actual perturbation.** If both operations zero the same support, their losses coincide exactly. Otherwise deterministic rounding residuals can differ in sign, direction, and scale from deletion. First-order terms need not vanish on held-out calibration data, and increasing precision does not impose monotone rank agreement.
2. **Specify both support and grid.** A pruning channel can overlap several quantizer grids. Holding its support fixed while changing scale-sharing changes the quantization intervention. Full group curvature further makes error direction matter. The OPT enlargement and the CIFAR seed reversal rule out extrapolating a small-sample directional effect into a universal law.
3. **Separate normalization from the objective.** Raw magnitude is coordinate dependent. Compatible reparameterization preserves appropriately recomputed loss-based scores; layer percentiles can remove a scale artifact. Neither invariance nor normalization makes a score a universal substitute for task damage.
4. **Validate decisions under explicit constraints.** Correlation and Top-k overlap are not compression utility. Native selection itself has a defined surrogate, search space, and calibration sample. Common caps, exactly consumed bytes, and fixed sparsity are different comparisons. Poor proxy transfers and negative test regret must both be retained.

The strongest universal conclusions come from the exact identities and counterexamples. Model results establish behavior for the executed protocols and give counterexamples to overly broad empirical claims; they do not prove universal superiority of a particular score.

## 11. Resolved issues and remaining limitations

| Issue | Current status | Remaining boundary |
| --- | --- | --- |
| Too few OPT channels | Expanded 16→132, across every MLP block; support held fixed | One checkpoint and a finite channel sample |
| Coarse OPT quantizer | Per-output-channel precision allocation implemented; tensor results archived | Three-bit RTN remains severely degraded; practical usability is not solved |
| Missing modern criteria | Wanda and explicitly limited AWQ-style sensitivity added to all requested OPT comparisons | Not full Wanda/AWQ compression pipelines |
| Rank-only evaluation | τ-b, ρ, Top-20% Jaccard, and signed native-rule regret recorded | Pointwise intervals; limited independent models |
| No trained ResNet replication | Three CIFAR-adapted ResNet-18 models pass the >92% gate | ImageNet remains unrun; three seeds, not five |
| Tiny high-bit loss changes | CPU float64, TF32 disabled, fixed 256 images, cached prefixes and direct-edit checks | Finite calibration sample and 32 coordinates per model |
| Invalid residual rescaling | BN folded; only internal producer/consumer pairs rescaled; all assertions passed | Scope is the specified positive homogeneous transformations |
| Budget ambiguity | Unequal parameter counts and overhead included; cap and exact-byte regret separated | Storage is analytic for CIFAR/OPT; low-bit runtime speed is not demonstrated |
| Local Taylor approximation | Actual losses measured and approximation errors retained | Large actions and ReLU-region changes can invalidate local predictions |
| Recovery and shift | Small-CNN activation, recovery, calibration-size, shift, and CPU INT8 controls completed | These controls are not replicated across the new CIFAR/OPT experiments |
| Statistical generalization | Independent model seeds separated from overlapping calibration draws | Exploratory analysis, no comprehensive multiplicity correction or public preregistration |

These boundaries cannot be removed by relabeling the current evidence. In particular, the report does not claim that all previously discussed limitations have been solved.

## Appendix A. Additional numerical results from earlier completed experiments

The appendices retain completed experiment families that otherwise appear only as summaries in the main text. Their metrics, seed counts, and objectives differ from the current CIFAR/OPT protocols and should not be pooled indiscriminately.

### A.1 Small-CNN FP baselines
''')
    parts.append(table(['Dataset','Architecture','Models','Mean FP accuracy (%)','Mean FP CE'],
                       [[g['dataset'],g['arch'],g['baseline_acc']['n'],num(g['baseline_acc']['mean'],3),num(g['baseline_ce']['mean'],6)] for g in revision['groups']]))
    parts.append('### A.2 Small-CNN storage audit: all allocation-rule summaries\n\nFive-seed intervals below are the saved model-seed intervals from the packet-budget audit. Accuracy is expressed as percent; regret compares test NLL with the joint calibration optimum under the same packet cap. These 625-assignment searches supersede the smaller search as the primary small-CNN storage audit.\n')
    parts.append(table(['Dataset/architecture','Cap','Rule','Test accuracy (%) [95% CI]','Test NLL','ΔNLL vs calibration optimum [95% CI]'],
                       [[r['dataset']+'/'+r['arch'],r['bit_cap'],r['method'],interval(r['test_accuracy']['mean'],r['test_accuracy']['model_seed_CI95'],2,100),num(r['test_NLL']['mean'],6),interval(r['paired_NLL_difference_vs_cal_optimum']['mean'],r['paired_NLL_difference_vs_cal_optimum']['model_seed_CI95'],6)] for r in audit['budget_groups']]))
    parts.append('### A.3 Quantizer and compensation controls\n\nThese single-layer tests use their own reconstruction objective and test subset. Costs of codebooks/scales differ, so the table is not an equal-byte ranking of complete compression systems.\n')
    parts.append(table(['Dataset/architecture','Quantizer/control','Test ΔCE [95% CI]','Mean local reconstruction error'],
                       [[r['dataset']+'/'+r['arch'],r['method'],interval(r['test_delta_CE']['mean'],r['test_delta_CE']['model_seed_CI95'],6),num(r['exact_local_reconstruction']['mean'],6)] for r in audit['quantizer_groups']]))
    parts.append('### A.4 Activation quantization, clipping, bias correction, and recovery\n\nEntries below preserve the original experiment labels and report mean test accuracy (%) across five models. A32 denotes floating-point activations; A8/A4 denote activation precision. These are the earlier small-CNN robustness experiments, not new CIFAR or OPT measurements.\n')
    methods = list(revision['groups'][0]['robustness'])
    parts.append(table(['Control']+[g['dataset']+'/'+g['arch'] for g in revision['groups']],
                       [[m]+[num(g['robustness'][m]['acc']['mean'],3) for g in revision['groups']] for m in methods]))
    parts.append('### A.5 Frozen-decision recovery and brightness shift\n\nThe 100-step recovery study holds selected decisions fixed rather than reoptimizing every assignment after recovery. Gains are percentage points. The separate robustness fine-tuning/QAT study used its own 200-step protocol.\n')
    parts.append(table(['Dataset/architecture','Frozen decision','Before accuracy (%)','After accuracy (%)','Mean gain (pp)'],
                       [[g['dataset']+'/'+g['arch'],m,num(r['acc_before']['mean'],3),num(r['acc_after']['mean'],3),num(r['paired_acc_gain_pp']['mean'],3)] for g in revision['groups'] for m,r in g['decision_recovery'].items()]))
    parts.append(table(['Dataset/architecture','Shifted FP accuracy (%)','Source-calibrated quantized accuracy (%)','Shift-calibrated quantized accuracy (%)'],
                       [[g['dataset']+'/'+g['arch']]+[num(g['shift'][k]['mean'],3) for k in ['FP','source_calibration','shifted_calibration']] for g in revision['groups']]))
    parts.append('### A.6 Calibration-size variation\n\nEach row pools the existing 30 subset draws per model; these overlapping subsets are not independent trained models. The statistic below is the mean number of distinct selected configurations across the five models. Full per-model accuracy quantiles are in the source JSON.\n')
    parts.append(table(['Dataset/architecture','Calibration examples','Mean distinct configurations'],
                       [[r['dataset']+'/'+r['arch'],r['calibration_n'],num(r['mean_distinct_configs_across5models_30draws_each'],2)] for r in additional['calibration_sampling']]))
    parts.append('### A.7 Native CPU INT8 and physical pruning\n\nOne seed-0 model per setting; medians are milliseconds. Speedup is FP32 time / INT8 time, so values below one indicate slowdown. These hardware observations do not establish speedups for mixed 2/3/4/6/8-bit experiments.\n')
    parts.append(table(['Dataset/architecture','Batch','FP32 ms','INT8 ms','Physical pruning FP32 ms','INT8 speedup'],
                       [[r['dataset']+'/'+r['arch'],t['batch_size'],num(t['median_ms']['FP32']),num(t['median_ms']['native_INT8']),num(t['median_ms']['physical_pruning_FP32']),num(t['INT8_speedup_vs_FP32'],3)] for r in additional['native_execution'] for t in r['timing']]))

    parts.append('## Appendix B. Initial synthetic pilots (historical, distinct objectives)\n\nThese three pilots predate the 4,800-setting audit. Their overlap is a retained fraction at the selected low-damage tail, **not Top-20% Jaccard**. Their damage-cost ratios/regrets are quadratic or reconstruction quantities, **not test NLL regret**. The source files preserve exact generators, seeds, tie rules, and uncertainty conventions.\n\n')
    p1,p2,p3=[read(f'work/exp{i}_results.json') for i in [1,2,3]]
    parts.append('### B.1 Scalar quadratic perturbations\n\nThirty seeds and 2,048 weights per setting. The table preserves original score-transfer cost ratios; ratio one is the native same-count optimum.\n')
    parts.append(table(['Curvature log spread','Action','Mean Spearman','Original overlap fraction','Mean transfer cost ratio'],
                       [[r['sigma_h'],r['mode'],num(r['rho']['mean']),num(r['overlap']['mean']),num(r['transfer_ratio']['mean'])] for r in p1['summary']]))
    parts.append('### B.2 Grouped full-curvature reconstruction\n\nThirty seeds; group sizes 1/4/16; lowest 20% selected. The reported regret is isolated quadratic damage divided by the native same-count minimum, minus one. It is not joint task-loss regret.\n')
    parts.append(table(['Regime','Correlation parameter','Group size','Mean pruning–rounding ρ','Mean transfer regret','Overlap fraction'],
                       [[r['regime'],r['r'],r['group_size'],num(r['rho_P_Q']['mean']),num(r['transfer_P_to_Q_regret']['mean']),num(r['transfer_P_to_Q_overlap']['mean'])] for r in p2['summary']]))
    parts.append('### B.3 Two-layer teacher reconstruction and rescaling\n\nThirty random-network seeds, 256 calibration and 2,048 test examples. The uncompressed network is its own teacher; no task training is involved. The selection optimum is exact only for an additive isolated-damage surrogate.\n')
    parts.append(table(['Scale','Score','ρ with pruning','ρ with quantization','Isolated Q cost ratio','Joint test Q loss','Joint test P loss'],
                       [[r['c'],r['score'],num(r['rho_P']['mean']),num(r['rho_Q']['mean']),num(r['isolated_Q_cost_ratio']['mean']),num(r['test_joint_Q_loss']['mean'],6),num(r['test_joint_P_loss']['mean'],6)] for r in p3['summary']]))
    parts.append('## Appendix C. Reproducibility, provenance, and coverage\n\nThe old 623-file evidence archive predates the OPT extension and CIFAR replication. It is retained as historical evidence and must not be described as a complete archive of the current report. The source manifest generated alongside this report lists the input paths used for this consolidation. Existing PDF/HTML drafts are not updated by this Markdown build.\n\n')
    paths = [
        ('outputs/plan_audit_results.json','Earlier plan-audit aggregate tables'),
        ('work/plan_audit/theory_checks.json','Exact examples and synthetic generator results'),
        ('work/plan_audit/validation.json','Earlier 20-model and packet validation'),
        ('work/plan_audit/statistical_addendum.json','Earlier statistical sensitivity checks'),
        ('work/revision/summary.json','Small-CNN recovery, shift, earlier budgets and importance'),
        ('outputs/additional_experiment_results.json','Calibration-size and native hardware experiments'),
        ('work/plan_audit/transformer_checks.json','Current OPT extension and retained legacy sections'),
        ('work/plan_audit/transformer_checks_tensor_wide_archive.json','Frozen tensor-wide OPT archive'),
        ('work/plan_audit/transformer_extension_samples.npz','OPT sequence-level samples'),
        ('work/plan_audit/transformer_extension_validation.json','OPT validation'),
        ('outputs/resnet18_cifar10_audit.json','All three CIFAR audit results and aggregates'),
        ('work/resnet18_cifar10_validation.log','CIFAR confidence-interval and decision validation'),
        ('work/validate_resnet18_cifar10_audit.py','Read-only CIFAR validator'),
        ('work/resnet18_cifar10/README.md','CIFAR protocols and resume/extension commands'),
        ('outputs/pruning_quantization_research_report_2026-11-26.md','Preserved prior Markdown report'),
        ('work/build_current_research_report.py','This report generator'),
    ]
    parts.append(table(['Evidence','File'],[[label,link(path)] for path,label in paths]))
    parts.append('The earlier 1,620-assignment / 560-channel-mask study is retained in the revision summary and raw `work/revision/` files; it is not counted as additional trained models or substituted for the later packet-aware searches. Detailed per-layer ranking, nested-support, outlier, and alternate-bootstrap rows remain in the linked JSON files. They are summarized by experiment family here rather than silently discarded or expanded into thousands of near-duplicate table rows.\n\n')
    parts.append('```powershell\n# Existing checkpoints and audits are resumed when their fingerprints match.\npython work/resnet18_cifar10_audit.py --mode all --seeds 0 1 2\npython work/validate_resnet18_cifar10_audit.py --bootstrap\n# Optional future expansion; not claimed as completed in this report:\npython work/resnet18_cifar10_audit.py --mode all --seeds 0 1 2 3 4\n# Rebuild this report from the saved numerical evidence:\npython work/build_current_research_report.py\n```\n\n')
    refs = old[old.index('## References'):old.index('## Evidence and reproducibility')]
    refs = refs.replace('https://proceedings.neurips.cc/paper_files/paper/2020/file/d77c703536718b95308130ff2e5cf9ee-Paper.pdf','https://arxiv.org/abs/1911.03852')
    parts.append(refs)
    report = '\n'.join(parts)
    contents = []
    def anchor(match):
        heading = match.group(1)
        if re.match(r'\d+\.', heading):
            slug = 'section-' + heading.split('.')[0]
        elif heading.startswith('Appendix '):
            slug = 'appendix-' + heading.split()[1].rstrip('.').lower()
        elif heading == 'References':
            slug = 'references'
        else:
            return match.group(0)
        contents.append(f'- [{heading}](#{slug})')
        return f'<a id="{slug}"></a>\n\n## {heading}'
    report = re.sub(r'^## (.+)$', anchor, report, flags=re.MULTILINE)
    report = report.replace('### Reading the evidence',
                            '### Contents\n\n'+'\n'.join(contents)+'\n\n### Reading the evidence',1)
    # Validate local file links and table structure before replacing the report.
    missing = []
    for path in re.findall(r'\]\((C:/[^)]+)\)', report):
        if not Path(path).exists():
            missing.append(path)
    assert not missing, missing
    assert report.count('```') % 2 == 0
    assert report.count('$$') % 2 == 0
    tables = re.findall(r'(?:^\|.*\n)+', report, re.MULTILINE)
    for block in tables:
        columns = [len(re.split(r'(?<!\\)\|', row)) for row in block.strip().splitlines()]
        assert len(set(columns)) == 1, block.splitlines()[0]
    assert not re.search(r'\b(?:TODO|TBD|FIXME)\b', report)
    OUT.write_text(report, encoding='utf-8')
    sources.append('work/build_current_research_report.py')
    manifest = {'report':str(OUT.relative_to(ROOT)).replace('\\','/'), 'date':'2026-11-27',
                'inputs':sources,
                'coverage':{'small_CNN_checkpoints':20,'CIFAR_checkpoints':3,'OPT_checkpoints':1,
                            'OPT_coupled_channels':132,'CIFAR_assignments':1875,'CIFAR_selected_decisions':36},
                'checks':{'local_links_exist':True,'balanced_code_fences':True,'balanced_display_math':True,
                          'consistent_table_columns':True,'no_placeholders':True,
                          'CIFAR_completed_and_validated':True,'OPT_extension_validated':True},
                'word_count':len(report.split()),'lines':len(report.splitlines()),'table_count':len(tables)}
    (ROOT/'outputs/pruning_quantization_report_sources.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))


if __name__ == '__main__':
    main()

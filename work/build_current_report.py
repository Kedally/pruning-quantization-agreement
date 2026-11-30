"""Build the English Markdown report directly from the completed evidence."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'outputs'; A=ROOT/'work'/'plan_audit'
def read(p): return json.loads(p.read_text(encoding='utf8'))
d=read(OUT/'plan_audit_results.json');lm=read(A/'transformer_checks.json');v=read(A/'validation.json');st=read(A/'statistical_addendum.json')
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
def ci(x,scale=1):
    m=x['mean']*scale;interval=x['model_seed_CI95']
    return f'{m:.3f} [{interval[0]*scale:.3f}, {interval[1]*scale:.3f}]' if interval else f'{m:.3f}'
def link(label,path):return f'[{label}]({path.resolve().as_posix()})'
parts=[]
parts.append(r'''# When Do Pruning and Quantization Importance Criteria Agree?

## An empirical and theoretical study of perturbation type, granularity, and normalization

**Research report — 26 November 2026**  
**Status:** completed experiments available at this date; ImageNet replication remains unrun. This English Markdown report consolidates the original study, subsequent extensions, and the audit of the supplied research plan. It does not treat proposed experiments as completed results.

## Abstract

Pruning and quantization can share a perturbation-based loss objective without sharing a universal importance ranking. We examine when their rankings agree using exact quadratic counterexamples, 4,800 synthetic settings, 20 trained CNN checkpoints, and a pretrained OPT-125M model. Three factors organize the analysis: zeroing versus rounding, the relationship between pruning groups and quantization grids, and normalization of scores across layers. The supplied monotonic bit-width hypothesis fails as a universal statement: an exact example increases Spearman correlation from −1 at 6 bits to −0.3 at 8 bits while keeping the dead-zone fraction zero. A fixed-coordinate, double-precision CNN replication also produces non-monotone point estimates in 71 of 80 sampled layer sweeps, although those counts alone do not establish population-level significance. A proposed crest-factor correlation formula requires a covariance correction. On the same 16 transformer channels, tensor-wide quantization gives Kendall’s τ-b of 0.78–0.85 across calibration draws, whereas per-output-channel quantization gives −0.30 to 0.26. Function-preserving rescaling changes magnitude rankings while preserving appropriately transformed loss-based quantities. Equal-budget tests and reverse transfer further show that ranking disagreement and decision quality must be evaluated separately. The evidence supports action-specific importance under a common framework, with explicit curvature, support, quantizer, recovery, and resource assumptions.

## 1. Research question and relationship to prior work

Importance is not a property of a parameter alone. It is a property of a parameter or group **under an intervention and an objective**. Removing a large weight, rounding it onto a nearby grid point, and compensating its error through other weights are different interventions. A score appropriate for one need not rank the others correctly.

The central question is therefore: **what determines agreement between pruning and quantization importance?** We distinguish numerical proportionality, equality of rankings, empirical correlation, and usefulness for a constrained compression decision. These are progressively different claims; none should be substituted for another.

This study does not claim novelty for a unified second-order compression framework. Optimal Brain Compression already places pruning and quantization within a common constrained reconstruction framework [1]. Our focus is the conditions under which specific rankings transfer. Wanda combines weight magnitude and input activation norms with per-output comparisons [2]. AWQ uses activation-informed scaling to change quantization behavior [3]. HAWQ-V2 uses curvature and quantization perturbations in precision selection [4], while GPTQ includes error compensation [5]. Consequently, “pruning importance” and “quantization importance” each describe families of criteria rather than one canonical quantity.

## 2. Theory: a shared objective does not imply a shared ranking

### 2.1 Define the action and retain the sign of loss changes

For parameters θ, action δ, gradient g, and Hessian H evaluated at the reference model,

$$
D(\delta)=L(\theta+\delta)-L(\theta)
\approx g^\top\delta+\tfrac12\delta^\top H\delta.
$$

Pruning a fixed support uses δₚ=−w on that support. Quantization uses δq=Q(w)−w. All other parameters remain fixed unless recovery is explicitly specified. Actual cross-entropy differences can be negative. We retain those signs; absolute Taylor scores and nonnegative allocation heuristics are labeled separately.

At a stationary exact quadratic with a diagonal scalar criterion,

$$
P_i=\tfrac12H_{ii}w_i^2,\qquad
Q_i=\tfrac12H_{ii}e_i^2=r_iP_i,
\qquad r_i=e_i^2/w_i^2.
$$

A common positive ratio rᵢ is sufficient for identical rankings. It is not necessary for agreement on a particular finite collection. Exact equality of weak rankings also requires matching ties. Curvature is shared, but the perturbation energy is action dependent.

**Dead-zone identity.** Nearest rounding with a zero code gives eᵢ=−wᵢ when |wᵢ|<s/2. With identical support and treatment of all other parameters, the interventions—and therefore their true losses—are identical. This needs neither stationarity nor a Taylor approximation. Boundary ties require a specified rounding rule. A high dead-zone fraction can increase agreement; low bit width does not by itself imply divergence.

**High-resolution approximation.** If E[e]=0 and E[eeᵀ]=s²I/12 conditional on the reference curvature, then

$$
\mathbb E[D_q]\approx\frac{s^2}{24}\operatorname{tr}(H).
$$

This is an expected-noise result, not a pointwise identity for deterministic rounding. Grid position, clipping, correlated errors, and weight-dependent maxabs scales can violate its premises. For an actual rounding error, the signed first-order term can dominate even when its hypothetical noise expectation would vanish.

### 2.2 Granularity, covariance, and the crest factor

For a group with nonnegative diagonal curvature hᵢ, define

$$
P_g=\tfrac12\sum_i h_iw_i^2,\quad
\kappa_g=\frac{\max_i|w_i|}
{\sqrt{\sum_i h_iw_i^2/\sum_i h_i}},\quad
K=2^{b-1}-1.
$$

For a shared maxabs scale s=max|w|/K and the high-resolution model,

$$
\frac{\overline Q_g}{P_g}=\frac{\kappa_g^2}{12K^2}.
$$

Let X=log P, Z=log κ, Vₓ=Var(X), Vz=Var(Z), and C=Cov(X,Z). At a common bit width, the correct log-domain correlation is

$$
\rho_{\log}=\frac{V_x+2C}
{\sqrt{V_x(V_x+4V_z+4C)}}.
$$

The simpler expression (1+4Vz/Vₓ)⁻¹ᐟ² requires C=0. Independence is sufficient, but stronger than necessary. Converting Pearson to Spearman using (6/π)arcsin(ρ/2) additionally requires a Gaussian copula; normal marginal distributions alone are insufficient. These logarithmic formulas apply to positive surrogate scores, not arbitrary signed measured loss changes.

Two further boundaries matter. First, pruning the lowest-magnitude 20% of a group is a different action from zeroing the whole group, so its damage cannot be substituted into this ratio. Second, a structural pruning channel can span several quantization grids. In that case the expected diagonal score is Σᵢhᵢs²q(i)/24, rather than one group scale times a trace.

Full group curvature introduces another distinction. The scores are wᵀHw/2 and eᵀHe/2. Proportionality for **every** positive-semidefinite H requires eeᵀ=cwwᵀ; coordinatewise equality eᵢ²=cwᵢ² alone does not suffice. To see this, test the difference against rank-one matrices H=vvᵀ: equality for every v forces equality of the two outer products.

### 2.3 Normalization, reparameterization, and recovery

For a function-preserving positive diagonal reparameterization θ′=Dθ, derivatives and matched actions transform as g′=D⁻ᵀg, H′=D⁻ᵀHD⁻¹, and δ′=Dδ. Both Taylor terms are invariant. Raw magnitudes generally are not. In a residual network, a valid test rescales an internal ReLU producer/consumer pair, including producer bias, while preserving the identity path. Quantization also requires its grids to transform compatibly.

Layer percentiles, mean-normalized scores, task loss divided by weight energy, and SQNR are different quantities. Full group zeroing has relative reconstruction error equal to one, giving an all-tied inverse-SQNR ranking. Normalization can remove a parameterization artifact, but can also erase meaningful absolute loss costs. Raw between-layer scale variance is itself gauge dependent and cannot universally determine invariant true-loss correlations.

Recovery changes the optimization problem. For a stationary quadratic with positive-definite H, fixing one displacement to d and optimizing all remaining coordinates gives d²/(2[H⁻¹]ᵢᵢ), rather than Hᵢᵢd²/2. This is a common constrained objective, but pruning and rounding still impose different d. A reconstruction optimum is also not automatically an optimum of task loss.

Finally, Wanda is proportional to the square root of **diagonal linear-reconstruction OBD**, up to normalization conventions. It need not equal the square root of loss-Hessian OBD. Similarly, a mean-absolute-activation statistic is not determined by second moments alone; the complete AWQ method should not be labeled “only H.”

## 3. Falsifiable hypotheses and experimental design

The following strong hypotheses were examined, including cases that could reject them. They originated in the supplied plan; the completed study is exploratory, not a public preregistration. Corrections derived after inspecting evidence are identified as such.

| Hypothesis | Operational test | Rejection or restriction |
| --- | --- | --- |
| H1: agreement decreases monotonically with bit width, mediated by dead-zone proportion | Exact quadratic examples and 2/3/4/6/8-bit sweeps; derivatives and actual loss on the same samples | An exact increase with unchanged dead-zone proportion rejects universality; noisy empirical reversals alone do not establish a population effect |
| H2: a crest-factor variance ratio explains agreement, with no residual granularity effect | Gaussian/Student-t groups; test covariance, formula calibration, and held-out generator seeds; change quantizer grouping on fixed real channels | Systematic formula miscalibration or residual group-size prediction restricts the claim |
| H3: layer normalization lowers agreement and second-order scores are invariant under valid rescaling | Compare global and normalized scores; recompute derivatives after rescaling; evaluate equal-budget decisions | Opposite normalization directions reject a universal rule; invariance requires matched actions and scales |

**Models and data.** The CNN study uses MNIST and Fashion-MNIST, plain and residual small CNNs, and five independently trained seeds per setting: 20 checkpoints. Training used 54,000 examples, with separate 2,000-example validation and calibration splits and 2,000 reserved examples. Models were trained for 10 epochs with Adam; checkpoint selection used validation cross-entropy. Strict convergence is not assumed. Official 10,000-example test sets were excluded from training and compression selection.

The initial importance study samples eight weights per layer, eight coupled hidden channels, and four whole weight tensors. Nested groups of 1/2/4/8 use the same 32 coordinates to control support. The audit adds a CPU float64 replication using exactly the same 32 indices across all 20 checkpoints, separating model-seed variation from coordinate sampling. Rank diagnostics use 256 calibration and 512 test examples; allocation uses 512 calibration examples and the full test set. Compression evaluation disables TF32.

The transformer study uses one pretrained OPT-125M checkpoint and WikiText-2 raw data. Three seeds select 128 validation sequences each; their union contains 342 distinct sequences. These are overlapping calibration resamples, not independently trained models. Context and stride are 256, with 255 scored targets per sequence and no inserted BOS. Evaluation uses all 1,123 complete test sequences, totaling 286,365 targets. Reported perplexity is specific to this protocol.

**Statistics and controls.** Kendall’s τ-b is primary, with Spearman reported alongside it. Exact numerical ties are retained; undefined correlations are null rather than zero. Paired example/sequence bootstraps quantify uncertainty conditional on the fitted model. CNN seed intervals use a t interval with four degrees of freedom; original sampled-coordinate estimates vary both model and coordinate seeds. Synthetic regressions use generator-seed clusters and leave-seed-out prediction. Transformer test comparisons also use circular moving-block bootstrap lengths 1, 8, and 32. There is no multiplicity-adjusted universal-equivalence claim.

## 4. Experiment 1: zeroing versus rounding

### 4.1 Exact counterexamples

Consider L(θ)=‖θ−w*‖²/2 at θ=w*, with H=I. For weights (0.9, 0.7, 0.5, 0.3, 0.1), all scalar interventions use the original tensor’s maxabs grid. Exact rational arithmetic gives Spearman correlation −1 at 6 bits and −0.3 at 8 bits. Both dead-zone fractions are zero. Thus H1 fails as a universal statement: grid position contributes information not captured by dead-zone proportion.

The plan’s proposed group example, A=(0.9,0.2,−0.2,0.15) and B=(0.6,0.55,−0.6,0.58), has pruning costs 0.45625 and 0.67945. Actual 6-bit rounding gives costs approximately 2.2112×10⁻⁵ and 3.2726×10⁻⁵, preserving that order. At 8 bits the costs become 3.1775×10⁻⁶ and 2.5451×10⁻⁶, reversing it. The failed 6-bit case is retained rather than replaced silently.

### 4.2 Trained-model results and Taylor reliability

The original sampled-coordinate sweeps are non-monotone in 73/80 layer cases; the fixed-coordinate float64 replication gives 71/80. These are point-estimate counts over finite coordinate samples, not 71 independent hypothesis rejections. The exact counterexample establishes non-universality; the empirical controls show that the phenomenon is not eliminated by fixing coordinates or increasing numerical precision.

The table below compares local predictions against actual calibration CE changes over 640 scalar interventions per action. “First-order share” is the median |gδ|/(|gδ|+|Hᵢᵢδ²/2|), not the fraction of observed loss explained.
''')
parts.append(table(['Action','First-order MAE','First + second MAE','Median first-order share'],[[r['action'],f"{r['first_order_MAE']:.3g}",f"{r['first_plus_second_MAE']:.3g}",f"{100*r['median_first_order_absolute_share']:.2f}%"] for r in v['float64_Taylor_diagnostics']]))
parts.append('''At 8 bits, the median first-order share is 99.80%. The second-order correction improves mean approximation error there, but its absolute contribution is small. Conversely, adding a local quadratic term worsens the mean error for full scalar deletion and 2-bit rounding. Small-error Taylor accuracy therefore cannot be extrapolated to large pruning actions.

'''+f"![Layer-wise bit sweep]({(OUT/'audit_bit_sweep.png').as_posix()})\n\n"+'''*Figure 1. Mean calibration τ-b over the original five model/coordinate seeds in each CNN setting. Each layer contains eight sampled coordinates. The separate float64 replication fixes coordinates across seeds.*

## 5. Experiment 2: granularity, tails, and quantization grids

### 5.1 Controlled groups and the correlation formula

The synthetic experiment contains 4,800 settings: 20 generator seeds, group sizes 16/64/256, Gaussian or Student-t weights with 30/8/3 degrees of freedom, two curvature spreads, two group-scale spreads, and five bit widths. Each setting compares 128 groups with known diagonal curvature. Actual rounding costs are kept separate from high-resolution expected costs.

For the expected-cost model, the independence-based log-correlation prediction has RMSE 0.1139. Regressing observed correlation on that prediction gives slope 0.880, with generator-cluster bootstrap interval [0.863, 0.899], rather than one. Including covariance reduces the maximum discrepancy to 5.6×10⁻¹⁶. This last agreement validates an algebraic identity; it is not evidence that the high-resolution approximation predicts real rounding exactly.

The prespecified signs for dead-zone proportion, crest-factor variance ratio, and scale variance were positive, negative, and positive. A descriptive regression has leave-seed-out R²=0.738. Removing those predictors individually gives R²=0.719, 0.709, and 0.383. Adding log group size raises R² to 0.741; its standardized coefficient is −0.0130, with generator-cluster interval [−0.0170,−0.00935]. The variance ratio alone therefore does not exhaust granularity effects in this generator family. These regressions do not identify a causal mechanism in trained networks.

'''+f"![Correlation formula audit]({(OUT/'audit_correlation_formula.png').as_posix()})\n\n"+'''*Figure 2. Predictions versus observed correlations inside the high-resolution expected-cost model. The right panel verifies the covariance-corrected identity; actual deterministic rounding remains a separate test.*

### 5.2 Full curvature and matched real channels

Coordinatewise error ratios cannot determine group rankings. For H=[[1,0.9],[0.9,1]], let A=(10/11,10/9) and B=(10/11,−10/9), with nearest-integer rounding. Every coordinate has e²=0.01w². Nevertheless, pruning costs are approximately 1.93960 and 0.12142, while quantization costs are 0.001214 and 0.019396: the ordering reverses because error directions interact differently with off-diagonal curvature.

Real weight/channel/layer comparisons additionally change candidate support, so they are not by themselves causal tests of granularity. Nested coordinate groups address this confound in the CNNs. In OPT, the stronger control holds the same 16 coupled channels fixed and changes only tensor-wide versus per-output-channel quantization. The following table uses weight-only pruning and includes paired sequence-bootstrap intervals for τ-b.
''')
rows=[]
for seed in range(3):
    rr=[r for r in lm['correlations'] if r['draw']==seed and r['kind']=='channel' and r['P']=='P_weights']
    row=[seed+1]
    for mode in ['Q4_tensor','Q4_channel']:
        r=next(r for r in rr if r['Q']==mode);lo,hi=r['tau_b_ci95'];row.extend([f"{r['tau_b']:.3f} [{lo:.3f}, {hi:.3f}]",f"{r['spearman']:.3f}"])
    rows.append(row)
parts.append(table(['Calibration draw','Tensor τ-b [95% CI]','Tensor Spearman','Channel τ-b [95% CI]','Channel Spearman'],rows))
parts.append('''The distinction persists with larger calibration samples than the original four-sequence pilot. Each ranking contains three tied pairs. Zeroing producer bias as well produces the same reported rankings. This is expected for these coupled interventions: the corresponding consumer column is also zeroed, removing the producer channel’s contribution.

For the 24 MLP tensors, actual 20%-pruning versus 4-bit-quantization τ-b is only 0.087, 0.080, and 0.036 across draws. The within-channel and across-tensor results should not be conflated. Their contrast illustrates why the pruning support, quantization grid, and aggregation level must all be specified.

## 6. Experiment 3: normalization and practical transfer

### 6.1 Gauge controls and normalization

After folding batch normalization, the CNN test rescales conv2 weights and bias by α and conv3 weights by 1/α, for α∈{1/8,1,8}. FP logits and complete W4 calibration loss remain identical in the recorded checks. Independently recomputed scalar OBD scores differ by at most 1.16×10⁻⁷ in absolute value, while raw magnitude rankings change. A separate tenfold single-channel transformation, compensated in the consumer, preserves logits to 3.82×10⁻⁶ but can change shared-grid quantization behavior. Literal uncompensated outlier injection is evaluated relative to its own changed baseline.

Normalization does not have a universal directional effect. The table reports calibration τ-b for 4-bit scalar interventions, with exploratory five-seed intervals. The original model/coordinate seeds both vary here.
''')
rows=[]
for ds,ar in [('mnist','plain'),('mnist','residual'),('fashion','plain'),('fashion','residual')]:
    rows.append([ds+'/'+ar]+[ci(next(r['tau_b'] for r in d['normalization_groups'] if r['dataset']==ds and r['arch']==ar and r['mode']==mode)) for mode in ['actual','both_layer_mean_abs_normalized','both_layer_quantile_normalized']])
parts.append(table(['Setting','Raw','Layer mean-absolute normalization','Layer quantiles'],rows))
parts.append('''Normalization lowers the point estimate in some settings and raises it in others; intervals are often broad. Mean-absolute normalization uses a positive denominator for signed damages. Relative task loss divided by weight energy is recorded separately and is not labeled SQNR. H3’s invariance component is supported under its stated conditions, but its universal direction-of-correlation component is not.

### 6.2 Pruning scores transferred to bit allocation

For each CNN, all 625 assignments of {2,3,4,6,8} bits to four weight tensors are scored on calibration data: 12,500 assignments overall. Storage caps equal the actual packet sizes of uniform 3-bit or 4-bit models, including headers, FP32 scales, biases, and padding. A common cap does not require identical consumption. The joint calibration optimum is exact only within these finite spaces and need not minimize test loss.

The native curvature objective is one half of average loss-Hessian trace times squared quantization error, estimated with 64 Rademacher probes per layer. It is a HAWQ-style sensitivity objective, not the entire published HAWQ pipeline. Pruning reuse uses max(0,P20)·2⁻²ᵇ, where P20 is the measured loss from deleting the lowest-magnitude 20% of a tensor. The OBD reuse variant uses a positive clipped estimate of the diagonal and the same pruning support. These mappings are explicit heuristics.

'''+f"![Equal-budget allocation tests]({(OUT/'audit_budget_transfer.png').as_posix()})\n\n"+'''*Figure 3. Mean full-test accuracy across five model seeds per CNN setting. Lines connect categorical allocation rules for readability, not a continuous optimization path. Seed intervals and paired NLL differences are stored in the results JSON; the figure shows means only.*

For OPT, precision allocation concerns the 24 equal-size MLP matrices; other weights remain FP. Dynamic programming minimizes each additive score under average 3/4-bit caps. The following NLL ranges summarize three calibration draws, not confidence intervals; lower is better.
''')
rows=[]
for method in ['uniform','magnitude','reconstruction_OBD','HAWQ_loss_trace','isolated_Q','P20_actual']:
    row=[method]
    for cap in [3,4]:
        vals=[r['nll'] for r in lm['bit_decisions'] if r['method']==method and r['average_bit_cap']==cap]
        row.append(f'{min(vals):.4f}' if max(vals)==min(vals) else f'{min(vals):.4f}–{max(vals):.4f}')
    rows.append(row)
parts.append(table(['Allocation score','3-bit cap: test NLL','4-bit cap: test NLL'],rows))
parts.append('''The FP baseline is NLL 3.9022, PPL 49.51. Even the best listed 4-bit additive selection, NLL 7.6671, is severely degraded. These are stress tests of transfer within a poor tensor-wide quantizer family, not competitive compression results. The earlier per-output-channel MLP4 control achieved PPL 68.76 under the same test protocol, emphasizing the importance of quantizer design. Moreover, uniform 3-bit NLL is lower than uniform 4-bit NLL here: task loss need not improve monotonically across these non-nested grids.

### 6.3 Quantization scores transferred to sparsity quotas

Reverse transfer removes exactly 50% of eligible weights across all 72 attention and MLP linear matrices. Embeddings, biases, and normalization remain dense; the removal equals 33.91% of all model parameters. Every method uses the same within-matrix magnitude order. Only quotas change, chosen from 0/25/50/75/100% by minimizing Σₗsₗrₗ² under the exact removal budget. This deliberately specified quota heuristic is not a full implementation of a named pruning algorithm.
''')
rows=[]
for method in ['uniform','magnitude','reconstruction_OBD','HAWQ_loss_trace']:
    vals=[r['nll'] for r in lm['sparsity_decisions'] if r['method']==method]
    rows.append([method,f'{min(vals):.4f}' if min(vals)==max(vals) else f'{min(vals):.4f}–{max(vals):.4f}'])
parts.append(table(['Quota score','Test NLL across calibration draws'],rows))
parts.append('''Uniform quotas outperform the tested transferred scores. For quantization-derived quotas, paired NLL increases over uniform are 1.973, 2.453, and 2.167. Eight-sequence moving-block bootstrap intervals are respectively [1.928,2.024], [2.404,2.504], and [2.122,2.213], conditional on this checkpoint and these selections. This rejects usefulness of that specific transfer rule here; it does not establish that all joint optimization methods are inferior.

## 7. Additional validation and interpretation

The audit extends beyond diagonal, stationary, weight-only RTN assumptions without pretending to eliminate every limitation:

- **Objective identity:** real-activation checks give τ-b=1 between Wanda and diagonal reconstruction OBD, versus mean τ-b≈0.711 between Wanda and the sampled loss-Hessian OBD scores.
- **Full reconstruction covariance:** controlled conv2 experiments include sequential OBS-style compensation, per-output grids, activation-informed scaling, and Lloyd quantizers. A 15-level control matches symmetric 4-bit RTN’s codebook cardinality; a separate 16-level variant uses the additional available code. Metadata costs differ, so equal-byte claims are not made. Compensation lowers damped reconstruction error in 20/20 CNNs, but improves test CE in 18/20. These are single-layer tests with 512 test examples, not full GPTQ/AWQ reproductions.
- **Recovery and activations:** the earlier CNN extension includes activation quantization, calibration-range controls, bias correction, matched 200-step fine-tuning versus QAT, and a brightness-shift test. A further experiment freezes allocation/mask choices before 100-step recovery. It does not exhaustively reselect configurations after recovery.
- **Calibration variation:** the earlier CNN allocation study uses 30 subset draws at each of 64/256/1,024 examples for 20 models, totaling 1,800 subsets and 3,600 decisions. Overlapping draws are not independent model replications.
- **Storage and execution:** all 280 selected audit packets pass decoding checks with identical logits; 63 bit-packing round trips preserve earlier encodings and cover cross-byte bit widths. Separate CPU INT8 experiments on four seed-0 CNNs show slower batch-1 inference but modest batch-64 gains. They do not benchmark the mixed 2/3/4/6/8-bit configurations.

The defensible sharing rule is conditional: share an objective and curvature representation when their assumptions match, but compute the score for the actual intervention. Exact dead-zone identity, compatible proportional errors, and function-preserving transformations provide meaningful agreement conditions. Outside them, perturbation direction, quantizer-grid coupling, first-order terms, recovery, and the resource constraint can change either rankings or decisions.

## 8. Limitations and remaining work

1. **ImageNet is unrun.** The requested ResNet-18/ImageNet replication could not be executed because the dataset is unavailable locally, as confirmed by the user. Small CNNs do not substitute for it. One OPT-125M checkpoint also does not establish generality to modern multi-billion-parameter models.
2. **Finite candidate and calibration samples remain.** Eight weights per CNN layer and sixteen transformer channels provide limited ranking resolution. Conditional bootstrap intervals do not replace model, dataset, or architecture replication. The three transformer draws overlap.
3. **Curvature estimates are uncertain.** Scalar CNN derivatives are directly computed, but large trace estimates are stochastic. Transformer traces use three disjoint groups of 24 matrices to fit GPU memory; directions outside each group are zero. Cross terms cancel in expectation, adding variance. Four of 216 tensor/draw trace estimates are negative. The incomplete initial full-vector pass was superseded and is not used for selection. This implementation amendment is documented.
4. **Large actions exceed local theory.** Full tensor deletion, 2-bit rounding, and 100% layer quotas can invalidate local Taylor approximations. Actual CE is measured, but this diagnoses approximation failure rather than making the approximation valid.
5. **Transfer rules and search spaces are restricted.** The chosen bit-decay and quadratic-quota mappings are specific heuristics. Poor outcomes cannot establish universal inferiority of pruning-based allocation, HAWQ, or joint compression. Exact CNN calibration search and additive transformer dynamic programming have different optimality scopes.
6. **The statistical analysis is exploratory.** No public preregistration or comprehensive multiplicity correction is claimed. Some explanations and protocol amendments followed observed failures. Strongest general claims rest on explicit identities or exact counterexamples, while empirical claims remain tied to executed settings.

## 9. Conclusion

Pruning and quantization importance agree when their interventions align relative to the relevant objective and curvature, not simply because both compress a model. Dead-zone identity explains one exact agreement regime, while deterministic grid position rejects universal bit-width monotonicity. Group covariance and mismatched quantization grids explain why coordinatewise similarities need not survive aggregation. Normalization can correct a scale artifact or change the optimization target, and neither rank correlation nor a shared Taylor formula guarantees useful transfer under a resource budget. The current evidence supports a common action-aware framework with separate perturbation costs, followed by direct decision-level validation.

## References

1. Frantar, Singh, and Alistarh. [Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning](https://arxiv.org/abs/2208.11580).
2. Sun et al. [A Simple and Effective Pruning Approach for Large Language Models (Wanda)](https://arxiv.org/abs/2306.11695).
3. Lin et al. [AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration](https://arxiv.org/abs/2306.00978).
4. Dong et al. [HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2020/file/d77c703536718b95308130ff2e5cf9ee-Paper.pdf).
5. Frantar et al. [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323).

## Evidence and reproducibility

Tables in this report are generated from saved JSON measurements. The report does not overwrite earlier PDFs or raw results. The evidence package contains 623 indexed evidence files plus a manifest and passed ZIP integrity, count, packet-cost, and hash checks. It predates this report and therefore does not contain this Markdown file itself.
''')
parts.append('\n'.join('- '+link(label,path) for label,path in [
('Audit results, with intervals and protocol details',OUT/'plan_audit_results.json'),('Full audit code and evidence archive',OUT/'plan_audit_evidence.zip'),
('Validation results and Taylor diagnostics',A/'validation.json'),('Statistical addendum and paired test comparisons',A/'statistical_addendum.json'),
('Transformer raw results',A/'transformer_checks.json'),('Theory derivations and qualifications',A/'THEORY_CORRECTIONS.txt'),
('Earlier recovery and CNN evidence summary',ROOT/'work/revision/summary.json'),('Earlier calibration and hardware extension results',OUT/'additional_experiment_results.json'),
('Reproducibility instructions',A/'README.txt')]))
text='\n\n'.join(parts)+'\n'
dest=OUT/'pruning_quantization_research_report.md';dest.write_text(text,encoding='utf8')
assert text.count('```')%2==0 and text.count('$$')%2==0
assert all((OUT/n).exists() for n in ['audit_bit_sweep.png','audit_correlation_formula.png','audit_budget_transfer.png'])
print(json.dumps({'file':str(dest),'words':len(text.split()),'bytes':dest.stat().st_size,'figures':text.count('!['),'tables':text.count('| --- |')}))

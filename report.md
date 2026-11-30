---
title: "When Do Pruning and Quantization Importance Criteria Agree?"
subtitle: "Perturbation Geometry, Granularity, and Normalization"
lang: en
---

## Abstract {.unnumbered}

Pruning and quantization both rank model parameters by sensitivity to perturbation, yet whether a single importance score can guide both operations remains open. We address this with five exact characterizations (Propositions P1–P5) and experiments spanning 4,800 synthetic quadratics, 20 small-CNN checkpoints, 5 CIFAR-10 ResNet-18 models, and OPT-125M (132 coupled MLP channels; 24 MLP matrices for matrix-level sensitivity analysis and mixed-precision allocation; 72 attention and MLP weight matrices for reverse pruning), isolating three drivers of divergence: perturbation type, quantizer granularity, and parameter normalization.

Across bit widths, agreement tracks grid alignment and dead-zone collapse rather than precision alone. On CIFAR-10 ResNet-18, the rank correlation between pruning and rounding drops from Kendall's $\tau_b = 0.984$ at 2 bits to $\tau_b = 0.083$ at 8 bits, and 71 of 80 small-CNN layer sweeps behave nonmonotonically across precisions. Switching between per-tensor and per-output-channel quantization alters rounding sensitivity through dynamic range and outlier exposure while keeping pruning energy on the same coupled channels fixed. Under function-preserving layer rescaling, raw magnitude correlations drop to $\tau_b = 0.684$ ($\alpha = 1/8$) and $\tau_b = 0.486$ ($\alpha = 8$), while recomputed Hessian-based OBD scores, within-layer percentiles, and measured quantization loss remain exactly invariant ($\tau_b = 1.000$).

At the decision level, transferring scores between the two problems is unreliable under matched compression budgets. Using signed stage-pruning loss for mixed-precision bit allocation raises CIFAR-10 test NLL from $0.328$ to $8.824$ at 3 bits and from $0.207$ to $6.494$ at 4 bits, and degrades 5-bit OPT-125M test NLL from $3.960$ to $4.177$ (baseline: uniform allocation throughout); rank-transformed stage scores shrink the CIFAR-10 penalty to $+0.729$ at 3 bits and $-0.012$ at 4 bits relative to uniform, so the penalty depends strongly on how scores are mapped to allocations. In the reverse direction, setting per-matrix sparsity quotas over the 72 attention and MLP matrices of OPT-125M from any of six scalar scores, quantization-derived (HAWQ trace, AWQ-style) or pruning-derived (magnitude, OBD, Wanda, P20), adds $2.0$ to $5.1$ nats of test loss over uniform sparsity at 30% and 50%. Pruning and quantization importance criteria are neither formally equivalent nor stably correlated: they coincide exactly in the dead-zone regime and otherwise require intervention-specific scoring.

# 1. Introduction

Pruning and quantization both order weights, channels, or tensors by how much perturbing them increases loss. Because of this shared goal, pruning metrics are often reused for mixed-precision bit allocation, and activation- or error-weighted quantization scores are sometimes borrowed to set sparsity budgets. Yet the two families measure different quantities. Pruning scores (magnitude $|w|$, first-order Taylor saliency $|w \cdot \nabla L|$, gradient norms, and Hessian-based criteria such as Optimal Brain Damage (OBD) and Optimal Brain Surgeon (OBS) [1, 2]) estimate the cost of moving a weight to zero. Quantization sensitivity depends on the rounding error induced by a particular grid, bit width, clipping threshold, and the outlier weights that set a tensor's dynamic range. A large weight sitting on a quantization grid point is costly to prune and free to quantize; a small weight near a rounding midpoint reverses that order.

We analyze when pruning and quantization criteria agree, when they diverge, and whether ranking differences matter at matched compression budgets. Our analysis isolates three factors: **perturbation type** (zeroing versus rounding on identical coordinates across bit widths), **granularity and support alignment** (per-tensor versus per-output-channel grids on fixed coupled channels), and **normalization** (ranking stability under function-preserving layer rescaling).

We pair exact propositions and counterexamples (Section 2) with empirical sweeps across 4,800 synthetic quadratic problems, 20 trained small-CNN checkpoints [8, 9], 5 CIFAR-10 ResNet-18 models (94.6%–95.1% test accuracy; 96 scalar coordinates and 96 coupled channels per seed) [5, 10], and pretrained OPT-125M evaluated on WikiText-2 (132 coupled MLP channels; 24 MLP matrices for matrix-level sensitivity analysis and mixed-precision allocation; 72 attention and MLP weight matrices for reverse pruning) [6, 7]. Beyond rank correlations, we test both forward transfer (pruning scores driving mixed-precision bit allocation) and reverse transfer (scalar sensitivity scores driving layer-wise sparsity quotas) under exact byte and parameter budgets.

# 2. Theoretical Framework: Propositions P1–P5

Let $L(\theta)$ be the calibration loss. For a perturbation $\delta$, define signed damage as $D(\delta) = L(\theta + \delta) - L(\theta)$, allowing negative values when deleting or rounding a parameter lowers finite-sample loss. For twice-differentiable $L$,

$$D(\delta) = g^\top \delta + \tfrac{1}{2} \delta^\top H \delta + o(\|\delta\|^2).$$

Pruning and quantization share this local expansion [14] but apply different displacements: pruning sets $\delta_P = -w$ on the selected support, while quantization sets $\delta_Q = e = Q(w) - w$. OBD evaluates isolated deletions using diagonal curvature, whereas OBS adjusts the remaining weights to compensate [1, 2]; as shown in Appendix A, OBS reweights curvature via $(H^{-1})_{ii}$ without removing the dependence on the target displacement. Propositions P1, P3, and P4 analyze the stationary quadratic regime ($g = 0$) to isolate displacement geometry and curvature, while Section 4 measures the first-order term $g^\top \delta$ directly on trained networks.

**Proposition P1 (Scalar agreement depends on relative error).** At a stationary diagonal quadratic with $H_{ii} > 0$, let $P_i = H_{ii} w_i^2 / 2$ and $Q_i = H_{ii} e_i^2 / 2$. For $w_i \neq 0$, $Q_i = r_i P_i$ with $r_i = e_i^2 / w_i^2$. A common positive ratio $r_i$ preserves all rankings and ties; unequal ratios preserve the strict order of $P_i > P_j$ if and only if $r_i P_i > r_j P_j$.

A reversal occurs on $L(\theta) = \|\theta - w\|^2 / 2$ with $w = (0.9, 0.4)$ under nearest rounding on a uniform grid of step $0.3$. Pruning costs are $(0.405, 0.080)$ and rounding costs are $(0, 0.005)$: even with isotropic curvature, the more important weight to keep is less sensitive to quantization.

**Proposition P2 (Dead-zone equality is an intervention identity).** If a symmetric grid containing zero rounds every weight in the selected support to zero, pruning and rounding produce the same parameter vector and identical loss. Away from rounding ties, $|w_i| < s / 2$ suffices for step size $s$. Because this identity requires neither stationarity nor smoothness, low bit widths yield high pruning–quantization agreement as weights collapse into the dead zone. Agreement need not decay monotonically with bit width, however, since surviving weights cross moving rounding boundaries as $s$ shrinks.

**Proposition P3 (Grouped agreement depends on perturbation direction).** Under a stationary quadratic, group scores are $w^\top H w / 2$ and $e^\top H e / 2$. Proportionality holds for every positive-semidefinite $H$ if and only if $e e^\top = c w w^\top$ for some $c \ge 0$. Matching entrywise squared errors is not enough: for $w = (1, 1)$, $e = (1, -1)$, and $H = \left(\begin{smallmatrix} 1 & 1 \\ 1 & 1 \end{smallmatrix}\right)$, pruning cost is $2$ while perturbation cost is $0$. Off-diagonal curvature separates error directions even when coordinatewise magnitudes match. The example concerns a general perturbation direction: a deterministic rounding grid maps equal weights to equal values, so this $e$ is not realizable by RTN on that support.

**Proposition P4 (High-resolution agreement depends on distribution shape).** Under the high-resolution quantization noise model (zero-mean error with conditional covariance $s^2 I / 12$ at fixed curvature), expected quadratic damage is $s^2 \operatorname{tr}(H) / 24$. With diagonal nonnegative curvature and a maxabs group grid with integer codes $-K, \ldots, K$, where $K = 2^{b-1} - 1$ is the largest positive code,

$$\frac{\mathbb{E}[Q_g]}{P_g} = \frac{\kappa_g^2}{12 K^2}, \qquad \kappa_g = \frac{\max_i |w_i|}{\sqrt{\sum_i H_{ii} w_i^2 / \sum_i H_{ii}}}.$$

Group pruning energy $P_g$ omits the curvature-weighted crest factor $\kappa_g$, and deterministic rounding departs further from this expectation through clipping, correlated errors, and grid alignment. Switching from per-tensor to per-channel quantization replaces a shared scale with output-specific scales, changing quantization sensitivity on the same parameter support [3, 4].

Setting $X = \log P_g$ and $Z = \log \kappa_g$, the log expected quantization score equals $X + 2Z$ up to an additive constant at fixed bit width. Its Pearson correlation with $X$ is $(V_X + 2C) / \sqrt{V_X (V_X + 4V_Z + 4C)}$, where $C = \operatorname{Cov}(X, Z)$. Both the sign and strength of correlation depend directly on how scale energy covaries with the crest factor, so two criteria with moderate global correlation can still disagree sharply near a specific allocation cutoff.

**Proposition P5 (Invariance requires transforming both coordinates and actions).** Under an invertible positive diagonal reparameterization $\theta' = A \theta$ preserving the model function, gradients and curvature transform as $g' = A^{-\top} g$ and $H' = A^{-\top} H A^{-1}$, while a matched perturbation transforms as $\delta' = A \delta$. Both Taylor terms remain invariant, whereas raw parameter magnitudes shift. Quantizers remain invariant only if their grids scale compatibly with $A$. Inside a ReLU block, scaling producer weights and bias by $\alpha > 0$ while dividing consumer weights by $\alpha$ leaves the block function unchanged, whereas rescaling across a residual junction does not. Full proofs and the compensated OBS derivation appear in Appendix A.

# 3. Experimental Protocol

Every comparison fixes the parameter support, calibration objective, and quantizer definition. Because quantized scores produce frequent ties, we report Kendall's $\tau_b$ as the primary rank correlation alongside Spearman's $\rho$ and Top-20% Jaccard overlap, then test whether ranking discrepancies alter held-out NLL under matched compression budgets. Four hypotheses guide the experiments, each paired with the test that could falsify it.

| Hypothesis | Falsification test | Outcome |
| :--- | :--- | :--- |
| H1: Pruning and rounding share a universal ordering | Fixed-grid exact quadratic reversal | Rejected by P1 counterexample |
| H2: Finer grids universally increase pruning–quantization agreement | Same coupled support, per-tensor vs. per-channel grid toggle, paired seed comparisons | Rejected: all 5 point shifts are negative; 2 paired CIs exclude zero |
| H3: Raw magnitude is functionally invariant | Function-preserving internal rescaling after BN folding | Rejected: magnitude $\tau_b$ falls to 0.684 and 0.486, while recomputed OBD and within-layer percentiles stay at 1.000 |
| H4: High rank similarity guarantees successful transfer | Equal-budget held-out NLL comparisons | Not supported; native and transferred decisions diverge under budget constraints |

The small-CNN suite trains 20 checkpoints across MNIST and Fashion-MNIST [8, 9] (plain and residual architectures, 5 seeds each). The CIFAR-10 suite trains 5 ResNet-18 models with a $3 \times 3$ stride-1 stem, standard crop/flip augmentation, and cosine learning-rate decay, selecting checkpoints on 744 validation images. Candidate supports are fixed across seeds and drawn uniformly at random within each layer or block: 12 scalar coordinates in each of 8 representative convolutions (96 scalars) and 12 internal channels in each of 8 residual blocks (96 channels). High-bit scalar perturbations (6 and 8 bits) are evaluated in CPU float64 over 256 calibration images to limit float32 rounding error and precision loss in loss differences; lower-bit, coupled-channel, and derivative evaluations run in GPU float32 with TF32 disabled.

On OPT-125M (evaluated on WikiText-2 [7]), we compare six post-training criterion families against measured pruning and quantization loss: weight magnitude ($|w|$), diagonal linear-reconstruction OBD, HAWQ loss trace [13], Wanda ($|w| \cdot \|x\|_2$) [11], an AWQ-style activation-weighted sensitivity score (using AWQ's activation weighting without its grid-search scaling) [12], and signed 20%-pruning loss (P20 actual, zeroing the lowest-magnitude 20% of weights in the support). Per weight, Wanda's score is the square root of the diagonal linear-reconstruction OBD score ($\propto w^2 \|x\|_2^2$), so the two rank weights identically under the same normalization but differ numerically, and once aggregated into matrix scores their rankings need not agree; loss-Hessian OBD instead targets end-to-end task loss. Magnitude, OBD, Wanda, and P20 actual originate in pruning; HAWQ trace and the AWQ-style score originate in quantization. The CIFAR-10 analyses compare measured pruning and quantization losses directly, and its allocation experiments use magnitude, reconstruction OBD, and P20 variants (Section 7); HAWQ trace, Wanda, and the AWQ-style score are evaluated on OPT-125M only. Uncertainty intervals use hierarchical model-and-item bootstrapping on CIFAR-10 (3,000 replicates) and item or moving-block bootstrapping across 3 calibration draws on OPT-125M; full inference procedures and multiplicity adjustments are detailed in Appendix A.

# 4. Factor 1: Perturbation Type

Across the 4,800 synthetic quadratic settings (128 groups each), a leave-seed-out regression based on Proposition P4 explains $R^2 = 0.738$ of the variance in observed pruning–quantization rank agreement. Removing scale variance drops $R^2$ to $0.383$, while removing the curvature-weighted crest factor drops it to $0.709$.

On trained small CNNs, 71 of 80 layer sweeps follow nonmonotone rank-agreement trajectories across bit widths, even on fixed coordinates in float64. Moving to higher precision changes where individual weights land relative to grid midpoints, so rounding rankings do not converge smoothly toward pruning rankings.

Taylor accuracy also depends strongly on perturbation size. In the 8-bit small-CNN sweep, the first-order rounding term $g^\top \delta_Q$, with $\delta_Q = Q(w) - w$, accounts for a median $99.8\%$ of $|g^\top \delta_Q| + |\tfrac{1}{2} \delta_Q^\top H \delta_Q|$. Pruning's first-order term is $-g^\top w$ (displacement $-w$), a different quantity from $g^\top \delta_Q$, so this shows that first-order terms dominate small rounding perturbations, not that the pruning score $|w \cdot \nabla L|$ predicts rounding damage. Including the second-order Hessian term lowers mean approximation error at 8 bits, but raises it under full deletion and 2-bit rounding, where large displacements leave the quadratic neighborhood.

![Figure 1. Rank agreement across bit widths. Left: CIFAR-10 ResNet-18, measured pruning loss versus measured rounding loss (hierarchical bootstrap across 5 seeds and nested items). Right: OPT-125M, six proxy criteria versus measured matrix rounding loss (item bootstrap across 24 MLP matrices).](figures/fig1_bit_sweep.png)

On CIFAR-10 ResNet-18 (Figure 1, left), mean agreement between measured pruning loss and measured rounding loss drops from $\tau_b = 0.984$ (95% CI $[0.951, 1.000]$) at 2 bits (where most coordinates collapse into the dead zone) to $\tau_b = 0.083$ (95% CI $[-0.009, 0.173]$) at 8 bits. Across seeds, variation at 8 bits ($0.0021$) sits below the item-sampling expectation ($0.0096$; Appendix A.1), so the drop is not attributable to any single seed.

The right panel differs in what it correlates: on OPT-125M (Figure 1, right), the six proxy criteria are compared with measured matrix rounding sensitivity, and the rank correlations are weak outside the 2–3 bit regime: across all 30 criterion-by-bit-width Kendall tests, only four survive 5% Benjamini–Hochberg FDR control (reconstruction OBD, Wanda, and AWQ-style at 2 bits, plus HAWQ loss trace at 3 bits). Once weights leave the dead zone, neither pruning proxies nor standard trace/activation predictors reliably order matrices by rounding damage.

# 5. Factor 2: Granularity and Support Alignment

Evaluating quantizer granularity requires holding the physical parameter support constant. Channel pruning deletes coupled weights across a producer output and its consumer input, while per-output-channel quantization assigns separate scales per output filter or row. We therefore define each candidate channel as an internal producer output paired with its consumer input column, applying pruning and quantization to the exact same weights while computing quantizer scales from the unchanged full tensors or output groups.

In CIFAR-10 ResNet-18, candidates are `conv1` output filters paired with their `conv2` input columns inside residual blocks, leaving shortcuts and folded biases untouched. In OPT-125M, candidates are internal `fc1`–activation–`fc2` channels across all 12 MLP blocks (11 channels per block, drawn uniformly at random; 132 total).

On CIFAR-10, switching from per-tensor to per-output-channel quantization lowers mean pruning–quantization correlation from $\tau_b = 0.155$ to $\tau_b = -0.056$. Per-tensor correlations across seeds 0–4 are $0.126, 0.052, 0.167, 0.236,$ and $0.194$, dropping to $-0.050, 0.005, -0.201, -0.061,$ and $0.026$ under per-channel grids. All five paired shifts are negative, with two 95% within-block bootstrap intervals excluding zero (Figure 2). Pooling across seeds, the mean paired shift is $-0.211$ (95% CI $[-0.355, -0.062]$), from a post-processing step on the saved 96-channel data: 3,000 paired bootstrap replicates that resample models, redraw items within blocks, and share indices across the two quantizers.

![Figure 2. Per-tensor versus per-output-channel rank agreement on identical CIFAR-10 channel supports (left) and paired channel-minus-tensor shifts with 3,000 within-block bootstrap replicates per seed (right).](figures/fig2_granularity_paired.png)

Proposition P4 accounts for this drop. Under a single tensor scale, one outlier inflates the step size across ordinary channels; per-channel scaling ties rounding error to each channel's own dynamic range, altering quantization rankings while leaving pruning energy on those coupled channels unchanged. Finer quantization grids can lower total rounding error while reducing agreement with pruning.

On the 132 OPT-125M coupled channels (Table 1), six of seven criteria shift negatively when moving from per-tensor to per-channel grids, but only full-channel pruning ($-0.3703$) has an interval that excludes zero. Signed 20%-pruning loss (P20 actual) moves in the opposite direction ($+0.1752$), also with an interval that excludes zero.

**Table 1.** OPT-125M 132-channel pruning–quantization rank correlation under per-tensor and per-channel grids.

| OPT criterion | Tensor $\tau_b$ | Channel $\tau_b$ | Paired shift [95% CI] |
| :--- | :---: | :---: | :---: |
| Magnitude | 0.0254 | -0.0077 | -0.0331 [-0.1844, 0.1225] |
| Recon. OBD | 0.0595 | -0.0029 | -0.0624 [-0.2183, 0.0946] |
| HAWQ trace | 0.0073 | -0.0115 | -0.0187 [-0.1379, 0.1023] |
| P20 actual | 0.0655 | 0.2408 | 0.1752 [0.0123, 0.3415] |
| Wanda | 0.0795 | 0.0283 | -0.0512 [-0.2147, 0.1019] |
| AWQ-style | 0.0579 | -0.0072 | -0.0651 [-0.2302, 0.0875] |
| Full-channel prune | 0.3700 | -0.0003 | -0.3703 [-0.5411, -0.2056] |

# 6. Factor 3: Normalization and Reparameterization

Raw parameter magnitude is coordinate-dependent. In any positively homogeneous producer–consumer pair, multiplying producer weights and biases by $\alpha > 0$ and dividing consumer weights by $\alpha$ leaves the network output unchanged.

On CIFAR-10 ResNet-18, we fold BatchNorm into the preceding convolutions (including biases) and rescale internal `conv1`–ReLU–`conv2` pairs by $\alpha \in \{1/8, 1, 8\}$ while keeping residual shortcuts fixed. Across all five seeds, rescaled checkpoints reproduce the $\alpha = 1$ logits exactly in float64 (maximum discrepancy $0$, tolerance $10^{-5}$), since powers of two are exact in binary floating point; BN folding itself matches the unfolded network to within $10^{-14}$ (Appendix A.1).

Against the $\alpha = 1$ baseline, mean raw-magnitude correlation drops to $\tau_b = 0.684$ at $\alpha = 1/8$ and $\tau_b = 0.486$ at $\alpha = 8$ (Figure 3). Recomputed OBD scores, within-layer percentiles, and measured quantization loss remain exactly rank-invariant ($\tau_b = 1.000$ across all seeds, bit widths, and scales). This holds because the rescaling is applied to whole layers, so each layer's quantizer step scales with $\alpha$ (or $1/\alpha$) and the grid compatibility required by P5 is satisfied. Channel-wise rescalings under per-tensor quantization, as in AWQ-style scaling [12], do not in general satisfy that condition, so the invariance of measured quantization loss is not guaranteed there.

![Figure 3. Rank stability under function-preserving rescaling relative to $\alpha = 1$. Recomputed OBD and within-layer percentiles coincide at $\tau_b = 1.000$.](figures/fig3_normalization_rescaling.png)

By Proposition P5, gradients and curvature scale inversely with parameter coordinates under $\theta' = A \theta$, cancelling the transformed perturbation $A \delta$, whereas raw magnitude has no compensating factor. Within-layer percentiles also resist rescaling, but they erase inter-layer cost differences: two weights at the 90th percentile of different layers rarely incur equal loss increases, which distorts cross-layer bit or sparsity budgets. Normalized reconstruction ratios have a related problem: dividing group deletion damage by deleted parameter energy sets every nonzero group's relative error to $1$, so the score is invariant but no longer ranks anything.

# 7. Decision-Level Transfer: Bit Allocation and Reverse Pruning

To test whether ranking discrepancies degrade actual compressed models, we evaluate equal-budget mixed-precision bit allocation on CIFAR-10 ResNet-18 and OPT-125M, plus reverse sparsity allocation on OPT-125M. All decisions rely strictly on calibration data; per-seed bit vectors, byte totals, and full confidence intervals are reported in Appendices A.2 and A.3.

The allocation rules are defined by their objectives. *Native joint* (CIFAR-10) minimizes the measured joint calibration loss of the complete assignment. *Additive Q* (CIFAR-10), *Native Q* (OPT-125M), and *Isolated Q* (small CNNs) minimize the sum of isolated per-stage or per-matrix calibration-loss increments from quantization; they are signed and additive, not jointly optimal. Transferred scalar rules minimize $\sum_g \max(0, s_g)\, 2^{-2 b_g}$ over bit widths $b_g$, where $s_g$ is the stage or matrix score (for P20 absolute, $s_g = |\Delta \mathrm{CE}_g|$; for P20 rank, the ascending rank 1–4). On OPT-125M the HAWQ rule instead uses $\tfrac{1}{2} \max(0, \bar h_\ell)\, \|Q_b(W_\ell) - W_\ell\|_F^2$, where $\bar h_\ell$ is the mean diagonal of the loss Hessian. In the reverse direction, scalar rules minimize $\sum_\ell \max(0, s_\ell)\, p_\ell^2$ over per-matrix sparsities $p_\ell$ subject to the global removed-weight count, whereas Native prune minimizes the squared magnitude of the removed weights, $D_\ell(p) = \sum_{j \le \lfloor p n_\ell \rfloor} w_{\ell,(j)}^2$ with weights sorted by $|w|$, and evaluates no calibration loss.

On CIFAR-10, grouping the 20 convolutional layers into 4 residual stages yields $5^4 = 625$ candidate bit assignments per model, with storage accounting for payloads, quantizer scales, biases, classifier weights, and assignment metadata. We compare a native joint calibration rule (minimizing joint calibration loss under the byte cap) against uniform quantization and transferred rules derived from stage pruning scores, tracking held-out test NLL, $\Delta$ versus uniform, and common-cap regret relative to the native joint rule.

![Figure 4. Held-out test NLL relative to uniform allocation (positive values indicate worse performance). CIFAR-10 intervals resample 5 model clusters; OPT-125M intervals use 3,000 paired block-bootstrap replicates of length 8.](figures/fig4_decision_regret.png)

Transferring signed stage-pruning loss (P20 actual) fails under both CIFAR-10 budgets, raising test NLL from $0.328$ to $8.824$ at 3 bits and from $0.207$ to $6.494$ at 4 bits relative to uniform allocation (Table 2). Nine of the 20 seed-stage calibration scores are negative (as are 6 of 20 on validation), so clipping negative scores to zero flattens the distinctions needed to allocate bits across stages. The signal is also weak: 19 of the 20 calibration intervals for stage-level P20 loss include zero, and 9 of the 20 scores change sign between calibration and validation (Appendix A.2), so these scores are noisy estimates of 20% pruning damage. The clipped scores also leave bytes unused (for example, seed 4 selects 2/8/2/2 and spends 3,241,948 of 5,638,540 bytes at the 4-bit cap; Appendix A.2), so these figures reflect the score-to-allocation mapping as well as ranking disagreement. Exact-storage regret ($+6.524$ and $+4.264$) shows the penalty remains large at equal bytes. Using absolute loss magnitudes (P20 absolute) or ascending stage ranks (P20 rank) avoids that collapse, though P20 absolute still trails uniform by $+2.772$ nats at 3 bits. At 4 bits, P20 rank ($0.195$) and reconstruction OBD ($0.191$; Appendix A.2) slightly edge out native joint calibration ($0.201$), so the calibration optimum does not always carry over to test NLL.

On OPT-125M, mixed-precision allocation solves an exact dynamic program (DP) over 24 equal-size MLP matrices. At 3, 4, and 5 bits, magnitude transfer selects the same uniform bit vectors as the uniform baseline (test NLL $7.358$, $4.230$, and $3.960$), showing how tight discrete budgets can mask underlying ranking differences. At 4 bits, uniform quantization also beats Native Q ($4.230$ vs. $4.405$), and P20 actual degrades sharply to $6.327$. The quantization-derived AWQ-style score does worse than P20 actual at both budgets ($8.800$ vs. $8.195$ at 3 bits; $7.463$ vs. $6.327$ at 4 bits; Appendix A.3), so the failure is not specific to scores borrowed from pruning. At 5 bits, uniform quantization reaches perplexity $52.46$ (NLL $3.960$, well below the $1.3\times$ floating-point threshold of $64.36$ from FP perplexity $49.51$); Native Q improves to $3.940$ ($\Delta = -0.020$), while P20 actual worsens to $4.177$ ($\Delta = +0.217$).

**Table 2.** Mixed-precision bit allocation under matched byte budgets on CIFAR-10 ResNet-18 (3- and 4-bit caps) and OPT-125M (4- and 5-bit caps).

| Model (caps) | Rule | Lower cap: NLL; $\Delta$ vs. uniform; common-cap regret | Higher cap: NLL; $\Delta$ vs. uniform; common-cap regret |
| :--- | :--- | :--- | :--- |
| CIFAR (3, 4) | Uniform | 0.328; 0.000; 0.000 | 0.207; 0.000; +0.006 |
| CIFAR (3, 4) | Native joint | 0.328; 0.000; 0.000 | 0.201; -0.006; 0.000 |
| CIFAR (3, 4) | P20 actual | 8.824; +8.496; +8.496 | 6.494; +6.286; +6.292 |
| CIFAR (3, 4) | P20 absolute | 3.100; +2.772; +2.772 | 0.210; +0.003; +0.009 |
| CIFAR (3, 4) | P20 rank | 1.057; +0.729; +0.729 | 0.195; -0.012; -0.006 |
| OPT (4, 5) | Uniform | 4.230; 0.000; -0.175 | 3.960; 0.000; +0.020 |
| OPT (4, 5) | Native Q | 4.405; +0.175; 0.000 | 3.940; -0.020; 0.000 |
| OPT (4, 5) | P20 actual | 6.327; +2.097; +1.922 | 4.177; +0.217; +0.237 |

In the reverse direction, we allocate per-matrix sparsity quotas over the 72 attention and MLP weight matrices of OPT-125M at 30% and 50% sparsity while keeping within-matrix magnitude pruning order fixed (quarter-step quotas at 50%, which meet the removed-weight count exactly, and tenth-step quotas at 30% with largest-remainder rounding). Uniform sparsity slightly outperforms Native prune ($4.082$ vs. $4.104$ at 30%; $5.086$ vs. $5.524$ at 50%). The transfer failure is far larger and does not split by the family a score comes from: all six scalar scores lose $2.0$ to $5.1$ nats to uniform sparsity (Table 3). HAWQ trace, a quantization-derived score, is the least damaging ($+2.036$ and $+2.138$), whereas reconstruction OBD, a pruning criterion, is among the worst ($+4.897$ and $+4.956$). Wanda is itself a pruning method [11], so its failure here is not evidence about quantization-derived scores. More generally, Table 3 shows that these scalar scores fail inside the quota allocation whichever family they come from, whereas Native prune does not. The plans also differ structurally: at 50% sparsity the scalar rules fully remove 9 to 30 of the 72 attention and MLP matrices, while Native prune and uniform remove none (Appendix A.3). This difference may contribute to the loss gap and is not isolated here, so Table 3 does not show that quantization-derived scores fail specifically.

**Table 3.** Reverse pruning on OPT-125M: held-out test NLL under matched 30% and 50% sparsity budgets over the 72 attention and MLP matrices.

| Quota rule | 30% NLL | 30% $\Delta$ vs. uniform | 50% NLL | 50% $\Delta$ vs. uniform |
| :--- | :---: | :---: | :---: | :---: |
| Uniform | 4.082 | 0.000 | 5.086 | 0.000 |
| Native prune | 4.104 | +0.022 | 5.524 | +0.439 |
| Magnitude | 7.956 | +3.874 | 8.252 | +3.166 |
| Recon. OBD | 8.979 | +4.897 | 10.041 | +4.956 |
| HAWQ trace | 6.119 | +2.036 | 7.224 | +2.138 |
| P20 actual | 7.358 | +3.276 | 7.688 | +2.602 |
| Wanda | 9.209 | +5.127 | 8.611 | +3.525 |
| AWQ-style | 9.000 | +4.918 | 9.214 | +4.128 |

# 8. Discussion and Practical Implications

The counterexamples in Propositions P1 and P3 rule out formal equivalence between pruning and quantization importance criteria, and the sweeps show that their correlation is not stable across bit widths, quantizer granularities, or the models tested. Agreement is exact in the dead-zone regime (P2) and holds when the relative rounding error is constant across the compared weights (P1); elsewhere, the two rankings separate along displacement geometry, quantizer partitioning, and coordinate scaling.

For joint compression frameworks, this means pruning and quantization can share curvature estimators and local loss expansions, but cannot share a single scalar importance score. Mixed-precision allocation must score the actual rounding displacement $\delta_Q = Q(w) - w$ under the deployed quantizer partition rather than recycling zeroing energy. Cross-layer allocation also requires scores that are invariant to function-preserving rescaling, keep inter-layer loss scale, and keep sign information so that negative finite-sample pruning losses are not clipped to zero. Global rank correlation is a weak proxy for compression quality because allocation hinges on parameters near the budget boundary; any transferred score should be checked directly on held-out loss against uniform and native baselines under matched storage budgets.

# 9. Limitations

First, CIFAR-10 ResNet-18 serves as an architectural proxy for larger vision benchmarks because ImageNet models were not evaluated locally. Five independently trained seeds (96 sampled items per family) give limited power for seed-level variance, and the 744-image split used for checkpoint selection is a diagnostic check, not an independent holdout set.

Second, the OPT-125M experiments evaluate a single pretrained checkpoint. Item-bootstrap and permutation intervals therefore cover variation across sampled matrices or channels within that checkpoint; variation across independently trained language models is not measured. Within the 30-test OPT matrix family, only 4 comparisons survive 5% BH correction.

Third, decision-level comparisons rely on simulated quantized weights and analytical byte budgets rather than measured hardware latency. Candidate bit-width sets (OPT 4-bit versus 5-bit) and sparsity quota grids (tenth-step at 30% versus quarter-step at 50%) also differ across regimes, preventing direct single-factor comparisons across budgets. In reverse pruning, largest-remainder rounding enforces identical global removed-weight counts after DP selection on nominal quotas, and calibration-optimal allocations optimize in-sample loss, so they can be beaten on held-out data.

Finally, the theory rests on standard assumptions: second-order Taylor expansions degrade under large perturbations, high-resolution quantization noise models assume conditional error uniformity, and layer-wise reconstruction objectives differ from end-to-end task loss. The experiments also test individual sensitivity predictors on controlled supports rather than full pipelines such as GPTQ or AWQ scale search.

# References

1. Yann LeCun, John S. Denker, and Sara A. Solla. Optimal Brain Damage. Advances in Neural Information Processing Systems 2, pp. 598–605, 1990.
2. Babak Hassibi and David G. Stork. Second Order Derivatives for Network Pruning: Optimal Brain Surgeon. Advances in Neural Information Processing Systems 5, pp. 164–171, 1993.
3. Markus Nagel, Rana Ali Amjad, Mart van Baalen, Christos Louizos, and Tijmen Blankevoort. Up or Down? Adaptive Rounding for Post-Training Quantization. Proceedings of ICML, PMLR 119, pp. 7197–7206, 2020.
4. Raghuraman Krishnamoorthi. Quantizing Deep Convolutional Networks for Efficient Inference: A Whitepaper. arXiv:1806.08342, 2018.
5. Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. Deep Residual Learning for Image Recognition. CVPR, pp. 770–778, 2016. DOI: 10.1109/CVPR.2016.90.
6. Susan Zhang et al. OPT: Open Pre-trained Transformer Language Models. arXiv:2205.01068, 2022.
7. Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer Sentinel Mixture Models. ICLR, 2017; arXiv:1609.07843.
8. Yann LeCun, Léon Bottou, Yoshua Bengio, and Patrick Haffner. Gradient-Based Learning Applied to Document Recognition. Proceedings of the IEEE 86(11), pp. 2278–2324, 1998. DOI: 10.1109/5.726791.
9. Han Xiao, Kashif Rasul, and Roland Vollgraf. Fashion-MNIST: A Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747, 2017.
10. Alex Krizhevsky. Learning Multiple Layers of Features from Tiny Images. Technical Report, University of Toronto, 2009.
11. Mingjie Sun, Zhuang Liu, Anna Bair, and J. Zico Kolter. A Simple and Effective Pruning Approach for Large Language Models. ICLR, 2024; arXiv:2306.11695.
12. Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration. Proceedings of Machine Learning and Systems 6, 2024; arXiv:2306.00978.
13. Zhen Dong, Zhewei Yao, Daiyaan Arfeen, Amir Gholami, Michael W. Mahoney, and Kurt Keutzer. HAWQ-V2: Hessian Aware trace-Weighted Quantization of Neural Networks. Advances in Neural Information Processing Systems 33, 2020; arXiv:1911.03852.
14. Elias Frantar, Sidak Pal Singh, and Dan Alistarh. Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning. NeurIPS 35, 2022; arXiv:2208.11580.

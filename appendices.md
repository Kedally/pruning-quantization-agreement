# Appendix A. Proofs and Extended Controls

## Proofs of Propositions P1–P5

**Proposition P1.** For an exact stationary diagonal quadratic, $L(w + \delta) - L(w) = \tfrac{1}{2} \sum_i H_{ii} \delta_i^2$. Single-coordinate pruning sets $\delta_i = -w_i$, giving $P_i = H_{ii} w_i^2 / 2$, whereas rounding sets $\delta_i = e_i$, giving $Q_i = H_{ii} e_i^2 / 2$. Whenever $w_i \neq 0$, $Q_i = r_i P_i$ with $r_i = e_i^2 / w_i^2$. Multiplying by a common positive constant $r > 0$ preserves all strict inequalities and ties; a zero ratio collapses all quantization scores to ties, and zero weights ($w_i = 0$) have $P_i = 0$ and are evaluated directly. For positive scores $P_i > P_j$, strict order is preserved if and only if $r_i P_i > r_j P_j$ (equivalently $r_i / r_j > P_j / P_i$ when $r_j > 0$). In the Section 2 counterexample, $w = (0.9, 0.4)$ on a grid of step $0.3$ gives $e = (0, -0.1)$ and an exact ranking inversion.

**Proposition P2.** Let $S$ be the selected parameter support. If $Q(w_i) = 0$ for every $i \in S$, both pruning and rounding zero out all coordinates in $S$ and leave coordinates outside $S$ unchanged. Because the resulting parameter vectors are identical, any deterministic loss evaluation on the same examples produces identical loss without requiring smoothness or stationarity. Away from midpoint ties, $|w_i| < s / 2$ guarantees $Q(w_i) = 0$.

**Proposition P3.** Let $M = e e^\top - c w w^\top$. Requiring $e^\top H e = c w^\top H w$ for every positive-semidefinite $H$ is equivalent to $\operatorname{tr}(H M) = 0$ for all $H \succeq 0$. Sufficiency ($M = 0 \implies \operatorname{tr}(H M) = 0$) is immediate. For necessity, testing rank-one matrices $H = v v^\top$ gives $v^\top M v = 0$ for all $v$. Evaluating $v = e_i$ forces all diagonal entries of $M$ to zero, and evaluating $v = e_i + e_j$ forces all off-diagonal entries to zero, so $M = 0$. For $w \neq 0$ and $c > 0$, this requires $e = \pm \sqrt{c}\, w$.

**Proposition P4.** Conditioning on fixed group weights, gradient, and Hessian, the high-resolution error law $\mathbb{E}[e] = 0$ and $\mathbb{E}[e e^\top] = s^2 I / 12$ cancels the linear term and yields

$$\mathbb{E}\!\left[\tfrac{1}{2} e^\top H e\right] = \tfrac{1}{2} \operatorname{tr}\!\left(H \mathbb{E}[e e^\top]\right) = \frac{s^2}{24} \operatorname{tr}(H).$$

For diagonal nonnegative curvature with positive trace and positive pruning energy, substituting the maxabs step $s = \max_i |w_i| / K$ gives

$$\frac{\mathbb{E}[Q_g]}{P_g} = \frac{\max_i |w_i|^2 \sum_i H_{ii}}{12 K^2 \sum_i H_{ii} w_i^2} = \frac{\kappa_g^2}{12 K^2}.$$

Writing $X = \log P_g$, $Z = \log \kappa_g$, and $Y = \log \mathbb{E}[Q_g] = X + 2Z + \text{const.}$, expanding $\operatorname{Cov}(X, Y) = V_X + 2C$ and $\operatorname{Var}(Y) = V_X + 4V_Z + 4C$ (with $C = \operatorname{Cov}(X, Z)$) gives $\operatorname{Corr}(X, Y) = (V_X + 2C) / \sqrt{V_X (V_X + 4V_Z + 4C)}$, which requires $V_X > 0$ and $V_X + 4V_Z + 4C > 0$.

**Proposition P5.** For $L'(\theta') = L(A^{-1} \theta')$ with invertible linear map $A$, the chain rule gives $g' = A^{-\top} g$ and $H' = A^{-\top} H A^{-1}$. Contracting with a compatibly transformed perturbation $\delta' = A \delta$ yields $g'^\top \delta' = g^\top \delta$ and $\delta'^\top H' \delta' = \delta^\top H \delta$. Inside a BatchNorm-folded ReLU block, positive homogeneity preserves $W_2 \operatorname{ReLU}(W_1 x + b_1) + b_2$ under $(W_1, b_1, W_2) \mapsto (\alpha W_1, \alpha b_1, W_2 / \alpha)$ for any $\alpha > 0$. Common positive scaling within a layer preserves within-layer percentiles, while quantizer invariance additionally requires $Q'(A\theta) = A Q(\theta)$ on the matched support.

**Compensated extension (OBS).** For positive-definite $H$, minimizing $\tfrac{1}{2} \delta^\top H \delta$ subject to $\delta_i = d$ via the Lagrangian $\mathcal{L}(\delta, \lambda) = \tfrac{1}{2} \delta^\top H \delta - \lambda (e_i^\top \delta - d)$ yields $H \delta = \lambda e_i$, $\lambda = d / (H^{-1})_{ii}$, $\delta = d H^{-1} e_i / (H^{-1})_{ii}$, and optimal cost $d^2 / [2 (H^{-1})_{ii}]$. More generally, for independent linear constraints $C \delta = d$, the optimum is $\delta = H^{-1} C^\top (C H^{-1} C^\top)^{-1} d$ with cost $\tfrac{1}{2} d^\top (C H^{-1} C^\top)^{-1} d$. Because pruning and rounding still impose different target displacements $d$, compensation alters the curvature weighting without removing perturbation dependence.

## A.1 CIFAR-10 ResNet-18 Baselines and Item Inference

| Seed | FP accuracy (%) | Scalar items | Coupled channels | Fold logit error |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 95.13 | 96 | 96 | 7.99e-15 |
| 1 | 94.56 | 96 | 96 | 9.77e-15 |
| 2 | 95.04 | 96 | 96 | 7.11e-15 |
| 3 | 94.88 | 96 | 96 | 8.88e-15 |
| 4 | 94.97 | 96 | 96 | 6.22e-15 |

Hierarchical intervals use 3,000 model-cluster and nested-item bootstrap replicates. The 7-comparison BH correction applies to the seed-heterogeneity tests below.

| Comparison | Mean $\tau_b$ [95% CI] | Observed seed var. | Sampling-null var. | $p$ | BH $q$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Scalar (2-bit) | 0.984 [0.951, 1.000] | 0.0005 | 0.0005 | 0.285 | 0.621 |
| Scalar (3-bit) | 0.820 [0.720, 0.907] | 0.0086 | 0.0047 | 0.119 | 0.621 |
| Scalar (4-bit) | 0.308 [0.197, 0.416] | 0.0058 | 0.0109 | 0.711 | 0.830 |
| Scalar (6-bit) | 0.005 [-0.113, 0.124] | 0.0108 | 0.0095 | 0.343 | 0.621 |
| Scalar (8-bit) | 0.083 [-0.009, 0.173] | 0.0021 | 0.0096 | 0.921 | 0.921 |
| Coupled (per-tensor) | 0.155 [0.065, 0.240] | 0.0049 | 0.0066 | 0.542 | 0.759 |
| Coupled (per-channel) | -0.056 [-0.160, 0.046] | 0.0079 | 0.0073 | 0.355 | 0.621 |

| Seed | Channel minus tensor $\tau_b$ [95% CI] | Spearman shift [95% CI] | Jaccard shift [95% CI] |
| :---: | :---: | :---: | :---: |
| 0 | -0.175 [-0.385, 0.047] | -0.227 [-0.514, 0.084] | -0.074 [-0.268, 0.114] |
| 1 | -0.047 [-0.304, 0.224] | -0.077 [-0.425, 0.296] | 0.074 [-0.139, 0.268] |
| 2 | -0.368 [-0.587, -0.152] | -0.489 [-0.792, -0.185] | -0.190 [-0.339, 0.000] |
| 3 | -0.297 [-0.550, -0.024] | -0.394 [-0.736, -0.011] | -0.157 [-0.362, 0.074] |
| 4 | -0.168 [-0.414, 0.093] | -0.189 [-0.528, 0.161] | -0.074 [-0.327, 0.078] |

## A.2 CIFAR-10 Bit Allocation and P20 Controls

Test NLL averages 5 independently trained seeds, with 95% CIs computed from 3,000 bootstrap replicates over model-level paired differences. Common-cap regret subtracts the native joint calibration rule; exact-storage regret subtracts the native rule at identical byte usage. Each byte total admits only 1 to 3 exact-cost candidates, so exact-storage regret can be 0.000 while common-cap regret is large (reconstruction OBD at the 3-bit cap: $+1.445$ versus $0.000$); the two should be read together.

| Cap | Rule | Test NLL | $\Delta$ vs. uniform [95% CI] | Common-cap regret [95% CI] | Exact-storage regret [95% CI] |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 3 | Native joint | 0.328 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 3 | Additive Q | 0.328 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 3 | Magnitude | 0.328 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 3 | Recon. OBD | 1.773 | 1.445 [1.163, 1.726] | 1.445 [1.163, 1.726] | 0.000 [0.000, 0.000] |
| 3 | P20 actual | 8.824 | 8.496 [2.810, 14.764] | 8.496 [2.810, 14.764] | 6.524 [1.185, 12.399] |
| 3 | P20 absolute | 3.100 | 2.772 [0.941, 5.337] | 2.772 [0.941, 5.337] | 1.527 [0.000, 3.896] |
| 3 | P20 rank | 1.057 | 0.729 [0.200, 1.257] | 0.729 [0.200, 1.257] | 0.000 [0.000, 0.000] |
| 3 | Uniform | 0.328 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 4 | Native joint | 0.201 | -0.006 [-0.013, 0.003] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| 4 | Additive Q | 0.204 | -0.003 [-0.012, 0.006] | 0.003 [0.000, 0.008] | 0.000 [0.000, 0.000] |
| 4 | Magnitude | 0.207 | 0.000 [0.000, 0.000] | 0.006 [-0.003, 0.013] | 0.004 [0.000, 0.008] |
| 4 | Recon. OBD | 0.191 | -0.016 [-0.020, -0.010] | -0.010 [-0.015, -0.005] | -0.010 [-0.021, 0.000] |
| 4 | P20 actual | 6.494 | 6.286 [1.047, 12.543] | 6.292 [1.056, 12.543] | 4.264 [0.324, 8.212] |
| 4 | P20 absolute | 0.210 | 0.003 [-0.003, 0.008] | 0.009 [-0.004, 0.020] | 0.008 [0.003, 0.012] |
| 4 | P20 rank | 0.195 | -0.012 [-0.020, -0.003] | -0.006 [-0.014, 0.003] | -0.010 [-0.021, 0.000] |
| 4 | Uniform | 0.207 | 0.000 [0.000, 0.000] | 0.006 [-0.003, 0.013] | 0.004 [0.000, 0.008] |

Per-seed stage bit vectors and byte totals (including metadata and floating-point parameters):

| Seed | Cap | Rule | Stage bits | Bytes / cap | Exact-cost candidates |
| :---: | :---: | :--- | :---: | :---: | :---: |
| 0 | 3 | Native joint | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 0 | 3 | Additive Q | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 0 | 3 | Magnitude | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 0 | 3 | Recon. OBD | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 0 | 3 | P20 actual | 2/2/2/3 | 3,897,308 / 4,243,636 | 2 |
| 0 | 3 | P20 absolute | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 0 | 3 | P20 rank | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 0 | 3 | Uniform | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 0 | 4 | Native joint | 6/3/4/4 | 5,610,300 / 5,638,540 | 2 |
| 0 | 4 | Additive Q | 6/3/4/4 | 5,610,300 / 5,638,540 | 2 |
| 0 | 4 | Magnitude | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 0 | 4 | Recon. OBD | 8/8/6/3 | 5,450,988 / 5,638,540 | 3 |
| 0 | 4 | P20 actual | 2/2/2/4 | 4,945,884 / 5,638,540 | 2 |
| 0 | 4 | P20 absolute | 8/8/6/3 | 5,450,988 / 5,638,540 | 3 |
| 0 | 4 | P20 rank | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 0 | 4 | Uniform | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 1 | 3 | Native joint | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 1 | 3 | Additive Q | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 1 | 3 | Magnitude | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 1 | 3 | Recon. OBD | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 1 | 3 | P20 actual | 2/6/6/2 | 4,159,452 / 4,243,636 | 3 |
| 1 | 3 | P20 absolute | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 1 | 3 | P20 rank | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 1 | 3 | Uniform | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 1 | 4 | Native joint | 8/4/3/3 | 4,402,412 / 5,638,540 | 3 |
| 1 | 4 | Additive Q | 8/4/3/3 | 4,402,412 / 5,638,540 | 3 |
| 1 | 4 | Magnitude | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 1 | 4 | Recon. OBD | 8/8/6/3 | 5,450,988 / 5,638,540 | 3 |
| 1 | 4 | P20 actual | 2/8/8/2 | 4,814,812 / 5,638,540 | 2 |
| 1 | 4 | P20 absolute | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 1 | 4 | P20 rank | 8/8/6/3 | 5,450,988 / 5,638,540 | 3 |
| 1 | 4 | Uniform | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 2 | 3 | Native joint | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 2 | 3 | Additive Q | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 2 | 3 | Magnitude | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 2 | 3 | Recon. OBD | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 2 | 3 | P20 actual | 6/6/2/3 | 4,234,044 / 4,243,636 | 3 |
| 2 | 3 | P20 absolute | 6/6/2/3 | 4,234,044 / 4,243,636 | 3 |
| 2 | 3 | P20 rank | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 2 | 3 | Uniform | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 2 | 4 | Native joint | 6/8/4/3 | 4,889,404 / 5,638,540 | 2 |
| 2 | 4 | Additive Q | 8/8/4/3 | 4,926,700 / 5,638,540 | 2 |
| 2 | 4 | Magnitude | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 2 | 4 | Recon. OBD | 8/8/6/3 | 5,450,988 / 5,638,540 | 3 |
| 2 | 4 | P20 actual | 4/8/3/4 | 5,638,540 / 5,638,540 | 3 |
| 2 | 4 | P20 absolute | 4/8/3/4 | 5,638,540 / 5,638,540 | 3 |
| 2 | 4 | P20 rank | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 2 | 4 | Uniform | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 3 | 3 | Native joint | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 3 | 3 | Additive Q | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 3 | 3 | Magnitude | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 3 | 3 | Recon. OBD | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 3 | 3 | P20 actual | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 3 | 3 | P20 absolute | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 3 | 3 | P20 rank | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 3 | 3 | Uniform | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 3 | 4 | Native joint | 6/8/4/3 | 4,889,404 / 5,638,540 | 2 |
| 3 | 4 | Additive Q | 6/8/4/3 | 4,889,404 / 5,638,540 | 2 |
| 3 | 4 | Magnitude | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 3 | 4 | Recon. OBD | 8/8/6/3 | 5,450,988 / 5,638,540 | 3 |
| 3 | 4 | P20 actual | 8/8/8/2 | 4,926,700 / 5,638,540 | 2 |
| 3 | 4 | P20 absolute | 4/4/8/3 | 5,638,540 / 5,638,540 | 3 |
| 3 | 4 | P20 rank | 8/8/6/3 | 5,450,988 / 5,638,540 | 3 |
| 3 | 4 | Uniform | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 4 | 3 | Native joint | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 4 | 3 | Additive Q | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 4 | 3 | Magnitude | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 4 | 3 | Recon. OBD | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 4 | 3 | P20 actual | 2/8/2/2 | 3,241,948 / 4,243,636 | 2 |
| 4 | 3 | P20 absolute | 6/6/2/3 | 4,234,044 / 4,243,636 | 3 |
| 4 | 3 | P20 rank | 6/6/6/2 | 4,234,044 / 4,243,636 | 3 |
| 4 | 3 | Uniform | 3/3/3/3 | 4,243,636 / 4,243,636 | 1 |
| 4 | 4 | Native joint | 4/4/8/3 | 5,638,540 / 5,638,540 | 3 |
| 4 | 4 | Additive Q | 6/4/3/4 | 5,413,692 / 5,638,540 | 3 |
| 4 | 4 | Magnitude | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |
| 4 | 4 | Recon. OBD | 8/8/6/3 | 5,450,988 / 5,638,540 | 3 |
| 4 | 4 | P20 actual | 2/8/2/2 | 3,241,948 / 5,638,540 | 2 |
| 4 | 4 | P20 absolute | 4/8/3/4 | 5,638,540 / 5,638,540 | 3 |
| 4 | 4 | P20 rank | 8/8/6/3 | 5,450,988 / 5,638,540 | 3 |
| 4 | 4 | Uniform | 4/4/4/4 | 5,638,540 / 5,638,540 | 3 |

Stage-level signed P20 calibration and validation losses (scaled by $10^3$), together with the absolute-magnitude and ascending-rank weights derived from calibration data:

| Seed | Stage | Cal. P20 ($\times 10^{-3}$) [95% CI] | Val. P20 ($\times 10^{-3}$) [95% CI] | Abs. weight ($\times 10^{-3}$) | Rank weight |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 1 | -0.010 [-0.276, 0.242] | 0.059 [-0.072, 0.192] | 0.010 | 3 |
| 0 | 2 | -3.651 [-7.961, 0.398] | -0.083 [-2.082, 2.149] | 3.651 | 1 |
| 0 | 3 | -1.454 [-4.017, 0.905] | 1.000 [-0.496, 2.627] | 1.454 | 2 |
| 0 | 4 | 0.709 [-0.389, 1.748] | -0.295 [-0.838, 0.208] | 0.709 | 4 |
| 1 | 1 | -0.092 [-0.547, 0.325] | -0.007 [-0.258, 0.224] | 0.092 | 2 |
| 1 | 2 | 0.170 [-2.494, 2.515] | 0.339 [-1.635, 2.294] | 0.170 | 3 |
| 1 | 3 | 1.691 [-1.137, 4.865] | -0.232 [-2.746, 2.301] | 1.691 | 4 |
| 1 | 4 | -1.266 [-2.647, -0.019] | 0.204 [-0.474, 0.923] | 1.266 | 1 |
| 2 | 1 | 0.020 [-0.348, 0.359] | 0.154 [-0.039, 0.394] | 0.020 | 1 |
| 2 | 2 | 2.048 [-0.540, 5.278] | 0.302 [-1.227, 1.846] | 2.048 | 4 |
| 2 | 3 | 0.090 [-2.600, 2.919] | 2.149 [0.262, 4.156] | 0.090 | 2 |
| 2 | 4 | 0.329 [-0.580, 1.274] | 0.071 [-0.349, 0.494] | 0.329 | 3 |
| 3 | 1 | 0.095 [-0.256, 0.477] | -0.007 [-0.157, 0.163] | 0.095 | 3 |
| 3 | 2 | 0.069 [-2.144, 2.509] | 1.400 [-0.356, 3.307] | 0.069 | 2 |
| 3 | 3 | 2.943 [-0.696, 7.004] | 0.856 [-1.300, 3.162] | 2.943 | 4 |
| 3 | 4 | -0.257 [-1.418, 0.750] | 0.441 [-0.218, 1.171] | 0.257 | 1 |
| 4 | 1 | -0.093 [-2.086, 1.903] | 0.088 [-0.711, 0.954] | 0.093 | 3 |
| 4 | 2 | 2.735 [-0.680, 6.475] | 2.308 [0.090, 4.744] | 2.735 | 4 |
| 4 | 3 | -0.149 [-3.337, 2.664] | -0.613 [-2.550, 1.258] | 0.149 | 2 |
| 4 | 4 | -0.610 [-2.064, 0.600] | 0.508 [-0.122, 1.150] | 0.610 | 1 |

## A.3 OPT-125M Allocation and Reverse Pruning

Confidence intervals use 3,000 paired circular moving-block bootstrap replicates of length 8, shared across rules and the 3 calibration draws with fixed DP decisions. Every rule within a regime matches the exact payload or removed-weight count. Candidate bit sets are $\{2, 3, 4, 6, 8\}$ at 3 and 4 bits, and $\{3, 4, 5, 6, 8\}$ at 5 bits; reverse pruning uses quarter-step quotas at 50% sparsity and tenth-step quotas at 30% sparsity. Reverse pruning covers the 72 attention and MLP weight matrices (4 attention projections, `fc1`, and `fc2` in each of 12 blocks); sparsity is measured over the eligible weights in these matrices, excluding embeddings, biases, and other model parameters. In the reverse direction HAWQ trace uses its scalar 4-bit trace-error score. At 50% sparsity, the number of the 72 attention and MLP matrices fully removed (quota 100%) across the 3 calibration draws is 17 for magnitude, 24 for reconstruction OBD, 9–17 for HAWQ trace, 26–30 for P20 actual, 19 for Wanda, and 19–20 for AWQ-style; Native prune and uniform remove none.

### 3-bit mixed-precision allocation

| Rule | Test NLL | PPL | $\Delta$ vs. uniform [95% CI] | Native regret [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| Magnitude | 7.358 | 1,568.29 | 0.000 [0.000, 0.000] | 0.724 [0.703, 0.746] |
| Recon. OBD | 8.461 | 4,725.75 | 1.103 [1.077, 1.129] | 1.827 [1.797, 1.856] |
| HAWQ trace | 8.020 | 3,041.15 | 0.662 [0.647, 0.679] | 1.386 [1.360, 1.412] |
| P20 actual | 8.195 | 3,623.80 | 0.838 [0.821, 0.854] | 1.562 [1.536, 1.586] |
| Wanda | 8.447 | 4,661.59 | 1.089 [1.063, 1.117] | 1.813 [1.783, 1.843] |
| AWQ-style | 8.800 | 6,632.15 | 1.442 [1.417, 1.467] | 2.166 [2.136, 2.195] |
| Native Q | 6.634 | 760.29 | -0.724 [-0.746, -0.703] | 0.000 [0.000, 0.000] |
| Uniform | 7.358 | 1,568.29 | 0.000 [0.000, 0.000] | 0.724 [0.703, 0.746] |

### 4-bit mixed-precision allocation

| Rule | Test NLL | PPL | $\Delta$ vs. uniform [95% CI] | Native regret [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| Magnitude | 4.230 | 68.72 | 0.000 [0.000, 0.000] | -0.175 [-0.184, -0.167] |
| Recon. OBD | 7.529 | 1,860.84 | 3.299 [3.267, 3.330] | 3.123 [3.095, 3.153] |
| HAWQ trace | 4.284 | 72.54 | 0.054 [0.050, 0.059] | -0.121 [-0.132, -0.111] |
| P20 actual | 6.327 | 559.75 | 2.097 [2.064, 2.131] | 1.922 [1.889, 1.956] |
| Wanda | 4.730 | 113.24 | 0.500 [0.488, 0.511] | 0.324 [0.314, 0.335] |
| AWQ-style | 7.463 | 1,742.15 | 3.233 [3.189, 3.276] | 3.057 [3.017, 3.098] |
| Native Q | 4.405 | 81.89 | 0.175 [0.167, 0.184] | 0.000 [0.000, 0.000] |
| Uniform | 4.230 | 68.72 | 0.000 [0.000, 0.000] | -0.175 [-0.184, -0.167] |

### 5-bit mixed-precision allocation

| Rule | Test NLL | PPL | $\Delta$ vs. uniform [95% CI] | Native regret [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| Magnitude | 3.960 | 52.46 | 0.000 [0.000, 0.000] | 0.020 [0.017, 0.024] |
| Recon. OBD | 4.234 | 68.99 | 0.274 [0.269, 0.279] | 0.294 [0.288, 0.300] |
| HAWQ trace | 3.971 | 53.03 | 0.011 [0.010, 0.012] | 0.031 [0.027, 0.035] |
| P20 actual | 4.177 | 65.19 | 0.217 [0.213, 0.222] | 0.237 [0.231, 0.243] |
| Wanda | 4.032 | 56.40 | 0.072 [0.069, 0.076] | 0.093 [0.089, 0.096] |
| AWQ-style | 4.049 | 57.35 | 0.089 [0.085, 0.093] | 0.109 [0.106, 0.113] |
| Native Q | 3.940 | 51.41 | -0.020 [-0.024, -0.017] | 0.000 [0.000, 0.000] |
| Uniform | 3.960 | 52.46 | 0.000 [0.000, 0.000] | 0.020 [0.017, 0.024] |

### 50% sparsity (reverse pruning)

| Rule | Test NLL | PPL | $\Delta$ vs. uniform [95% CI] | Native regret [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| Magnitude | 8.252 | 3,834.39 | 3.166 [3.115, 3.217] | 2.727 [2.681, 2.774] |
| Recon. OBD | 10.041 | 22,956.81 | 4.956 [4.915, 5.000] | 4.517 [4.475, 4.561] |
| HAWQ trace | 7.224 | 1,371.67 | 2.138 [2.102, 2.174] | 1.699 [1.667, 1.731] |
| P20 actual | 7.688 | 2,182.10 | 2.602 [2.560, 2.645] | 2.164 [2.122, 2.204] |
| Wanda | 8.611 | 5,489.59 | 3.525 [3.475, 3.576] | 3.086 [3.034, 3.139] |
| AWQ-style | 9.214 | 10,033.15 | 4.128 [4.083, 4.174] | 3.689 [3.645, 3.733] |
| Native prune | 5.524 | 250.74 | 0.439 [0.419, 0.459] | 0.000 [0.000, 0.000] |
| Uniform | 5.086 | 161.71 | 0.000 [0.000, 0.000] | -0.439 [-0.459, -0.419] |

### 30% sparsity (reverse pruning)

| Rule | Test NLL | PPL | $\Delta$ vs. uniform [95% CI] | Native regret [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| Magnitude | 7.956 | 2,852.84 | 3.874 [3.829, 3.918] | 3.852 [3.807, 3.897] |
| Recon. OBD | 8.979 | 7,935.88 | 4.897 [4.840, 4.954] | 4.875 [4.818, 4.932] |
| HAWQ trace | 6.119 | 454.23 | 2.036 [2.014, 2.059] | 2.014 [1.993, 2.036] |
| P20 actual | 7.358 | 1,568.30 | 3.276 [3.234, 3.315] | 3.254 [3.212, 3.294] |
| Wanda | 9.209 | 9,991.34 | 5.127 [5.071, 5.185] | 5.105 [5.050, 5.163] |
| AWQ-style | 9.000 | 8,106.26 | 4.918 [4.871, 4.965] | 4.896 [4.848, 4.943] |
| Native prune | 4.104 | 60.59 | 0.022 [0.019, 0.025] | 0.000 [0.000, 0.000] |
| Uniform | 4.082 | 59.28 | 0.000 [0.000, 0.000] | -0.022 [-0.025, -0.019] |

## A.4 Matrix Multiple Testing and Channel Inference

The full 30-test OPT matrix family (including permutation-null standard errors and all three rank metrics) is archived in [OPT item inference](evidence/opt_items.json); paired 132-channel estimates and bootstrap intervals are in [OPT channel inference](evidence/opt_channels.json). The four tests surviving 5% BH FDR control are listed in Section 4.

## A.5 Compute Breakdown

Wall-clock time of the completion run (CIFAR-10 diagnostics and OPT-125M controls) was approximately 3.0 hours (10,973.07 s), with CPU workers overlapping GPU execution. This is not the cost of reproducing all experiments: seeds 0–2 were resumed from cached checkpoints and seed 3 from epoch 29. Summed recorded epoch times over all 120 epochs are 8,806, 4,980, 4,550, 4,521, and 4,343 s for seeds 0–4 (27,200 s in total).

| Component | Time (s) | Notes |
| :--- | :---: | :--- |
| Training invocation, seed 0 | 0.07 | Resumed from cached checkpoint |
| Training invocation, seed 1 | 0.07 | Resumed from cached checkpoint |
| Training invocation, seed 2 | 0.08 | Resumed from cached checkpoint |
| Training invocation, seed 3 | 3,360.75 | Resumed at epoch 29, trained to epoch 120 |
| Training invocation, seed 4 | 4,384.59 | Trained from epoch 0 |
| GPU diagnostics, seed 0 | 350.52 | Includes cache I/O and CPU postprocessing |
| GPU diagnostics, seed 1 | 332.12 | Includes cache I/O and CPU postprocessing |
| GPU diagnostics, seed 2 | 347.70 | Includes cache I/O and CPU postprocessing |
| GPU diagnostics, seed 3 | 456.42 | Includes cache I/O and CPU postprocessing |
| GPU diagnostics, seed 4 | 443.63 | Includes cache I/O and CPU postprocessing |
| OPT-125M controls | 1,186.53 | Serialized GPU subprocess |
| Total wall-clock elapsed (completion run) | 10,973.07 | Overlapping workers counted once |

## A.6 Extended Small-CNN Controls

Additional controls on the 20 small-CNN checkpoints (archived in [small-CNN evidence](evidence/small_cnn.json), [synthetic and budget evidence](evidence/synthetic.json), and [additional experiments](evidence/additional.json)) extend the main analysis beyond diagonal, stationary, weight-only RTN:

* **Objective alignment:** Real-activation checks yield $\tau_b = 1.000$ between per-weight Wanda and diagonal reconstruction OBD scores, versus mean $\tau_b \approx 0.711$ between Wanda and sampled loss-Hessian OBD.
* **Full reconstruction covariance:** Single-layer `conv2` controls (512 test examples) compare sequential OBS-style compensation, per-channel grids, activation-informed scaling, and 15-/16-level Lloyd quantizers. Compensation lowers damped reconstruction error in 20/20 models and improves test cross-entropy in 18/20 models.
* **Activations, recovery, and calibration variance:** Supplementary controls test A8/A4 activation quantization, clipping, bias correction, 200-step fine-tuning versus QAT, 100-step recovery under frozen decisions, brightness shift, and 30 calibration-subset draws per model across 64/256/1,024 examples (3,600 decisions total).
* **Storage and CPU latency:** All 280 audit packets pass bit-exact logit decoding, and 63 cross-byte bit-packing round trips preserve original encodings. On CPU INT8 (seed 0), batch-1 inference is slower than FP32 due to quantization overhead, while batch-64 yields 3%–14% speedups.

### A.6.1 Small-CNN floating-point baselines

| Dataset | Architecture | Models | Mean FP accuracy (%) | Mean FP CE |
| :--- | :--- | :---: | :---: | :---: |
| MNIST | Plain | 5 | 98.85 | 0.0359 |
| MNIST | Residual | 5 | 98.73 | 0.0376 |
| Fashion-MNIST | Plain | 5 | 89.49 | 0.2951 |
| Fashion-MNIST | Residual | 5 | 89.58 | 0.2927 |

### A.6.2 Small-CNN storage audit (625-assignment search)

Five-seed 95% CIs are symmetric $t$ intervals across models under identical packet caps; regret compares test NLL against the joint calibration optimum (`Cal. loss`). Accuracy interval bounds above 100% are truncated at 100%.

| Dataset / Architecture | Cap | Rule | Test accuracy (%) [95% CI] | Test NLL | $\Delta$NLL vs. cal. opt. [95% CI] |
| :--- | :---: | :--- | :---: | :---: | :---: |
| MNIST / Plain | 3 | Cal. loss | 80.77 [75.09, 86.45] | 0.636 | 0.000 [0.000, 0.000] |
| MNIST / Plain | 3 | Isolated Q | 76.35 [68.04, 84.66] | 0.741 | 0.105 [-0.137, 0.347] |
| MNIST / Plain | 3 | HAWQ trace | 50.76 [28.60, 72.91] | 1.389 | 0.753 [0.257, 1.248] |
| MNIST / Plain | 3 | Magnitude | 48.19 [24.11, 72.28] | 2.006 | 1.370 [-0.419, 3.159] |
| MNIST / Plain | 3 | OBD diag. (20%) | 50.76 [28.60, 72.91] | 1.389 | 0.753 [0.257, 1.248] |
| MNIST / Plain | 3 | P20 actual | 33.82 [17.75, 49.89] | 2.255 | 1.619 [0.355, 2.883] |
| MNIST / Plain | 3 | Uniform | 80.58 [75.01, 86.15] | 0.658 | 0.022 [-0.040, 0.084] |
| MNIST / Plain | 4 | Cal. loss | 98.42 [98.22, 98.62] | 0.050 | 0.000 [0.000, 0.000] |
| MNIST / Plain | 4 | Isolated Q | 98.30 [98.03, 98.57] | 0.052 | 0.002 [-0.005, 0.009] |
| MNIST / Plain | 4 | HAWQ trace | 98.22 [97.68, 98.76] | 0.054 | 0.004 [-0.013, 0.021] |
| MNIST / Plain | 4 | Magnitude | 96.38 [91.77, 100.00] | 0.112 | 0.062 [-0.076, 0.199] |
| MNIST / Plain | 4 | OBD diag. (20%) | 98.08 [97.49, 98.67] | 0.058 | 0.007 [-0.010, 0.025] |
| MNIST / Plain | 4 | P20 actual | 50.11 [12.76, 87.46] | 1.798 | 1.748 [0.010, 3.486] |
| MNIST / Plain | 4 | Uniform | 97.80 [96.49, 99.10] | 0.072 | 0.022 [-0.031, 0.074] |
| MNIST / Residual | 3 | Cal. loss | 86.71 [75.54, 97.89] | 0.432 | 0.000 [0.000, 0.000] |
| MNIST / Residual | 3 | Isolated Q | 86.37 [75.41, 97.33] | 0.445 | 0.013 [-0.023, 0.049] |
| MNIST / Residual | 3 | HAWQ trace | 62.81 [33.38, 92.23] | 1.078 | 0.646 [0.026, 1.267] |
| MNIST / Residual | 3 | Magnitude | 55.18 [32.05, 78.31] | 1.263 | 0.831 [0.347, 1.315] |
| MNIST / Residual | 3 | OBD diag. (20%) | 55.18 [32.05, 78.31] | 1.263 | 0.831 [0.347, 1.315] |
| MNIST / Residual | 3 | P20 actual | 50.65 [31.57, 69.72] | 2.241 | 1.809 [-0.153, 3.771] |
| MNIST / Residual | 3 | Uniform | 86.37 [75.41, 97.33] | 0.445 | 0.013 [-0.023, 0.049] |
| MNIST / Residual | 4 | Cal. loss | 98.21 [98.09, 98.33] | 0.055 | 0.000 [0.000, 0.000] |
| MNIST / Residual | 4 | Isolated Q | 98.22 [97.96, 98.48] | 0.055 | 0.000 [-0.004, 0.003] |
| MNIST / Residual | 4 | HAWQ trace | 98.15 [97.90, 98.40] | 0.056 | 0.001 [-0.005, 0.007] |
| MNIST / Residual | 4 | Magnitude | 97.61 [96.29, 98.93] | 0.073 | 0.018 [-0.019, 0.054] |
| MNIST / Residual | 4 | OBD diag. (20%) | 97.66 [96.42, 98.90] | 0.072 | 0.016 [-0.018, 0.051] |
| MNIST / Residual | 4 | P20 actual | 69.24 [32.49, 100.00] | 1.995 | 1.940 [-1.389, 5.269] |
| MNIST / Residual | 4 | Uniform | 97.23 [95.84, 98.61] | 0.083 | 0.028 [-0.011, 0.068] |
| Fashion-MNIST / Plain | 3 | Cal. loss | 71.20 [65.38, 77.02] | 1.007 | 0.000 [0.000, 0.000] |
| Fashion-MNIST / Plain | 3 | Isolated Q | 68.93 [61.03, 76.82] | 1.083 | 0.076 [-0.135, 0.287] |
| Fashion-MNIST / Plain | 3 | HAWQ trace | 51.40 [31.86, 70.94] | 1.381 | 0.374 [-0.257, 1.005] |
| Fashion-MNIST / Plain | 3 | Magnitude | 51.40 [31.86, 70.94] | 1.381 | 0.374 [-0.257, 1.005] |
| Fashion-MNIST / Plain | 3 | OBD diag. (20%) | 51.40 [31.86, 70.94] | 1.381 | 0.374 [-0.257, 1.005] |
| Fashion-MNIST / Plain | 3 | P20 actual | 61.90 [46.89, 76.91] | 1.142 | 0.135 [-0.048, 0.318] |
| Fashion-MNIST / Plain | 3 | Uniform | 62.06 [38.32, 85.81] | 1.925 | 0.918 [-1.376, 3.212] |
| Fashion-MNIST / Plain | 4 | Cal. loss | 87.20 [86.31, 88.08] | 0.358 | 0.000 [0.000, 0.000] |
| Fashion-MNIST / Plain | 4 | Isolated Q | 86.75 [85.49, 88.02] | 0.372 | 0.014 [-0.012, 0.040] |
| Fashion-MNIST / Plain | 4 | HAWQ trace | 87.36 [86.76, 87.96] | 0.359 | 0.002 [-0.014, 0.018] |
| Fashion-MNIST / Plain | 4 | Magnitude | 85.49 [81.90, 89.09] | 0.409 | 0.051 [-0.049, 0.152] |
| Fashion-MNIST / Plain | 4 | OBD diag. (20%) | 85.50 [81.81, 89.20] | 0.412 | 0.054 [-0.048, 0.157] |
| Fashion-MNIST / Plain | 4 | P20 actual | 77.27 [64.13, 90.41] | 0.715 | 0.357 [-0.197, 0.912] |
| Fashion-MNIST / Plain | 4 | Uniform | 86.96 [86.16, 87.76] | 0.364 | 0.006 [-0.014, 0.026] |
| Fashion-MNIST / Residual | 3 | Cal. loss | 76.58 [70.71, 82.46] | 0.718 | 0.000 [0.000, 0.000] |
| Fashion-MNIST / Residual | 3 | Isolated Q | 72.69 [59.79, 85.59] | 0.881 | 0.162 [-0.107, 0.432] |
| Fashion-MNIST / Residual | 3 | HAWQ trace | 58.23 [37.45, 79.01] | 1.348 | 0.630 [-0.032, 1.291] |
| Fashion-MNIST / Residual | 3 | Magnitude | 35.98 [31.07, 40.89] | 1.940 | 1.221 [1.048, 1.395] |
| Fashion-MNIST / Residual | 3 | OBD diag. (20%) | 71.12 [59.79, 82.44] | 0.874 | 0.155 [-0.085, 0.396] |
| Fashion-MNIST / Residual | 3 | P20 actual | 38.58 [20.05, 57.11] | 2.202 | 1.483 [0.003, 2.963] |
| Fashion-MNIST / Residual | 3 | Uniform | 72.53 [61.29, 83.78] | 0.935 | 0.217 [-0.170, 0.603] |
| Fashion-MNIST / Residual | 4 | Cal. loss | 87.67 [87.13, 88.21] | 0.348 | 0.000 [0.000, 0.000] |
| Fashion-MNIST / Residual | 4 | Isolated Q | 86.71 [86.10, 87.31] | 0.373 | 0.025 [0.005, 0.045] |
| Fashion-MNIST / Residual | 4 | HAWQ trace | 86.33 [84.41, 88.25] | 0.383 | 0.035 [-0.033, 0.104] |
| Fashion-MNIST / Residual | 4 | Magnitude | 84.23 [80.86, 87.60] | 0.459 | 0.112 [-0.006, 0.229] |
| Fashion-MNIST / Residual | 4 | OBD diag. (20%) | 87.27 [86.28, 88.26] | 0.357 | 0.009 [-0.011, 0.030] |
| Fashion-MNIST / Residual | 4 | P20 actual | 55.50 [21.10, 89.89] | 1.657 | 1.309 [-0.543, 3.162] |
| Fashion-MNIST / Residual | 4 | Uniform | 85.36 [82.18, 88.54] | 0.412 | 0.064 [-0.008, 0.137] |

### A.6.3 Single-layer quantizer and compensation controls (`conv2`)

| Dataset / Architecture | Quantizer / Control | Test $\Delta$CE [95% CI] | Mean recon. error |
| :--- | :--- | :---: | :---: |
| MNIST / Plain | RTN-4 (per-tensor) | 0.0044 [0.0011, 0.0077] | 0.0815 |
| MNIST / Plain | RTN-4 (per-channel) | 0.0044 [0.0007, 0.0081] | 0.0507 |
| MNIST / Plain | OBS-4 (fixed order) | 0.0005 [-0.0008, 0.0018] | 0.0163 |
| MNIST / Plain | Lloyd (15-level) | 0.0036 [-0.0024, 0.0095] | 0.0344 |
| MNIST / Plain | Lloyd (16-level) | 0.0060 [0.0020, 0.0101] | 0.0312 |
| MNIST / Plain | Act. scaling (grid) | 0.0046 [0.0021, 0.0072] | 0.0575 |
| MNIST / Residual | RTN-4 (per-tensor) | 0.0042 [-0.0020, 0.0103] | 0.0934 |
| MNIST / Residual | RTN-4 (per-channel) | 0.0027 [-0.0029, 0.0083] | 0.0533 |
| MNIST / Residual | OBS-4 (fixed order) | -0.0002 [-0.0016, 0.0012] | 0.0212 |
| MNIST / Residual | Lloyd (15-level) | 0.0029 [0.0000, 0.0058] | 0.0355 |
| MNIST / Residual | Lloyd (16-level) | 0.0024 [-0.0033, 0.0082] | 0.0353 |
| MNIST / Residual | Act. scaling (grid) | 0.0077 [0.0023, 0.0131] | 0.0693 |
| Fashion-MNIST / Plain | RTN-4 (per-tensor) | 0.0194 [0.0098, 0.0289] | 0.1147 |
| Fashion-MNIST / Plain | RTN-4 (per-channel) | 0.0189 [0.0080, 0.0297] | 0.0590 |
| Fashion-MNIST / Plain | OBS-4 (fixed order) | 0.0032 [-0.0012, 0.0076] | 0.0221 |
| Fashion-MNIST / Plain | Lloyd (15-level) | 0.0137 [-0.0003, 0.0277] | 0.0470 |
| Fashion-MNIST / Plain | Lloyd (16-level) | 0.0139 [0.0013, 0.0264] | 0.0490 |
| Fashion-MNIST / Plain | Act. scaling (grid) | 0.0111 [0.0004, 0.0217] | 0.0617 |
| Fashion-MNIST / Residual | RTN-4 (per-tensor) | 0.0157 [0.0043, 0.0271] | 0.1114 |
| Fashion-MNIST / Residual | RTN-4 (per-channel) | 0.0055 [-0.0033, 0.0143] | 0.0615 |
| Fashion-MNIST / Residual | OBS-4 (fixed order) | 0.0038 [-0.0014, 0.0090] | 0.0233 |
| Fashion-MNIST / Residual | Lloyd (15-level) | 0.0049 [-0.0008, 0.0105] | 0.0602 |
| Fashion-MNIST / Residual | Lloyd (16-level) | 0.0057 [-0.0011, 0.0125] | 0.0505 |
| Fashion-MNIST / Residual | Act. scaling (grid) | 0.0051 [0.0011, 0.0091] | 0.0702 |

### A.6.4 Activation quantization, clipping, bias correction, and recovery

Mean test accuracy (%) across 5 models; A32 denotes floating-point activations and A8/A4 denote quantized activations.

| Control | MNIST / Plain | MNIST / Residual | Fashion-MNIST / Plain | Fashion-MNIST / Residual |
| :--- | :---: | :---: | :---: | :---: |
| Per-tensor, A32 (max) | 97.80 | 97.23 | 86.96 | 85.36 |
| Per-channel, A32 (max) | 98.24 | 98.44 | 88.05 | 87.52 |
| Clip 99%, A32 (max) | 98.32 | 98.48 | 87.82 | 88.25 |
| Per-channel, A8 (max) | 98.24 | 98.45 | 88.03 | 87.52 |
| Per-channel, A4 (max) | 98.12 | 98.03 | 87.27 | 87.01 |
| Per-channel, A4 (p99.9) | 98.10 | 98.25 | 86.95 | 87.11 |
| Bias correction | 98.57 | 98.60 | 88.51 | 88.49 |
| Float fine-tune + requant | 98.06 | 98.02 | 87.15 | 86.75 |
| QAT (STE) | 98.68 | 98.65 | 88.57 | 88.70 |

### A.6.5 Frozen-decision recovery (100 steps) and brightness shift

The recovery experiments use a smaller candidate set, $\{2, 4, 8\}$ (81 assignments), at the weight-equivalent 4-bit cap, whereas A.6.2 searches $\{2, 3, 4, 6, 8\}$ (625 assignments). All three quantization selectors choose uniform 4-bit in all 20 models, so the three rules share identical Before accuracies, which equal the Uniform accuracies in A.6.2, and identical After accuracies, which reflect 100 steps of recovery.

| Dataset / Architecture | Frozen decision | Before (%) | After (%) | Mean gain (pp) |
| :--- | :--- | :---: | :---: | :---: |
| MNIST / Plain | Quant. (joint cal. opt.) | 97.80 | 98.68 | 0.88 |
| MNIST / Plain | Quant. (additive action-aware) | 97.80 | 98.68 | 0.88 |
| MNIST / Plain | Quant. (pruning reuse) | 97.80 | 98.68 | 0.88 |
| MNIST / Plain | Prune (joint cal. opt.) | 95.86 | 98.26 | 2.40 |
| MNIST / Plain | Prune (additive channel) | 91.63 | 97.92 | 6.29 |
| MNIST / Residual | Quant. (joint cal. opt.) | 97.23 | 98.54 | 1.32 |
| MNIST / Residual | Quant. (additive action-aware) | 97.23 | 98.54 | 1.32 |
| MNIST / Residual | Quant. (pruning reuse) | 97.23 | 98.54 | 1.32 |
| MNIST / Residual | Prune (joint cal. opt.) | 97.15 | 98.31 | 1.16 |
| MNIST / Residual | Prune (additive channel) | 94.40 | 98.37 | 3.97 |
| Fashion-MNIST / Plain | Quant. (joint cal. opt.) | 86.96 | 88.68 | 1.72 |
| Fashion-MNIST / Plain | Quant. (additive action-aware) | 86.96 | 88.68 | 1.72 |
| Fashion-MNIST / Plain | Quant. (pruning reuse) | 86.96 | 88.68 | 1.72 |
| Fashion-MNIST / Plain | Prune (joint cal. opt.) | 86.02 | 88.09 | 2.08 |
| Fashion-MNIST / Plain | Prune (additive channel) | 84.87 | 87.86 | 2.99 |
| Fashion-MNIST / Residual | Quant. (joint cal. opt.) | 85.36 | 88.73 | 3.37 |
| Fashion-MNIST / Residual | Quant. (additive action-aware) | 85.36 | 88.73 | 3.37 |
| Fashion-MNIST / Residual | Quant. (pruning reuse) | 85.36 | 88.73 | 3.37 |
| Fashion-MNIST / Residual | Prune (joint cal. opt.) | 87.50 | 88.71 | 1.21 |
| Fashion-MNIST / Residual | Prune (additive channel) | 86.88 | 88.58 | 1.70 |

| Dataset / Architecture | Shifted FP (%) | Source-calibrated Q (%) | Shift-calibrated Q (%) |
| :--- | :---: | :---: | :---: |
| MNIST / Plain | 97.76 | 96.78 | 96.84 |
| MNIST / Residual | 97.57 | 96.74 | 97.05 |
| Fashion-MNIST / Plain | 86.07 | 84.27 | 85.20 |
| Fashion-MNIST / Residual | 85.43 | 84.62 | 85.10 |

### A.6.6 Calibration-size stability

Mean number of distinct configurations selected across 30 subset draws per model (averaged over 5 models):

| Dataset / Architecture | Calibration examples | Mean distinct configs |
| :--- | :---: | :---: |
| MNIST / Plain | 64 | 7.00 |
| MNIST / Plain | 256 | 4.80 |
| MNIST / Plain | 1,024 | 2.20 |
| MNIST / Residual | 64 | 6.00 |
| MNIST / Residual | 256 | 4.20 |
| MNIST / Residual | 1,024 | 1.60 |
| Fashion-MNIST / Plain | 64 | 6.40 |
| Fashion-MNIST / Plain | 256 | 3.60 |
| Fashion-MNIST / Plain | 1,024 | 1.80 |
| Fashion-MNIST / Residual | 64 | 5.20 |
| Fashion-MNIST / Residual | 256 | 3.60 |
| Fashion-MNIST / Residual | 1,024 | 2.00 |

### A.6.7 Native CPU INT8 and physical pruning latency

Median latency in milliseconds for seed-0 models (INT8 speedup = FP32 / INT8):

| Dataset / Architecture | Batch | FP32 (ms) | INT8 (ms) | Physical prune FP32 (ms) | INT8 speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Fashion-MNIST / Plain | 1 | 0.255 | 0.475 | 0.230 | 0.54× |
| Fashion-MNIST / Plain | 64 | 2.635 | 2.375 | 2.566 | 1.11× |
| Fashion-MNIST / Residual | 1 | 0.256 | 0.489 | 0.223 | 0.52× |
| Fashion-MNIST / Residual | 64 | 2.816 | 2.468 | 2.703 | 1.14× |
| MNIST / Plain | 1 | 0.243 | 0.447 | 0.210 | 0.54× |
| MNIST / Plain | 64 | 2.519 | 2.391 | 2.398 | 1.05× |
| MNIST / Residual | 1 | 0.268 | 0.503 | 0.234 | 0.53× |
| MNIST / Residual | 64 | 2.562 | 2.488 | 2.491 | 1.03× |

# Appendix B. Synthetic Pilots

These three preliminary pilots precede the 4,800-setting synthetic study. Overlap measures the retained fraction in the low-damage tail, and cost ratios/regrets are evaluated on quadratic or reconstruction objectives.

## B.1 Scalar Quadratic Perturbations

Thirty seeds with 2,048 weights per setting (cost ratio $1.00$ equals the native optimum):

| Curvature log spread | Action | Mean Spearman $\rho$ | Tail overlap | Mean transfer cost ratio |
| :---: | :--- | :---: | :---: | :---: |
| 0 | Relative control | 1.000 | 1.000 | 1.00 |
| 0 | 2-bit rounding | 0.000 | 0.504 | 3.94 |
| 0 | 3-bit rounding | 0.006 | 0.166 | 30.59 |
| 0 | 4-bit rounding | 0.001 | 0.214 | 23.41 |
| 0 | 8-bit rounding | -0.004 | 0.200 | 25.54 |
| 1 | Relative control | 1.000 | 1.000 | 1.00 |
| 1 | 2-bit rounding | 0.439 | 0.507 | 3.89 |
| 1 | 3-bit rounding | 0.312 | 0.250 | 22.69 |
| 1 | 4-bit rounding | 0.295 | 0.255 | 33.66 |
| 1 | 8-bit rounding | 0.285 | 0.256 | 32.51 |
| 3 | Relative control | 1.000 | 1.000 | 1.00 |
| 3 | 2-bit rounding | 0.820 | 0.675 | 3.19 |
| 3 | 3-bit rounding | 0.746 | 0.562 | 14.47 |
| 3 | 4-bit rounding | 0.725 | 0.553 | 37.80 |
| 3 | 8-bit rounding | 0.715 | 0.552 | 197.73 |

## B.2 Grouped Full-Curvature Reconstruction

Thirty seeds; lowest 20% selected. Transfer regret is isolated quadratic damage divided by the native same-count minimum, minus one.

| Regime | Correlation | Group size | Mean pruning–rounding $\rho$ | Mean transfer regret | Tail overlap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Coherent | 0.0 | 1 | 0.267 | 32.79 | 0.241 |
| Coherent | 0.0 | 4 | 0.379 | 2.26 | 0.294 |
| Coherent | 0.0 | 16 | 0.416 | 0.64 | 0.356 |
| Coherent | 0.5 | 1 | 0.267 | 32.79 | 0.241 |
| Coherent | 0.5 | 4 | 0.334 | 2.64 | 0.286 |
| Coherent | 0.5 | 16 | 0.249 | 0.88 | 0.233 |
| Coherent | 0.9 | 1 | 0.267 | 32.79 | 0.241 |
| Coherent | 0.9 | 4 | 0.250 | 3.84 | 0.261 |
| Coherent | 0.9 | 16 | 0.143 | 1.31 | 0.156 |
| Random sign | 0.0 | 1 | 0.267 | 32.79 | 0.241 |
| Random sign | 0.0 | 4 | 0.379 | 2.26 | 0.294 |
| Random sign | 0.0 | 16 | 0.416 | 0.64 | 0.356 |
| Random sign | 0.5 | 1 | 0.267 | 32.79 | 0.241 |
| Random sign | 0.5 | 4 | 0.351 | 2.55 | 0.272 |
| Random sign | 0.5 | 16 | 0.343 | 0.70 | 0.300 |
| Random sign | 0.9 | 1 | 0.267 | 32.79 | 0.241 |
| Random sign | 0.9 | 4 | 0.296 | 3.93 | 0.261 |
| Random sign | 0.9 | 16 | 0.282 | 1.08 | 0.356 |

## B.3 Two-Layer Teacher Reconstruction and Rescaling

Thirty random-network seeds with 256 calibration and 2,048 test examples (uncompressed network as teacher):

| Scale | Score | $\rho$ with pruning | $\rho$ with quant. | Isolated Q cost ratio | Joint test Q loss | Joint test P loss |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0.1 | Magnitude | 0.504 | 0.025 | 36.16 | 0.0609 | 0.0671 |
| 0.1 | Magnitude (layer-mean) | 0.948 | 0.057 | 10.48 | 0.0179 | 0.0179 |
| 0.1 | Pruning damage | 1.000 | 0.165 | 8.35 | 0.0144 | 0.0145 |
| 0.1 | Pruning damage (layer-mean) | 0.999 | 0.166 | 8.34 | 0.0144 | 0.0146 |
| 0.1 | Quant. damage | 0.165 | 1.000 | 1.00 | 0.0018 | 0.7514 |
| 0.1 | Quant. damage (layer-mean) | 0.168 | 0.990 | 1.03 | 0.0018 | 0.7556 |
| 1.0 | Magnitude | 0.924 | 0.063 | 11.64 | 0.0190 | 0.0190 |
| 1.0 | Magnitude (layer-mean) | 0.948 | 0.057 | 10.48 | 0.0179 | 0.0179 |
| 1.0 | Pruning damage | 1.000 | 0.165 | 8.35 | 0.0144 | 0.0145 |
| 1.0 | Pruning damage (layer-mean) | 0.999 | 0.166 | 8.34 | 0.0144 | 0.0146 |
| 1.0 | Quant. damage | 0.165 | 1.000 | 1.00 | 0.0018 | 0.7514 |
| 1.0 | Quant. damage (layer-mean) | 0.168 | 0.990 | 1.03 | 0.0018 | 0.7556 |
| 10.0 | Magnitude | 0.467 | 0.051 | 36.21 | 0.0581 | 0.0681 |
| 10.0 | Magnitude (layer-mean) | 0.948 | 0.057 | 10.48 | 0.0179 | 0.0179 |
| 10.0 | Pruning damage | 1.000 | 0.165 | 8.35 | 0.0144 | 0.0145 |
| 10.0 | Pruning damage (layer-mean) | 0.999 | 0.166 | 8.34 | 0.0144 | 0.0146 |
| 10.0 | Quant. damage | 0.165 | 1.000 | 1.00 | 0.0018 | 0.7514 |
| 10.0 | Quant. damage (layer-mean) | 0.168 | 0.990 | 1.03 | 0.0018 | 0.7556 |

# Appendix C. Reproducibility Artifacts

All measurement logs, figure inputs, and vector plots are packaged alongside the report:

| Artifact | File |
| :--- | :--- |
| CIFAR-10 results | [cifar.json](evidence/cifar.json.gz) |
| OPT-125M core results | [opt.json](evidence/opt.json) |
| OPT-125M matrix inference | [opt_items.json](evidence/opt_items.json) |
| OPT-125M completion controls | [opt_completion.json](evidence/opt_completion.json) |
| OPT-125M channel inference | [opt_channels.json](evidence/opt_channels.json) |
| Small-CNN results | [small_cnn.json](evidence/small_cnn.json) |
| Synthetic quadratic audit | [synthetic.json](evidence/synthetic.json) |
| Extended controls | [additional.json](evidence/additional.json) |
| Theory verification | [theory.json](evidence/theory.json) |
| Compute timing log | [compute_timing.json](evidence/compute_timing.json) |
| Completion validation | [completion_validation.json](evidence/completion_validation.json) |
| Small-CNN validation | [small_cnn_validation.json](evidence/small_cnn_validation.json) |
| Synthetic pilots (1–3) | [pilot_1.json](evidence/pilot_1.json), [pilot_2.json](evidence/pilot_2.json), [pilot_3.json](evidence/pilot_3.json) |
| Figure data and paired CIs | [figure_data.json](evidence/figure_data.json) |

Vector figures: [Figure 1](figures/fig1_bit_sweep.pdf), [Figure 2](figures/fig2_granularity_paired.pdf), [Figure 3](figures/fig3_normalization_rescaling.pdf), [Figure 4](figures/fig4_decision_regret.pdf).
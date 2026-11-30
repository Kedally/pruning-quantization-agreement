"""Experiment 2: granularity and interaction in exact quadratic regression.

Falsifiable hypotheses fixed before running:
H2a: Coarser groups do not necessarily produce higher pruning/rounding rank
agreement. The strong rival predicts rho(weight)<=rho(channel)<=rho(layer)
for every seed and correlation setting. Report violations, not only means.
H2b: With fixed diagonal curvature, increasing off-diagonal correlations can
degrade diagonal score rankings at group sizes >1, but cannot do so at size 1.

This is a mechanism experiment, not a trained-network benchmark. The loss is
exactly L(theta)=||X(theta-w)||^2/(2*n), X=sqrt(n)*chol(H).T. All reported
selection regrets concern the SUM OF ISOLATED candidate interventions. This
is additive for layer candidates but not generally for weights/channels.
No scipy or external data needed; run using Python 3 and numpy.
"""
from pathlib import Path
import json
import numpy as np

N = 256
SEEDS = range(30)
CORRELATIONS = (0.0, 0.5, 0.9)
GRANULARITIES = (1, 4, 16)
STEP = 0.25


def ranks(a):
    a = np.asarray(a)
    order = np.argsort(a, kind="stable")
    result = np.empty(len(a), dtype=float)
    vals = a[order]
    starts = np.r_[0, np.flatnonzero(vals[1:] != vals[:-1]) + 1]
    ends = np.r_[starts[1:], len(a)]
    for lo, hi in zip(starts, ends):
        result[order[lo:hi]] = (lo + hi - 1) / 2
    return result


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def selection(proxy, truth, fraction=0.2):
    k = max(1, int(np.floor(len(proxy) * fraction)))
    chosen = np.argsort(proxy, kind="stable")[:k]
    best = np.argsort(truth, kind="stable")[:k]
    return {
        "regret": float(truth[chosen].sum() / truth[best].sum() - 1),
        "overlap": float(len(set(chosen) & set(best)) / k),
        "k": k,
    }


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    half = float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "ci95_halfwidth": half, "n": len(values)}


def main():
    rows = []
    max_verification_error = 0.0
    channel_matrix = np.kron(np.eye(4), np.ones((4, 4)))
    corr_template = 0.6 * channel_matrix + 0.4 * np.ones((16, 16))
    for seed in SEEDS:
        rng = np.random.default_rng(12000 + seed)
        magnitude = rng.uniform(0.05, 1.75, N)
        random_sign = rng.choice([-1.0, 1.0], N)
        diagonal_scale = np.exp(rng.normal(0.0, 0.5, N))
        layer_corr_factor = rng.uniform(0.0, 1.0, N // 16)
        for regime in ("coherent", "random_sign"):
            w = magnitude.copy() if regime == "coherent" else magnitude * random_sign
            e = STEP * np.rint(w / STEP) - w
            for r in CORRELATIONS:
                H = np.zeros((N, N))
                for layer in range(N // 16):
                    sl = slice(layer * 16, (layer + 1) * 16)
                    t = r * layer_corr_factor[layer]
                    C = (1 - t) * np.eye(16) + t * corr_template
                    D = diagonal_scale[sl]
                    H[sl, sl] = D[:, None] * C * D[None, :]
                h = np.diag(H)
                # X yields the same exact loss via forward predictions.
                X = np.sqrt(N) * np.linalg.cholesky(H).T
                for m in GRANULARITIES:
                    P, Q, Pd, Qd = [], [], [], []
                    for start in range(0, N, m):
                        sl = slice(start, start + m)
                        hg, wg, eg = H[sl, sl], w[sl], e[sl]
                        P.append(float(0.5 * wg @ hg @ wg))
                        Q.append(float(0.5 * eg @ hg @ eg))
                        Pd.append(float(0.5 * np.dot(h[sl], wg * wg)))
                        Qd.append(float(0.5 * np.dot(h[sl], eg * eg)))
                    P, Q, Pd, Qd = map(np.asarray, (P, Q, Pd, Qd))
                    # Verify both actions on a changing candidate, by prediction.
                    j = (seed * 7) % len(P)
                    sl = slice(j * m, (j + 1) * m)
                    for perturbation, expected in ((-w[sl], P[j]), (e[sl], Q[j])):
                        delta = np.zeros(N)
                        delta[sl] = perturbation
                        actual = float(np.square(X @ delta).sum() / (2 * N))
                        max_verification_error = max(max_verification_error, abs(actual - expected))
                    pq = selection(P, Q)
                    dq = selection(Qd, Q)
                    dp = selection(Pd, P)
                    rows.append({
                        "seed": seed, "regime": regime, "r": r,
                        "group_size": m, "candidate_count": N // m,
                        "selected_count": pq["k"],
                        "rho_P_Q": spearman(P, Q),
                        "rho_Pdiag_P": spearman(Pd, P),
                        "rho_Qdiag_Q": spearman(Qd, Q),
                        "transfer_P_to_Q_regret": pq["regret"],
                        "transfer_P_to_Q_overlap": pq["overlap"],
                        "Qdiag_to_Q_regret": dq["regret"],
                        "Pdiag_to_P_regret": dp["regret"],
                        "mean_P_full_over_diag": float(np.mean(P / Pd)),
                        "mean_Q_full_over_diag": float(np.mean(Q / Qd)),
                    })

    metric_names = [k for k in rows[0] if k.startswith(("rho_", "transfer_", "Qdiag_", "Pdiag_", "mean_"))]
    summaries = []
    for regime in ("coherent", "random_sign"):
        for r in CORRELATIONS:
            for m in GRANULARITIES:
                subset = [x for x in rows if x["regime"] == regime and x["r"] == r and x["group_size"] == m]
                summaries.append({"regime": regime, "r": r, "group_size": m,
                                  **{metric: mean_ci([x[metric] for x in subset]) for metric in metric_names}})
    violations = []
    for regime in ("coherent", "random_sign"):
        for r in CORRELATIONS:
            values = []
            for seed in SEEDS:
                subset = sorted([x for x in rows if x["seed"] == seed and x["regime"] == regime and x["r"] == r], key=lambda x: x["group_size"])
                rho = [x["rho_P_Q"] for x in subset]
                values.append(bool(rho[0] > rho[1] or rho[1] > rho[2]))
            violations.append({"regime": regime, "r": r, "nonmonotonic_seeds": sum(values), "seeds": len(values)})

    paired_effects = []
    for regime in ("coherent", "random_sign"):
        for m in GRANULARITIES:
            differences = []
            for seed in SEEDS:
                paired = {x["r"]: x for x in rows if x["regime"] == regime and x["group_size"] == m and x["seed"] == seed}
                differences.append(paired[0.9]["rho_P_Q"] - paired[0.0]["rho_P_Q"])
            paired_effects.append({"regime": regime, "group_size": m,
                                   "rho_P_Q_at_r0.9_minus_r0": mean_ci(differences)})

    # Strong counterexample: coordinate Q=.01*P exactly, but grouping reverses
    # the block order. Both blocks share PSD curvature and integer grid.
    Hc = np.array([[1.0, 0.9], [0.9, 1.0]])
    counterexample = []
    for label, wc in (("A", np.array([10 / 11, 10 / 9])), ("B", np.array([10 / 11, -10 / 9]))):
        ec = np.rint(wc) - wc
        assert np.allclose(ec ** 2, 0.01 * wc ** 2)
        counterexample.append({"block": label, "w": wc.tolist(), "e": ec.tolist(),
                               "coordinate_Q_over_P": (ec ** 2 / wc ** 2).tolist(),
                               "P_full": float(0.5 * wc @ Hc @ wc),
                               "Q_full": float(0.5 * ec @ Hc @ ec),
                               "P_diag": float(0.5 * wc @ wc),
                               "Q_diag": float(0.5 * ec @ ec)})
    result = {
        "experiment": "granularity", "numpy_version": np.__version__,
        "setup": {"N": N, "seeds": list(SEEDS), "rng_seed_offset": 12000,
                  "step": STEP, "r_values": list(CORRELATIONS),
                  "weight_magnitude": "Uniform(0.05,1.75)",
                  "diag_scale": "exp(Normal(0,0.5)); H_ii=diag_scale_i^2",
                  "layer_corr_factor": "Uniform(0,1), paired across r and regimes",
                  "H_layer": "D*((1-t)I+t*(0.6 blockdiag(J4,J4,J4,J4)+0.4 J16))*D; t=r*layer_corr_factor",
                  "quantizer": "Q(w)=0.25*rint(w/0.25), range [-1.75,1.75], no clipping; 15 symmetric levels",
                  "loss": "||X(theta-w)||^2/(2*N), X=sqrt(N)*chol(H).T",
                  "regret": "sum of true isolated candidate damages selected by proxy / minimum same-count sum - 1",
                  "selection": "floor(0.2 * candidate_count), lowest scores; counts 51,12,3 for m=1,4,16",
                  "ci": "mean +/- 1.96*sample SD/sqrt(30), approximate independent-seed confidence intervals"},
        "max_forward_quadratic_abs_difference": max_verification_error,
        "summary": summaries, "nonmonotonicity": violations,
        "paired_effects": paired_effects,
        "counterexample": {"H": Hc.tolist(), "eigenvalues": np.linalg.eigvalsh(Hc).tolist(), "step": 1.0, "blocks": counterexample},
        "per_seed": rows,
    }
    path = Path(__file__).with_name("exp2_results.json")
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for s in summaries:
        print(s["regime"], s["r"], s["group_size"],
              "rhoPQ", round(s["rho_P_Q"]["mean"], 4),
              "rhoPdiag", round(s["rho_Pdiag_P"]["mean"], 4),
              "rhoQdiag", round(s["rho_Qdiag_Q"]["mean"], 4),
              "regretPQ", round(s["transfer_P_to_Q_regret"]["mean"], 4),
              "regretQdiag", round(s["Qdiag_to_Q_regret"]["mean"], 4))
    print("nonmonotonicity", violations)
    print("forward loss maximum absolute error", max_verification_error)


if __name__ == "__main__":
    main()

"""Experiment 3: parameterization, normalization and action-specific importance.

Only NumPy is required. Run `python exp3.py`; JSON is saved beside this file.
This is a synthetic, random, teacher-matched ReLU model, NOT a trained benchmark.

Pre-run falsifiable predictions:
H3a: c-rescaling changes raw-magnitude global rankings, whereas layer-mean
     normalization and exact action damages retain their rankings.
H3b: restoring magnitude scale invariance does not make pruning and quantization
     damages rank-equivalent (test Spearman and quantization allocation regret).
H3c: dividing actual damage by its layer mean can increase the cost of an
     equal-size, equal-count selection, even though it is scale-invariant.

Loss is 0.5 * mean_samples sum_outputs (f_changed - f_teacher)^2.
Single-weight damage is evaluated exactly, including ReLU crossings. Selection
uses calibration data only. Simultaneous-mask test damage is a secondary outcome;
sum of isolated damages is NOT asserted to equal simultaneous damage.
"""
import json
from pathlib import Path
import numpy as np

SEEDS = list(range(3000, 3030))
CS = [0.1, 1.0, 10.0]
N_CAL, N_TEST = 256, 2048
K = 51  # floor(0.20 * 256)


def rankdata(a):
    a = np.asarray(a)
    order = np.argsort(a, kind="stable")
    out = np.empty(a.size, dtype=float)
    start = 0
    while start < a.size:
        stop = start + 1
        while stop < a.size and a[order[stop]] == a[order[start]]:
            stop += 1
        out[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return out


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def quantize(W):
    s = np.max(np.abs(W)) / 3.0
    Q = s * np.clip(np.rint(W / s), -3, 3)
    # Remove endpoint floating-point artifacts; not a clipping/tuning heuristic.
    return np.where(np.abs(Q-W) < 1e-14*np.max(np.abs(W)), W, Q)


def forward(X, U, V):
    return np.maximum(X @ U.T, 0) @ V.T


def exact_single_damages(X, U, V, dU, dV):
    Z = X @ U.T
    A = np.maximum(Z, 0)
    result_u = np.empty_like(U)
    for h in range(U.shape[0]):
        # Each column corresponds to perturbing one distinct input weight.
        change = np.maximum(Z[:, h, None] + X*dU[h], 0) - A[:, h, None]
        result_u[h] = 0.5*np.mean(change**2, axis=0)*np.sum(V[:, h]**2)
    result_v = 0.5*(dV**2)*np.mean(A**2, axis=0)[None, :]
    return np.concatenate([result_u.ravel(), result_v.ravel()])


def layer_normalize(scores):
    return np.concatenate([x / np.mean(x) for x in np.split(scores, 2)])


def bottom(scores):
    return np.argsort(scores, kind="stable")[:K]


def overlap(a, b):
    # Fraction of selected entries retained, not Jaccard.
    return float(np.intersect1d(bottom(a), bottom(b)).size / K)


def apply_mask(U, V, indices, mode):
    w = np.concatenate([U.ravel(), V.ravel()])
    target = (np.zeros_like(w) if mode == "prune" else
              np.concatenate([quantize(U).ravel(), quantize(V).ravel()]))
    w[indices] = target[indices]
    return w[:128].reshape(U.shape), w[128:].reshape(V.shape)


def summarize(values):
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    half = float(1.96*x.std(ddof=1)/np.sqrt(len(x)))
    return {"mean": mean, "ci95_low": mean-half, "ci95_high": mean+half,
            "n_seeds": int(len(x))}


def main():
    rows, checks = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        U0 = rng.normal(size=(16, 8)) / np.sqrt(8)
        V0 = rng.normal(size=(8, 16)) / np.sqrt(16)
        Xc = rng.normal(size=(N_CAL, 8))
        Xt = rng.normal(size=(N_TEST, 8))
        Yt = forward(Xt, U0, V0)
        cache = {}
        for c in CS:
            U, V = c*U0, V0/c
            P = exact_single_damages(Xc, U, V, -U, -V)
            Q = exact_single_damages(Xc, U, V, quantize(U)-U, quantize(V)-V)
            m = np.concatenate([U.ravel()**2, V.ravel()**2])
            scores = {"magnitude": m, "magnitude_layermean": layer_normalize(m),
                      "pruning_damage": P, "pruning_damage_layermean": layer_normalize(P),
                      "quantization_damage": Q, "quantization_damage_layermean": layer_normalize(Q)}
            cache[c] = {"scores": scores, "P": P, "Q": Q}
            oracle_q = float(Q[bottom(Q)].sum())
            oracle_p = float(P[bottom(P)].sum())
            for name, score in scores.items():
                idx = bottom(score)
                Up, Vp = apply_mask(U, V, idx, "prune")
                Uq, Vq = apply_mask(U, V, idx, "quantize")
                rows.append({"seed": seed, "c": c, "score": name,
                             "rho_P": spearman(score, P), "rho_Q": spearman(score, Q),
                             "isolated_Q_cost_ratio": float(Q[idx].sum()/oracle_q),
                             "isolated_P_cost_ratio": float(P[idx].sum()/oracle_p),
                             "test_joint_Q_loss": float(0.5*np.mean(np.sum((forward(Xt,Uq,Vq)-Yt)**2,axis=1))),
                             "test_joint_P_loss": float(0.5*np.mean(np.sum((forward(Xt,Up,Vp)-Yt)**2,axis=1))),
                             "Q_mean_layer1_over_layer2": float(Q[:128].mean()/Q[128:].mean()),
                             "P_mean_layer1_over_layer2": float(P[:128].mean()/P[128:].mean())})
            checks.append({"seed":seed,"c":c,
                           "function_max_abs_error":float(np.max(np.abs(forward(Xt,U,V)-Yt)))})
        for row in rows[-len(CS)*6:]:
            base = cache[1.0]["scores"][row["score"]]
            cur = cache[row["c"]]["scores"][row["score"]]
            row["cross_c_rho"] = spearman(base,cur)
            row["cross_c_bottom_retention"] = overlap(base,cur)
        for c in CS:
            for task in ["P","Q"]:
                checks.append({"seed":seed,"c":c,"task":task,
                               "damage_max_abs_error":float(np.max(np.abs(cache[c][task]-cache[1.0][task])))})
        # Verify analytic single-weight evaluation against actual forward passes.
        for task, mode in [("P","prune"),("Q","quantize")]:
            idx = int(rng.integers(256))
            Ua, Va = apply_mask(U0,V0,[idx],mode)
            actual = 0.5*np.mean(np.sum((forward(Xc,Ua,Va)-forward(Xc,U0,V0))**2,axis=1))
            predicted = cache[1.0][task][idx]
            assert np.isclose(actual,predicted,atol=1e-12,rtol=1e-10)
    metrics = ["rho_P","rho_Q","isolated_Q_cost_ratio","isolated_P_cost_ratio",
               "test_joint_Q_loss","test_joint_P_loss","cross_c_rho","cross_c_bottom_retention",
               "Q_mean_layer1_over_layer2","P_mean_layer1_over_layer2"]
    summary = []
    for c in CS:
        for name in rows[0:6]:
            score = name["score"]
            group = [r for r in rows if r["c"]==c and r["score"]==score]
            summary.append({"c":c,"score":score,**{m:summarize([r[m] for r in group]) for m in metrics}})
    result = {"design":{"seeds":SEEDS,"calibration_samples":N_CAL,"test_samples":N_TEST,
                        "U_shape":[16,8],"V_shape":[8,16],"weight_distribution":"U_ij~N(0,1/8), V_ij~N(0,1/16)",
                        "input_distribution":"independent standard normal",
                        "teacher":"the same uncompressed randomly initialized network; no fitting",
                        "loss":"0.5 * mean_samples sum_outputs squared difference from teacher",
                        "quantizer":"signed symmetric 3-bit, integer levels -3..3; maxabs/3 scale frozen per layer",
                        "compression_count":K,"total_weights":256,"rescalings":CS,
                        "ci":"mean +/- 1.96 * sample std / sqrt(30); independent random network seeds",
                        "selection_cost":"sum of isolated calibration damages; exact oracle for this additive surrogate only",
                        "tie_handling":"average ranks; stable weight index for selection ties"},
              "summary":summary,"rows":rows,"checks":checks,
              "versions":{"numpy":np.__version__}}
    Path(__file__).with_name("exp3_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    for item in summary:
        print(item["c"],item["score"],"rhoQ",round(item["rho_Q"]["mean"],4),
              "Qratio",round(item["isolated_Q_cost_ratio"]["mean"],4),
              "retention",round(item["cross_c_bottom_retention"]["mean"],4),
              "jointQ",round(item["test_joint_Q_loss"]["mean"],6))
    print("max function error",max(x.get("function_max_abs_error",0) for x in checks))
    print("max damage error",max(x.get("damage_max_abs_error",0) for x in checks))


if __name__ == "__main__":
    main()

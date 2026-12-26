"""EXPLORATORY (DEVIATIONS.md, item 10): no correction, conversion with paired-sample differences, or re-estimation of
the intercept in a local sample. Run from the repository root: python paired_prediction/exploratory_correction.py"""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "paired_prediction")
import numpy as np, pandas as pd, os
import evaluate as ev
from joblib import Parallel, delayed
fm = {"__name__": "fm"}; exec(open("paired_prediction/fit_models.py").read(), fm)
base, CHEM, LAB, PCT = fm["base"], fm["CHEM"], fm["LAB"], fm["PCT"]
S = pd.concat([pd.read_csv(ev.RES + f) for f in os.listdir(ev.RES) if f.startswith("settings_")])
KEYS = {"logistic": dict(C=float), "boosting": dict(max_leaf_nodes=int, max_iter=int), "forest": dict(min_samples_leaf=int), "neural": dict(hidden_layer_sizes=eval, alpha=float)}
def setting(m, c, o):
    q = S[(S.comparison == c) & (S.outcome == o) & (S.features == "LAB") & S[list(KEYS[m])].notna().all(axis=1)]
    assert len(q) == 1, (m, c, o); return {k: f(q[k].iloc[0]) for k, f in KEYS[m].items()}
NS, B = (100, 200, 500, 1000, 2000), 500
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); inv = lambda x: 1 / (1 + np.exp(-x))
def intercept(lp, y):                                    # Newton steps: expected cases = observed cases (0.5 if none)
    t, a = max(y.sum(), 0.5), 0.0
    for _ in range(50):
        q = inv(lp + a); s = (t - q.sum()) / (q * (1 - q)).sum(); a += np.clip(s, -1, 1)
        if abs(s) < 1e-8: break
    return a
def job(m, c, k, o):
    z = ev.P[m, c, o]; d, v = base.loc[z["dev_idx"], LAB], base.loc[z["val_idx"], LAB].copy(); y = z["y_val"]; n = len(y)
    ms = fm["fit"](m, setting(m, c, o), d, z["y_dev"]); assert np.abs(fm["pred"](ms, v) - z["LAB_val"]).max() < 1e-6
    v[CHEM] = v[CHEM].values / np.array([1 + PCT[k][a] / 100 for a in CHEM]); p2 = fm["pred"](ms, v)
    ones = np.ones(ev.N); oe = lambda p: np.log(ev.sums(z["val_idx"], y, ones) / ev.sums(z["val_idx"], p, ones))
    r = {"none": oe(z["LAB_val"]), "paired": oe(p2)}; lp = logit(z["LAB_val"]); L = {}
    for s in NS:
        e = np.zeros((B, 2))
        for b in range(B):
            q = np.random.default_rng([20261229, s, b]).permutation(n); i, t = q[:s], q[s:]; a = intercept(lp[i], y[i])
            e[b] = np.log(y[t].sum() / inv(lp[t] + a).sum()), np.log(y[t].sum() / z["LAB_val"][t].sum())
        L[s] = e
    return r, L
rows, comb = [], []
for c, k in (("change1", 1), ("change2", 2)):
    ks = [(m, o) for m in ev.MODELS for o in ev.PRIMARY]; res = Parallel(2)(delayed(job)(m, c, k, o) for m, o in ks)
    sets = {"three outcomes": ks} | {o: [x for x in ks if x[1] == o] for o in ev.PRIMARY}
    for nm, kk in sets.items():
        R_ = [res[ks.index(x)] for x in kk]
        for w in ("none", "paired"):
            a = np.array([r[w] for r, _ in R_]); rows.append(dict(comparison=c, outcome=nm, correction=w, n=0, mean_abs_ln_OE=ev.s(np.abs(a).mean(0)), geometric_mean_OE="%.3f" % np.exp(a[:, 0].mean())))
        rows.append(dict(comparison=c, outcome=nm, correction="none minus paired", n=0, mean_abs_ln_OE=ev.s(np.mean([np.abs(r["none"]) - np.abs(r["paired"]) for r, _ in R_], 0))))
        for s in NS:
            e = np.array([L[s] for _, L in R_]); x = np.abs(e[:, :, 0]).mean(0); y0 = np.abs(e[:, :, 1]).mean(0); q = np.percentile(x, [2.5, 97.5])
            rows.append(dict(comparison=c, outcome=nm, correction="local", n=s, mean_abs_ln_OE="%.3f (%.3f to %.3f)" % (x.mean(), *q), geometric_mean_OE="%.3f" % np.exp(e[:, :, 0].mean()), better_than_none_pct=round(100 * np.mean(np.abs(e[:, :, 0]) < np.abs(e[:, :, 1])), 1)))
    for (m, o), (r, L) in zip(ks, res): comb.append(dict(comparison=c, model=m, outcome=o, OE_none=round(np.exp(r["none"][0]), 3), OE_paired=round(np.exp(r["paired"][0]), 3), **{f"local_{s}": round(np.abs(L[s][:, 0]).mean(), 3) for s in NS}))
r = pd.DataFrame(rows); r.to_csv(ev.RES + "exploratory_correction.csv", index=False); print(r.to_string()); q = pd.DataFrame(comb); q.to_csv(ev.RES + "exploratory_correction_combinations.csv", index=False); print(q.to_string())

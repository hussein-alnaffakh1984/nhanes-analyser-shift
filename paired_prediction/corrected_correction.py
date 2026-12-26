"""DEVIATIONS.md, item 11: ways to correct the models, extended version of item 10. Run after corrected_measure.py."""
import sys, io, contextlib, warnings; warnings.filterwarnings("ignore"); sys.argv = [sys.argv[0], "full"]; sys.path.insert(0, "paired_prediction")
import numpy as np, pandas as pd, os
from joblib import Parallel, delayed
src = open("paired_prediction/exploratory_population_adjustment.py").read().split("rows, bal = [], []")[0].replace("R = 500", "R = 1"); g = {"__name__": "adj"}
with contextlib.redirect_stdout(io.StringIO()): exec(src, g)
ev, weights, D = g["ev"], g["weights"], g["D"]; fm = {"__name__": "fm"}; exec(open("paired_prediction/fit_models.py").read(), fm)
base, CHEM, LAB, PCT = fm["base"], fm["CHEM"], fm["LAB"], fm["PCT"]
S = pd.concat([pd.read_csv(ev.RES + f) for f in os.listdir(ev.RES) if f.startswith("settings_")])
KEYS = {"logistic": dict(C=float), "boosting": dict(max_leaf_nodes=int, max_iter=int), "forest": dict(min_samples_leaf=int), "neural": dict(hidden_layer_sizes=eval, alpha=float)}
def setting(m, c, o):
    q = S[(S.comparison == c) & (S.outcome == o) & (S.features == "LAB") & S[list(KEYS[m])].notna().all(axis=1)]; assert len(q) == 1; return {k: f(q[k].iloc[0]) for k, f in KEYS[m].items()}
NS, B = (100, 200, 500, 1000, 2000), 500
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); inv = lambda x: 1 / (1 + np.exp(-np.clip(x, -30, 30)))
def intercept(lp, y):
    t, a = max(y.sum(), 0.5), 0.0
    for _ in range(50):
        q = inv(lp + a); s = (t - q.sum()) / (q * (1 - q)).sum(); a += np.clip(s, -1, 1)
        if abs(s) < 1e-8: break
    return a
def both(lp, y):                                         # intercept and slope, ridge 1e-3 for stability
    b = np.array([0.0, 1.0]); X = np.column_stack([np.ones(len(lp)), lp])
    for _ in range(50):
        q = inv(X @ b); H = (X * (q * (1 - q))[:, None]).T @ X + 1e-3 * np.eye(2); s = np.linalg.solve(H, X.T @ (y - q) - 1e-3 * (b - [0, 1])); b = b + np.clip(s, -1, 1)
        if np.abs(s).max() < 1e-8: break
    return b
def job(m, c, k, o):
    z = ev.P[m, c, o]; d, v = base.loc[z["dev_idx"], LAB], base.loc[z["val_idx"], LAB]; y = z["y_val"].astype(float); n = len(y); cl = ev.cl[z["val_idx"]]
    ms = fm["fit"](m, setting(m, c, o), d, z["y_dev"]); assert np.abs(fm["pred"](ms, v) - z["LAB_val"]).max() < 1e-6
    w = weights(z["dev_idx"], z["val_idx"], o)[0][0]; A = np.column_stack([D[a].fillna(D[a].median()).values for a in CHEM]); fac = (w @ A[z["val_idx"]]) / w.sum() / A[z["dev_idx"]].mean(0)
    def conv(f): x = v.copy(); x[CHEM] = x[CHEM].values / f; return fm["pred"](ms, x)
    ones = np.ones(ev.N); oe = lambda p: np.log(ev.sums(z["val_idx"], y, ones) / ev.sums(z["val_idx"], p, ones))
    r = {"none": oe(z["LAB_val"]), "paired": oe(conv(np.array([1 + PCT[k][a] / 100 for a in CHEM]))), "population": oe(conv(fac))}; lp = logit(z["LAB_val"]); L = {}
    order = {}
    for des in ("random", "clustered"):
        for s in NS:
            e = np.zeros((B, 3)); ncase = np.zeros(B)
            for b in range(B):
                rg = np.random.default_rng([20261230, s, b])
                if des == "random": q = np.argsort(rg.random(ev.N)[z["val_idx"]])                 # the same people for every outcome and model
                else: q = np.lexsort((rg.random(ev.N)[z["val_idx"]], rg.permutation(ev.cl.max() + 1)[cl]))      # whole sampling units, one after another
                i, t = q[:s], q[s:]; O = np.log(y[t].sum()); f = lambda p: O - np.log(p.sum()); bb = both(lp[i], y[i])
                e[b] = f(z["LAB_val"][t]), f(inv(lp[t] + intercept(lp[i], y[i]))), f(inv(bb[0] + bb[1] * lp[t])); ncase[b] = y[i].sum()
            L[des, s] = (e, ncase.mean())
    return r, L
rows = []
for c, k in (("change1", 1), ("change2", 2)):
    ks = [(m, o) for m in ev.MODELS for o in ev.PRIMARY]; res = Parallel(2)(delayed(job)(m, c, k, o) for m, o in ks)
    for nm, kk in ({"three outcomes": ks} | {o: [x for x in ks if x[1] == o] for o in ev.PRIMARY}).items():
        R_ = [res[ks.index(x)] for x in kk]; a0 = np.array([np.abs(r["none"]) for r, _ in R_])
        for w in ("none", "paired", "population"):
            a = np.array([np.abs(r[w]) for r, _ in R_]); rows.append(dict(comparison=c, outcome=nm, correction=w, error=ev.s(a.mean(0)), minus_none=ev.s((a - a0).mean(0)) if w != "none" else ""))
        for des in ("random", "clustered"):
            for s in NS:
                e = np.abs(np.array([L[des, s][0] for _, L in R_])); mean = e.mean(0)          # repeat x method
                for j, w in ((1, "intercept"), (2, "intercept and slope")):
                    x = mean[:, j]; rows.append(dict(comparison=c, outcome=nm, correction=w, design=des, n=s, cases=round(np.mean([L[des, s][1] for _, L in R_]), 0), error="%.3f (%.3f to %.3f)" % (x.mean(), *np.percentile(x, [2.5, 97.5])),
                        better_pct=round(100 * np.mean(x < mean[:, 0])), better_than_paired_pct=round(100 * np.mean(x < np.mean([np.abs(r["paired"][0]) for r, _ in R_])))))
r = pd.DataFrame(rows); r.to_csv(ev.RES + "corrected_correction.csv", index=False); print(r.to_string())

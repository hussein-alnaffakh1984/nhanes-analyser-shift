"""DEVIATIONS.md, item 14: how often re-estimating the intercept in a local sample reduces the error of a single model.
Same samples as corrected_correction.py. Run after it, from the repository root."""
import sys, numpy as np, pandas as pd
s = open("paired_prediction/corrected_correction.py").read(); exec(s[:s.index("def job(")])
rows = []
for c in ("change1", "change2"):
    E = {}
    for m in ev.MODELS:
        for o in ev.PRIMARY:
            z = ev.P[m, c, o]; y = z["y_val"].astype(float); cl = ev.cl[z["val_idx"]]; p0 = z["LAB_val"]; lp = logit(p0)
            for des in ("random", "clustered"):
                for n in NS:
                    e = np.zeros((B, 2))
                    for b in range(B):
                        rg = np.random.default_rng([20261230, n, b])
                        q = np.argsort(rg.random(ev.N)[z["val_idx"]]) if des == "random" else np.lexsort((rg.random(ev.N)[z["val_idx"]], rg.permutation(ev.cl.max() + 1)[cl]))
                        a, t = q[:n], q[n:]; O = np.log(y[t].sum())
                        e[b] = abs(O - np.log(p0[t].sum())), abs(O - np.log(inv(lp[t] + intercept(lp[a], y[a])).sum()))
                    E[m, o, des, n] = e
    for des in ("random", "clustered"):
        for n in NS:
            share = {k: 100 * (E[k + (des, n)][:, 1] < E[k + (des, n)][:, 0]).mean() for k in [(m, o) for m in ev.MODELS for o in ev.PRIMARY]}
            rows.append(dict(comparison=c, design=des, n=n, single_model_better=np.mean(list(share.values())), **{o: np.mean([share[m, o] for m in ev.MODELS]) for o in ev.PRIMARY}))
pd.DataFrame(rows).round(2).to_csv("paired_prediction/results/single_model_recalibration.csv", index=False)

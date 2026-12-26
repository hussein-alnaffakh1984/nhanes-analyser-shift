"""EXPLORATORY (DEVIATIONS.md, item 13): effect of an analyser change and of corrections on classification and net benefit. Run from the repository root."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
src = open("paired_prediction/corrected_correction.py").read().split("def job(")[0]; exec(src)
N_LOCAL, REP, K3 = 500, 200, (1.0, 0.5, 1.5)
one = np.ones(ev.N)
def job(m, c, k, o):
    z = ev.P[m, c, o]; d, v = base.loc[z["dev_idx"], LAB], base.loc[z["val_idx"], LAB]; y = z["y_val"].astype(float); n = len(y)
    ms = fm["fit"](m, setting(m, c, o), d, z["y_dev"]); assert np.abs(fm["pred"](ms, v) - z["LAB_val"]).max() < 1e-6
    x = v.copy(); x[CHEM] = x[CHEM].values / np.array([1 + PCT[k][a] / 100 for a in CHEM]); P = {"none": z["LAB_val"], "paired": fm["pred"](ms, x)}; out = {}
    nd, nv = ev.sums(z["dev_idx"], np.ones(len(d)), one), ev.sums(z["val_idx"], np.ones(n), one)
    for q in K3:
        t = q * z["y_dev"].mean(); w = t / (1 - t); a, b = z["LAB_dev_none"] >= t, z["LAB_dev_mean"] >= t; r = {"threshold": np.full(ev.R + 1, t)}
        dv = lambda f: 1000 * ev.sums(z["dev_idx"], f.astype(float), one) / nd; r["dev_up"], r["dev_down"] = dv(b & ~a), dv(a & ~b); r["dev_changed"] = r["dev_up"] + r["dev_down"]
        r["dev_case_changed"] = dv((a != b) & (z["y_dev"] == 1))
        vv = lambda f: 1000 * ev.sums(z["val_idx"], f.astype(float), one) / nv; r["cases"] = vv(y == 1)
        for h, p in P.items():
            g = p >= t; r[h + "_above"], r[h + "_tp"], r[h + "_fp"] = vv(g), vv(g & (y == 1)), vv(g & (y == 0)); r[h + "_nb"] = r[h + "_tp"] - w * r[h + "_fp"]
        r["paired_minus_none_nb"] = r["paired_nb"] - r["none_nb"]; r["paired_minus_none_tp"] = r["paired_tp"] - r["none_tp"]; r["paired_minus_none_fp"] = r["paired_fp"] - r["none_fp"]
        lp = logit(P["none"]); L = np.zeros((REP + 1, 3))
        for j in range(1, REP + 1):
            i = np.argsort(np.random.default_rng([20261230, N_LOCAL, j]).random(ev.N)[z["val_idx"]]); s, e = i[:N_LOCAL], i[N_LOCAL:]; ne = len(e)
            h1, h0 = inv(lp[e] + intercept(lp[s], y[s])) >= t, P["none"][e] >= t; tp = 1000 * ((h1 & (y[e] == 1)).sum() - (h0 & (y[e] == 1)).sum()) / ne; fp = 1000 * ((h1 & (y[e] == 0)).sum() - (h0 & (y[e] == 0)).sum()) / ne; L[j] = tp - w * fp, tp, fp
        L[0] = L[1:].mean(0); out[q] = (r, L)
    return out
rows = []; f1 = lambda a: "%.1f (%.1f to %.1f)" % (a[0], *np.percentile(a[1:], [2.5, 97.5]))
for c, k in (("change1", 1), ("change2", 2)):
    ks = [(m, o) for m in ev.MODELS for o in ev.PRIMARY]; res = Parallel(2)(delayed(job)(m, c, k, o) for m, o in ks)
    for q in K3:
        sets = {"three outcomes": ks} | {o: [x for x in ks if x[1] == o] for o in ev.PRIMARY} | {"model: " + m: [x for x in ks if x[0] == m] for m in ev.MODELS}
        for nm, kk in sets.items():
            S_ = [res[ks.index(x)][q] for x in kk]; d = dict(comparison=c, threshold_factor=q, set=nm)
            for key in S_[0][0]: d[key] = f1(np.mean([s[0][key] for s in S_], 0)) if key != "threshold" else round(float(np.mean([s[0][key][0] for s in S_])), 3)
            for j, key in enumerate(("nb", "tp", "fp")): x = np.mean([s[1][:, j] for s in S_], 0); d["local500_minus_none_" + key] = f1(x)
            d["local500_better_pct"] = round(100 * np.mean(np.mean([s[1][1:, 0] for s in S_], 0) > 0)); rows.append(d)
r = pd.DataFrame(rows); r.to_csv(ev.RES + "decision_effect.csv", index=False)
print(r[(r.threshold_factor == 1)].T.to_string()); print(r[(r.threshold_factor != 1) & (r.set == "three outcomes")].T.to_string())

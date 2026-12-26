"""EXPLORATORY (DEVIATIONS.md, item 9): simulation with the adjusted population change of each analyte instead of the
paired-sample difference. Run from the repository root: python paired_prediction/exploratory_source.py"""
import sys, warnings; warnings.filterwarnings("ignore"); sys.argv = [sys.argv[0], "full"]; sys.path.insert(0, "paired_prediction")
import numpy as np, pandas as pd, contextlib, io, os
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
src = open("paired_prediction/exploratory_population_adjustment.py").read().split("rows, bal = [], []")[0].replace("R = 500", "R = 200")
g = {"__name__": "adj"}
with contextlib.redirect_stdout(io.StringIO()): exec(src, g)
ev, W, weights, D, R = g["ev"], g["W"], g["weights"], g["D"], g["R"]
fm = {"__name__": "fm"}; exec(open("paired_prediction/fit_models.py").read(), fm)
base, CHEM, LAB, PCT = fm["base"], fm["CHEM"], fm["LAB"], fm["PCT"]
assert (base.index == D.index).all() and np.allclose(base.sodium_si.fillna(0), D.sodium_si.fillna(0))
S = pd.concat([pd.read_csv(ev.RES + f) for f in os.listdir(ev.RES) if f.startswith("settings_")])
KEYS = {"logistic": dict(C=float), "boosting": dict(max_leaf_nodes=int, max_iter=int), "forest": dict(min_samples_leaf=int), "neural": dict(hidden_layer_sizes=eval, alpha=float)}
def setting(m, c, o):
    q = S[(S.comparison == c) & (S.outcome == o) & (S.features == "LAB") & S[list(KEYS[m])].notna().all(axis=1)]
    q = q[q["C"].isna()] if m != "logistic" else q
    if m == "forest": q = q[q.max_leaf_nodes.isna()]
    assert len(q) == 1, (m, c, o, len(q)); return {k: f(q[k].iloc[0]) for k, f in KEYS[m].items()}

rng = np.random.default_rng(20261228); SPL = 10
out, shifts = {}, []
def job(m, c, o, facs):
    """expected cases (weighted by every replicate) for each vector of analyte factors; first = unchanged"""
    z = ev.P[m, c, o]; d = base.loc[z["dev_idx"], LAB]; y = z["y_dev"]; prm = setting(m, c, o); P = np.zeros((len(facs), len(d)))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=fm["SEED"]).split(d, y):
        ms = fm["fit"](m, prm, d.iloc[tr], y[tr]); x0 = d.iloc[te]
        for i, f in enumerate(facs):
            x = x0.copy(); x[CHEM] = x[CHEM].values * f; P[i, te] = fm["pred"](ms, x)
    assert np.abs(P[0] - z["LAB_dev_none"]).max() < 1e-6, "refit differs from the stored model"
    return P
for c, k in (("change1", 1), ("change2", 2)):
    z = ev.P["logistic", c, "kidney"]; dv, vl = z["dev_idx"], z["val_idx"]; pw, _ = weights(dv, vl, None)
    A = np.column_stack([D[a].fillna(D[a].median()).values for a in CHEM])
    fac = lambda wv, wd: (wv @ A[vl]) / wv.sum(-1, keepdims=True) / ((wd @ A[dv]) / wd.sum(-1, keepdims=True))
    F = fac(W[:, vl] * pw, W[:, dv])                                   # replicate x analyte
    st = D.strata.values[vl].astype(int); cl = ev.cl[vl]; half = []
    for s in range(SPL):                                               # one of the sampling units of each stratum in each half
        h = np.zeros(len(vl), bool)
        for q in np.unique(st):
            u = rng.permutation(np.unique(cl[st == q])); h |= np.isin(cl, u[:max(1, len(u) // 2)]) & (st == q)
        half += [h, ~h]
    H = np.vstack([fac((pw[0] * h)[None], np.ones((1, len(dv)))) for h in half])
    paired = np.array([1 + PCT[k][a] / 100 for a in CHEM])
    facs = np.vstack([np.ones(15), paired, F, H])
    res = Parallel(2)(delayed(job)(m, c, o, facs) for m in ev.MODELS for o in ev.PRIMARY)
    acc = {n: [] for n in ("paired", "population", "observed", "half_sim", "half_obs")}; i = 0
    pwo = {o: weights(ev.P["logistic", c, o]["dev_idx"], ev.P["logistic", c, o]["val_idx"], o)[0] for o in ev.PRIMARY}
    for m in ev.MODELS:
        for o in ev.PRIMARY:
            P = res[i]; i += 1; z = ev.P[m, c, o]; dd, vv = z["dev_idx"], z["val_idx"]; wd = W[:, dd]; e0 = wd @ P[0]
            acc["paired"].append(np.log(e0 / (wd @ P[1]))); acc["population"].append(np.log(e0 / (wd * P[2:R + 3]).sum(1)))
            acc["half_sim"].append(np.log(P[0].sum() / P[R + 3:].sum(1)))
            f, fh = {}, {}
            for fs in ("T0", "LAB"):
                ww = W[:, vv] * pwo[o]; od = (wd @ z["y_dev"]) / (wd @ z[fs + "_dev_none"]); f[fs] = np.log((ww @ z["y_val"]) / (ww @ z[fs + "_val"]) / od)
                full = pd.Series(range(len(vl)), index=vl); hh = np.array([(~h)[full[vv].values] for h in half]) * pwo[o][0]
                fh[fs] = np.log((hh @ z["y_val"]) / (hh @ z[fs + "_val"]) / od[0])
            acc["observed"].append(f["LAB"] - f["T0"]); acc["half_obs"].append(fh["LAB"] - fh["T0"])
    a = {n: np.array(v) for n, v in acc.items()}                       # combination x replicate
    e1, e2 = np.abs(a["paired"] - a["observed"]).mean(0), np.abs(a["population"] - a["observed"]).mean(0)
    he = np.abs(a["half_sim"] - a["half_obs"]).mean(0); hp = np.abs(a["paired"][:, :1] - a["half_obs"]).mean(0)
    for n in ("paired", "population", "observed"): shifts.append(dict(comparison=c, quantity="mean ln ratio, " + n, value=ev.s(a[n].mean(0)), ratio="%.3f (%.3f to %.3f)" % (np.exp(a[n].mean(0)[0]), *np.exp(ev.ci(a[n].mean(0))))))
    shifts += [dict(comparison=c, quantity="error, paired-sample differences", value=ev.s(e1)), dict(comparison=c, quantity="error, population changes", value=ev.s(e2)),
               dict(comparison=c, quantity="error, no change", value=ev.s(np.abs(a["observed"]).mean(0))), dict(comparison=c, quantity="error reduction", value=ev.s(e1 - e2)),
               dict(comparison=c, quantity="split halves: mean error, population changes", value="%.3f (range %.3f to %.3f)" % (he.mean(), he.min(), he.max())),
               dict(comparison=c, quantity="split halves: mean error, paired-sample differences", value="%.3f (range %.3f to %.3f)" % (hp.mean(), hp.min(), hp.max())),
               dict(comparison=c, quantity="split halves: population changes closer", value=f"{int((he < hp).sum())} of {2 * SPL}"),
               dict(comparison=c, quantity="split halves: mean ln ratio, simulated / observed", value="%.3f / %.3f" % (a["half_sim"].mean(), a["half_obs"].mean()))]
    j = 0
    for m in ev.MODELS:
        for o in ev.PRIMARY: out[c, m, o] = [np.exp(a[n][j, 0]) for n in ("paired", "population", "observed")]; j += 1
r = pd.DataFrame(shifts); r.to_csv(ev.RES + "exploratory_source.csv", index=False); print(r.to_string())
t = pd.DataFrame([(*k, *np.round(v, 3)) for k, v in out.items()], columns=["comparison", "model", "outcome", "simulated_paired", "simulated_population", "observed_adjusted"]); t.to_csv(ev.RES + "exploratory_source_combinations.csv", index=False); print(t.to_string())

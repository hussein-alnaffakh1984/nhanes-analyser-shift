"""DEVIATIONS.md, item 11: change in O/E of the laboratory model itself. Run from the repository root (OMP_NUM_THREADS=1)."""
import sys, io, contextlib, warnings; warnings.filterwarnings("ignore"); sys.argv = [sys.argv[0], "full"]; sys.path.insert(0, "paired_prediction")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
src = open("paired_prediction/exploratory_population_adjustment.py").read().split("rows, bal = [], []")[0]; g = {"__name__": "adj"}
with contextlib.redirect_stdout(io.StringIO()): exec(src, g)
ev, W, weights, D = g["ev"], g["W"], g["weights"], g["D"]; ONE = np.ones(ev.N)
COMP = ("change1", "change2", "control1", "control2")
def pw(c, o):
    z = ev.P["logistic", c, "kidney" if o is None else o]; return weights(z["dev_idx"], z["val_idx"], o)[0]
jobs = [(c, o) for c in COMP for o in (*ev.PRIMARY, None)]; PW = dict(zip(jobs, Parallel(2, max_nbytes=None)(delayed(pw)(*j) for j in jobs)))
def change(c, m, o, how):
    z = ev.P[m, c, o]; vi, di = z["val_idx"], z["dev_idx"]
    if how == "adjusted":
        wv, wd = W[:, vi] * PW[c, o], W[:, di]; return np.log((wv @ z["y_val"]) / (wv @ z["LAB_val"])) - np.log((wd @ z["y_dev"]) / (wd @ z["LAB_dev_none"]))
    w = ev.SURVEY if how == "survey-weighted" else ONE
    return np.log(ev.sums(vi, z["y_val"], w) / ev.sums(vi, z["LAB_val"], w)) - np.log(ev.sums(di, z["y_dev"], w) / ev.sums(di, z["LAB_dev_none"], w))
rows, comb = [], []
for how in ("unadjusted", "survey-weighted", "adjusted"):
    for c in COMP:
        X = {(m, o): change(c, m, o, how) for m in ev.MODELS for o in ev.PRIMARY}; n = len(X["logistic", "kidney"]); w = ev.SURVEY if how == "survey-weighted" else ONE
        S = {k: ev.ln_sim(ev.P[k[0], c, k[1]], w)[:n] if c.startswith("change") else np.zeros(n) for k in X}
        sets = {"three outcomes": ev.PRIMARY, "without kidney function": ev.PRIMARY[:2]} | {o: [o] for o in ev.PRIMARY}
        for nm, os_ in sets.items():
            ks = [(m, o) for m in ev.MODELS for o in os_]; x, s = np.array([X[k] for k in ks]), np.array([S[k] for k in ks]); e0, e1 = np.abs(x).mean(0), np.abs(s - x).mean(0)
            r = dict(analysis=how, comparison=c, outcome=nm, ln_observed=ev.s(x.mean(0)), error_no_change=ev.s(e0))
            if c.startswith("change"): r |= dict(ln_simulated=ev.s(s.mean(0)), signed_difference=ev.s((s - x).mean(0)), error_simulation=ev.s(e1), gain=ev.s(e0 - e1))
            rows.append(r)
        for k in X: comb.append(dict(analysis=how, comparison=c, model=k[0], outcome=k[1], observed=np.exp(X[k][0]), lo=np.exp(ev.ci(X[k])[0]), hi=np.exp(ev.ci(X[k])[1]), simulated=np.exp(S[k][0])))
r = pd.DataFrame(rows); r.to_csv(ev.RES + "corrected_measure.csv", index=False); print(r[r.outcome.isin(["three outcomes", "without kidney function"]) | (r.analysis == "adjusted")].to_string())
pd.DataFrame(comb).round(4).to_csv(ev.RES + "corrected_measure_combinations.csv", index=False)

# analytes: paired mean difference, change in the mean expected from the CDC equations, adjusted population change (also in the controls)
fm = {"__name__": "fm"}; exec(open("paired_prediction/fit_models.py").read(), fm); base, CHEM, LAB, PCT = fm["base"], fm["CHEM"], fm["LAB"], fm["PCT"]; out, FAC = [], {}
for c in COMP:
    z = ev.P["logistic", c, "kidney"]; dv, vl = z["dev_idx"], z["val_idx"]; k = {"change1": 1, "change2": 2}.get(c); eq = fm["by_equation"](base.loc[dv], k) if k else None; ww = W[:, vl] * PW[c, None]; FAC[c] = {}
    for a in CHEM:
        x = D[a].fillna(D[a].median()).values; ch = 100 * ((ww @ x[vl]) / ww.sum(1) / ((W[:, dv] @ x[dv]) / W[:, dv].sum(1)) - 1); lo, hi = ev.ci(ch); FAC[c][a] = 1 + ch[0] / 100
        has = bool(k) and a in (fm["EQ"] if k == 1 else fm["EQL"]); e = 100 * (eq[a].mean() / base.loc[dv, a].mean() - 1) if has else np.nan
        best = e if has else (PCT[k][a] if k else np.nan)
        out.append(dict(comparison=c, analyte=fm["NAME"][a], paired=PCT[k][a] if k else np.nan, equation=round(e, 2), population=round(ch[0], 2), lo=round(lo, 2), hi=round(hi, 2), mean_difference_inside=bool(k and lo <= PCT[k][a] <= hi), equation_or_mean_inside=bool(k and lo <= best <= hi)))
q = pd.DataFrame(out); q.to_csv(ev.RES + "corrected_analytes.csv", index=False); print(q.to_string())
import json; json.dump(FAC, open(ev.RES + "population_factors.json", "w"), indent=1)

# description only: predictions after the population changes, against the change in expected risk, in the controls as well
from sklearn.model_selection import StratifiedKFold
import os; S_ = pd.concat([pd.read_csv(ev.RES + f) for f in os.listdir(ev.RES) if f.startswith("settings_")])
KEYS = {"logistic": dict(C=float), "boosting": dict(max_leaf_nodes=int, max_iter=int), "forest": dict(min_samples_leaf=int), "neural": dict(hidden_layer_sizes=eval, alpha=float)}
def setting(m, c, o):
    s = S_[(S_.comparison == c) & (S_.outcome == o) & (S_.features == "LAB") & S_[list(KEYS[m])].notna().all(axis=1)]; assert len(s) == 1; return {k: f(s[k].iloc[0]) for k, f in KEYS[m].items()}
def dec(c, m, o):
    z = ev.P[m, c, o]; d = base.loc[z["dev_idx"], LAB]; y = z["y_dev"]; e = 0.0
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=fm["SEED"]).split(d, y):
        ms = fm["fit"](m, setting(m, c, o), d.iloc[tr], y[tr]); x = d.iloc[te].copy(); x[CHEM] = x[CHEM].values * np.array([FAC[c][a] for a in CHEM]); e += fm["pred"](ms, x).sum()
    w = PW[c, o][0]; f = lambda s: np.log((w @ z[s + "_val"]) / w.sum() / z[s + "_dev_none"].mean())
    return dict(comparison=c, model=m, outcome=o, simulated_population=-np.log(e / z["LAB_dev_none"].sum()), expected_risk_change=-(f("LAB") - f("T0")))
t = pd.DataFrame(Parallel(2)(delayed(dec)(c, m, o) for c in COMP for m in ev.MODELS for o in ev.PRIMARY)); t.round(4).to_csv(ev.RES + "population_description.csv", index=False)
t["abs_diff"] = (t.simulated_population - t.expected_risk_change).abs(); print(t.groupby("comparison").mean(numeric_only=True).round(3).to_string())

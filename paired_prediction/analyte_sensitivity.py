"""EXPLORATORY (DEVIATIONS.md, item 12): change in O/E for a small bias in one analyte, model unchanged. Run from the repository root."""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "paired_prediction")
import numpy as np, pandas as pd, os
import evaluate as ev
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
fm = {"__name__": "fm"}; exec(open("paired_prediction/fit_models.py").read(), fm); base, CHEM, LAB, PCT = fm["base"], fm["CHEM"], fm["LAB"], fm["PCT"]
S = pd.concat([pd.read_csv(ev.RES + f) for f in os.listdir(ev.RES) if f.startswith("settings_")])
KEYS = {"logistic": dict(C=float), "boosting": dict(max_leaf_nodes=int, max_iter=int), "forest": dict(min_samples_leaf=int), "neural": dict(hidden_layer_sizes=eval, alpha=float)}
def setting(m, c, o):
    q = S[(S.comparison == c) & (S.outcome == o) & (S.features == "LAB") & S[list(KEYS[m])].notna().all(axis=1)]; assert len(q) == 1; return {k: f(q[k].iloc[0]) for k, f in KEYS[m].items()}
def job(c, m, o):
    z = ev.P[m, c, o]; d = base.loc[z["dev_idx"], LAB]; y = z["y_dev"]; k = {"change1": 1, "change2": 2}[c]
    sh = {(a, t): f for a in CHEM for t, f in (("+", 1.01), ("-", 0.99), ("paired", 1 + PCT[k][a] / 100))}; e = dict.fromkeys(sh, 0.0)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=fm["SEED"]).split(d, y):
        ms = fm["fit"](m, setting(m, c, o), d.iloc[tr], y[tr])
        for (a, t), f in sh.items(): x = d.iloc[te].copy(); x[a] = x[a] * f; e[a, t] += fm["pred"](ms, x).sum()
    e0 = z["LAB_dev_none"].sum(); L = {j: np.log(e0 / v) for j, v in e.items()}
    return [dict(comparison=c, model=m, outcome=o, analyte=fm["NAME"][a], paired_difference=PCT[k][a], pct_per_1=100 * (np.exp((L[a, "+"] - L[a, "-"]) / 2) - 1), pct_paired=100 * (np.exp(L[a, "paired"]) - 1)) for a in CHEM]
r = pd.DataFrame(sum(Parallel(2)(delayed(job)(c, m, o) for c in ("change1", "change2") for m in ev.MODELS for o in ev.PRIMARY), [])); r.round(4).to_csv(ev.RES + "analyte_sensitivity.csv", index=False)

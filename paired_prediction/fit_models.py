"""Step 1 of the analysis plan: fit the models and store predictions.

For every comparison, outcome and model type this script stores
  * out-of-fold predictions in the development data,
  * out-of-fold predictions after the paired-sample differences are applied to the held-out fold,
  * predictions in the validation period.
Model settings are chosen by five-fold cross-validated log loss in the development data only.
Run from the repository root:  python paired_prediction/fit_models.py <model> [comparison ...]
"""
import sys, os, json, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss

SEED = 20261226
OUT = "paired_prediction/predictions/"; os.makedirs(OUT, exist_ok=True); os.makedirs("res", exist_ok=True)
exec(open("revision.py").read().split("res={}")[0])          # df, base (creatinine on one scale), EQ, EQL, SI, SI2

CHEM = ["glucose_si","sodium_si","potassium_si","chloride_si","bicarbonate_si","albumin_si","total_protein_si","calcium_si",
        "phosphorus_si","uric_acid_si","cholesterol_si","triglycerides_si","alt_si","ast_si","alp_si"]
T0 = ["age","sex_female"]; LAB = T0 + CHEM
b = pd.read_csv("res_bm/aps_vs_bridging.csv").set_index("analyte")
NAME = dict(zip(CHEM, ["Glucose","Sodium","Potassium","Chloride","Total CO2","Albumin","Total protein","Calcium","Phosphate","Urate",
                       "Cholesterol","Triglycerides","ALT","AST","ALP"]))
PCT = {1: {c: b.J_mean_diff[NAME[c]] for c in CHEM}, 2: {c: b.L_mean_diff[NAME[c]] for c in CHEM}}

def by_mean(x, k, skip=()):
    x = x.copy()
    for c in CHEM:
        if c not in skip: x[c] = x[c] * (1 + PCT[k][c] / 100)
    return x

def by_equation(x, k):
    """Previous analyser -> new analyser: numerical inverse of the published (new -> previous) equations."""
    x = x.copy(); E, S = (EQ, SI) if k == 1 else (EQL, SI2)
    for c in CHEM:
        if c in E:
            u = x[c] / S[c]; g = np.linspace(max(u.min() * 0.3, 1e-3), u.max() * 2.0, 200001)
            f = np.asarray(E[c](g)); assert np.all(np.diff(f) > 0), c
            x[c] = np.interp(u, f, g) * S[c]; x.loc[u.isna(), c] = np.nan
    return x

Y = {"diabetes": base.diabetes_dx, "hypertension": base.hypertension_dx, "kidney": base.y, "albuminuria": base.albuminuria_ge30,
     "anaemia": pd.Series(np.where(base.sex_female == 1, base.hemoglobin_si < 120, base.hemoglobin_si < 130), index=base.index).astype(float).where(base.hemoglobin_si.notna())}
A, B_, C_ = "2011-2012", "2013-2014", "2015-2016"; P, L = "2017-2020", "2021-2023"
COMP = {"change1": ([A, B_, C_], P, [1]), "change2": ([P], L, [2]), "control1": ([A], B_, []), "control2": ([A, B_], C_, []),
        "cumulative": ([A, B_, C_], L, [1, 2])}

imp = lambda: SimpleImputer(strategy="median")
GRID = {
 "logistic": [dict(C=c) for c in (0.01, 0.1, 1, 10)],
 "boosting": [dict(max_leaf_nodes=m, max_iter=i) for m in (7, 15) for i in (100, 200)],
 "forest":   [dict(min_samples_leaf=m) for m in (5, 20, 50)],
 "neural":   [dict(hidden_layer_sizes=h, alpha=a) for h in ((16,), (32, 16)) for a in (0.01, 1.0)],
}
def make(name, prm, seed=SEED):
    if name == "logistic": return make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=5000, **prm))
    if name == "boosting": return make_pipeline(imp(), HistGradientBoostingClassifier(learning_rate=0.05, random_state=seed, **prm))
    if name == "forest":   return make_pipeline(imp(), RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=1, random_state=seed, **prm))
    if name == "neural":   return make_pipeline(imp(), StandardScaler(), MLPClassifier(batch_size=512, max_iter=40, tol=0, n_iter_no_change=1000, random_state=seed, **prm))
def fit(name, prm, X, y):
    seeds = [SEED + i for i in range(5)] if name == "neural" else [SEED]
    return [make(name, prm, s).fit(X, y) for s in seeds]
pred = lambda ms, X: np.mean([m.predict_proba(X)[:, 1] for m in ms], axis=0)

def run(name):
    log = []
    for cn, (dev, val, shifts) in COMP.items():
        for on, yy in Y.items():
            t = time.time(); ok = yy.notna()
            d = base[base.cycle.isin(dev) & ok]; v = base[(base.cycle == val) & ok]; yd = yy[d.index].astype(int).values
            folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(d, yd))
            out = dict(dev_idx=d.index.values, val_idx=v.index.values, y_dev=yd, y_val=yy[v.index].astype(int).values)
            for fs, F in (("T0", T0), ("LAB", LAB)):
                best = None
                for prm in GRID[name]:
                    o = np.zeros(len(d))
                    for tr, te in folds: o[te] = make(name, prm).fit(d[F].iloc[tr], yd[tr]).predict_proba(d[F].iloc[te])[:, 1]
                    ll = log_loss(yd, np.clip(o, 1e-6, 1 - 1e-6))
                    if best is None or ll < best[0]: best = (ll, prm)
                prm = best[1]; log.append(dict(comparison=cn, outcome=on, features=fs, logloss=round(best[0], 5), **{k: str(x) for k, x in prm.items()}))
                X = {"none": d[F]}
                if fs == "LAB" and shifts:
                    m, e = d, d
                    for k in shifts: m = by_mean(m, k); e = by_equation(e, k)
                    X["mean"], X["equation"] = m[F], e[F]
                    if len(shifts) == 1:
                        for c in CHEM: X["skip_" + c] = by_mean(d, shifts[0], (c,))[F]
                oof = {k: np.zeros(len(d)) for k in X}
                for tr, te in folds:
                    ms = fit(name, prm, d[F].iloc[tr], yd[tr])
                    for k, x in X.items(): oof[k][te] = pred(ms, x.iloc[te])
                for k in X: out[f"{fs}_dev_{k}"] = oof[k]
                out[f"{fs}_val"] = pred(fit(name, prm, d[F], yd), v[F])
            np.savez_compressed(f"{OUT}{name}_{cn}_{on}.npz", **out)
            print(name, cn, on, round(time.time() - t, 1), "s", flush=True)
    pd.DataFrame(log).to_csv(f"paired_prediction/results/settings_{name}{"_" + "_".join(sys.argv[2:]) if len(sys.argv) > 2 else ""}.csv", index=False)

if __name__ == "__main__":
    if len(sys.argv) > 2: COMP = {k: v for k, v in COMP.items() if k in sys.argv[2:]}     # optional subset of comparisons
    run(sys.argv[1])

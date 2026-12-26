"""EXPLORATORY (added after the primary results): does the 2021 disagreement remain when validation participants are
weighted to resemble the development participants?

Weights: odds of belonging to the development period from a logistic model with age (spline), sex, race/ethnicity,
diabetes, hypertension, fasting time, half-year of examination and age x sex, age x race terms.
The diagnosis that is the outcome is left out of its own weights. Weights are re-estimated in every bootstrap replicate (500).
Exam session is not used because it is missing for the whole 2021-2023 cycle.
With the argument "full", body mass index (spline), income-to-poverty ratio and education are added (missing values as a category).
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, "paired_prediction")
import evaluate as ev
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer
R = 500; D = ev.D; M = ev.M[:R + 1]; W = M[:, ev.cl]
e = pd.read_csv("extra_vars.csv").drop_duplicates("SEQN").set_index("SEQN").reindex(D.SEQN).reset_index()
sp = SplineTransformer(n_knots=6, degree=3, include_bias=False).fit_transform(D[["age"]])
cat = lambda s: pd.get_dummies(s.astype("object").where(s.notna(), "missing").astype(str), drop_first=True).values.astype(float)
fast = pd.cut(e.PHAFSTHR, [-1, 4, 8, 12, 100], labels=False)
sex, race = D.sex_female.values.reshape(-1, 1), cat(D.race_eth); age = ((D.age - 50) / 20).values.reshape(-1, 1)
BASE = np.hstack([sp, sex, race, cat(fast), cat(e.RIDEXMON), sp * sex, age * race])
FULL = "full" in sys.argv[1:]; TAG = "_full" if FULL else ""
if FULL:
    q = pd.read_csv("paired_prediction/participant_extra.csv").set_index("SEQN").reindex(D.SEQN).reset_index()
    bm = q.bmi.fillna(q.bmi.median()).clip(15, 60); print("missing BMI, income, education", pd.DataFrame(dict(c=D.cycle, b=q.bmi.isna(), i=q.income_ratio.isna(), e=q.education.isna())).groupby("c").mean().round(3))
    BASE = np.hstack([BASE, SplineTransformer(n_knots=5, degree=3, include_bias=False).fit_transform(bm.values.reshape(-1, 1)), q.bmi.isna().values.reshape(-1, 1).astype(float),
                      cat(pd.cut(q.income_ratio, [-1, 1, 2, 3, 4, 4.99, 6], labels=False)), cat(q.education.where(q.education < 6))])
DX = {"diabetes": cat(D.diabetes_dx), "hypertension": cat(D.hypertension_dx)}
print("missing fasting time / session (not used) / half-year, by cycle"); print(pd.DataFrame(dict(c=D.cycle, f=e.PHAFSTHR.isna(), s=e.PHDSESN.isna(), m=e.RIDEXMON.isna())).groupby("c").mean().round(3))

def weights(dev, val, skip):
    X = np.hstack([BASE] + [v for k, v in DX.items() if k != skip]); ix = np.r_[dev, val]; t = np.r_[np.ones(len(dev)), np.zeros(len(val))]
    Z = X[ix]; Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1); out = np.zeros((R + 1, len(val))); co = None
    m = LogisticRegression(C=10, max_iter=300, warm_start=True)
    for r in range(R + 1):
        m.fit(Z, t, sample_weight=W[r][ix]); p = np.clip(m.predict_proba(Z[len(dev):])[:, 1], 1e-4, 1 - 1e-4); w = p / (1 - p)
        w = np.minimum(w, np.quantile(w, 0.99)); out[r] = w / w.mean()
    return out, X

rows, bal = [], []
OBS, ADJ, SIM = {}, {}, {}
for c in ("change1", "change2", "control1", "control2"):
    for o in ev.PRIMARY:
        z = ev.P["logistic", c, o]; dv, vl = z["dev_idx"], z["val_idx"]; pw, X = weights(dv, vl, o)
        smd = lambda w: np.abs((X[dv].mean(0) - np.average(X[vl], axis=0, weights=w)) / np.where(X[dv].std(0) > 0, X[dv].std(0), 1)).max()
        bal.append(dict(comparison=c, outcome=o, max_std_diff_before=round(smd(np.ones(len(vl))), 3), max_std_diff_after=round(smd(pw[0]), 3), effective_n=int(pw[0].sum() ** 2 / (pw[0] ** 2).sum()), n=len(vl)))
        for m in ev.MODELS:
            z = ev.P[m, c, o]; k = (m, c, o); f = {}
            for fs in ("T0", "LAB"):
                ww = W[:, vl] * pw; od = (W[:, dv] @ z["y_dev"]) / (W[:, dv] @ z[fs + "_dev_none"])
                f[fs] = np.log((ww @ z["y_val"]) / (ww @ z[fs + "_val"]) / od)
            ADJ[k] = f["LAB"] - f["T0"]; OBS[k] = ev.ln_obs(z, np.ones(ev.N))[:R + 1]
            SIM[k] = ev.ln_sim(z, np.ones(ev.N))[:R + 1] if c.startswith("change") else np.zeros(R + 1)
for c in ("change1", "change2", "control1", "control2"):
    for nm, os_ in [("all three", ev.PRIMARY)] + [(o, [o]) for o in ev.PRIMARY]:
        ks = [(m, c, o) for m in ev.MODELS for o in os_]; mean = lambda T, g=lambda v: v: np.mean([g(T[k]) for k in ks], 0)
        err = np.mean([np.abs(SIM[k] - ADJ[k]) for k in ks], 0); none = mean(ADJ, np.abs)
        rows.append(dict(comparison=c, outcome=nm, ln_observed=ev.s(mean(OBS)), ln_observed_adjusted=ev.s(mean(ADJ)), ln_simulated=ev.s(mean(SIM)),
                         error_no_change=ev.s(none), error_simulation=ev.s(err), gain=ev.s(none - err), signed_difference=ev.s(mean(SIM) - mean(ADJ))))
pd.set_option("display.width", 260, "display.max_columns", 30)
r = pd.DataFrame(rows); b = pd.DataFrame(bal); r.to_csv(ev.RES + f"exploratory_population_adjustment{TAG}.csv", index=False); b.to_csv(ev.RES + f"exploratory_balance{TAG}.csv", index=False)
print(b.to_string()); print(r.to_string())

# analyte by analyte: adjusted mean change versus paired-sample difference
p = pd.read_csv("res_bm/aps_vs_bridging.csv").set_index("analyte"); nm = dict(glucose="Glucose", sodium="Sodium", potassium="Potassium", chloride="Chloride", bicarbonate="Total CO2", albumin="Albumin", total_protein="Total protein", calcium="Calcium", phosphorus="Phosphate", uric_acid="Urate", cholesterol="Cholesterol", triglycerides="Triglycerides", alt="ALT", ast="AST", alp="ALP")
out = []
for c, col in (("change1", "J_mean_diff"), ("change2", "L_mean_diff")):
    z = ev.P["logistic", c, "kidney"]; dv, vl = z["dev_idx"], z["val_idx"]; pw, _ = weights(dv, vl, None)
    for a, n in nm.items():
        x = np.nan_to_num(D[a + "_si"].fillna(D[a + "_si"].median()).values); ww = W[:, vl] * pw
        ch = 100 * ((ww @ x[vl]) / ww.sum(1) / ((W[:, dv] @ x[dv]) / W[:, dv].sum(1)) - 1)
        out.append(dict(comparison=c, analyte=n, paired=p.loc[n, col], population_adjusted=round(ch[0], 2), lo=round(ev.ci(ch)[0], 2), hi=round(ev.ci(ch)[1], 2), paired_inside=bool(ev.ci(ch)[0] <= p.loc[n, col] <= ev.ci(ch)[1])))
q = pd.DataFrame(out); q.to_csv(ev.RES + f"exploratory_analyte_changes{TAG}.csv", index=False); print(q.to_string())

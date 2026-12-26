"""Step 2 of the analysis plan: simulated versus observed calibration change.

Observed ratio  = [O/E laboratory model, validation / O/E cross-validated, development] / [same for the age-sex model]
Simulated ratio = expected cases without / with the paired-sample differences in held-out development folds (model unchanged)
Gain            = mean |ln observed| - mean |ln simulated - ln observed|   (> 0: simulation better than assuming no change)
Intervals: Rao-Wu bootstrap of primary sampling units within strata, 1,000 replicates, the same draws for all outcomes,
models and periods; fitted models are held fixed.
"""
import numpy as np, pandas as pd, os
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
R, SEED = 1000, 20261227
D = pd.read_csv("nhanes_ckd_dataset.csv"); N = len(D)
MODELS = ["logistic", "boosting", "forest", "neural"]; PRIMARY = ["diabetes", "hypertension", "kidney"]
OUTC = PRIMARY + ["albuminuria", "anaemia"]; COMP = ["change1", "change2", "control1", "control2", "cumulative"]
RES = "paired_prediction/results/"

rng = np.random.default_rng(SEED)
cl = pd.factorize(D.strata.astype(int).astype(str) + "_" + D.psu.astype(int).astype(str))[0]; st = D.strata.astype(int).values
groups = [np.unique(cl[st == h]) for h in np.unique(st)]
M = np.zeros((R + 1, cl.max() + 1)); M[0] = 1
for r in range(1, R + 1):
    for g in groups: np.add.at(M[r], rng.choice(g, len(g) - 1), len(g) / (len(g) - 1))
SURVEY = D.WT_MEC.values

def sums(idx, x, w):                     # weighted total of x in every replicate, via PSU totals
    return M @ np.bincount(cl[idx], weights=x * w[idx], minlength=M.shape[1])
P = {(m, c, o): dict(np.load(f"paired_prediction/predictions/{m}_{c}_{o}.npz")) for m in MODELS for c in COMP for o in OUTC}

def ln_obs(z, w):
    f = {}
    for fs in ("T0", "LAB"):
        ov = sums(z["val_idx"], z["y_val"], w) / sums(z["val_idx"], z[fs + "_val"], w)
        od = sums(z["dev_idx"], z["y_dev"], w) / sums(z["dev_idx"], z[fs + "_dev_none"], w)
        f[fs] = np.log(ov / od)
    return f["LAB"] - f["T0"]
def ln_sim(z, w, how="mean"):
    return np.log(sums(z["dev_idx"], z["LAB_dev_none"], w) / sums(z["dev_idx"], z["LAB_dev_" + how], w))
ci = lambda a: np.percentile(a[1:], [2.5, 97.5])
s = lambda a, f=lambda v: v: "%.3f (%.3f to %.3f)" % (f(a[0]), *f(ci(a)))

def main():
    rows, summ = [], []
    ones = np.ones(N)
    for wn, w in (("unweighted", ones), ("survey-weighted", SURVEY)):
        O, S, E = {}, {}, {}
        for k, z in P.items():
            O[k] = ln_obs(z, w); has = k[1] in ("change1", "change2", "cumulative")
            S[k] = ln_sim(z, w) if has else np.zeros(R + 1); E[k] = ln_sim(z, w, "equation") if has else np.zeros(R + 1)
            yv = z["y_val"]; lp = np.log(np.clip(z["LAB_val"], 1e-6, 1 - 1e-6) / (1 - np.clip(z["LAB_val"], 1e-6, 1 - 1e-6))).reshape(-1, 1)
            rows.append(dict(weights=wn, model=k[0], comparison=k[1], outcome=k[2], events=int(yv.sum()), n=len(yv),
                observed=round(np.exp(O[k][0]), 3), obs_lo=round(np.exp(ci(O[k])[0]), 3), obs_hi=round(np.exp(ci(O[k])[1]), 3),
                simulated=round(np.exp(S[k][0]), 3), simulated_equation=round(np.exp(E[k][0]), 3),
                diff_ln=round(S[k][0] - O[k][0], 3), diff_lo=round(ci(S[k] - O[k])[0], 3), diff_hi=round(ci(S[k] - O[k])[1], 3),
                AUC_dev=round(roc_auc_score(z["y_dev"], z["LAB_dev_none"]), 3), AUC_val=round(roc_auc_score(yv, z["LAB_val"]), 3),
                AUC_val_agesex=round(roc_auc_score(yv, z["T0_val"]), 3),
                OE_dev=round(z["y_dev"].sum() / z["LAB_dev_none"].sum(), 3), OE_val=round(yv.sum() / z["LAB_val"].sum(), 3), OE_val_agesex=round(yv.sum() / z["T0_val"].sum(), 3),
                slope_val=round(LogisticRegression(C=1e8, max_iter=2000).fit(lp, yv).coef_[0][0], 3)))
        sets = {"primary (3 outcomes, 4 models)": (PRIMARY, MODELS), "without kidney function": (PRIMARY[:2], MODELS)}
        sets.update({"model: " + m: (PRIMARY, [m]) for m in MODELS}); sets.update({"outcome: " + o: ([o], MODELS) for o in OUTC})
        for c in COMP:
            for nm, (os_, ms) in sets.items():
                ks = [(m, c, o) for m in ms for o in os_]
                none = np.mean([np.abs(O[k]) for k in ks], 0); signed = np.mean([O[k] for k in ks], 0)
                d = dict(weights=wn, comparison=c, set=nm, error_no_change=s(none), mean_signed_ln_observed=s(signed))
                if c.startswith("c") and not c.startswith("control"):
                    for lab, T in (("mean", S), ("equation", E)):
                        er = np.mean([np.abs(T[k] - O[k]) for k in ks], 0)
                        d["error_simulation_" + lab] = s(er); d["gain_" + lab] = s(none - er)
                    d["mean_signed_ln_simulated"] = s(np.mean([S[k] for k in ks], 0))
                summ.append(d)
        if wn == "unweighted":
            lo = []
            for c in ("change1", "change2"):
                base_er = np.mean([np.abs(S[m, c, o] - O[m, c, o])[0] for m in MODELS for o in PRIMARY])
                for a in [k[13:] for k in P["logistic", c, "kidney"] if k.startswith("LAB_dev_skip_")]:
                    T = {(m, o): ln_sim(P[m, c, o], ones, "skip_" + a) for m in MODELS for o in PRIMARY}
                    lo.append(dict(comparison=c, left_out=a, error_simulation=round(np.mean([np.abs(T[m, o][0] - O[m, c, o][0]) for m, o in T]), 4),
                                   change_vs_all=round(np.mean([np.abs(T[m, o][0] - O[m, c, o][0]) for m, o in T]) - base_er, 4),
                                   effect_on_ln_simulated=round(np.mean([S[m, c, o][0] - T[m, o][0] for m, o in T]), 4)))
            pd.DataFrame(lo).to_csv(RES + "leave_one_analyte_out.csv", index=False)
    pd.DataFrame(rows).to_csv(RES + "all_combinations.csv", index=False); pd.DataFrame(summ).to_csv(RES + "summary.csv", index=False)

if __name__ == "__main__": main()

"""Secondary analysis 6 of the plan: FIB-4 referral category when the same participants' results are converted between analysers.

FIB-4 = age x AST / (platelets x sqrt(ALT)); categories <1.3, 1.3-2.67, >2.67. Reference: liver stiffness >= 8 kPa (complete elastography).
Conversions:  Cobas 6000 -> DxC 660i (2017 change reversed) and Cobas 6000 -> Cobas 8000 (2021 change), participants of 2017-March 2020;
              Cobas 8000 -> Cobas 6000, participants of 2021-2023.   Mean paired differences (main) and CDC equations.
Platelets, age and stiffness are never converted. Intervals: 1,000 Rao-Wu replicates.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "paired_prediction"); import evaluate as ev
exec(open("revision.py").read().split("res={}")[0].split("raw0=df.copy()")[0])           # EQ, EQL, SI, SI2
D = ev.D.merge(pd.read_csv("paired_prediction/participant_extra.csv"), on="SEQN", how="left"); W = ev.M[:, ev.cl]
b = pd.read_csv("res_bm/aps_vs_bridging.csv").set_index("analyte"); J, L = b.J_mean_diff, b.L_mean_diff
def inv(f, u):
    g = np.linspace(max(np.nanmin(u) * .3, 1e-3), np.nanmax(u) * 2, 400001); return np.interp(u, f(g), g)
A, T = D.ast_si.values, D.alt_si.values
EQX = {"to DxC 660i": (EQ["ast_si"](A), EQ["alt_si"](T)), "to Cobas 8000": (inv(EQL["ast_si"], A) if "ast_si" in EQL else A, inv(EQL["alt_si"], T)),
       "to Cobas 6000": (EQL["ast_si"](A) if "ast_si" in EQL else A, EQL["alt_si"](T))}
MD = {"to DxC 660i": (A / (1 + J.AST / 100), T / (1 + J.ALT / 100)), "to Cobas 8000": (A * (1 + L.AST / 100), T * (1 + L.ALT / 100)), "to Cobas 6000": (A / (1 + L.AST / 100), T / (1 + L.ALT / 100))}
f4 = lambda a, t: D.age.values * a / (D.platelets_si.values * np.sqrt(t))
base_ok = D[["ast_si", "alt_si", "platelets_si", "age"]].notna().all(axis=1) & (D.elastography_status == 1) & D.liver_stiffness_kpa.notna()
rows = []
for cyc, dirs in (("2017-2020", ["to DxC 660i", "to Cobas 8000"]), ("2021-2023", ["to Cobas 6000"])):
    for grp, sel in (("all adults", np.ones(len(D), bool)), ("age 35 or older", (D.age >= 35).values)):
        ix = np.where(base_ok & (D.cycle == cyc) & sel)[0]; y = (D.liver_stiffness_kpa.values[ix] >= 8).astype(float)
        for wn, w0 in (("unweighted", np.ones(len(ix))), ("survey-weighted", D.WT_MEC.values[ix])):
            w = W[:, ix] * w0; pc = lambda z, d=None: 100 * (w @ z.astype(float)) / (w.sum(1) if d is None else w @ d.astype(float))
            o = f4(A, T)[ix]
            for d in dirs:
                for how, (a, t) in (("mean difference", MD[d]), ("CDC equation", EQX[d])):
                    n = f4(a, t)[ix]; r0, r1 = o >= 1.3, n >= 1.3; c0, c1 = np.digitize(o, [1.3, 2.67]), np.digitize(n, [1.3, 2.67]); f = lambda v: "%.1f (%.1f to %.1f)" % (v[0], *ev.ci(v))
                    rows.append(dict(participants=cyc, group=grp, weights=wn, conversion=d, method=how, n=len(ix), stiff=int(y.sum()), median_ratio=round(np.median(n / o), 3),
                        referred_measured=f(pc(r0)), referred_converted=f(pc(r1)), difference=f(pc(r1) - pc(r0)), category_changed=f(pc(c0 != c1)), n_changed=int((c0 != c1).sum()),
                        sens_measured=f(pc(r0 * y, y)), sens_converted=f(pc(r1 * y, y)), sens_diff=f(pc(r1 * y, y) - pc(r0 * y, y)),
                        spec_measured=f(pc(~r0 * (1 - y), 1 - y)), spec_converted=f(pc(~r1 * (1 - y), 1 - y)), spec_diff=f(pc(~r1 * (1 - y), 1 - y) - pc(~r0 * (1 - y), 1 - y))))
pd.DataFrame(rows).to_csv(ev.RES + "fib4.csv", index=False)

"""DEVIATIONS.md, item 11: additions to corrected_measure.py (unadjusted, 1,000 replicates). Run from the repository root."""
import sys; sys.path.insert(0, "paired_prediction")
import numpy as np, pandas as pd, evaluate as ev
one = np.ones(ev.N); K = [(m, o) for m in ev.MODELS for o in ev.PRIMARY]; f = lambda i, y, p: np.log(ev.sums(i, y, one) / ev.sums(i, p, one)); rows = []; E = {}
for c in ("change1", "change2", "control1", "control2"):
    X = np.array([f(z["val_idx"], z["y_val"], z["LAB_val"]) - f(z["dev_idx"], z["y_dev"], z["LAB_dev_none"]) for z in (ev.P[m, c, o] for m, o in K)]); E[c] = np.abs(X).mean(0)
    if c.startswith("change"):
        for h in ("mean", "equation"):
            S = np.array([ev.ln_sim(ev.P[m, c, o], one, h) for m, o in K]); e = np.abs(S - X).mean(0); rows += [dict(comparison=c, quantity=f"{h}: simulated ratio", value="%.4f (%.4f to %.4f)" % (np.exp(S.mean(0)[0]), *np.exp(ev.ci(S.mean(0))))), dict(comparison=c, quantity=f"{h}: error", value=ev.s(e)), dict(comparison=c, quantity=f"{h}: gain", value=ev.s(E[c] - e))]
for c in ("change1", "change2"): rows.append(dict(comparison=c, quantity="absolute change minus mean of controls", value=ev.s(E[c] - (E["control1"] + E["control2"]) / 2)))
r = pd.DataFrame(rows); r.to_csv(ev.RES + "corrected_extra.csv", index=False); print(r.to_string())

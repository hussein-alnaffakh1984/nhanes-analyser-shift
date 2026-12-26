"""Figures 1-3 and S1 from the stored result files. Run from the repository root."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
RES, OUT = "paired_prediction/results/", "paired_prediction/figures/"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "legend.frameon": False, "savefig.dpi": 600})
OBS, SIM, GR = "#1b1b1b", "#C2410C", "#6B6B6B"
MOD = {"logistic": "Logistic", "boosting": "Boosting", "forest": "Forest", "neural": "Neural net"}; OC = {"diabetes": "Diabetes", "hypertension": "Hypertension", "kidney": "Reduced kidney\nfunction"}
def letter(ax, s, dx=-.02, dy=1.03): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right", va="bottom")
def tri(s): a, r = s.split(" (", 1); lo, hi = r.rstrip(")").split(" to "); return float(a), float(lo), float(hi)

def fig1():
    a = pd.read_csv(RES + "all_combinations.csv"); a = a[a.weights == "unweighted"]
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 4.1), sharey=True, sharex=True)
    for ax, c, t, l in zip(axs, ("change1", "change2"), ("2017: DxC to Cobas 6000", "2021: Cobas 6000 to Cobas 8000"), "ab"):
        y, yt, yl = 0, [], []
        for o in OC:
            for m in MOD:
                r = a[(a.comparison == c) & (a.outcome == o) & (a.model == m)].iloc[0]
                ax.plot([r.simulated, r.observed], [y, y], color="#CFCFCF", lw=2.2, zorder=1, solid_capstyle="butt")
                ax.errorbar(r.observed, y, xerr=[[r.observed - r.obs_lo], [r.obs_hi - r.observed]], fmt="o", ms=4, color=OBS, lw=1, zorder=3, label="Observed (95% CI)" if y == 0 else None)
                ax.plot(r.simulated, y, "D", ms=4.6, mfc="white", mec=SIM, mew=1.3, zorder=4, label="Simulated from paired samples" if y == 0 else None)
                yt.append(y); yl.append(MOD[m]); y -= 1
            y -= .8
        ax.axvline(1, color=GR, lw=.8, ls=(0, (4, 3)), zorder=0); ax.set_xscale("log"); ax.set_xticks([.7, .8, .9, 1, 1.1, 1.2]); ax.set_xticklabels(["0.7", "0.8", "0.9", "1.0", "1.1", "1.2"]); ax.minorticks_off()
        ax.set_xlim(.68, 1.31); ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_title(t, loc="left"); ax.set_xlabel("Change in observed/expected ratio (1 = no change)"); letter(ax, l)
        ax.tick_params(axis="y", length=0)
    for k, o in enumerate(OC): axs[0].text(-.27, -1.5 - k * 4.8, OC[o], transform=axs[0].get_yaxis_transform(), rotation=90, ha="center", va="center")
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", ncol=2, bbox_to_anchor=(.56, 0)); fig.subplots_adjust(left=.17, right=.985, top=.93, bottom=.185, wspace=.07)
    return fig

def fig2():
    s = pd.read_csv(RES + "summary.csv"); s = s[(s.weights == "unweighted") & s.set.str.startswith("primary")].set_index("comparison")
    e = [pd.read_csv(RES + f"exploratory_population_adjustment{t}.csv").query("outcome == 'all three'").set_index("comparison") for t in ("", "_full")]
    rows = ["No adjustment", "Demographic and\nclinical variables", "Also BMI, income\nand education"]
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.35), sharey=True, sharex=True)
    for ax, c, t, l in zip(axs, ("change1", "change2"), ("2017", "2021"), "ab"):
        v = [tri(s.loc[c, "mean_signed_ln_observed"]), tri(e[0].loc[c, "ln_observed_adjusted"]), tri(e[1].loc[c, "ln_observed_adjusted"])]; sm = np.exp(tri(s.loc[c, "mean_signed_ln_simulated"])[0])
        for i, x in enumerate(np.exp(v)): ax.errorbar(x[0], -i, xerr=[[x[0] - x[1]], [x[2] - x[0]]], fmt="o", ms=5, color=OBS, lw=1.1, label="Observed (95% CI)" if i == 0 else None)
        ax.axvline(sm, color=SIM, lw=1.6, label="Simulated from paired samples"); ax.axvline(1, color=GR, lw=.8, ls=(0, (4, 3)))
        ax.set_yticks([0, -1, -2]); ax.set_yticklabels(rows); ax.set_ylim(-2.5, .5); ax.set_xscale("log"); ax.set_xticks([.8, .9, 1, 1.1]); ax.set_xticklabels(["0.8", "0.9", "1.0", "1.1"]); ax.minorticks_off(); ax.set_xlim(.78, 1.18)
        ax.set_title(t, loc="left"); ax.set_xlabel("Change in observed/expected ratio (1 = no change)"); ax.tick_params(axis="y", length=0); letter(ax, l)
    h, l = axs[0].get_legend_handles_labels(); o = [l.index("Simulated from paired samples"), l.index("Observed (95% CI)")]
    fig.legend([h[i] for i in o], [l[i] for i in o], loc="lower center", ncol=2, bbox_to_anchor=(.57, 0)); fig.subplots_adjust(left=.17, right=.985, top=.9, bottom=.31, wspace=.07); return fig

def fig3():
    f = pd.read_csv(RES + "fib4.csv"); f = f[(f.group == "all adults") & (f.weights == "unweighted") & (f.method == "mean difference") & (f.participants == "2017-2020")].set_index("conversion")
    lab = ["DxC 660i\n(converted)", "Cobas 6000\n(measured)", "Cobas 8000\n(converted)"]; fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.5))
    for ax, k, t, l, yn, yl in zip(axs, ("referred", "sens", "spec"), ("FIB-4 of 1.3 or higher", "Stiffness ≥ 8 kPa detected", "Stiffness < 8 kPa excluded"), "abc", ("Participants (%)", "Sensitivity (%)", "Specificity (%)"), ((20, 40), (30, 60), (60, 85))):
        v = np.array([tri(f.loc["to DxC 660i", k + "_converted"]), tri(f.loc["to DxC 660i", k + "_measured"]), tri(f.loc["to Cobas 8000", k + "_converted"])]); x = np.arange(3)
        for i in x: ax.errorbar(i, v[i, 0], yerr=[[v[i, 0] - v[i, 1]], [v[i, 2] - v[i, 0]]], fmt="o" if i == 1 else "D", ms=5, color=OBS if i == 1 else SIM, mfc=OBS if i == 1 else "white", mew=1.3, lw=1.1)
        for i in x: ax.text(i + .1, v[i, 0], f"{v[i,0]:.0f}%", ha="left", va="center")
        ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_xlim(-.45, 2.55); ax.set_ylim(*yl); ax.set_yticks(range(yl[0], yl[1] + 1, 5)); ax.set_title(t, loc="left"); ax.set_ylabel(yn); letter(ax, l, -.12); ax.tick_params(axis="x", labelsize=7)
    fig.subplots_adjust(left=.07, right=.99, top=.88, bottom=.17, wspace=.34); return fig

def figS1():
    fig, axs = plt.subplots(2, 3, figsize=(7.1, 4.9)); col = dict(zip(MOD, ["#1b1b1b", "#C2410C", "#0F766E", "#5B4BB7"])); mk = dict(zip(MOD, "osD^"))
    for i, c in enumerate(("change1", "change2")):
        for j, o in enumerate(OC):
            ax = axs[i, j]; ax.plot([0, 1], [0, 1], color=GR, lw=.8, ls=(0, (4, 3))); mx = 0
            for m in MOD:
                z = np.load(f"paired_prediction/predictions/{m}_{c}_{o}.npz"); p, y = z["LAB_val"], z["y_val"]; q = np.array_split(np.argsort(p), 10)
                a, b = [p[k].mean() for k in q], [y[k].mean() for k in q]; mx = max(mx, *a, *b); ax.plot(a, b, marker=mk[m], ms=3.2, lw=1, color=col[m], label=MOD[m])
            ax.set_xlim(-.02, mx * 1.05); ax.set_ylim(-.02, mx * 1.05); ax.set_title(("2017" if i == 0 else "2021") + ": " + OC[o].replace("\n", " ").lower(), loc="left"); letter(ax, "abcdef"[3 * i + j], -.1)
            if i: ax.set_xlabel("Predicted risk")
            if not j: ax.set_ylabel("Observed proportion")
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4); fig.subplots_adjust(left=.075, right=.99, top=.95, bottom=.15, wspace=.25, hspace=.33); return fig

if __name__ == "__main__":
    for n, f in (("Figure1", fig1), ("Figure2", fig2), ("Figure3", fig3), ("FigureS1", figS1)):
        g = f(); g.savefig(OUT + n + ".png"); g.savefig(OUT + n + ".tif", pil_kwargs={"compression": "tiff_lzw"}); plt.close(g)

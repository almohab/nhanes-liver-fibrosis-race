"""Figures 1-4 and S1 of the revised manuscript, drawn from the saved result files.
Run:  python code/figures_v2.py <project_root> [output_folder]"""
import os, sys, numpy as np, pandas as pd, matplotlib
import matplotlib.pyplot as plt

ROOT = globals().get("ROOT") or sys.argv[1]
OUT = globals().get("OUT") or (sys.argv[2] if len(sys.argv) > 2 else ROOT + "/results/figures_v2")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, ROOT + "/code")
import cohort, core
TAB, AUD = ROOT + "/results/tables", ROOT + "/results/audit"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, ORANGE, DARK, GREY = "#1f5aa6", "#c2670f", "#333333", "#7a7a7a"
FIGS = {}

def letter(ax, s, dx=-0.12):
    ax.text(dx, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")

def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    FIGS[name] = fig

# ---------------- Figure 1: participant flow
def fig1():
    f = pd.read_csv(TAB + "/participant_flow.csv")
    names = ["In demographic file", "Age 18 years or older", "Complete, reliable elastography",
             "No hepatitis B antigen or HCV RNA", "No reported other liver disease", "No significant alcohol use",
             "Race or ethnicity not other or multiracial", "Analysed: AST, ALT, platelets, albumin, BMI present"]
    fig, ax = plt.subplots(figsize=(7.0, 6.0)); ax.axis("off"); ax.set_xlim(0, 2); ax.set_ylim(-0.4, 8.6)
    for col, per, title in [(0, "2017-2020", "2017 to March 2020 (development)"), (1, "2021-2023", "August 2021 to August 2023 (evaluation)")]:
        n = f[f.period == per].n.tolist()
        ax.text(col + 0.5, 8.35, title, ha="center", fontsize=9)
        for i, (lab, v) in enumerate(zip(names, n)):
            y = 7.6 - i * 1.05
            lost = "" if i == 0 else f"\n({n[i-1] - v:,} left out)"
            ax.text(col + 0.5, y, f"{lab}\nn = {v:,}{lost}", ha="center", va="center", fontsize=7,
                    bbox=dict(boxstyle="round,pad=0.4", fc="#eef2f8" if i == 7 else "white", ec=DARK, lw=0.7))
            if i < 7:
                ax.annotate("", xy=(col + 0.5, y - 0.70), xytext=(col + 0.5, y - 0.38), arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7))
    save(fig, "fig1_flow.png")

# ---------------- Figure 2: replication and power
def fig2():
    d = pd.read_csv(TAB + "/nit_auroc_differences.csv")
    d = d[(d.contrast == "NH Black - NH White") & (d.weighting == "weighted")]
    p = pd.read_csv(AUD + "/power_and_change.csv")
    scores, names = ["FIB4", "APRI", "NFS"], ["FIB-4", "APRI", "NFS"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, sharex=True, gridspec_kw={"wspace": 0.12})
    for ax, t, lab, s in zip(axes, [9.7, 13.6], ["Stiffness ≥9.7 kPa", "Stiffness ≥13.6 kPa"], "ab"):
        ax.axvline(0, color=GREY, lw=0.8, ls="--")
        for i, sc in enumerate(scores):
            y = 2 - i
            pr = p[(p.score == sc) & (p.threshold == t)].iloc[0]
            ax.plot(pr.published, y + 0.24, "D", color=ORANGE, ms=5, label="Published 2017 to 2020 (no interval given)" if i == 0 else None)
            for per, dy, col, m, l, face in [("2017-2020", 0.0, GREY, "o", "2017 to 2020, this study", "white"),
                                             ("2021-2023", -0.24, BLUE, "s", "2021 to 2023, this study", BLUE)]:
                r = d[(d.score == sc) & (d.threshold == t) & (d.period == per)].iloc[0]
                ax.errorbar(r["diff"], y + dy, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt=m, color=col, mfc=face,
                            ms=5, capsize=2, lw=1.1, label=l if i == 0 else None)
            ax.text(0.53, y - 0.24, f"power {100 * pr.power_for_published:.0f}%", fontsize=7, color=DARK, va="center")
        ax.set_yticks([2, 1, 0]); ax.set_yticklabels(names); ax.set_xlim(-0.45, 0.72); ax.set_ylim(-0.55, 2.55)
        ax.set_xticks([-0.4, -0.2, 0, 0.2, 0.4]); ax.set_title(lab); letter(ax, s, -0.07 if s == "b" else -0.13)
    fig.supxlabel("AUROC difference, Black minus White adults (below 0: worse in Black adults)", fontsize=9, y=0.01)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), fontsize=7)
    save(fig, "fig2_replication.png")

# ---------------- Figure 3: predictors against algorithm
def fig3():
    a = pd.read_csv(AUD + "/ablation.csv")
    perf = pd.read_csv(TAB + "/model_performance_2021_2023.csv")
    order = ["1 FIB-4 variables (age, AST, ALT, platelets)", "2 plus BMI", "3 plus waist", "4 plus GGT",
             "5 all 16 predictors", "6 body size only (age, sex, BMI, waist)"]
    names = ["Age, AST, ALT, platelets", "+ BMI", "+ waist", "+ GGT", "All 16 predictors", "Age, sex, BMI, waist\n(no blood test)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True, sharex=True, gridspec_kw={"wspace": 0.08})
    for ax, grp, title, s in zip(axes, ["All", "NH Black"], ["All adults", "Black adults"], "ab"):
        fib = perf[(perf.model.str.startswith("FIB4")) & (perf.group == grp)].iloc[0]
        ax.axvspan(fib.auroc_lo, fib.auroc_hi, color="#e4e4e4", label="FIB-4 score, 95% CI")
        ax.axvline(fib.auroc, color=GREY, lw=1.1, label="FIB-4 score")
        for i, f in enumerate(order):
            y = 5 - i
            for mod, dy, col, m, l in [("logistic", 0.14, BLUE, "o", "Logistic regression"), ("xgboost", -0.14, ORANGE, "^", "XGBoost")]:
                r = a[(a.features == f) & (a.model == mod) & (a.group == grp)].iloc[0]
                ax.errorbar(r.auroc, y + dy, xerr=[[r.auroc - r.lo], [r.hi - r.auroc]], fmt=m, color=col, ms=5, capsize=2, lw=1.1,
                            label=l if i == 0 else None)
        ax.set_yticks(range(5, -1, -1)); ax.set_yticklabels(names); ax.set_xlim(0.3, 0.9); ax.set_title(title)
        ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]); letter(ax, s, -0.08 if s == "b" else -0.3)
    fig.supxlabel("AUROC for stiffness ≥8 kPa in 2021 to 2023", fontsize=9, y=0.01)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=7)
    save(fig, "fig3_ablation.png")

# ---------------- Figure 4: what the race term changes
def fig4():
    r = pd.read_csv(AUD + "/race_term_cutoffs.csv")
    r = r[r.outcome == ">=10.1 kPa"].sort_values("cutoff")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"wspace": 0.3})
    for m, col, ls, mk, lab in [("sensitivity", BLUE, "-", "o", "Sensitivity"), ("specificity", ORANGE, "-", "^", "Specificity")]:
        a.plot(r.cutoff, 100 * r[m + "_with"], ls, marker=mk, color=col, ms=4, lw=1.3, label=lab + ", with race term")
        a.plot(r.cutoff, 100 * r[m + "_without"], "--", marker=mk, color=col, mfc="white", ms=4, lw=1.3, label=lab + ", without")
    off = {"sensitivity": -0.05, "specificity": 0.05}
    for m, col, mk, lab in [("sensitivity", BLUE, "o", "Sensitivity gained"), ("specificity", ORANGE, "^", "Specificity lost")]:
        sign = -1 if m == "sensitivity" else 1
        y = 100 * sign * r[m + "_diff"]
        lo = 100 * np.minimum(sign * r[m + "_diff_lo"], sign * r[m + "_diff_hi"])
        hi = 100 * np.maximum(sign * r[m + "_diff_lo"], sign * r[m + "_diff_hi"])
        b.errorbar(r.cutoff + off[m], y, yerr=[y - lo, hi - y], fmt=mk, color=col, ms=4, capsize=2, lw=1.1, label=lab)
    for ax, s in zip((a, b), "ab"):
        ax.axvline(7.3, color=GREY, lw=0.8, ls=":"); ax.set_xlabel("Cut-off of the liver stiffness score"); letter(ax, s)
    a.set_ylabel("Black adults (%)"); a.set_ylim(-3, 103); b.set_ylabel("Change on removing the race term\n(percentage points)")
    b.axhline(0, color=GREY, lw=0.8)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.3), ncol=2, fontsize=7)
    b.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=2, fontsize=7)
    save(fig, "fig4_race_term.png")

# ---------------- Figure S1: calibration and decision curves
def figS1():
    pr = pd.read_csv(TAB + "/predictions_2021_2023.csv")
    d, _, _ = cohort.load(ROOT + "/data/raw", "2021-2023")
    m = pr.merge(d[["SEQN", "SDMVSTRA", "SDMVPSU"]], on="SEQN", how="left", validate="one_to_one")
    np.random.seed(20261225)
    M, df = core.rw_multipliers(m.SDMVSTRA.values, m.SDMVPSU.values, 1000)
    M = np.asarray(M); M = M if M.shape[1] == len(m) else M.T
    from scipy.stats import t as tdist
    models = [("logistic (race-free)", "Logistic", BLUE, "o"), ("xgboost (race-free)", "XGBoost", ORANGE, "^"),
              ("FIB4 (recalibrated on 2017-2020)", "FIB-4", GREY, "s"), ("NFS (recalibrated on 2017-2020)", "NFS", DARK, "D")]
    dc = pd.read_csv(TAB + "/decision_curves.csv"); dc = dc[dc.group == "All"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.3})
    edges = [0, 0.03, 0.05, 0.08, 0.12, 0.20, 0.35, 1.0001]
    rows = []
    a.plot([0, 0.7], [0, 0.7], color=GREY, lw=0.8, ls="--")
    for col_name, lab, col, mk in models:
        p, y, w = m[col_name].values, m.y.values, m.wt.values
        xs, ys, es = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = (p >= lo) & (p < hi)
            if s.sum() < 50:
                continue
            obs = np.sum(w[s] * y[s]) / np.sum(w[s])
            W = M[:, s] * w[s]
            boot = (W @ y[s]) / W.sum(1)
            se = np.nanstd(boot, ddof=1)
            xs.append(np.sum(w[s] * p[s]) / np.sum(w[s])); ys.append(obs); es.append(tdist.ppf(0.975, df) * se)
            rows.append((lab, lo, hi, int(s.sum()), int(y[s].sum()), xs[-1], obs, es[-1]))
        a.errorbar(xs, ys, yerr=es, fmt=mk + "-", color=col, ms=4, capsize=2, lw=1.0, label=lab)
        g = dc[dc.model == col_name]
        b.plot(g.threshold, g.net_benefit, color=col, lw=1.4, ls="-" if lab in ("Logistic", "XGBoost") else "-.", label=lab)
    g = dc[dc.model == models[0][0]]
    b.plot(g.threshold, g.treat_all, color=DARK, lw=0.9, ls=":", label="Refer all")
    b.axhline(0, color=GREY, lw=0.8, label="Refer none")
    a.set_xlabel("Predicted risk of stiffness ≥8 kPa"); a.set_ylabel("Observed proportion (weighted)"); a.set_xlim(0, 0.6); a.set_ylim(0, 0.8)
    b.set_xlabel("Risk threshold for referral"); b.set_ylabel("Net benefit"); b.set_xlim(0.03, 0.30); b.set_ylim(-0.02, 0.1)
    a.legend(loc="upper left", fontsize=7); b.legend(loc="upper right", fontsize=7)
    letter(a, "a"); letter(b, "b")
    pd.DataFrame(rows, columns=["model", "bin_lo", "bin_hi", "n", "events", "mean_predicted", "observed", "ci_halfwidth"]).to_csv(AUD + "/calibration_bins.csv", index=False)
    save(fig, "figS1_calibration_dca.png")

for fn in (fig1, fig2, fig3, fig4, figS1):
    fn()

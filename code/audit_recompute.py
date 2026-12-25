"""Independent second implementation of the main results (audit). Imports nothing from the project's own code.
Run:  python code/audit_recompute.py <project_root>   ->  results/audit/recompute_check.csv
AUROC: scikit-learn roc_auc_score with sample weights. Standard error: stratified delete-one-PSU jackknife
(the main analysis used a Rao-Wu bootstrap), so agreement checks both the point estimates and the variance method."""
import sys, os, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
ROOT = sys.argv[1]; RAW = ROOT + "/data/raw"; TAB = ROOT + "/results/tables"; OUT = ROOT + "/results/audit"
os.makedirs(OUT, exist_ok=True)

def rd(name, cols):
    d = pd.read_sas(f"{RAW}/{name}.xpt", format="xport")
    d = d[["SEQN"] + [c for c in cols if c in d.columns]].copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d.loc[d[c].abs() < 1e-60, c] = 0.0
    return d.set_index("SEQN")

def cohort(period):
    pre, suf = ("P_", "") if period == "2017-2020" else ("", "_L")
    n = lambda s: pre + s + suf
    d = rd(n("DEMO"), ["RIAGENDR", "RIDAGEYR", "RIDRETH3", "SDMVSTRA", "SDMVPSU", "WTMECPRP"])
    for stem, cols in [("LUX", ["LUAXSTAT", "LUXSMED"]), ("BMX", ["BMXWT", "BMXBMI", "BMXWAIST"]),
                       ("BIOPRO", ["LBXSATSI", "LBXSASSI", "LBXSAL", "WTPH2YR"]), ("CBC", ["LBXPLTSI"]), ("GHB", ["LBXGH"]),
                       ("GLU", ["LBXGLU"]), ("DIQ", ["DIQ010", "DIQ050", "DIQ070"]), ("MCQ", ["MCQ510D", "MCQ510E", "MCQ510F"]),
                       ("HEPBD", ["LBDHBG"]), ("HEPC", ["LBXHCR"]), ("ALQ", ["ALQ111", "ALQ121", "ALQ130"])]:
        d = d.join(rd(n(stem), cols))
    d = d[d.RIDAGEYR >= 18]
    d = d[(d.LUAXSTAT == 1) & d.LUXSMED.notna()]
    d = d[(d.LBDHBG != 1) & (d.LBXHCR != 1)]
    other = [c for c in ["MCQ510D", "MCQ510E", "MCQ510F"] if c in d.columns]
    d = d[d[other].isna().all(axis=1)]
    days = {0: 0, 1: 365, 2: 313, 3: 182, 4: 104, 5: 52, 6: 30, 7: 12, 8: 9, 9: 4.5, 10: 1.5}
    grams = d.ALQ130.where(d.ALQ130 < 100) * 14 * d.ALQ121.map(days) / 365
    grams[(d.ALQ111 == 2) | (d.ALQ121 == 0)] = 0
    d = d[~(grams > np.where(d.RIAGENDR == 2, 20, 30))]
    d = d[d.RIDRETH3 != 7]
    d = d[d[["LBXSASSI", "LBXSATSI", "LBXPLTSI", "LBXSAL", "BMXBMI"]].notna().all(axis=1)].copy()
    alt = d.LBXSATSI
    if period == "2021-2023": alt = (-1.529 + 1.035 * alt).clip(lower=1)
    ast, plt, alb, age = d.LBXSASSI, d.LBXPLTSI, d.LBXSAL, d.RIDAGEYR
    dm = (d.DIQ010 == 1) | (d.DIQ050 == 1) | (d.DIQ070 == 1) | (d.LBXGH >= 6.5) | (d.LBXGLU >= 126)
    dys = dm | (d.LBXGH >= 5.7) | (d.LBXGLU >= 100)
    d["FIB4"] = age * ast / (plt * alt ** 0.5)
    d["APRI"] = ast / 40 * 100 / plt
    d["NFS"] = -1.675 + 0.037 * age + 0.094 * d.BMXBMI + 1.13 * dys + 0.99 * ast / alt - 0.013 * plt - 0.66 * alb
    black = (d.RIDRETH3 == 4).astype(float)
    d["black"] = black.astype(bool)
    for name, b in [("LSS", black), ("LSS_norace", 0 * black)]:
        d[name] = np.exp(0.007035 * d.BMXWT - 0.1061 * b + 0.183221 * dm + 0.008539 * ast - 0.0018 * plt - 0.21011 * alb + 2.259087)
    d["wt"] = d["WTPH2YR"] if period == "2021-2023" else d["WTMECPRP"]
    d["race"] = d.RIDRETH3.map({1: "Hispanic", 2: "Hispanic", 3: "NH White", 4: "NH Black", 6: "NH Asian"})
    return d

def wauc(d, score, th, mask):
    s = d[mask & (d.wt > 0)]
    return roc_auc_score(s.LUXSMED >= th, s[score], sample_weight=s.wt)

def jackknife(d, fun):
    est = fun(d); var = 0.0; npsu = 0; nstr = 0
    for h, sh in d.groupby("SDMVSTRA"):
        ids = sorted(sh.SDMVPSU.unique()); k = len(ids); npsu += k; nstr += 1
        reps = []
        for j in ids:
            e = d.copy()
            e.loc[(e.SDMVSTRA == h) & (e.SDMVPSU == j), "wt"] = 0.0
            e.loc[(e.SDMVSTRA == h) & (e.SDMVPSU != j), "wt"] *= k / (k - 1)
            reps.append(fun(e))
        var += (k - 1) / k * sum((r - est) ** 2 for r in reps)
    se = var ** 0.5; df = npsu - nstr; t = stats.t.ppf(0.975, df)
    return est, se, est - t * se, est + t * se, df

D = {p: cohort(p) for p in ["2017-2020", "2021-2023"]}
saved_n = pd.read_csv(f"{TAB}/participant_flow.csv").groupby("period").n.last()
saved_auc = pd.read_csv(f"{TAB}/nit_auroc_by_race.csv").query("weighting=='weighted'").set_index(["period", "threshold", "score", "group"])
saved_dif = pd.read_csv(f"{TAB}/nit_auroc_differences.csv").query("weighting=='weighted'").set_index(["period", "threshold", "score", "contrast"])
rows = []
for p, d in D.items():
    rows.append(dict(item=f"{p} cohort size", saved=saved_n[p], recomputed=len(d)))
    for th in (9.7, 13.6):
        for sc in ["FIB4", "APRI", "NFS"]:
            for g in ["Hispanic", "NH White", "NH Black", "NH Asian"]:
                rows.append(dict(item=f"{p} AUROC {sc} >={th} {g}", saved=saved_auc.loc[(p, th, sc, g)].auc, recomputed=wauc(d, sc, th, d.race == g)))
            fun = lambda e: wauc(e, sc, th, e.race == "NH Black") - wauc(e, sc, th, e.race == "NH White")
            est, se, lo, hi, df = jackknife(d, fun)
            r = saved_dif.loc[(p, th, sc, "NH Black - NH White")]
            rows.append(dict(item=f"{p} difference {sc} >={th}", saved=r["diff"], recomputed=est, saved_se=r.se, recomputed_se=se,
                             saved_lo=r.lo, saved_hi=r.hi, recomputed_lo=lo, recomputed_hi=hi))
sun = pd.read_csv(f"{TAB}/sun_external_validation.csv")
sun = sun[sun.population == "all eligible adults"].set_index(["variant", "group", "outcome"])
d = D["2021-2023"]
for var, sc in [("published (with race term)", "LSS"), ("race term removed", "LSS_norace")]:
    for lab, th, strict in [("F3-F4 (LSM>=10.1)", 10.1, False), ("F4 (LSM>14)", 14, True)]:
        for g in ["NH Black", "All"]:
            m = np.ones(len(d), bool) if g == "All" else (d.race == g).values
            s = d[m]; y = s.LUXSMED > th if strict else s.LUXSMED >= th
            rows.append(dict(item=f"2021-2023 Sun score AUROC {lab} {g} {var}", saved=sun.loc[(var, g, lab)].auroc, recomputed=roc_auc_score(y, s[sc], sample_weight=s.wt)))
    b = d[d.black]
    rows.append(dict(item=f"2021-2023 Sun score Black adults flagged >=7.3 {var}", saved=sun.loc[(var, "NH Black", "F3-F4 (LSM>=10.1)")]["flagged_at_7.3"],
                     recomputed=np.average(b[sc] >= 7.3, weights=b.wt)))
R = pd.DataFrame(rows); R["abs_diff"] = (R.saved - R.recomputed).abs()
R.to_csv(f"{OUT}/recompute_check.csv", index=False)
print("rows", len(R), " largest difference in point estimates:", R.abs_diff.max())
q = R.dropna(subset=["saved_se"])
print("jackknife SE / bootstrap SE: min %.3f  median %.3f  max %.3f" % tuple(np.percentile(q.recomputed_se / q.saved_se, [0, 50, 100])))
ex = lambda lo, hi: (lo > 0) | (hi < 0)
print("contrasts whose 'interval excludes zero' status differs:", int((ex(q.saved_lo, q.saved_hi) != ex(q.recomputed_lo, q.recomputed_hi)).sum()), "of", len(q))
print(q[["item", "saved", "saved_lo", "saved_hi", "recomputed_lo", "recomputed_hi"]].round(3).to_string(index=False))

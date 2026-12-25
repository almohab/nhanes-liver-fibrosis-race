"""Analyses added after the scientific audit. All are post hoc and labelled so in the paper.
Run:  python code/audit_analyses.py <project_root>   ->  results/audit/*.csv
A  power and between-period tests      D  race term of the published score: consequences and refit
B  entry-rule and definition checks    E  which predictors drive model performance (feature ablation)
C  published score on the rebuilt at-risk population, and record overlap between cycles"""
import sys, os, json, itertools, warnings, numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import least_squares
ROOT = sys.argv[1]; sys.path.insert(0, ROOT + "/code")
import cohort, core
RAW, TAB, OUT = ROOT + "/data/raw", ROOT + "/results/tables", ROOT + "/results/audit"
os.makedirs(OUT, exist_ok=True); warnings.filterwarnings("ignore", category=RuntimeWarning)
PER = ["2017-2020", "2021-2023"]
def save(rows, name): pd.DataFrame(rows).to_csv(f"{OUT}/{name}.csv", index=False); print("saved", name, flush=True)

def full(period):
    """merged + derived, plus serum triglycerides/glucose and measured blood pressure"""
    d = cohort.derive(cohort.merged(RAW, period))
    bio, bpx = {"2017-2020": ("P_BIOPRO", "P_BPXO"), "2021-2023": ("BIOPRO_L", "BPXO_L"), "2017-2018": ("BIOPRO_J", "BPXO_J")}[period]
    b = cohort.read(RAW, bio)[["SEQN", "LBXSTR", "LBXSGL"]]
    p = cohort.read(RAW, bpx)
    p["sbp"] = p[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1); p["dbp"] = p[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1)
    return d.merge(b, on="SEQN", how="left").merge(p[["SEQN", "sbp", "dbp"]], on="SEQN", how="left")
F = {p: full(p) for p in PER + ["2017-2018"]}

def with_weight(el):
    if "WTPH2YR" in el.columns and el.WTPH2YR.notna().any(): return el.assign(wt=el.WTPH2YR)
    return el.assign(wt=el["WTMECPRP" if "WTMECPRP" in el.columns else "WTMEC2YR"])

def primary(period):
    el, _, _ = cohort.load(RAW, period)
    if period == "2021-2023": el = core.bridge_2021(el)
    return core.add_scores(el).reset_index(drop=True)
D = {p: primary(p) for p in PER}

# ---------------- A: power and between-period tests ----------------
dif = pd.read_csv(f"{TAB}/nit_auroc_differences.csv").query("weighting=='weighted' and contrast=='NH Black - NH White'")
# published NH Black minus NH White AUROC differences (Bril and Gray 2024, Table 3)
PUB = {("FIB4", 9.7): .59 - .63, ("APRI", 9.7): .50 - .63, ("NFS", 9.7): .74 - .76, ("FIB4", 13.6): .52 - .64, ("APRI", 13.6): .52 - .67, ("NFS", 13.6): .76 - .78}
rows = []
def power(delta, se, df):
    tc = stats.t.ppf(.975, df); nc = abs(delta) / se
    return float(stats.nct.sf(tc, df, nc) + stats.nct.cdf(-tc, df, nc))
for (sc, th), pub in PUB.items():
    a = dif[(dif.score == sc) & (dif.threshold == th)].set_index("period")
    o, n = a.loc["2017-2020"], a.loc["2021-2023"]
    dd = n["diff"] - o["diff"]; se = np.hypot(n.se, o.se)
    dfw = se ** 4 / (n.se ** 4 / n.df + o.se ** 4 / o.df)
    rows.append(dict(score=sc, threshold=th, published=pub, diff_2017=o["diff"], diff_2021=n["diff"], lo_2021=n.lo, hi_2021=n.hi,
                     published_inside_2021_interval=bool(n.lo <= pub <= n.hi), power_for_published=power(pub, n.se, n.df),
                     change=dd, change_lo=dd - stats.t.ppf(.975, dfw) * se, change_hi=dd + stats.t.ppf(.975, dfw) * se,
                     change_p=2 * stats.t.sf(abs(dd / se), dfw)))
save(rows, "power_and_change")

# ---------------- B: entry rules and definitions (NH Black - NH White, weighted) ----------------
def contrasts(d, label, period, B=1000, scores=("FIB4", "APRI", "NFS")):
    d = d[d.wt > 0].reset_index(drop=True)
    M, df = core.rw_multipliers(d.SDMVSTRA, d.SDMVPSU, B=B); w = d.wt.values.astype(float); out = []
    for th in (9.7, 13.6):
        y = (d.lsm >= th).astype(int).values
        for sc in scores:
            ok = d[sc].notna().values; v = {}
            for g in ["NH Black", "NH White"]:
                m = (d.race == g).values & ok
                v[g] = (core.auc_w(y[m], d[sc].values[m], w[m])[0], core.auc_w(y[m], d[sc].values[m], w[m] * M[:, m]), int(y[m].sum()), int(m.sum()))
            delta = v["NH Black"][0] - v["NH White"][0]; se, lo, hi = core.se_ci(delta, v["NH Black"][1] - v["NH White"][1], df)
            out.append(dict(analysis=label, period=period, threshold=th, score=sc, n_cohort=len(d), n_black=v["NH Black"][3], events_black=v["NH Black"][2],
                            auc_black=v["NH Black"][0], auc_white=v["NH White"][0], diff=delta, lo=lo, hi=hi))
    return out

def variant(period, mcq=True, labs=("ast", "alt", "plt", "alb", "bmi"), need_cap=False, drop_cryptogenic=False):
    d = F[period]; m = (d.age >= 18) & (d.LUAXSTAT == 1) & d.lsm.notna() & ~((d.LBDHBG == 1) | (d.LBXHCR == 1)) & (d.race != "Other")
    if mcq:
        for c in ("MCQ510D", "MCQ510E", "MCQ510F"):
            if c in d.columns: m &= d[c].isna()
    m &= ~(d.alcohol_g_day > np.where(d.female == 1, 20, 30))
    if need_cap: m &= d.cap.notna()
    if drop_cryptogenic:
        crf = ((d.bmi >= np.where(d.RIDRETH3 == 6, 23, 25)) | (d.dysglycemia == 1) | (d.sbp >= 130) | (d.dbp >= 85) | (d.BPQ020 == 1)
               | (d.LBXSTR >= 150) | (d.hdl <= np.where(d.female == 1, 50, 40)))
        m &= ~((d.cap >= 288) & ~crf)
    m &= d[list(labs)].notna().all(axis=1)
    el = with_weight(d[m])
    if period == "2021-2023": el = core.bridge_2021(el)
    return core.add_scores(el)

def at_risk_guideline(period):
    """Population of the replicated study's at-risk table: dysglycaemia, AST or ALT > 30, or at least 2 cardiometabolic factors."""
    d = variant(period)
    h = cohort.read(RAW, "P_HSCRP" if period == "2017-2020" else "HSCRP_L")[["SEQN", "LBXHSCRP"]]
    ins = d.insulin
    d = d.merge(h, on="SEQN", how="left")
    asian = d.RIDRETH3 == 6
    n = ((d.waist >= np.where(d.female == 1, np.where(asian, 80, 88), np.where(asian, 90, 102))).astype(int) + (d.LBXSTR >= 150).astype(int)
         + (d.hdl < np.where(d.female == 1, 50, 40)).astype(int) + ((d.sbp >= 130) | (d.dbp >= 85) | (d.BPQ020 == 1)).astype(int)
         + (d.LBXHSCRP >= 2).astype(int) + ((d.fpg * d.insulin / 405) >= 3).astype(int))
    return d[(d.dysglycemia == 1) | (d.ast > 30) | (d.alt > 30) | (n >= 2)]

rows, sizes = [], []
for p in PER:
    base = variant(p)
    assert len(base) == len(D[p]), "variant() must reproduce the primary cohort"
    n110 = base.copy()
    ifg = ((n110.diabetes == 1) | (n110.fpg >= 110)).astype(int)
    n110["NFS"] = core.nfs(n110.age, n110.bmi, ifg, n110.ast, n110.alt, n110.plt, n110.alb)
    V = {"primary": base, "NFS with fasting glucose >=110 or diabetes": n110,
         "liver-disease questionnaire not used, albumin and BMI not required": variant(p, mcq=False, labs=("ast", "alt", "plt")),
         "CAP required, cryptogenic steatosis excluded": variant(p, need_cap=True, drop_cryptogenic=True),
         "guideline at-risk population": at_risk_guideline(p)}
    for lab, d in V.items():
        rows += contrasts(d, lab, p, scores=("NFS",) if lab.startswith("NFS") else ("FIB4", "APRI", "NFS"))
        c = d.race.value_counts()
        sizes.append(dict(analysis=lab, period=p, n=len(d), Hispanic=int(c.get("Hispanic", 0)), NH_White=int(c.get("NH White", 0)),
                          NH_Black=int(c.get("NH Black", 0)), NH_Asian=int(c.get("NH Asian", 0))))
save(rows, "entry_rule_checks"); save(sizes, "entry_rule_sizes")

# ---------------- C: published score population, overlap, external validation ----------------
def sun_pop(d, logic="stated criteria without the liver-enzyme requirement"):
    m = (d.age >= 18) & d.lsm.notna() & ~((d.LBDHBG == 1) | (d.LBXHCR == 1)) & ~((d.ast > 500) | (d.alt > 500))
    m &= d.drinks_per_day.notna() & ~(d.drinks_per_day > np.where(d.female == 1, 2, 3))
    m &= ~((d.LUXSIQRM > 30) & (d.lsm >= 7.1)) & ~(d.MCQ160B == 1)
    m &= d[["weight_kg", "waist", "ast", "plt", "alb"]].notna().all(axis=1)
    central = d.waist >= np.where(d.female == 1, 80, np.where(d.RIDRETH3 == 6, 90, 94))
    nmet = (central.astype(int) + (d.LBXSTR >= 150).astype(int) + (d.hdl < np.where(d.female == 1, 50, 40)).astype(int)
            + ((d.sbp >= 130) | (d.dbp >= 85) | (d.BPQ020 == 1)).astype(int) + (d.fpg >= 100).astype(int))
    c1 = (d.diabetes == 1) | (d.hba1c >= 5.7); c2 = (d.alt > 30) | (d.ast > 30)
    keep = c1 & (nmet >= 2)
    if logic == "all three stated criteria": keep &= c2
    return with_weight(d[m & keep]).reset_index(drop=True)
rows = [dict(rule=r, period=p, n=len(sun_pop(F[p], r)), published={"2017-2020": 2414, "2017-2018": 1562}.get(p))
        for r in ["stated criteria without the liver-enzyme requirement", "all three stated criteria"] for p in ["2017-2020", "2017-2018", "2021-2023"]]
save(rows, "score_population_rebuild")

KEYS = ["age", "female", "RIDRETH3", "BMXWT", "BMXHT", "BMXWAIST", "ast", "alt", "plt", "alb", "lsm", "cap", "hba1c"]
def keyset(d):
    d = d.dropna(subset=["lsm", "ast", "BMXWT"]); return d[KEYS].round(4).astype(str).agg("|".join, axis=1)
a, b = sun_pop(F["2017-2020"]), sun_pop(F["2017-2018"])
rows = []
for lab, small, big in [("all 2017-2018 records found in 2017-March 2020", F["2017-2018"], F["2017-2020"]),
                        ("negative control: 2021-2023 records found in 2017-March 2020", F["2021-2023"], F["2017-2020"]),
                        ("rebuilt 2017-2018 group found in rebuilt 2017-March 2020 group", b, a)]:
    ks, kb = keyset(small), keyset(big)
    rows.append(dict(check=lab, records=len(ks), found=int(ks.isin(set(kb)).sum()), duplicate_keys_small=int(ks.duplicated().sum()), duplicate_keys_big=int(kb.duplicated().sum())))
save(rows, "overlap_records")

def score_rows(d, label, B=2000):
    M, df = core.rw_multipliers(d.SDMVSTRA, d.SDMVPSU, B=B); w = d.wt.values.astype(float); out = []
    black = (d.race == "NH Black").values.astype(float)
    for variant_, bl in [("with race term", black), ("without race term", 0 * black)]:
        lss = core.lss_sun(d.weight_kg.values, bl, d.diabetes.values, d.ast.values, d.plt.values, d.alb.values)
        for g in ["NH Black", "All"]:
            m = np.ones(len(d), bool) if g == "All" else (d.race == g).values
            for o, y in [("F3-F4 (>=10.1 kPa)", (d.lsm >= 10.1).values), ("F4 (>14 kPa)", (d.lsm > 14).values)]:
                y = y[m].astype(float); est = core.auc_w(y, lss[m], w[m])[0]; se, lo, hi = core.se_ci(est, core.auc_w(y, lss[m], w[m] * M[:, m]), df)
                out.append(dict(population=label, variant=variant_, group=g, outcome=o, n=int(m.sum()), events=int(y.sum()), auroc=est, lo=lo, hi=hi))
    return out
ext = core.bridge_2021(sun_pop(F["2021-2023"])).reset_index(drop=True)
save(score_rows(ext, "rebuilt at-risk 2021-2023"), "score_rebuilt_validation")

# ---------------- D: what the race term does ----------------
d = D["2021-2023"]; d = d[d.wt > 0].reset_index(drop=True)
M, df = core.rw_multipliers(d.SDMVSTRA, d.SDMVPSU, B=2000)
m = (d.race == "NH Black").values; w = d.wt.values[m].astype(float); W = w * M[:, m]; s = d[m]
s1 = core.lss_sun(s.weight_kg.values, 1.0, s.diabetes.values, s.ast.values, s.plt.values, s.alb.values)
s0 = core.lss_sun(s.weight_kg.values, 0.0, s.diabetes.values, s.ast.values, s.plt.values, s.alb.values)
rows = []
for out_, y in [(">=8 kPa", (s.lsm >= 8).values), (">=10.1 kPa", (s.lsm >= 10.1).values), (">14 kPa", (s.lsm > 14).values)]:
    for cut in [6.0, 6.5, 7.0, 7.3, 8.0, 9.0]:
        v = {}
        for lab, sc in [("with", s1), ("without", s0)]:
            f = (sc >= cut)
            def ratio(num, den):
                den_w = (w * den).sum(); e = (w * num).sum() / den_w if den_w else np.nan
                return e, (W @ num.astype(float)) / (W @ den.astype(float))
            v[lab] = {"flagged": ratio(f, np.ones(len(s), bool)), "sensitivity": ratio(f & y, y), "specificity": ratio(~f & ~y, ~y),
                      "ppv": ratio(f & y, f), "npv": ratio(~f & ~y, ~f)}
            v[lab]["count"] = int(f.sum()); v[lab]["true_pos"] = int((f & y).sum())
        r = dict(outcome=out_, cutoff=cut, n=len(s), events=int(y.sum()), flagged_with=v["with"]["count"], flagged_without=v["without"]["count"],
                 cases_found_with=v["with"]["true_pos"], cases_found_without=v["without"]["true_pos"])
        for k in ["flagged", "sensitivity", "specificity", "ppv", "npv"]:
            e1, b1 = v["with"][k]; e0, b0 = v["without"][k]; se, lo, hi = core.se_ci(e1 - e0, b1 - b0, df)
            r.update({f"{k}_with": e1, f"{k}_without": e0, f"{k}_diff": e1 - e0, f"{k}_diff_lo": lo, f"{k}_diff_hi": hi})
        rows.append(r)
save(rows, "race_term_cutoffs")

def fit_score(d, weighted=False, start=(2.259087, 0.007035, -0.1061, 0.183221, 0.008539, -0.0018, -0.21011)):
    """Refit the published functional form LSM = exp(linear predictor) by least squares (unweighted unless stated)."""
    X = np.c_[np.ones(len(d)), d.weight_kg, (d.race == "NH Black").astype(float), d.diabetes, d.ast, d.plt, d.alb].astype(float)
    y = d.lsm.values.astype(float); sw = np.sqrt(d.wt.values / d.wt.mean()) if weighted else np.ones(len(d))
    r = least_squares(lambda b: sw * (np.exp(np.clip(X @ b, -20, 20)) - y), np.array(start), x_scale=[1, .005, .1, .1, .005, .001, .1])
    return r.x
NAMES = ["intercept", "weight_kg", "black", "diabetes", "ast", "platelets", "albumin"]
pj = keyset(F["2017-2018"]); ka = keyset(a); minus_j = a.loc[ka.index[~ka.isin(set(pj))]]
pops = {"published": None, "rebuilt 2017-March 2020 (whole file)": a, "rebuilt 2017-March 2020 without 2017-2018 records": minus_j.reset_index(drop=True),
        "rebuilt 2017-2018": b, "rebuilt 2021-2023": ext}
rows = []
for lab, pop in pops.items():
    for wt_ in ([False] if pop is None else [False, True]):
        if pop is None:
            est = [2.259087, 0.007035, -0.1061, 0.183221, 0.008539, -0.0018, -0.21011]; lo = hi = [np.nan] * 7; n = 2414
        else:
            est = fit_score(pop, wt_); n = len(pop)
            key = list(zip(pop.SDMVSTRA, pop.SDMVPSU)); groups = pd.Series(range(len(pop))).groupby(pd.factorize(pd.Series(key))[0]).apply(list)
            strata = {}
            for i, idx in enumerate(groups): strata.setdefault(key[idx[0]][0], []).append(idx)
            rng = np.random.default_rng(20261225); boots = []
            for _ in range(300):
                take = []
                for psus in strata.values():
                    for j in rng.integers(0, len(psus), size=len(psus)): take += psus[j]
                boots.append(fit_score(pop.iloc[take], wt_, start=est))
            lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
        for k, name in enumerate(NAMES):
            rows.append(dict(sample=lab, weighted=wt_, n=n, term=name, estimate=est[k], lo=lo[k], hi=hi[k]))
save(rows, "score_refit")

# ---------------- E: predictors versus algorithm ----------------
import xgboost
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, GridSearchCV
CONT = ["age", "bmi", "waist", "ast", "alt", "ggt", "alp", "alb", "tbil", "plt", "hba1c", "hdl", "tchol"]; BIN = ["female", "diabetes", "hypertension"]
SETS = {"1 FIB-4 variables (age, AST, ALT, platelets)": ["age", "ast", "alt", "plt"],
        "2 plus BMI": ["age", "ast", "alt", "plt", "bmi"],
        "3 plus waist": ["age", "ast", "alt", "plt", "bmi", "waist"],
        "4 plus GGT": ["age", "ast", "alt", "plt", "bmi", "waist", "ggt"],
        "5 all 16 predictors": CONT + BIN,
        "6 body size only (age, sex, BMI, waist)": ["age", "female", "bmi", "waist"]}
dev, val = D["2017-2020"], D["2021-2023"]
ydev, yval = (dev.lsm >= 8).astype(int).values, (val.lsm >= 8).astype(int).values
cv = StratifiedKFold(5, shuffle=True, random_state=2026)
M, df = core.rw_multipliers(val.SDMVSTRA, val.SDMVPSU, B=1000); w = val.wt.values.astype(float)
black = (val.race == "NH Black").values
P, rows = {}, []
for sname, cols in SETS.items():
    cont = [c for c in cols if c in CONT]; bins = [c for c in cols if c in BIN]
    pre = ColumnTransformer([("c", make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=4, degree=3, extrapolation="linear"), StandardScaler()), cont),
                             ("b", SimpleImputer(strategy="median"), bins)])
    models = {"logistic": (make_pipeline(pre, LogisticRegression(max_iter=10000)), {"logisticregression__C": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1, 3]}),
              "xgboost": (make_pipeline(SimpleImputer(strategy="median"), xgboost.XGBClassifier(subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=2026, n_jobs=2, eval_metric="logloss")),
                          {"xgbclassifier__max_depth": [1, 2, 3, 4, 5, 6], "xgbclassifier__learning_rate": [0.01, 0.03], "xgbclassifier__n_estimators": [200, 400, 700]})}
    for kind, (est, grid) in models.items():
        gs = GridSearchCV(est, grid, scoring="neg_log_loss", cv=cv, n_jobs=1).fit(dev[cols].astype(float), ydev)
        q = gs.predict_proba(val[cols].astype(float))[:, 1]; P[(sname, kind)] = q
        for g, m in [("All", np.ones(len(val), bool)), ("NH Black", black)]:
            y = yval[m].astype(float); e = core.auc_w(y, q[m], w[m])[0]; se, lo, hi = core.se_ci(e, core.auc_w(y, q[m], w[m] * M[:, m]), df)
            rows.append(dict(features=sname, model=kind, group=g, n_features=len(cols), cv_log_loss=-gs.best_score_, best=json.dumps(gs.best_params_),
                             auroc=e, lo=lo, hi=hi, brier=np.average((q[m] - y) ** 2, weights=w[m])))
        print("fitted", sname, kind, flush=True)
save(rows, "ablation")
def auc_pair(qa, qb):
    ea, eb = core.auc_w(yval, qa, w)[0], core.auc_w(yval, qb, w)[0]
    se, lo, hi = core.se_ci(ea - eb, core.auc_w(yval, qa, w * M) - core.auc_w(yval, qb, w * M), df)
    return ea - eb, lo, hi
rows = []
for sname in SETS:
    d_, lo, hi = auc_pair(P[(sname, "xgboost")], P[(sname, "logistic")]); rows.append(dict(comparison="XGBoost minus logistic", features=sname, model="", diff=d_, lo=lo, hi=hi))
for kind in ["logistic", "xgboost"]:
    names = list(SETS)
    for a_, b_ in [(names[1], names[0]), (names[2], names[1]), (names[4], names[2]), (names[4], names[0])]:
        d_, lo, hi = auc_pair(P[(a_, kind)], P[(b_, kind)]); rows.append(dict(comparison=f"{a_}  minus  {b_}", features="", model=kind, diff=d_, lo=lo, hi=hi))
save(rows, "ablation_differences")
print("done")

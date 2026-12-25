"""All analyses of docs/protocol.md. Run from the project root:  python code/analysis.py <project_root>"""
import sys, json, time, warnings, platform
import numpy as np, pandas as pd
ROOT = sys.argv[1]; sys.path.insert(0, ROOT+"/code")
import cohort, core
from scipy import stats
import sklearn, xgboost
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import average_precision_score
from sklearn.base import clone
warnings.filterwarnings("ignore", category=RuntimeWarning)
RAW, TAB = ROOT+"/data/raw", ROOT+"/results/tables"
PER = ["2017-2020","2021-2023"]; GROUPS = ["Hispanic","NH White","NH Black","NH Asian","All"]
T0 = time.time()
def log(m): print(f"[{time.time()-T0:6.0f}s] {m}", flush=True)
def save(df, name): df.to_csv(f"{TAB}/{name}.csv", index=False)

def prep(per, bridge=True, **kw):
    el, flow, full = cohort.load(RAW, per, **kw)
    if per=="2021-2023" and bridge: el = core.bridge_2021(el)
    return core.add_scores(el).reset_index(drop=True), flow
D, FLOW = {}, []
for p in PER:
    D[p], f = prep(p); FLOW += [dict(period=p, step=a, n=b) for a,b in f]
save(pd.DataFrame(FLOW), "participant_flow")

def mask_of(d, g):
    if g=="All": return np.ones(len(d), bool)
    if g=="Not NH Black": return (d.race!="NH Black").values
    return (d.race==g).values

# ---------------- Table 1 ----------------
def wmean(x, w):
    m = np.isfinite(x); return np.sum(x[m]*w[m])/w[m].sum()
rows = []
for p in PER:
    d = D[p]
    for g in GROUPS:
        m = mask_of(d,g); s = d[m]; w = s.wt.values
        r = dict(period=p, group=g, n=int(m.sum()))
        for lab,col in [("Age, years","age"),("BMI, kg/m2","bmi"),("Waist, cm","waist"),("AST, U/L","ast"),("ALT, U/L","alt"),
                        ("Platelets, 1000/uL","plt"),("Albumin, g/dL","alb"),("Liver stiffness, kPa","lsm"),("CAP, dB/m","cap")]:
            r[lab] = wmean(s[col].values.astype(float), w)
        for lab,v in [("Female, %",s.female==1),("Diabetes, %",s.diabetes==1),("LSM >=8 kPa, %",s.lsm>=8),("LSM >=9.7 kPa, %",s.lsm>=9.7),("LSM >=13.6 kPa, %",s.lsm>=13.6)]:
            r[lab] = 100*wmean(v.values.astype(float), w)
        for th in (8,9.7,13.6): r[f"events >={th}"] = int((s.lsm>=th).sum())
        rows.append(r)
save(pd.DataFrame(rows), "table1_characteristics")

# ---------------- Aim 1 ----------------
def nhb_contrasts(d, weighted, thresholds=(9.7,13.6,12.0), B=2000):
    M, df = core.rw_multipliers(d.SDMVSTRA, d.SDMVPSU, B=B)
    w = (d.wt.values if weighted else np.ones(len(d))).astype(float)
    rows, diffs = [], []
    for th in thresholds:
        y = (d.lsm>=th).astype(int).values
        for sc in ["FIB4","APRI","NFS"]:
            est, boot = {}, {}
            for g in GROUPS+["Not NH Black"]:
                m = mask_of(d,g)
                est[g] = core.auc_w(y[m], d[sc].values[m], w[m])[0]; boot[g] = core.auc_w(y[m], d[sc].values[m], w[m]*M[:,m])
            for g in GROUPS:
                se,lo,hi = core.se_ci(est[g], boot[g], df); m = mask_of(d,g)
                rows.append(dict(threshold=th, score=sc, group=g, n=int(m.sum()), events=int(y[m].sum()), auc=est[g], lo=lo, hi=hi))
            for ref in ["NH White","Not NH Black"]:
                delta = est["NH Black"]-est[ref]; se,lo,hi = core.se_ci(delta, boot["NH Black"]-boot[ref], df)
                diffs.append(dict(threshold=th, score=sc, contrast=f"NH Black - {ref}", diff=delta, se=se, lo=lo, hi=hi,
                                  p=2*stats.t.sf(abs(delta/se), df), df=df))
    return pd.DataFrame(rows), pd.DataFrame(diffs)
A, F = [], []
for p in PER:
    for wn, wf in [("weighted",True),("unweighted",False)]:
        a, f = nhb_contrasts(D[p], wf); A.append(a.assign(period=p, weighting=wn)); F.append(f.assign(period=p, weighting=wn))
aucs, difs = pd.concat(A, ignore_index=True), pd.concat(F, ignore_index=True)
save(aucs, "nit_auroc_by_race"); save(difs, "nit_auroc_differences")
def verdicts(wn):
    a = difs[(difs.weighting==wn)&(difs.contrast=="NH Black - NH White")&(difs.threshold.isin([9.7,13.6]))]
    d0 = a[a.period=="2017-2020"].set_index(["score","threshold"]); d1 = a[a.period=="2021-2023"].set_index(["score","threshold"])
    out = d1[["diff","se","lo","hi","p","df"]].copy(); out.columns = ["diff_2021","se_2021","lo_2021","hi_2021","p_2021","df_2021"]
    out["diff_2017"]=d0["diff"]; out["lo_2017"]=d0.lo; out["hi_2017"]=d0.hi; out["p_2017"]=d0.p
    out["p_2021_holm"]=core.holm(out.p_2021.values); out["p_2017_holm"]=core.holm(out.p_2017.values)
    out["mdd_80"]=(stats.t.ppf(.975,out.df_2021)+stats.t.ppf(.80,out.df_2021))*out.se_2021
    def v(r):
        s = np.sign(r.diff_2017)
        if (r.lo_2021>0 and s>0) or (r.hi_2021<0 and s<0): return "replicated"
        if r.diff_2017<r.lo_2021 or r.diff_2017>r.hi_2021: return "not replicated"
        return "inconclusive"
    out["verdict"]=out.apply(v, axis=1)
    return out.reset_index().assign(weighting=wn)
save(pd.concat([verdicts("weighted"), verdicts("unweighted")]), "replication_verdicts")
bril = {("FIB4",9.7):(.66,.63,.59,.70,.63),("APRI",9.7):(.62,.63,.50,.72,.60),("NFS",9.7):(.78,.76,.74,.83,.77),
        ("FIB4",13.6):(.78,.64,.52,.83,.67),("APRI",13.6):(.65,.67,.52,.84,.65),("NFS",13.6):(.85,.78,.76,.91,.81)}   # Bril & Gray 2024, Table 3
t = aucs[(aucs.period=="2017-2020")&(aucs.weighting=="unweighted")]
save(pd.DataFrame([dict(score=sc, threshold=th, group=g, published=v, reproduced=t[(t.score==sc)&(t.threshold==th)&(t.group==g)].auc.iloc[0]) for (sc,th),vals in bril.items() for g,v in zip(GROUPS, vals)]), "reproduction_2017_2020")
log("Aim 1 done")

# sensitivity analyses (NH Black - NH White)
VAR = {"primary":{}, "unbridged chemistry":dict(bridge=False), "missing alcohol excluded":dict(drop_missing_alcohol=True),
       "quality rule relaxed":dict(relax_quality=True), "ages 35-64":dict(), "complete-case unweighted":dict()}
S = []
for name, kw in VAR.items():
    if name=="complete-case unweighted": continue
    for p in PER:
        if name=="unbridged chemistry" and p=="2017-2020": continue
        d,_ = prep(p, **kw)
        if name=="ages 35-64": d = d[(d.age>=35)&(d.age<=64)].reset_index(drop=True)
        _, f = nhb_contrasts(d, True, thresholds=(9.7,13.6), B=1000)
        S.append(f[f.contrast=="NH Black - NH White"].assign(analysis=name, period=p, n=len(d)))
save(pd.concat(S), "sensitivity_nit")
# exploratory (not prespecified): both periods pooled
pool = pd.concat([D[p].assign(wt=D[p].wt*(3.2 if p=="2017-2020" else 2.0)/5.2, SDMVSTRA=D[p].SDMVSTRA+(0 if p=="2017-2020" else 1000)) for p in PER], ignore_index=True)
a,f = nhb_contrasts(pool, True); save(f, "exploratory_pooled_differences"); save(a, "exploratory_pooled_auroc")
log("sensitivity done")

# ---------------- Aim 2: thresholds ----------------
rows=[]
for p in PER:
    d = D[p]; M, df = core.rw_multipliers(d.SDMVSTRA, d.SDMVPSU, B=2000); w = d.wt.values
    for th in (8.0, 9.7):
        y = (d.lsm>=th).values
        for cut in (1.3, 2.67):
            t = (d.FIB4>=cut).values
            for g in GROUPS:
                m = mask_of(d,g)
                for lab,num,den in [("sensitivity",t&y,y),("specificity",~t&~y,~y),("PPV",t&y,t),("NPV",~t&~y,~t),("referred",t,np.ones(len(d),bool))]:
                    n_, d_ = (num&m).astype(float), (den&m).astype(float)
                    est = (w*n_).sum()/(w*d_).sum() if d_.sum() else np.nan
                    boot = ((M*w)@n_)/((M*w)@d_)
                    se,lo,hi = core.se_ci(est, boot, df)
                    rows.append(dict(period=p, outcome=th, cutoff=cut, group=g, measure=lab, value=est, lo=max(0,lo), hi=min(1,hi), numerator=int(n_.sum()), denominator=int(d_.sum())))
save(pd.DataFrame(rows), "fib4_thresholds")
log("Aim 2 done")

# ---------------- Aim 3: published race-coefficient score ----------------
def at_risk(period, reading):
    """Rebuild the population of Sun 2024 as described. reading: how the three entry criteria combine."""
    d = cohort.derive(cohort.merged(RAW, period))
    d = d[(d.age>=18) & d.lsm.notna()]
    d = d[~((d.LBDHBG==1)|(d.LBXHCR==1))]
    d = d[~((d.ast>500)|(d.alt>500))]
    lim = np.where(d.female==1, 2, 3)
    d = d[d.drinks_per_day.notna() & ~(d.drinks_per_day>lim)]
    d = d[~((d.LUXSIQRM>30)&(d.lsm>=7.1))]
    d = d[~(d.MCQ160B==1)]
    d = d[d[["weight_kg","waist","ast","plt","alb"]].notna().all(axis=1)]
    asian = d.RIDRETH3==6
    central = d.waist >= np.where(d.female==1, 80, np.where(asian, 90, 94))
    nmet = (central.astype(int) + (d.tg>=150).astype(int) + (d.hdl < np.where(d.female==1,50,40)).astype(int)
            + (d.hypertension==1).astype(int) + (d.fpg>=100).astype(int))
    c1, c2, c3 = d.dysglycemia==1, (d.alt>30)|(d.ast>30), nmet>=2
    keep = {"any criterion": c1|c2|c3, "all criteria": c1&c2&c3, "dysglycaemia and >=2 metabolic factors": c1&c3}[reading]
    d = d[keep].copy()
    if "WTPH2YR" in d and d.WTPH2YR.notna().any(): d["wt"]=d.WTPH2YR
    else: d["wt"]=d["WTMECPRP" if "WTMECPRP" in d else "WTMEC2YR"]
    return d[d.wt>0].reset_index(drop=True)
recon = [dict(period=p, reading=r, n=len(at_risk(p,r)), published_n={"2017-2020":2414,"2017-2018":1562}.get(p)) for p in ["2017-2020","2017-2018"] for r in ["any criterion","all criteria","dysglycaemia and >=2 metabolic factors"]]
recon = pd.DataFrame(recon); save(recon, "sun_population_reconstruction")
pv = recon[recon.period=="2017-2020"]; READ = pv.iloc[(pv.n-2414).abs().argmin()].reading   # closest sample size only; the published n is not reproduced

perf, cal = [], []
pops = {"all eligible adults": D["2021-2023"],
        "at-risk: dysglycaemia and >=2 metabolic factors (closest n)": at_risk("2021-2023", "dysglycaemia and >=2 metabolic factors"),
        "at-risk: all three criteria (literal reading)": at_risk("2021-2023", "all criteria"),
        "at-risk: any criterion": at_risk("2021-2023", "any criterion")}
for pname, d in pops.items():
    M, df = core.rw_multipliers(d.SDMVSTRA, d.SDMVPSU, B=2000); w = d.wt.values
    black = (d.race=="NH Black").values.astype(float)
    for variant, b in [("published (with race term)", black), ("race term removed", np.zeros(len(d)))]:
        lss = core.lss_sun(d.weight_kg.values, b, d.diabetes.values, d.ast.values, d.plt.values, d.alb.values)
        prob = core.lss_prob_f3f4(lss)
        for g in GROUPS:
            m = mask_of(d,g); W = w[m]*M[:,m]
            for lab, y in [("F3-F4 (LSM>=10.1)", (d.lsm>=10.1).values[m].astype(float)), ("F4 (LSM>14)", (d.lsm>14).values[m].astype(float))]:
                est = core.auc_w(y, lss[m], w[m])[0]; se,lo,hi = core.se_ci(est, core.auc_w(y, lss[m], W), df)
                r = dict(population=pname, variant=variant, group=g, outcome=lab, n=int(m.sum()), events=int(y.sum()), auroc=est, auroc_lo=lo, auroc_hi=hi)
                for nm, num, den in [("sens_at_7.3", (lss[m]>=7.3)*y, y), ("spec_at_7.3", (lss[m]<7.3)*(1-y), 1-y), ("flagged_at_7.3", (lss[m]>=7.3).astype(float), np.ones(m.sum()))]:
                    e = (w[m]*num).sum()/(w[m]*den).sum(); se,l,h = core.se_ci(e, (W@num)/(W@den), df); r.update({nm:e, nm+"_lo":l, nm+"_hi":h})
                if lab.startswith("F3"):
                    o = (w[m]*y).sum()/w[m].sum(); ex = (w[m]*prob[m]).sum()/w[m].sum()
                    bo = (W@y)/W.sum(1); be = (W@prob[m])/W.sum(1)
                    se,l,h = core.se_ci(np.log(o/ex), np.log(bo/be), df)
                    r.update(observed=o, predicted=ex, obs_over_exp=o/ex, oe_lo=np.exp(l), oe_hi=np.exp(h), brier=(w[m]*(prob[m]-y)**2).sum()/w[m].sum())
                perf.append(r)
save(pd.DataFrame(perf), "sun_external_validation")
# effect of the race term in NH Black adults: paired differences (published minus removed)
rows=[]
for pname, d in pops.items():
    M, df = core.rw_multipliers(d.SDMVSTRA, d.SDMVPSU, B=2000); m = (d.race=="NH Black").values; w = d.wt.values[m]; W = w*M[:,m]
    s1 = core.lss_sun(d.weight_kg.values, m.astype(float), d.diabetes.values, d.ast.values, d.plt.values, d.alb.values)[m]
    s0 = core.lss_sun(d.weight_kg.values, 0.0, d.diabetes.values, d.ast.values, d.plt.values, d.alb.values)[m]
    for lab, sel in [("flagged at 7.3", np.ones(m.sum(),bool)), ("sensitivity for F4 at 7.3", (d.lsm>14).values[m]), ("sensitivity for F3-F4 at 7.3 (not a published use)", (d.lsm>=10.1).values[m])]:
        k = sel.astype(float); vals=[]
        for sc in (s1, s0):
            h = (sc>=7.3)*k; vals.append(((w*h).sum()/(w*k).sum(), (W@h)/(W@k), int(h.sum())))
        r = dict(population=pname, measure=lab, denominator=int(k.sum()), with_term_count=vals[0][2], without_term_count=vals[1][2])
        for nm, e, b in [("with_term", vals[0][0], vals[0][1]), ("without_term", vals[1][0], vals[1][1]), ("diff", vals[0][0]-vals[1][0], vals[0][1]-vals[1][1])]:
            se,lo,hi = core.se_ci(e, b, df); r.update({nm:e, nm+"_lo":lo, nm+"_hi":hi})
        rows.append(r)
save(pd.DataFrame(rows), "sun_race_term_effect")
log("Aim 3 done")

# ---------------- Aim 4: models ----------------
CONT = ["age","bmi","waist","ast","alt","ggt","alp","alb","tbil","plt","hba1c","hdl","tchol"]; BIN = ["female","diabetes","hypertension"]
RACE = ["race_Hispanic","race_NH Black","race_NH Asian"]
def X_of(d, aware):
    X = d[CONT+BIN].astype(float).copy()
    if aware:
        for r in RACE: X[r] = (d.race==r[5:]).astype(float)
    return X
dev, ext = D["2017-2020"], D["2021-2023"]
ydev, yext = (dev.lsm>=8).astype(int).values, (ext.lsm>=8).astype(int).values
miss = pd.DataFrame({"variable":CONT+BIN, "missing_2017_2020_pct":[100*dev[c].isna().mean() for c in CONT+BIN], "missing_2021_2023_pct":[100*ext[c].isna().mean() for c in CONT+BIN]})
save(miss, "missingness")
cv = StratifiedKFold(5, shuffle=True, random_state=2026)
def build(kind, aware):
    bins = BIN + (RACE if aware else [])
    if kind=="logistic":
        pre = ColumnTransformer([("c", make_pipeline(SimpleImputer(strategy="median"), SplineTransformer(n_knots=4, degree=3, extrapolation="linear"), StandardScaler()), CONT),
                                 ("b", SimpleImputer(strategy="median"), bins)])
        return make_pipeline(pre, LogisticRegression(max_iter=5000)), {"logisticregression__C":[0.003,0.01,0.03,0.1,0.3,1]}
    if kind=="random_forest":
        return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=500, random_state=2026, n_jobs=-1)), \
               {"randomforestclassifier__min_samples_leaf":[10,25,50,100], "randomforestclassifier__max_features":["sqrt",0.4]}
    return make_pipeline(SimpleImputer(strategy="median"), xgboost.XGBClassifier(subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=2026, n_jobs=-1, eval_metric="logloss")), \
           {"xgbclassifier__max_depth":[2,3,4], "xgbclassifier__learning_rate":[0.01,0.03], "xgbclassifier__n_estimators":[200,400,700]}
PRED, TUNE, FROZEN = {}, [], {}
for kind in ["logistic","random_forest","xgboost"]:
    for aware in (False, True):
        est, grid = build(kind, aware)
        gs = GridSearchCV(est, grid, scoring="neg_log_loss", cv=cv).fit(X_of(dev,aware), ydev)
        name = f"{kind} ({'race-aware' if aware else 'race-free'})"
        PRED[name] = gs.predict_proba(X_of(ext,aware))[:,1]
        FROZEN[name] = (clone(gs.best_estimator_).fit(X_of(dev,aware), ydev), aware)
        TUNE.append(dict(model=name, cv_log_loss=-gs.best_score_, best=json.dumps(gs.best_params_)))
        log(f"tuned {name}")
        g2 = gs.best_estimator_
        g2.fit(X_of(dev,aware), ydev, **{g2.steps[-1][0]+"__sample_weight": dev.wt.values/dev.wt.mean()})
        PRED[name+" [weighted training]"] = g2.predict_proba(X_of(ext,aware))[:,1]
for sc in ["FIB4","NFS"]:   # scores mapped to probabilities on development data only
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(dev[[sc]], ydev); PRED[f"{sc} (recalibrated on 2017-2020)"] = lr.predict_proba(ext[[sc]])[:,1]
save(pd.DataFrame(TUNE), "tuning")
pd.DataFrame(PRED).assign(SEQN=ext.SEQN, y=yext, race=ext.race, wt=ext.wt).to_csv(f"{TAB}/predictions_2021_2023.csv", index=False)

raw_ext = prep("2021-2023", bridge=False)[0]
assert (raw_ext.SEQN.values==ext.SEQN.values).all()
rows=[]
for name,(mod,aware) in FROZEN.items():
    for lab, d in [("bridged", ext), ("unbridged", raw_ext)]:
        q = mod.predict_proba(X_of(d,aware))[:,1]
        for g in GROUPS:
            m = mask_of(d,g); ww = d.wt.values[m]; y = yext[m].astype(float)
            rows.append(dict(model=name, chemistry=lab, group=g, auroc=core.auc_w(y,q[m],ww)[0], brier=(ww*(q[m]-y)**2).sum()/ww.sum(), obs_over_exp=(ww*y).sum()/(ww*q[m]).sum()))
save(pd.DataFrame(rows), "sensitivity_model_bridging")
def logit(p): p = np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def irls(y, x, w, offset=None, slope=True, iters=50):
    X = np.c_[np.ones_like(x), x] if slope else np.ones((len(x),1)); off = 0 if offset is None else offset
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1/(1+np.exp(-(X@b+off))); g = X.T@(w*(y-mu)); H = (X*(w*mu*(1-mu))[:,None]).T@X
        step = np.linalg.solve(H+1e-10*np.eye(len(b)), g); b += step
        if np.abs(step).max()<1e-8: break
    return b
M, df = core.rw_multipliers(ext.SDMVSTRA, ext.SDMVPSU, B=1000); w = ext.wt.values
met, dca = [], []
for name, p in PRED.items():
    for g in GROUPS:
        m = mask_of(ext,g); y = yext[m].astype(float); q = p[m]; ww = w[m]; W = ww*M[:,m]
        r = dict(model=name, group=g, n=int(m.sum()), events=int(y.sum()))
        for nm, e, boot in [
            ("auroc", core.auc_w(y,q,ww)[0], core.auc_w(y,q,W)),
            ("brier", (ww*(q-y)**2).sum()/ww.sum(), (W@((q-y)**2))/W.sum(1)),
            ("obs_over_exp", (ww*y).sum()/(ww*q).sum(), (W@y)/(W@q))]:
            se,lo,hi = core.se_ci(e, boot, df); r.update({nm:e, nm+"_lo":lo, nm+"_hi":hi})
        r["auprc"] = average_precision_score(y, q, sample_weight=ww); r["prevalence"] = (ww*y).sum()/ww.sum()
        x = logit(q); wn = ww/ww.mean()
        r["cal_slope"] = irls(y,x,wn)[1]; r["cal_in_large"] = irls(y,x,wn,offset=x,slope=False)[0]
        sl = np.array([irls(y,x,(W[i]/ww.mean()))[1] for i in range(300)]); se,lo,hi = core.se_ci(r["cal_slope"], sl, df); r.update(cal_slope_lo=lo, cal_slope_hi=hi)
        for t in (0.10,):
            ref = (q>=t).astype(float)
            r["referred_at_0.10"] = (ww*ref).sum()/ww.sum(); r["sens_at_0.10"] = (ww*ref*y).sum()/(ww*y).sum(); r["spec_at_0.10"] = (ww*(1-ref)*(1-y)).sum()/(ww*(1-y)).sum()
        met.append(r)
        for t in np.arange(0.03,0.301,0.01):
            ref = q>=t
            nb = ((ww*(ref&(y==1))).sum() - (ww*(ref&(y==0))).sum()*t/(1-t))/ww.sum()
            alln = r["prevalence"] - (1-r["prevalence"])*t/(1-t)
            dca.append(dict(model=name, group=g, threshold=round(float(t),2), net_benefit=nb, treat_all=alln))
save(pd.DataFrame(met), "model_performance_2021_2023"); save(pd.DataFrame(dca), "decision_curves")
# paired comparisons
rows=[]
pairs = [(f"{k} (race-aware)", f"{k} (race-free)") for k in ["logistic","random_forest","xgboost"]] + \
        [(f"{k} (race-free)", "FIB4 (recalibrated on 2017-2020)") for k in ["logistic","random_forest","xgboost"]]
for a,b in pairs:
    for g in GROUPS:
        m = mask_of(ext,g); y = yext[m].astype(float); ww = w[m]; W = ww*M[:,m]
        for nm, ea, ba, eb, bb in [("auroc", core.auc_w(y,PRED[a][m],ww)[0], core.auc_w(y,PRED[a][m],W), core.auc_w(y,PRED[b][m],ww)[0], core.auc_w(y,PRED[b][m],W)),
                                   ("brier", (ww*(PRED[a][m]-y)**2).sum()/ww.sum(), (W@((PRED[a][m]-y)**2))/W.sum(1), (ww*(PRED[b][m]-y)**2).sum()/ww.sum(), (W@((PRED[b][m]-y)**2))/W.sum(1))]:
            se,lo,hi = core.se_ci(ea-eb, ba-bb, df)
            rows.append(dict(model_a=a, model_b=b, group=g, metric=nm, diff=ea-eb, lo=lo, hi=hi, p=2*stats.t.sf(abs((ea-eb)/se), df)))
save(pd.DataFrame(rows), "model_comparisons")
json.dump(dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, xgboost=xgboost.__version__,
               bootstrap_seed=20261225, model_seed=2026, closest_sun_reading=READ, design_df={p:int(core.rw_multipliers(D[p].SDMVSTRA,D[p].SDMVPSU,B=2)[1]) for p in PER}),
          open(f"{TAB}/run_info.json","w"), indent=1)
log("all done")

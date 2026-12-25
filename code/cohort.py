"""Build the analysis cohorts from official NHANES XPT files (rules: docs/protocol.md)."""
import numpy as np, pandas as pd

def read(raw, name):
    d = pd.read_sas(f"{raw}/{name}.xpt", format="xport")
    num = d.select_dtypes("number").columns
    d[num] = d[num].mask(d[num].abs() < 1e-60, 0.0)   # XPT stores zero as ~5e-79
    d["SEQN"] = d["SEQN"].astype("int64")
    return d

KEEP = {
 "DEMO": ["RIAGENDR","RIDAGEYR","RIDRETH3","SDMVSTRA","SDMVPSU"],
 "LUX": ["LUAXSTAT","LUXSMED","LUXCAPM","LUXSIQRM","LUANMVGP"],
 "BMX": ["BMXWT","BMXHT","BMXBMI","BMXWAIST"],
 "BIOPRO": ["LBXSATSI","LBXSASSI","LBXSGTSI","LBXSAL","LBXSAPSI","LBXSTB","WTPH2YR"],
 "CBC": ["LBXPLTSI"], "GHB": ["LBXGH"], "GLU": ["LBXGLU"], "HDL": ["LBDHDD"], "TCHOL": ["LBXTC"],
 "TRIGLY": ["LBXTLG","LBXTR"], "INS": ["LBXIN"],
 "DIQ": ["DIQ010","DIQ050","DIQ070"], "BPQ": ["BPQ020"],
 "MCQ": ["MCQ160B","MCQ510D","MCQ510E","MCQ510F"],
 "HEPBD": ["LBDHBG"], "HEPC": ["LBXHCR"], "ALQ": ["ALQ111","ALQ121","ALQ130"],
}
DAYS = {0:0, 1:365, 2:313, 3:182, 4:104, 5:52, 6:30, 7:12, 8:9, 9:4.5, 10:1.5}   # ALQ121 -> drinking days/year

def merged(raw, period):
    fn = {"2017-2020": lambda s: "P_"+s, "2021-2023": lambda s: s+"_L", "2017-2018": lambda s: s+"_J"}[period]
    d = None
    for stem, cols in KEEP.items():
        t = read(raw, fn(stem))
        wcols = [w for w in ("WTMECPRP","WTMEC2YR") if w in t.columns] if stem=="DEMO" else []
        t = t[["SEQN"] + [c for c in cols if c in t.columns] + wcols]
        d = t if d is None else d.merge(t, on="SEQN", how="left", validate="one_to_one")
    d["period"] = period
    return d

def derive(d):
    d = d.copy()
    d["age"] = d.RIDAGEYR; d["female"] = (d.RIAGENDR==2).astype(int)
    d["race"] = d.RIDRETH3.map({1:"Hispanic",2:"Hispanic",3:"NH White",4:"NH Black",6:"NH Asian",7:"Other"})
    d["weight_kg"]=d.BMXWT; d["bmi"]=d.BMXBMI; d["waist"]=d.BMXWAIST
    for new, old in dict(ast="LBXSASSI", alt="LBXSATSI", ggt="LBXSGTSI", alb="LBXSAL", alp="LBXSAPSI",
                         tbil="LBXSTB", plt="LBXPLTSI", hba1c="LBXGH", fpg="LBXGLU", hdl="LBDHDD",
                         tchol="LBXTC", insulin="LBXIN", lsm="LUXSMED", cap="LUXCAPM").items():
        d[new] = d[old] if old in d.columns else np.nan
    d["tg"] = d["LBXTLG"] if "LBXTLG" in d.columns else d.get("LBXTR", np.nan)
    diq = (d.DIQ010==1) | (d.DIQ050==1) | (d.get("DIQ070", pd.Series(np.nan, index=d.index))==1)
    d["diabetes"] = (diq | (d.hba1c>=6.5) | (d.fpg>=126)).astype(int)
    d["dysglycemia"] = ((d.diabetes==1) | (d.hba1c>=5.7) | (d.fpg>=100)).astype(int)
    d["hypertension"] = np.where(d.BPQ020==1, 1.0, np.where(d.BPQ020==2, 0.0, np.nan))
    # alcohol: grams per day, 14 g per standard drink
    days = d.ALQ121.map(DAYS); drinks = d.ALQ130.where(d.ALQ130 < 100)
    g = drinks*14*days/365
    g = g.mask((d.ALQ111==2) | (d.ALQ121==0), 0.0)
    d["alcohol_g_day"] = g
    d["drinks_per_day"] = g/14
    return d

def eligibility(d, relax_quality=False, drop_missing_alcohol=False):
    """Return (eligible rows, list of (step, n remaining)) in a fixed order."""
    flow = []
    def step(mask, label):
        nonlocal d
        d = d[mask.loc[d.index]]; flow.append((label, len(d)))
    base = d
    flow.append(("In demographic file", len(d)))
    step(base.age>=18, "Age >= 18 years")
    if relax_quality: step(base.lsm.notna(), "Any liver stiffness value (quality rule relaxed)")
    else:            step((base.LUAXSTAT==1) & base.lsm.notna(), "Complete, reliable elastography")
    step(~((base.LBDHBG==1) | (base.LBXHCR==1)), "No hepatitis B surface antigen or HCV RNA")
    other = pd.Series(False, index=base.index)
    for c in ("MCQ510D","MCQ510E","MCQ510F"):
        if c in base.columns: other |= base[c].notna()
    step(~other, "No reported viral, autoimmune or other liver disease")
    lim = np.where(base.female==1, 20, 30)
    step(~(base.alcohol_g_day > pd.Series(lim, index=base.index)), "No significant alcohol use")
    if drop_missing_alcohol: step(base.alcohol_g_day.notna(), "Alcohol data present")
    step(base.race!="Other", "Race/ethnicity not Other or multiracial")
    step(base[["ast","alt","plt","alb","bmi"]].notna().all(axis=1), "AST, ALT, platelets, albumin, BMI present")
    return d, flow

def load(raw, period, **kw):
    full = derive(merged(raw, period))
    el, flow = eligibility(full, **kw)
    # phlebotomy weight where CDC provides one (2021-2023), otherwise examination weight
    if "WTPH2YR" in el.columns and el.WTPH2YR.notna().any():  el = el.assign(wt=el.WTPH2YR)
    else: el = el.assign(wt=el["WTMECPRP" if "WTMECPRP" in el.columns else "WTMEC2YR"])
    return el, flow, full

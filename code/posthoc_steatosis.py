"""Post hoc check, added after internal peer review: the three scores in adults with steatosis (CAP).
Usage: python code/posthoc_steatosis.py <project_root>"""
import sys, numpy as np, pandas as pd
from scipy import stats
ROOT = sys.argv[1]; sys.path.insert(0, f"{ROOT}/code")
import cohort, core

GROUPS_REF = ["NH White", "Not NH Black"]

def contrasts(d, B=2000):
    M, df = core.rw_multipliers(d.SDMVSTRA, d.SDMVPSU, B=B)
    w = d.wt.values.astype(float); black = (d.race == "NH Black").values
    masks = {"NH Black": black, "NH White": (d.race == "NH White").values, "Not NH Black": ~black}
    rows = []
    for th in (9.7, 13.6):
        y = (d.lsm >= th).astype(int).values
        for sc in ["FIB4", "APRI", "NFS"]:
            est = {g: core.auc_w(y[m], d[sc].values[m], w[m])[0] for g, m in masks.items()}
            boot = {g: core.auc_w(y[m], d[sc].values[m], w[m]*M[:, m]) for g, m in masks.items()}
            for ref in GROUPS_REF:
                delta = est["NH Black"] - est[ref]; se, lo, hi = core.se_ci(delta, boot["NH Black"] - boot[ref], df)
                rows.append(dict(threshold=th, score=sc, contrast=f"NH Black - {ref}", diff=delta, lo=lo, hi=hi,
                                 events_black=int(y[black].sum()), n_black=int(black.sum())))
    return pd.DataFrame(rows)

out = []
for per in ["2017-2020", "2021-2023"]:
    el, _, _ = cohort.load(f"{ROOT}/data/raw", per)
    if per == "2021-2023": el = core.bridge_2021(el)
    el = core.add_scores(el).reset_index(drop=True)
    for cut in (248, 285):
        d = el[el.cap >= cut].reset_index(drop=True)
        out.append(contrasts(d).assign(period=per, cap_cut=cut, n=len(d), cap_missing=int(el.cap.isna().sum())))
res = pd.concat(out, ignore_index=True)
res.to_csv(f"{ROOT}/results/tables/posthoc_steatosis.csv", index=False)
print(res[res.contrast == "NH Black - NH White"][["period","cap_cut","n","threshold","score","diff","lo","hi","events_black","cap_missing"]].round(3).to_string(index=False))

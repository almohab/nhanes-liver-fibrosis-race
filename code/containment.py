"""Are NHANES 2017-2018 (J) participants contained in the 2017-March 2020 (P) file?  python code/containment.py <root>"""
import sys, pandas as pd
ROOT=sys.argv[1]; sys.path.insert(0, ROOT+"/code"); import cohort
V = ["RIDAGEYR","RIAGENDR","RIDRETH3","BMXWT","BMXHT","BMXWAIST","LUXSMED","LUXCAPM","LBXSASSI","LBXSATSI","LBXPLTSI","LBXSAL"]
J = cohort.merged(ROOT+"/data/raw","2017-2018"); P = cohort.merged(ROOT+"/data/raw","2017-2020")
J = J.dropna(subset=["LUXSMED","LBXSASSI","BMXWT"]); P = P.dropna(subset=["LUXSMED","LBXSASSI","BMXWT"])
key = lambda d: d[V].round(4).astype(str).agg("|".join, axis=1)
n = key(J).map(key(P).value_counts()).fillna(0)
out = pd.DataFrame([dict(j_records=len(J), found_in_P=int((n>0).sum()), multiple=int((n>1).sum()), variables_matched=len(V))])
out.to_csv(ROOT+"/results/tables/cycle_overlap.csv", index=False); print(out.to_string(index=False))

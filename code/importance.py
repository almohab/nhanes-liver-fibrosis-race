"""Permutation importance of the CV-selected race-free model (XGBoost) on 2021-2023.  python code/importance.py <root>"""
import sys, json, numpy as np, pandas as pd
ROOT=sys.argv[1]; sys.path.insert(0, ROOT+"/code")
import cohort, core, xgboost
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
CONT=["age","bmi","waist","ast","alt","ggt","alp","alb","tbil","plt","hba1c","hdl","tchol"]; BIN=["female","diabetes","hypertension"]
dev = cohort.load(ROOT+"/data/raw","2017-2020")[0]; ext = core.bridge_2021(cohort.load(ROOT+"/data/raw","2021-2023")[0])
t = pd.read_csv(ROOT+"/results/tables/tuning.csv"); best = json.loads(t[t.model=="xgboost (race-free)"].best.iloc[0])
m = make_pipeline(SimpleImputer(strategy="median"), xgboost.XGBClassifier(subsample=0.8, colsample_bytree=0.8, min_child_weight=5, random_state=2026, n_jobs=-1, eval_metric="logloss"))
m.set_params(**best); X, Xe = dev[CONT+BIN].astype(float), ext[CONT+BIN].astype(float); m.fit(X, (dev.lsm>=8).astype(int))
y, w = (ext.lsm>=8).astype(int).values, ext.wt.values
p = m.predict_proba(Xe)[:,1]; base = core.auc_w(y,p,w)[0]
saved = pd.read_csv(ROOT+"/results/tables/predictions_2021_2023.csv")["xgboost (race-free)"].values
print("refit matches saved predictions, max difference:", float(np.abs(saved-p).max()))
rng = np.random.default_rng(2026); rows=[]
for c in CONT+BIN:
    drops=[]
    for _ in range(20):
        Z = Xe.copy(); Z[c] = rng.permutation(Z[c].values); drops.append(base-core.auc_w(y,m.predict_proba(Z)[:,1],w)[0])
    rows.append(dict(variable=c, auroc_drop=np.mean(drops), sd=np.std(drops, ddof=1)))
pd.DataFrame(rows).sort_values("auroc_drop", ascending=False).to_csv(ROOT+"/results/tables/permutation_importance.csv", index=False)

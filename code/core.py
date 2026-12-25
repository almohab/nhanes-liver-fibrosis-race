"""Non-invasive scores, survey-aware statistics (NHANES stratified PSU bootstrap)."""
import numpy as np, pandas as pd
from scipy import stats

def fib4(age, ast, alt, plt): return age*ast/(plt*np.sqrt(alt))
def apri(ast, plt, uln=40.0): return (ast/uln)*100.0/plt
def nfs(age, bmi, dysgly, ast, alt, plt, alb):
    return -1.675 + 0.037*age + 0.094*bmi + 1.13*dysgly + 0.99*(ast/alt) - 0.013*plt - 0.66*alb
def fli(tg, bmi, ggt, waist):
    z = 0.953*np.log(tg) + 0.139*bmi + 0.718*np.log(ggt) + 0.053*waist - 15.745
    return 100.0/(1.0+np.exp(-z))
def hsi(alt, ast, bmi, dm, female): return 8.0*(alt/ast) + bmi + 2.0*dm + 2.0*female
def nafld_lfs(mets, t2dm, insulin, ast, alt):
    return -2.89 + 1.18*mets + 0.45*t2dm + 0.15*insulin + 0.04*ast - 0.94*(ast/alt)
def lss_sun(wt, black, dm, ast, plt, alb):
    return np.exp(0.007035*wt - 0.1061*black + 0.183221*dm + 0.008539*ast - 0.0018*plt - 0.21011*alb + 2.259087)
def lss_prob_f3f4(lss): return np.clip(0.0091*lss**2 - 0.0791*lss + 0.1933, 0.0, 1.0)

def bridge_2021(d):
    """CDC Deming equations, Cobas 8000 -> 6000 scale (BIOPRO_L documentation). ALT, GGT, ALP bridged; AST, albumin: none.
    ALP was added after the first run (protocol amendment 1)."""
    d = d.copy(); d["alt"] = -1.529 + 1.035*d.alt; d["ggt"] = 0.9735 + 0.9444*d.ggt; d["alp"] = 0.6098 + 0.9041*d.alp
    d["alt"] = d.alt.clip(lower=1); d["ggt"] = d.ggt.clip(lower=1); return d

def add_scores(d):
    d = d.copy()
    d["FIB4"] = fib4(d.age, d.ast, d.alt, d.plt); d["APRI"] = apri(d.ast, d.plt)
    d["NFS"]  = nfs(d.age, d.bmi, d.dysglycemia, d.ast, d.alt, d.plt, d.alb)
    return d

# ---------- design-based bootstrap ----------
def rw_multipliers(strata, psu, B=2000, seed=20261225):
    """Rao-Wu rescaling bootstrap: (B, n) weight multipliers, and design degrees of freedom."""
    rng = np.random.default_rng(seed)
    key = pd.MultiIndex.from_arrays([np.asarray(strata), np.asarray(psu)])
    code, uniq = pd.factorize(key)
    h = np.array([u[0] for u in uniq]); M = np.ones((B, len(uniq)))
    for s in np.unique(h):
        idx = np.where(h == s)[0]; n = len(idx)
        if n < 2: continue
        draws = rng.integers(0, n, size=(B, n-1))
        cnt = np.stack([(draws == k).sum(1) for k in range(n)], axis=1)
        M[:, idx] = cnt * n/(n-1)
    df = len(uniq) - len(np.unique(h))
    return M[:, code], df

def auc_w(y, s, W):
    """Weighted AUROC with ties; W is (n,) or (B, n)."""
    y = np.asarray(y); s = np.asarray(s); W = np.atleast_2d(W)
    o = np.argsort(s, kind="mergesort"); y, s, W = y[o], s[o], W[:, o]
    start = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos = np.add.reduceat(W*(y == 1), start, axis=1); neg = np.add.reduceat(W*(y == 0), start, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    den = pos.sum(1)*neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos*(below + 0.5*neg)).sum(1)/den

def se_ci(est, boot, df):
    boot = boot[np.isfinite(boot)]; se = boot.std(ddof=1); t = stats.t.ppf(0.975, df)
    return se, est - t*se, est + t*se

def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for i, k in enumerate(o):
        run = max(run, min(1, (len(p)-i)*p[k])); adj[k] = run
    return adj

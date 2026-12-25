"""Worked-value tests for every score (computed term by term).  python code/test_scores.py <root>"""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]+"/code"); import core
T = [("FIB4", core.fib4(50,40,25,200), 2.0, 1e-9), ("APRI", core.apri(40,200), 0.5, 1e-9),
     ("NFS", core.nfs(50,30,1,40,50,200,4.0), -0.323, 1e-9), ("FLI", core.fli(150,30,40,100), 75.93, 0.01),
     ("HSI", core.hsi(40,32,30,1,1), 44.0, 1e-9), ("NAFLD_LFS", core.nafld_lfs(1,1,10,30,45), 0.8133333333, 1e-9),
     ("LSS", core.lss_sun(80,0,0,25,250,4.0), np.exp(1.7449120), 1e-4), ("race ratio", core.lss_sun(80,1,0,25,250,4.0)/core.lss_sun(80,0,0,25,250,4.0), np.exp(-0.1061), 1e-9),
     ("AUC ties", core.auc_w([0,1,0,1],[1,1,0,2],np.ones(4))[0], 0.875, 1e-12)]
bad = 0
for n,g,e,tol in T:
    ok = abs(g-e)<=tol; bad += not ok; print("PASS" if ok else "FAIL", n, float(g), e)
sys.exit(bad)

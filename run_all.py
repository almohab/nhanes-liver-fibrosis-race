"""Run the whole analysis in order. Usage: python run_all.py   (after python download_data.py)"""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
STEPS = ["test_scores", "analysis", "containment", "importance", "posthoc_steatosis",
         "audit_analyses", "audit_recompute", "figures_v2"]

for folder in ("results/tables", "results/audit", "results/figures_v2"):
    os.makedirs(os.path.join(ROOT, folder), exist_ok=True)
for step in STEPS:
    print("==", step, flush=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "code", step + ".py"), ROOT], check=True)
print("done")

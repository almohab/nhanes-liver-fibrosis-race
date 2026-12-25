# Non-invasive liver fibrosis tests and race in NHANES 2021-2023

Analysis code for the manuscript "Non-invasive liver fibrosis tests and race in NHANES 2021-2023: statistical power, independence of a published validation and the effect of a race term".

## Authors

Hadi Almohab (1, corresponding, [ORCID](https://orcid.org/0009-0001-4247-3119)), Deden Witarsyah (1), Adhi Kusnadi (1), Laila Fitriana (2), Deshinta Arrova Dewi (3), Anggy Pradiftha Junfithrana (1)

1. Faculty of Engineering, Computer, and Design, Nusa Putra University, Sukabumi 43152, Indonesia
2. Faculty of Teacher Training and Education, Universitas Sebelas Maret, Surakarta 57126, Indonesia
3. Faculty of Data Science and Information Technology, INTI International University, Nilai 71800, Malaysia

## Run

```
pip install -r requirements.txt
python download_data.py
python run_all.py
```

The study used Python 3.10.12. Outputs are written to `results/`. Random seeds are fixed (2026 for models, 20261225 for the bootstrap).

## Contents

| Path | Content |
|---|---|
| `code/cohort.py`, `code/core.py` | Cohort rules, scores, survey bootstrap |
| `code/test_scores.py` | Worked-value tests of the formulas |
| `code/analysis.py` | Cohorts, group comparisons, published score, models, sensitivity analyses |
| `code/containment.py`, `code/importance.py`, `code/posthoc_steatosis.py` | Record overlap, permutation importance, steatosis subgroup |
| `code/audit_analyses.py`, `code/audit_recompute.py` | Post hoc analyses and a second implementation of the main results |
| `code/figures_v2.py` | Figures of the manuscript |
| `data/manifest.json` | Address, size and SHA-256 of each CDC file |
| `docs/` | Protocol (written before outcome analysis, not publicly registered), amendment and data provenance |

## Data

No participant data is stored here. The files are public-use data from the US National Center for Health Statistics (NHANES). Their use is limited to statistical reporting and analysis, and no attempt may be made to identify participants.

An AI system (Claude, Anthropic) was used to write the analysis code, as disclosed in the manuscript.

The code is for research. It is not a clinical tool.

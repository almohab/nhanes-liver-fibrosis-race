# Analysis protocol (fixed before any outcome analysis)

Working title: Do racial and ethnic differences in non-invasive liver fibrosis tests replicate?
An independent replication and external validation study in NHANES August 2021 - August 2023.

Status at writing: data files downloaded and checksummed; no outcome has been tabulated or modelled.
This is a self-recorded protocol, not a public preregistration.

## Data
- Official CDC/NCHS public-use files only (data/raw/manifest.json: URL, size, SHA-256).
- Discovery period: 2017-March 2020 (P_ files). Independent period: August 2021-August 2023 (_L files).
- The 2017-2018 files (_J) are used only to test whether they are contained in the P_ files.

## Eligibility (follows Bril & Gray, Obesity 2024, doi:10.1002/oby.23960)
- Age >= 18; complete elastography (LUAXSTAT = 1: fasted >= 3 h, >= 10 measures, IQR/median < 30%).
- Exclude: HBsAg positive; HCV RNA positive; self-reported hepatitis/other chronic liver disease other than
  fatty liver; mean alcohol > 30 g/day (men) or > 20 g/day (women), 14 g per drink.
- Exclude race/ethnicity "Other / multiracial". Mexican American and Other Hispanic are combined.
- Missing alcohol data: retained in the primary analysis; excluded in a sensitivity analysis.
- Deviation from the original: steatogenic medication exclusion is not applied (prescription files not used).

## Outcomes (liver stiffness, kPa)
- Replication outcomes (as original): >= 9.7 (advanced fibrosis), >= 13.6 (cirrhosis); secondary >= 12.0.
- Clinical referral outcome for models: >= 8.0.

## Aim 1: replication (primary, confirmatory)
Claims tested: AUROC in non-Hispanic Black (NHB) adults minus AUROC in all other included adults, and
NHB minus non-Hispanic White, for FIB-4, APRI, NFS at >= 9.7 and >= 13.6 kPa.
Primary contrast (6 tests): NHB minus non-Hispanic White; Holm correction.
Verdict for each, in the 2021-2023 data:
- "replicated": 95% CI of the difference excludes 0 in the original direction;
- "not replicated": 95% CI excludes the difference estimated in 2017-2020 by the same code;
- otherwise "inconclusive". Minimum detectable difference (80% power) is reported for each.
Before testing 2021-2023, the same code must reproduce the original 2017-2020 AUROCs approximately.

## Aim 2: clinical thresholds
Sensitivity, specificity, PPV, NPV of FIB-4 >= 1.3 and >= 2.67 by race/ethnicity and period, outcome >= 8 and >= 9.7.

## Aim 3: external validation of a published race-coefficient score (Sun, Diseases 2024, doi:10.3390/diseases12070150)
Applied unchanged to 2021-2023, in the authors' at-risk population where it can be rebuilt and in all eligible adults:
AUROC, calibration of P(F3+F4) against LSM >= 10.1 kPa (authors' F3 definition), by race, with and without the race term.
Also: are 2017-2018 participants (the authors' validation set) contained in the 2017-2020 derivation file?

## Aim 4: machine-learning models (secondary)
- Predictors: age, sex, BMI, waist, diabetes, AST, ALT, GGT, ALP, albumin, total bilirubin, platelets,
  HbA1c, HDL, total cholesterol, hypertension. Race-aware versions add race/ethnicity. All use routine tests only.
- Algorithms: L2 logistic regression (splines), random forest, XGBoost.
- Tuning: 5-fold cross-validation inside 2017-2020 only, selecting on log loss. Models then frozen.
- One evaluation on 2021-2023. Comparators: FIB-4, NFS.
- Metrics: AUROC, AUPRC, Brier, calibration intercept and slope, O/E, decision curves (thresholds 0.03-0.30),
  overall and by race/ethnicity. Outcome >= 8 kPa.

## Statistics
- Primary estimates use NHANES examination/phlebotomy weights; uncertainty from a stratified
  PSU bootstrap (Rao-Wu rescaling, 2000 replicates). Unweighted results reported alongside
  (the original study did not describe weighting).
- Missing predictors: median imputation fitted on development data; missingness reported.
- 2021-2023 chemistry: CDC Cobas 8000 -> 6000 backward equations for ALT and GGT
  (none recommended for AST and albumin); unadjusted values as a sensitivity analysis.

## Sensitivity analyses
IQR/median and fasting rule relaxed; alcohol-missing excluded; unweighted; unbridged chemistry; ages 35-64.

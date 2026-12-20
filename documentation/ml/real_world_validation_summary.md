# XRisk — Real-World Empirical Validation Report

- **Generated At:** `2026-12-03T17:37:40.663026+00:00`
- **Validation Status:** `completed`
- **Genuine Real-World Validation Completed:** `True`
- **Network Access Used:** `False`

## 1. Methodology & Reproducibility Controls

- Identical frozen train/holdout split (`80% / 20%`, deterministic seed) and deterministic K-Fold / Stratified K-Fold CV partitions shared across all candidates.
- `TabularPreprocessor` is fitted strictly inside each training split/fold (never on validation/test rows).
- Dataset SHA-256 hashes, split fingerprints, hyperparameters, calibration metrics (ECE/MCE, Brier, PR-AUC), and regression split-conformal intervals recorded without fabricating missing values.

## 2. Evaluated Real-World Datasets

### Breast Cancer Wisconsin (Diagnostic) (`uci_breast_cancer_diagnostic`)
- **Origin / Synthetic:** `sklearn_offline_builtin_real_world` (`is_synthetic=False`)
- **Source:** UCI Machine Learning Repository — WDBC (Street, Wolberg & Mangasarian, IS&T/SPIE 1993; Operations Research 1995) bundled offline in scikit-learn
- **License:** CC BY 4.0 (UCI ML Repository) / BSD-3-Clause (scikit-learn)
- **Rows / Features:** `569` usable rows (`456` train / `113` holdout), `30` raw features (`30` encoded), `>=500` guideline: `True`
- **Target Definition (`diagnosis`):** Binary FNA breast mass diagnosis: 'malignant' (positive adverse class) vs 'benign' computed from digitized fine-needle aspirate nuclear morphology.
- **Provenance:** `sha256=2bb503b9a2e488c9...`, `split_fingerprint=9c6c0df13d55`, `cv=stratified_k_fold (5 folds)`

| Model | Status | HO Acc | HO Prec | HO Rec | HO F1 | ROC-AUC | PR-AUC | Brier | ECE | MCE | CV F1 (Mean ± Std) | Train ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L2_Logistic_Regression` | `ok` | 0.9912 | 0.9931 | 0.9881 | 0.9905 | 0.9973 | 0.9962 | 0.0139 | 0.0260 | 0.4228 | 0.9735 ± 0.0123 | 2070.89 |
| `Random_Forest_Classifier` | `ok` | 0.9646 | 0.9621 | 0.9621 | 0.9621 | 0.9903 | 0.9884 | 0.0307 | 0.0401 | 0.5040 | 0.9509 ± 0.0105 | 402.81 |
| `Gradient_Boosting_Classifier` | `ok` | 0.9646 | 0.9621 | 0.9621 | 0.9621 | 0.9916 | 0.9886 | 0.0322 | 0.0274 | 0.2509 | 0.9546 ± 0.0170 | 697.61 |

**Dataset Notes & Warnings:**
- 569 clinical instances with continuous numeric morphological features only (no categorical features or natural missingness).
- Diagnostic biopsy cohort characteristics differ from general screening populations.

### Diabetes Quantitative Disease Progression (LARS) (`lars_diabetes_progression`)
- **Origin / Synthetic:** `sklearn_offline_builtin_real_world` (`is_synthetic=False`)
- **Source:** LARS Study (Efron, Hastie, Johnstone & Tibshirani, Annals of Statistics 2004; https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html) bundled offline in scikit-learn
- **License:** Public Research Benchmark / BSD-3-Clause (scikit-learn)
- **Rows / Features:** `442` usable rows (`354` train / `88` holdout), `10` raw features (`10` encoded), `>=500` guideline: `False`
- **Target Definition (`disease_progression_1yr`):** Quantitative measure of diabetes disease progression one year after baseline from 10 clinical physiological predictors (age, sex, BMI, BP, 6 blood serum markers).
- **Provenance:** `sha256=9b19f1146948afda...`, `split_fingerprint=65f2d901ca4f`, `cv=k_fold (5 folds)`

| Model | Status | HO MAE | HO MSE | HO RMSE | HO R² | CV R² (Mean ± Std) | Conformal 90% Half-Width | Holdout Coverage | Train ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ridge_Linear_Regression` | `ok` | 47.1981 | 3308.6920 | 57.5212 | 0.4602 | 0.4863 ± 0.0362 | ±94.83 | 0.9205 | 3.56 |
| `Random_Forest_Regressor` | `ok` | 49.3201 | 3492.2879 | 59.0956 | 0.4302 | 0.4329 ± 0.0585 | ±101.52 | 0.9091 | 230.36 |
| `Gradient_Boosting_Regressor` | `ok` | 49.0653 | 3515.4608 | 59.2913 | 0.4265 | 0.4187 ± 0.0760 | ±100.85 | 0.8977 | 137.12 |

**Dataset Notes & Warnings:**
- 442 rows (< 500 preferred threshold), limiting statistical power for small subgroup comparisons.
- All 10 features are published pre-centered and L2-normalized by scikit-learn (sex appears as binary normalized values).
- [BELOW_PREFERRED_500_ROWS] Dataset contains 442 usable rows (below the 500-row preferred empirical benchmark guideline).

## 3. Scientific Limitations & Interpretation Scope

- Observed scores reflect strictly the evaluated datasets under the recorded splits and hyperparameters; no model family is claimed universally best.
- Offline benchmark metrics do not alone establish clinical, financial, or operational production readiness.
- Built-in 12-sector synthetic demo datasets were excluded and remain unmodified.

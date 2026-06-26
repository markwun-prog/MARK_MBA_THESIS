# Thesis Consistency and Alignment Notes

**Thesis:** Predicting Attrition Risk Among Technical Knowledge Workers  
**Programme:** MBA in Data Science = Xaltius × BHSS Switzerland  

---

## Overview

This document records consistency checks across the thesis chapters, confirming that all model results, figure references, SHAP rankings, and performance metrics are internally coherent.

---

## 1. Structural Alignment

| Chapter | Title | Methodological Basis |
|---|---|---|
| 3 | Methodology | Pipeline design, dataset rationale, proxy construction, feature engineering, model selection, SMOTE, evaluation metrics, SHAP |
| 4 | Dataset Analysis and Preprocessing | Data exploration outputs, class distribution, feature engineering outputs, N shrinkage explanation |
| 5 | Model Development and Results | All four model training runs, Tables 5.1=5.4, SHAP analysis, Figures 5.1=5.6 |
| 6 | Comparative Analysis | Head-to-head table (Table 6.1), predictor alignment (Table 6.2), Singapore vs global (Figure 6.1) |
| 7 | Discussion | Moderate performance interpretation, proxy limitation, IBM structural gap argument |

---

## 2. Model Name Consistency

| Name in Methodology | Name in Results | Consistent |
|---|---|---|
| Logistic Regression | Logistic Regression | ✓ |
| Decision Tree | Decision Tree | ✓ |
| Random Forest | Random Forest | ✓ |
| XGBoost | XGBoost | ✓ |

---

## 3. Figure Reference Check

| Figure in Text | File | Consistent |
|---|---|---|
| Figure 5.1: ROC curves SO 2023 | fig5_1_roc_curves_so.png | ✓ |
| Figure 5.2: Model comparison SO 2023 | fig5_2_model_comparison_so.png | ✓ |
| Figure 5.3: SHAP beeswarm XGBoost SO | fig5_3_shap_beeswarm_so.png | ✓ |
| Figure 5.4: SHAP bar XGBoost SO | fig5_4_shap_bar_so.png | ✓ |
| Figure 5.5: ROC curves IBM | fig5_5_roc_curves_ibm.png | ✓ |
| Figure 5.6: SHAP bar XGBoost IBM | fig5_6_shap_bar_ibm.png | ✓ |
| Figure 6.1: Singapore vs Global pie | fig6_1_sg_vs_global.png | ✓ |

---

## 4. SHAP Rankings Verified Against Source CSV

### Stack Overflow XGBoost (so_shap_importance.csv)

| Rank | Feature | Mean Absolute SHAP |
|---|---|---|
| 1 | TimeSearching_enc | 0.4582 |
| 2 | MgrSatisfaction | 0.4569 |
| 3 | OrgSize_enc | 0.3808 |
| 4 | Comp_log | 0.1593 |
| 5 | YearsCodePro_num | 0.1489 |
| 6 | YearsCode_num | 0.1489 |
| 7 | Is_FullStack | 0.1400 |
| 8 | EdLevel_enc | 0.1116 |
| 9 | RemoteWork_enc | 0.0907 |
| 10 | Uses_Python | 0.0877 |
| 11 | Is_Manager | 0.0706 |
| 12 | Age_enc | 0.0605 |

### IBM XGBoost (ibm_shap_importance.csv)

| Rank | Feature | Mean Absolute SHAP |
|---|---|---|
| 1 | JobSatisfaction | 0.7477 |
| 2 | Age | 0.6972 |
| 3 | EnvironmentSatisfaction | 0.6714 |
| 4 | YearsAtCompany | 0.6682 |
| 5 | WorkLifeBalance | 0.5450 |
| 6 | MonthlyIncome_log | 0.4415 |
| 7 | JobRole | 0.4328 |
| 8 | OverTime_enc | 0.3997 |
| 9 | Department | 0.0425 |

---

## 5. Performance Metrics Verified Against Source CSVs

### Stack Overflow 2023 (so_model_results.csv)

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Logistic Regression | 0.627 | 0.446 | 0.583 | 0.505 | 0.658 |
| Decision Tree | 0.658 | 0.476 | 0.485 | 0.481 | 0.663 |
| Random Forest | 0.673 | 0.500 | 0.430 | 0.463 | 0.669 |
| XGBoost | 0.677 | 0.506 | 0.379 | 0.433 | 0.640 |

### IBM HR Analytics (ibm_model_results.csv)

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Logistic Regression | 0.728 | 0.315 | 0.596 | 0.412 | 0.698 |
| Decision Tree | 0.694 | 0.228 | 0.383 | 0.286 | 0.589 |
| Random Forest | 0.752 | 0.314 | 0.468 | 0.376 | 0.698 |
| XGBoost | 0.782 | 0.351 | 0.426 | 0.385 | 0.704 |

### Comparative XGBoost Head-to-Head (comparative_results.csv)

| Metric | SO XGBoost | IBM XGBoost |
|---|---|---|
| Accuracy | 0.677 | 0.782 |
| Precision | 0.506 | 0.351 |
| Recall | 0.379 | 0.426 |
| F1 | 0.433 | 0.385 |
| AUC-ROC | 0.640 | 0.704 |

---

## 6. Research Question Coverage

| RQ | Evidence | Figures/Tables | Status |
|---|---|---|---|
| RQ1: Which factors predict IT attrition risk? | SHAP Table 5.2, Chapter 7.1 | Figures 5.3, 5.4 | Complete |
| RQ2: How do IT-specific models perform? | Table 5.1, Chapter 7.1 | Figures 5.1, 5.2 | Complete |
| RQ3: Do IBM predictors generalise to IT? | Tables 6.1, 6.2, Chapter 6 | Figure 5.6 | Complete |
| RQ4: What retention strategies can be derived? | Chapter 8 recommendations | Figure 6.1 | Complete |

---

## 7. Key Methodological Bridges

| Item | Explanation | Acknowledged in Thesis |
|---|---|---|
| N shrinkage (~46k → 4,726) | Knowledge_1-7 missingness drives NaN exclusion via MgrSatisfaction composite | Yes = Chapter 9.4 |
| Neutral exclusion from Knowledge_8 | Binary proxy construction; neutral = ambiguous signal | Yes = Chapter 1.6 |
| XGBoost for SHAP vs LR (best F1) | TreeExplainer efficiency; captures non-linear interactions | Partially |
| TimeSearching as burnout proxy | Closest available proxy in SO 2023 for daily friction | Yes = Chapters 5, 7 |
| IBM synthetic asymmetry | IBM used as illustrative benchmark, not empirical comparison | Yes = throughout |
| Singapore N=93 | Explicitly labelled exploratory throughout | Yes = Chapters 6, 9 |

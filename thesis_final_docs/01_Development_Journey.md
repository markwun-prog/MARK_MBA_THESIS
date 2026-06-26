# Thesis Development Journey

**Programme:** MBA in Data Science = Xaltius × BHSS Switzerland  
**Thesis:** Predicting Attrition Risk Among Technical Knowledge Workers  

---

## Overview

This document traces the development path of the thesis from the initial research brief to the final submitted version. It covers dataset selection, feature engineering, methodology design, iterative refinements, and the comparative analysis structure.

---

## Phase 1: Dataset Discovery and Selection

### 1.1 The Dataset Constraint

The research brief was explicit: the primary dataset must be a genuinely IT-specific real-world dataset. IBM HR Analytics was ruled out as the primary dataset on the grounds that it is a general-workforce synthetic dataset covering roles in sales, HR, and research = not software engineering, DevOps, or data engineering. The commonly cited IT Workforce Attrition Dataset from Kaggle was also evaluated and ruled out because it could not be verified as real employer data rather than synthetically generated.

This created a search problem. The following candidates were evaluated:

| Dataset | Status | Decision |
|---|---|---|
| IBM HR Analytics Employee Attrition | Synthetic, general workforce | Ruled out as primary |
| IT Workforce Attrition Dataset (Kaggle) | Likely synthetic, unverified | Ruled out as primary |
| Stack Overflow Annual Developer Survey 2023 | Real-world, IT-specific, N=89,184 | **Selected as primary** |

### 1.2 Why Stack Overflow 2023 Was Selected

The Stack Overflow Annual Developer Survey is the largest annual survey of technical practitioners in the world. It captures 89,184 responses covering software developers, data engineers, DevOps practitioners, cloud engineers, and related technical roles globally. It satisfies all three dataset requirements:

- **Real-world:** Actual self-reported data from working practitioners
- **IT-specific:** 100% technical worker population by survey design
- **Publicly available:** No data licensing required for academic use

### 1.3 The Missing Dependent Variable Problem

The Stack Overflow 2023 public dataset does not include a direct attrition or job-seeking variable. Stack Overflow removed the `JobSeek` and `JobSat` variables from the public release in the 2022=2023 survey cycle.

This was discovered during initial data exploration. The absence of `JobSeek` meant that a direct attrition label was not available, requiring a proxy approach.

**The resolution:** Use `Knowledge_8` = the Likert-scale item "I'm satisfied with my current job." Five response options: Strongly agree, Agree, Neither agree nor disagree, Disagree, Strongly disagree.

**Theoretical justification:** Mobley's (1977) intermediate linkage model establishes that job dissatisfaction is the first step in the voluntary turnover decision chain. This is the most widely cited theoretical basis for dissatisfaction-as-attrition-risk in the HRM literature.

**Proxy classification logic:**
- `AttritionRisk = 1`: Disagree or Strongly disagree (dissatisfied = elevated risk)
- `AttritionRisk = 0`: Agree or Strongly agree (satisfied = lower risk)
- Neutral responses: **excluded** (ambiguous signal)

### 1.4 Why the Neutral Group Was Excluded

Coding neutral responses as either 0 or 1 would inject noise into the target variable. Coding them as a third class would require ordinal or multinomial regression rather than binary classification. Excluding neutrals is standard practice in binary proxy construction and improves signal-to-noise ratio at the cost of some sample size.

---

## Phase 2: Feature Engineering Decisions

### 2.1 Column Exploration

The Stack Overflow 2023 dataset contains 80+ columns. A systematic review of available columns identified those with theoretical relevance across four categories from the research objectives:

- Demographic predictors (age, education)
- Organisational predictors (org size, manager quality)
- Role-specific predictors (role type, seniority)
- Technical-work factors (remote work, compensation, knowledge friction)

### 2.2 The MgrSatisfaction Composite

The SO 2023 survey includes `Knowledge_1` through `Knowledge_7` = seven Likert-scale items capturing different dimensions of management quality including professional development support, goal clarity, feedback quality, and trust.

Rather than using each item as a separate feature (which would introduce multicollinearity), a composite score was constructed: the mean of all seven items after encoding each as 0=4.

**Critical implication:** This composite drove the most significant missingness in the dataset. Respondents who skipped any of Knowledge_1 through Knowledge_7 were excluded during `dropna`. This is the primary reason the modelling sample shrank from ~32,000 rows (after proxy construction) to 4,726 rows.

### 2.3 The 12 Feature Set

| Feature | Source Column | Transformation | Rationale |
|---|---|---|---|
| RemoteWork_enc | RemoteWork | Remote=2, Hybrid=1, In-person=0 | Remote work as retention lever |
| Comp_log | ConvertedCompYearly | log1p() | Compensation, log-normalised for skew |
| YearsCodePro_num | YearsCodePro | Parse to numeric (0.5 for <1yr, 55 for >50yr) | Career stage proxy |
| YearsCode_num | YearsCode | Parse to numeric | Total coding experience |
| OrgSize_enc | OrgSize | Ordinal 0-8 | SME structural disadvantage hypothesis |
| EdLevel_enc | EdLevel | Ordinal 0-7 | Education level |
| TimeSearching_enc | TimeSearching | 0-4 ordinal (time categories) | Knowledge friction / burnout proxy |
| Is_FullStack | DevType | Binary: contains 'full-stack' | Technical role type |
| Uses_Python | LanguageHaveWorkedWith | Binary: contains 'Python' | Technical stack indicator |
| MgrSatisfaction | Knowledge_1-7 | Mean of 0-4 Likert encoding | Management quality composite |
| Is_Manager | ICorPM | Binary: 'People manager' | Management role distinction |
| Age_enc | Age | Ordinal 0-7 | Demographic |

### 2.4 Why TimeSearching as a Knowledge Friction Proxy

The SO 2023 public survey does not include a direct burnout or workload measure. `TimeSearching` (daily time spent searching for answers) was selected as a proxy because high search time indicates poor documentation, knowledge friction, or inefficient tooling = which are known drivers of developer dissatisfaction in the literature. The final SHAP result ranked it first (mean absolute SHAP = 0.4582), which is consistent with knowledge friction as a dissatisfaction driver.

---

## Phase 3: Methodology Design Choices

### 3.1 Why Four Models

The research brief called for interpretable machine learning models. The four-model design balances interpretability and predictive power:

| Model | Role |
|---|---|
| Logistic Regression | Interpretable baseline; auditable coefficients |
| Decision Tree | Visual rule extraction; accessible to HR practitioners |
| Random Forest | Ensemble; handles non-linearity; robust feature importance |
| XGBoost | State-of-the-art for tabular data; handles class imbalance via scale_pos_weight |

### 3.2 Why SMOTE

The SO 2023 modelling set has 32.7% AttritionRisk=1 = moderate class imbalance. Without correction, classifiers optimise for the majority class, producing misleadingly high accuracy while performing poorly on the at-risk minority. SMOTE (Synthetic Minority Over-sampling Technique) was applied to the training set only to prevent data leakage into the test evaluation.

### 3.3 Why F1 is the Primary Metric

In imbalanced classification, accuracy is misleading. A model predicting "no attrition" for every employee would achieve 67.3% accuracy on the SO dataset while being useless for HR purposes. F1 score (harmonic mean of precision and recall) is appropriate because it penalises both false positives and false negatives. AUC-ROC is secondary = it measures discrimination ability across all thresholds, independent of the default classification threshold.

### 3.4 Why SHAP TreeExplainer

TreeExplainer is computationally efficient for tree-based models and produces exact SHAP values rather than approximations. Since XGBoost was selected for SHAP analysis, TreeExplainer is the correct and most efficient choice. SHAP is used for global interpretability = ranking features by mean absolute SHAP value across the test set = to directly answer RQ1.

---

## Phase 4: Iterative Refinement

### 4.1 The N Shrinkage

After constructing the feature set and running `dropna`, the modelling N was smaller than expected: 4,726 versus the ~32,000 post-proxy rows. Investigation confirmed that `Knowledge_1-7` had high missingness = many SO 2023 respondents did not answer all seven management quality items. Since `MgrSatisfaction` requires all seven, any respondent missing one generated NaN and was excluded.

**Decision:** Accept the smaller N, document it as a limitation, and flag multiple imputation as a future research direction.

### 4.2 Scale Decisions

StandardScaler was applied only for Logistic Regression. Tree-based models (DT, RF, XGBoost) are scale-invariant and do not require feature normalisation. The scaler was fit on training data only and applied to test data to prevent leakage.

### 4.3 XGBoost scale_pos_weight

XGBoost's `scale_pos_weight` was calculated automatically as `count(class 0) / count(class 1)` from the training set. Since SMOTE produces a 50/50 split, scale_pos_weight ≈ 1.0 = a redundant but harmless safeguard alongside SMOTE.

### 4.4 Decision Tree max_depth

The Decision Tree was capped at `max_depth=6` as a regularisation decision to prevent memorisation of training patterns while allowing sufficient complexity for the 12-feature dataset.

---

## Phase 5: Comparative Design

### 5.1 IBM Positioning

IBM HR Analytics was retained as a general-workforce benchmark for a generalisation stress test, answering RQ3: do attrition predictors from a general-workforce dataset generalise to IT-specific contexts? The dual-dataset design provides empirical grounding for the methodological argument against using IBM as a primary IT attrition dataset.

### 5.2 The Comparative Result Logic

The comparative analysis identified:

**4 convergent predictor concepts (SO and IBM):**
1. Satisfaction (SO: MgrSatisfaction; IBM: JobSatisfaction, EnvironmentSatisfaction)
2. Compensation (SO: Comp_log; IBM: MonthlyIncome_log)
3. Career stage (SO: YearsCodePro_num; IBM: YearsAtCompany)
4. Burnout / workload (SO: TimeSearching_enc; IBM: WorkLifeBalance, OverTime_enc)

**3 IT-specific predictors structurally absent from IBM:**
1. Organisation size (OrgSize_enc)
2. Remote work arrangement (RemoteWork_enc)
3. Technical role type (Is_FullStack)

This convergence/divergence structure is the thesis's core empirical contribution to RQ3.

### 5.3 Singapore Subgroup

The Singapore subgroup (N=93) was included because the thesis is contextualised to the Singapore ICT workforce. N=93 is exploratory = adequate for descriptive comparison and directional context for Singapore-specific recommendations, though not for statistical inference.

The key Singapore finding (12.9% fully remote vs 38.0% globally) provided empirical grounding for Recommendation 5 (formalise hybrid/remote work policies) in the Singapore context.

---

## Development Path Summary

```
Research Brief
    │
    ▼
Dataset Search (IBM ruled out → IT Attrition Dataset ruled out → SO 2023 selected)
    │
    ▼
Data Exploration (no JobSeek/JobSat → Knowledge_8 proxy identified and justified)
    │
    ▼
Proxy Construction (binary AttritionRisk, neutral excluded, 32.7% class 1)
    │
    ▼
Feature Selection (12 features from 80+ columns, MgrSatisfaction composite)
    │
    ▼
Data Pipeline (filter full-time, proxy, engineer, dropna → N=4,726)
    │
    ▼
Class Imbalance Handling (SMOTE on training set only)
    │
    ▼
Model Training (4 models, 80/20 stratified split, F1/AUC primary metrics)
    │
    ▼
Results (best F1=0.505 LR, best AUC=0.663 DT, honest moderate performance)
    │
    ▼
SHAP Analysis (TreeExplainer → TimeSearching #1, MgrSatisfaction #2)
    │
    ▼
IBM Benchmark Pipeline (parallel analysis, same structure)
    │
    ▼
Comparative Analysis (4 convergent concepts, 3 IT-specific gaps)
    │
    ▼
Singapore Subgroup (N=93, 12.9% vs 38.0% remote, exploratory)
    │
    ▼
Recommendations (6 SHAP-grounded, Singapore contextualised)
    │
    ▼
Final Thesis
```

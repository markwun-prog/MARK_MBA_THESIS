# Appendix B: Technical Reference and Code Documentation

  
  
  

---

## B.1 Environment and Dependencies

| Component | Version |
|---|---|
| Python | 3.12 |
| scikit-learn | 1.9.0 |
| XGBoost | 3.3.0 |
| SHAP | 0.52.0 |
| imbalanced-learn | 0.14.2 |
| pandas | (compatible with Python 3.12) |
| numpy | (compatible) |
| matplotlib | (Agg backend = no display required) |
| seaborn | (imported but figures use matplotlib directly) |

**Run command:**
```bash
python3 thesis_pipeline.py
```

**Backend note:** `matplotlib.use('Agg')` is set at the top of the script. This forces non-interactive rendering so the script can run on headless servers and VMs without a GUI. All figures are saved to disk via `plt.savefig()`.

**Warnings suppressed:** `warnings.filterwarnings('ignore')` = suppresses convergence warnings from sklearn and XGBoost during hyperparameter fitting.

---

## B.2 Data Sources and File Structure

### Primary Dataset: Stack Overflow Annual Developer Survey 2023

| Property | Value |
|---|---|
| Source | https://survey.stackoverflow.co/2023 |
| File | survey_results_public.csv |
| Expected path | ./thesis_data/so2023/survey_results_public.csv |
| Raw shape | (89,184 rows, ~80+ columns) |
| Key columns used | Employment, Knowledge_1 through Knowledge_8, RemoteWork, ConvertedCompYearly, YearsCodePro, YearsCode, OrgSize, EdLevel, TimeSearching, DevType, LanguageHaveWorkedWith, ICorPM, Age, Country |

### Benchmark Dataset: IBM HR Analytics

| Property | Value |
|---|---|
| Source | Kaggle / IBM public release |
| File | ibm_hr.csv |
| Expected path | ./thesis_data/ibm_hr.csv |
| Shape | (1,470 rows, 35 columns) |
| Key columns | Attrition, Age, OverTime, MonthlyIncome, JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance, YearsAtCompany, JobRole, Department |

### Output Directory

All generated outputs are saved to:
```
./thesis_output/
```

Or (as packaged in FinalThesis_package):
```
/home/hellomyson/Downloads/FinalThesis_package/FInal_Thesis/figures/
```

### Output Files

| File | Type | Content |
|---|---|---|
| so_model_results.csv | CSV | SO 2023 model metrics (5 columns × 4 models) |
| ibm_model_results.csv | CSV | IBM model metrics |
| comparative_results.csv | CSV | XGBoost head-to-head SO vs IBM |
| so_shap_importance.csv | CSV | SHAP mean absolute values, SO XGBoost |
| ibm_shap_importance.csv | CSV | SHAP mean absolute values, IBM XGBoost |
| fig5_1_roc_curves_so.png | PNG (150 dpi) | ROC curves, 4 models, SO 2023 |
| fig5_2_model_comparison_so.png | PNG (150 dpi) | Performance bar chart, SO 2023 |
| fig5_3_shap_beeswarm_so.png | PNG (150 dpi) | SHAP beeswarm, XGBoost SO |
| fig5_4_shap_bar_so.png | PNG (150 dpi) | SHAP feature importance bar, XGBoost SO |
| fig5_5_roc_curves_ibm.png | PNG (150 dpi) | ROC curves, 4 models, IBM |
| fig5_6_shap_bar_ibm.png | PNG (150 dpi) | SHAP feature importance bar, XGBoost IBM |
| fig6_1_sg_vs_global.png | PNG (150 dpi) | Singapore vs Global pie charts |

---

## B.3 Proxy Variable Construction

### The Missing Dependent Variable Problem

Stack Overflow removed `JobSeek` (job-seeking status) and `JobSat` (job satisfaction) from the public survey release in the 2022=2023 cycle. The 2023 public dataset therefore does not contain a direct attrition or job-seeking outcome.

### Selected Proxy: Knowledge_8

`Knowledge_8` is a 5-point Likert-scale item: **"I'm satisfied with my current job."**

Response options:
1. Strongly agree
2. Agree
3. Neither agree nor disagree
4. Disagree
5. Strongly disagree

### Classification Logic

```python
high_risk = ['Disagree', 'Strongly disagree']   → AttritionRisk = 1
low_risk  = ['Agree', 'Strongly agree']          → AttritionRisk = 0
neutral   = ['Neither agree nor disagree']       → EXCLUDED
```

**Theoretical basis:** Mobley (1977) intermediate linkage model. Job dissatisfaction is the initiating condition in the voluntary turnover decision chain. The proxy captures early-stage attrition risk, not confirmed departure.

**Important:** The thesis explicitly does not claim to predict confirmed resignation. It models attrition risk as indicated by dissatisfaction.

### Class Distribution After Proxy Construction

| Stage | N | AttritionRisk=1 | AttritionRisk=0 |
|---|---|---|---|
| Raw SO 2023 | 89,184 | = | = |
| Full-time employed | ~46,000 | = | = |
| After removing neutral from Knowledge_8 | ~32,000 | ~32.7% | ~67.3% |
| After feature dropna (modelling set) | 4,726 | 32.7% | 67.3% |

---

## B.4 Feature Engineering = Full Annotated Reference

### Feature 1: RemoteWork_enc
- **Source column:** `RemoteWork`
- **Transformation:** Ordinal mapping = Remote=2, Hybrid=1, In-person=0
- **Type:** Integer 0-2
- **Rationale:** McKinsey (2021) identifies remote work flexibility as a primary retention lever for knowledge workers. The ordinal encoding reflects increasing location autonomy. Remote=highest autonomy=lowest expected attrition risk.

### Feature 2: Comp_log
- **Source column:** `ConvertedCompYearly`
- **Transformation:** `numpy.log1p()` (natural log of 1+x to handle zeros)
- **Type:** Float (log-scale USD)
- **Rationale:** Compensation is right-skewed across the global developer population. Log transformation normalises the distribution for model training. Higher compensation → lower expected attrition risk. log1p handles cases where compensation=0 or is missing.

### Feature 3: YearsCodePro_num
- **Source column:** `YearsCodePro`
- **Transformation:** Parse string to float; "Less than 1 year" → 0.5; "More than 50 years" → 55
- **Type:** Float (years)
- **Rationale:** Professional coding experience as career stage proxy. Mid-career workers (~5-10 years) have high marketability and potentially greater attrition risk. The non-linear career stage effect is captured by the model structure.

### Feature 4: YearsCode_num
- **Source column:** `YearsCode`
- **Transformation:** Same parse function as YearsCodePro_num
- **Type:** Float (years)
- **Rationale:** Total coding years (including pre-professional) complements professional experience. The distinction between YearsCode and YearsCodePro captures the difference between hobby/education coding and paid work.

### Feature 5: OrgSize_enc
- **Source column:** `OrgSize`
- **Transformation:** Ordinal encoding 0-8

| Value | Encoding |
|---|---|
| Just me - freelancer | 0 |
| 2 to 9 employees | 1 |
| 10 to 19 employees | 2 |
| 20 to 99 employees | 3 |
| 100 to 499 employees | 4 |
| 500 to 999 employees | 5 |
| 1,000 to 4,999 employees | 6 |
| 5,000 to 9,999 employees | 7 |
| 10,000 or more employees | 8 |

- **Type:** Integer 0-8
- **Rationale:** Smaller organisations have structural disadvantages (compensation, benefits, career progression) that predict higher attrition risk. This is the third-ranked SHAP predictor (0.3808), confirming the SME retention vulnerability hypothesis.

### Feature 6: EdLevel_enc
- **Source column:** `EdLevel`
- **Transformation:** Ordinal encoding 0-7 from primary school to professional degree
- **Type:** Integer 0-7
- **Rationale:** Education level as a proxy for career investment and market mobility. Highly educated workers may have more exit options.

### Feature 7: TimeSearching_enc
- **Source column:** `TimeSearching`
- **Transformation:** Ordinal 0-4

| Value | Encoding |
|---|---|
| Less than 15 minutes a day | 0 |
| 15-30 minutes a day | 1 |
| 30-60 minutes a day | 2 |
| 60-120 minutes a day | 3 |
| Over 120 minutes a day | 4 |

- **Type:** Integer 0-4
- **Rationale:** Daily time spent searching for answers is used as a knowledge friction and burnout proxy. Poor documentation, inadequate tooling, and knowledge silos increase search time and create daily frustration. This is the **top-ranked SHAP predictor** (mean absolute SHAP = 0.4582).
- **Caveat:** High search time could also reflect learning orientation (curiosity). Context matters for interpretation.

### Feature 8: Is_FullStack
- **Source column:** `DevType`
- **Transformation:** Binary = 1 if 'full-stack' appears in DevType string, else 0
- **Type:** Binary integer (0/1)
- **Rationale:** Full-stack developers face high demand and have broad market mobility. They are among the most commonly cited high-attrition technical role types in the literature.

### Feature 9: Uses_Python
- **Source column:** `LanguageHaveWorkedWith`
- **Transformation:** Binary = 1 if 'Python' appears in the semicolon-delimited string, else 0
- **Type:** Binary integer (0/1)
- **Rationale:** Python proficiency is a proxy for data/AI/ML-oriented technical workers, who are among the highest-demand and highest-mobility technical professionals.

### Feature 10: MgrSatisfaction
- **Source columns:** `Knowledge_1` through `Knowledge_7`
- **Transformation:** Each column encoded with Likert mapping (Strongly agree=4, Agree=3, Neither=2, Disagree=1, Strongly disagree=0), then composite = row mean of 7 encoded columns
- **Type:** Float 0.0-4.0
- **Rationale:** Management quality is a multi-dimensional construct. Seven items capture professional development support, goal clarity, feedback, trust, and psychological safety. The composite mean summarises overall management satisfaction. This is the **second-ranked SHAP predictor** (0.4569).
- **Key implication:** `Knowledge_1-7` missingness drives the NaN exclusion that reduces modelling N to 4,726.

### Feature 11: Is_Manager
- **Source column:** `ICorPM`
- **Transformation:** Binary = 1 if `ICorPM == 'People manager'`, else 0
- **Type:** Binary integer (0/1)
- **Rationale:** Individual contributors and people managers have different attrition dynamics. Managers may have higher organisational investment or may face different burnout patterns.

### Feature 12: Age_enc
- **Source column:** `Age`
- **Transformation:** Ordinal encoding 0-7

| Value | Encoding |
|---|---|
| Under 18 years old | 0 |
| 18-24 years old | 1 |
| 25-34 years old | 2 |
| 35-44 years old | 3 |
| 45-54 years old | 4 |
| 55-64 years old | 5 |
| 65 years or older | 6 |
| Prefer not to say | 7 |

- **Type:** Integer 0-7
- **Rationale:** Age captures career life stage, which interacts with attrition risk. Youngest cohorts (18-24) may have higher exploration mobility. Mid-career (25-44) may have peak market value. Ordinal encoding preserves the rank ordering.

---

## B.5 Model Configuration Reference

### Model 1: Logistic Regression

```python
LogisticRegression(
    max_iter=1000,          # Extended for convergence with multi-feature data
    class_weight='balanced', # Adjusts class weights inverse to frequency
    random_state=42
)
```

**Training data:** SMOTE-resampled + StandardScaler applied  
**Why StandardScaler:** Logistic Regression uses gradient-based optimisation; unscaled features with very different ranges (e.g., Comp_log ~4-14, Is_FullStack 0-1) can cause slow convergence or coefficient instability.  
**Why `class_weight='balanced'`:** Double correction alongside SMOTE = belt and suspenders approach to ensure minority class is not underweighted.  
**Result:** Best F1 (0.505) and good recall (0.583) = most balanced performance for HR use.

### Model 2: Decision Tree

```python
DecisionTreeClassifier(
    max_depth=6,             # Regularisation to prevent memorisation
    class_weight='balanced',
    random_state=42
)
```

**Training data:** SMOTE-resampled, NOT scaled (trees are scale-invariant)  
**max_depth=6:** Allows up to 64 leaf nodes = sufficient complexity for 12-feature problem while preventing overfitting.  
**Result:** Best AUC-ROC (0.663) = best discrimination across thresholds.

### Model 3: Random Forest

```python
RandomForestClassifier(
    n_estimators=200,        # 200 trees for stable ensemble estimates
    max_depth=10,            # Individual trees can go deeper (averaging handles overfitting)
    class_weight='balanced',
    random_state=42,
    n_jobs=-1                # Use all CPU cores for parallel training
)
```

**Training data:** SMOTE-resampled, NOT scaled  
**Result:** Intermediate performance (F1=0.463, AUC=0.669) = moderate across all metrics.

### Model 4: XGBoost

```python
xgb.XGBClassifier(
    n_estimators=300,        # More trees for gradient boosting convergence
    max_depth=6,
    learning_rate=0.05,      # Conservative learning rate for stable convergence
    scale_pos_weight=auto,   # Calculated as count(class 0)/count(class 1) in training set
    eval_metric='logloss',
    random_state=42,
    use_label_encoder=False  # Suppress deprecated warning
)
```

**Training data:** SMOTE-resampled, NOT scaled (XGBoost handles scale-invariant splits)  
**scale_pos_weight:** After SMOTE produces 50/50 split → scale_pos_weight ≈ 1.0  
**Result:** Best accuracy (0.677) and precision (0.506); selected for SHAP analysis as the gradient-boosted ensemble.

---

## B.6 SMOTE Application Logic

### Why SMOTE

Class imbalance in the SO dataset (32.7% minority) and IBM dataset (16.1% minority) means classifiers that optimise cross-entropy loss can achieve high accuracy by mostly predicting the majority class. Without resampling:
- Models learn to say "not at risk" most of the time
- F1 score for the at-risk class drops significantly
- Recall suffers = missed at-risk employees are a worse outcome than false positives in HR context

SMOTE (Synthetic Minority Over-sampling Technique) creates synthetic minority class samples by interpolating between existing minority samples in feature space. It increases the minority class representation in training data.

### When Applied

```python
# CRITICAL: SMOTE applied AFTER train/test split, BEFORE model training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      stratify=y, random_state=42)
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
# X_test and y_test are NEVER touched by SMOTE
```

**Why NOT on test set:** SMOTE on test data would introduce artificial data that doesn't represent real-world conditions. The test set must reflect the true class distribution to give honest performance estimates.

### Before/After Class Distribution

**Stack Overflow:**
| Split | N | Class 1 | Class 0 |
|---|---|---|---|
| Full modelling set | 4,726 | 32.7% | 67.3% |
| Train (before SMOTE) | ~3,781 | 32.7% | 67.3% |
| Train (after SMOTE) | ~5,050 | 50.0% | 50.0% |
| Test (unchanged) | ~945 | 32.7% | 67.3% |

**IBM:**
| Split | N | Class 1 | Class 0 |
|---|---|---|---|
| Full set | 1,470 | 16.1% | 83.9% |
| Train (before SMOTE) | ~1,176 | 16.1% | 83.9% |
| Train (after SMOTE) | ~1,972 | 50.0% | 50.0% |
| Test (unchanged) | ~294 | 16.1% | 83.9% |

---

## B.7 Evaluation Metric Rationale

### Primary Metric: F1 Score

F1 = 2 × (Precision × Recall) / (Precision + Recall)

F1 is the harmonic mean of precision and recall. It is the primary metric because:
1. **Imbalanced data:** Accuracy is misleading. A model predicting "no attrition" for all gets 67.3% accuracy on SO data = but is useless.
2. **HR use case:** Both false positives (unnecessary concern) and false negatives (missed at-risk employees) have costs. F1 penalises both.
3. **Standard in attrition literature:** Fallucchi et al. (2020) used F1 as primary metric in their IBM HR Analytics study.

### Secondary Metric: AUC-ROC

AUC-ROC measures the area under the Receiver Operating Characteristic curve. It represents the probability that the model ranks a positive case higher than a negative case. Values:
- 0.5 = random (useless)
- 0.6-0.7 = moderate discrimination
- 0.7-0.8 = acceptable
- >0.8 = good (rare in real-world cross-sectional data)

AUC-ROC is threshold-independent = it shows model discrimination ability across all possible decision thresholds, making it useful for comparison independent of the default 0.5 classification threshold.

### Why Accuracy Is Reported But Not Primary

Accuracy IS reported in all tables. It is NOT primary because:
- IBM XGBoost achieves 0.782 accuracy = but this partly reflects 83.9% majority class
- A model predicting "no attrition" for all IBM rows would get 83.9% accuracy
- Higher accuracy on IBM vs SO tells you more about class distribution than model quality

---

## B.8 SHAP Analysis Methodology

### Why TreeExplainer

SHAP has multiple explainer types:
- **TreeExplainer:** Exact SHAP values for tree-based models (DT, RF, XGBoost). Fast. Exact.
- **KernelExplainer:** Model-agnostic. Slow. Approximation.
- **LinearExplainer:** For linear models.

Since XGBoost is the target for SHAP analysis, TreeExplainer is the correct choice. It produces exact Shapley values without sampling approximation.

### How Global Feature Importance Is Calculated

```python
shap_values = explainer.shap_values(X_test)
# shap_values shape: (n_test_samples, n_features)
mean_shap = np.abs(shap_values).mean(axis=0)
# mean_shap: mean absolute SHAP per feature across all test samples
```

Each test sample gets a SHAP value per feature. The mean absolute SHAP across all samples gives the average contribution (magnitude) of each feature to the model's predictions. Higher = more important.

### Beeswarm vs Bar Plot

| Plot | What It Shows | Figure |
|---|---|---|
| Bar plot | Global: mean absolute SHAP per feature. Clean ranking. | Figure 5.4, 5.6 |
| Beeswarm | Global + direction: Each dot = one sample. Red = high feature value, blue = low. X-position = SHAP value (right = pushes toward AttritionRisk=1, left = pushes toward 0). Shows distribution AND direction. | Figure 5.3 |

**Reading the beeswarm:** A feature cluster pushed rightward (positive SHAP) with red dots = high feature value increases attrition risk prediction. E.g., low OrgSize (small company, blue dots) pushed right = small company increases risk.

### Critical Interpretation Note: SHAP ≠ Causation

SHAP explains what the **model** is doing. It does not establish causal relationships. TimeSearching being the top SHAP predictor means the XGBoost model relies heavily on TimeSearching to make predictions. It does not prove that reducing search time **causes** reduced attrition risk. The causal mechanism requires theoretical reasoning (supported by literature review) and ideally longitudinal data.

---

## B.9 Figure Generation Guide

### Figure 5.1: ROC Curves = Stack Overflow 2023

**File:** fig5_1_roc_curves_so.png  
**What it shows:** ROC curves for all 4 models on the SO 2023 test set. Each curve plots True Positive Rate vs False Positive Rate across all classification thresholds. The diagonal dashed line = random chance.  
**Research question answered:** RQ2 = How do models perform on IT-specific data?  
**Key takeaway:** Decision Tree achieves highest AUC (0.663). All models are above the random baseline.

### Figure 5.2: Model Performance Comparison = Stack Overflow 2023

**File:** fig5_2_model_comparison_so.png  
**What it shows:** Grouped bar chart with 5 metrics (Accuracy, Precision, Recall, F1, AUC-ROC) for all 4 models. Allows visual comparison across models and metrics simultaneously.  
**Key takeaway:** Logistic Regression achieves best F1 and recall. XGBoost achieves best accuracy and precision. No single model dominates all metrics.

### Figure 5.3: SHAP Beeswarm = XGBoost, Stack Overflow 2023

**File:** fig5_3_shap_beeswarm_so.png  
**What it shows:** Distribution and direction of SHAP contributions per feature, for all test samples. Features sorted by mean absolute SHAP (top = most important).  
**Research question answered:** RQ1 = Which factors are most associated with attrition risk?  
**Key takeaway:** TimeSearching and MgrSatisfaction dominate. Low MgrSatisfaction (blue dots, left-to-right) is clearly associated with higher attrition risk.

### Figure 5.4: SHAP Feature Importance Bar = XGBoost, Stack Overflow 2023

**File:** fig5_4_shap_bar_so.png  
**What it shows:** Clean horizontal bar chart of mean absolute SHAP, sorted descending.  
**Key takeaway:** Ranking confirmation = TimeSearching first, MgrSatisfaction second, OrgSize third, then a gap to Comp_log and career-stage features.

### Figure 5.5: ROC Curves = IBM HR Analytics Benchmark

**File:** fig5_5_roc_curves_ibm.png  
**What it shows:** Same as Figure 5.1 but for IBM benchmark.  
**Key takeaway:** IBM models achieve slightly higher AUC-ROC overall. XGBoost AUC=0.704. Reflects synthetic dataset consistency rather than model superiority.

### Figure 5.6: SHAP Feature Importance Bar = XGBoost, IBM

**File:** fig5_6_shap_bar_ibm.png  
**What it shows:** IBM SHAP ranking. Very different feature set from SO = IBM predictors are satisfaction, age, tenure, WLB, income.  
**Research question answered:** RQ3 = Do general-workforce predictors align with IT-specific predictors?

### Figure 6.1: Singapore vs Global Attrition Risk = Pie Charts

**File:** fig6_1_sg_vs_global.png  
**What it shows:** Two side-by-side pie charts = Global IT (SO 2023 full modelling set) and Singapore IT (SO 2023, Country=Singapore). Colours: green = low risk (satisfied), red = high risk (dissatisfied).  
**Research question answered:** RQ4 = Singapore-specific context for recommendations.  
**Key numbers:** Singapore vs Global attrition risk rates (see Chapter 6.2 for exact figures).

---

## B.10 IBM Benchmark Pipeline Differences

| Aspect | Stack Overflow Pipeline | IBM Pipeline |
|---|---|---|
| Target variable | AttritionRisk (proxy from Knowledge_8) | Attrition=='Yes' → 1, 'No' → 0 (direct label) |
| Raw N | 89,184 | 1,470 |
| Modelling N | 4,726 | ~1,470 (minimal NaN) |
| Class imbalance | 32.7% minority | 16.1% minority (more severe) |
| Features | 12 engineered features | 8-9 raw/lightly processed features |
| OverTime | Not applicable | Binary encoded: 'Yes'=1, 'No'=0 |
| MonthlyIncome | Not applicable | log1p() applied as Comp_log equivalent |
| JobRole / Department | Not applicable | LabelEncoder applied |
| SMOTE | Applied to training set | Applied to training set |
| SHAP | TreeExplainer on XGBoost | TreeExplainer on XGBoost |
| scale_pos_weight | Auto-calculated | Auto-calculated (higher, reflecting more severe imbalance before SMOTE) |
| DT max_depth | 6 | 6 |
| RF max_depth | 10 | 8 (slightly more regularised for smaller N) |

---

## B.11 Singapore Subgroup Analysis

### Method

```python
sg_model = so_model[so_model['Country'] == 'Singapore'].copy()
# Filter Knowledge_8 same as main pipeline
sg_model = sg_model.dropna(subset=['AttritionRisk'])
```

The Singapore subgroup is extracted from the SO 2023 modelling set (full-time employed, Knowledge_8 non-neutral). No separate model is trained on the Singapore subset due to insufficient N for train/test split.

### Sample Size

| Metric | Value |
|---|---|
| Singapore N (after filtering) | 93 |
| Global modelling N | 4,726 |
| Singapore share of modelling set | ~2.0% |

### Key Finding

| Group | Fully Remote |
|---|---|
| Singapore IT workers | 12.9% |
| Global IT workers | 38.0% |

**Significance:** Singapore's in-person work culture is structurally different from global norms. Given that `RemoteWork_enc` ranks 9th in SHAP importance (0.0907), Singapore workers face a structural retention risk factor relative to global peers: less access to the remote/hybrid work arrangements that are associated with lower attrition risk.

### Limitations of Singapore Analysis

1. **N=93 is exploratory only.** Confidence intervals would be wide. No statistical inference is appropriate.
2. **Self-selection:** SO survey respondents are not a random sample of Singapore's ICT workforce. English proficiency, Stack Overflow account, and awareness of the survey create selection bias.
3. **No Singapore-specific model.** The recommendations extrapolate from the global model's SHAP findings to Singapore context, supplemented by IMDA and MOM data.
4. **Appropriate use:** The Singapore analysis provides directional context for practitioners. It is not a representative national survey finding. Any Singapore-specific policy recommendation should be validated with larger local datasets.

---

## B.12 Reproducibility Checklist

To reproduce all thesis results exactly:

- [ ] Download Stack Overflow 2023 survey data from https://survey.stackoverflow.co/2023
- [ ] Place at: `thesis_data/so2023/survey_results_public.csv`
- [ ] Download IBM HR Analytics CSV (Kaggle: `pavansubhasht/ibm-hr-analytics-attrition-dataset`)
- [ ] Place at: `thesis_data/ibm_hr.csv`
- [ ] Install all dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost shap`
- [ ] Run: `python3 thesis_pipeline.py`
- [ ] All 11 output files will be generated in `thesis_output/`
- [ ] Random seed = 42 throughout = results are deterministic

---



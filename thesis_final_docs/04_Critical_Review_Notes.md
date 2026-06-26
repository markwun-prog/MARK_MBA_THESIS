# Critical Review Notes

**Thesis:** Predicting Attrition Risk Among Technical Knowledge Workers  
**Programme:** MBA in Data Science = Xaltius × BHSS Switzerland  

---

## Overview

This document reviews the methodology, results, and claims of the thesis to identify areas of strength, potential examiner questions, and recommended improvements.

---

## 1. Proxy Variable Validity

### The Core Issue

`Knowledge_8` measures job satisfaction. Job satisfaction is not identical to resignation intent, which is not identical to actual attrition. The study makes a three-step conceptual leap:

```
Dissatisfaction → Attrition Risk → Actual Resignation
     ↑                  ↑                  ↑
  Measured          Inferred           Not measured
```

### Assessment

Moderately serious = but handled well in the thesis. The proxy is theoretically grounded in Mobley (1977), explicitly disclosed in Chapter 1.6, and consistently labelled "attrition risk" rather than "confirmed attrition" throughout. The limitation is acknowledged in Chapter 9.4.

**Likely examiner question:** "Your proxy assumes dissatisfied employees are at elevated risk and satisfied ones are not. But many dissatisfied employees stay (golden handcuffs, visa status, family constraints). How do you address this?"

**Available response:** The thesis does not claim the proxy captures all attrition. It measures a theoretically grounded risk indicator. Moderate model performance (F1=0.505) is consistent with an imperfect proxy, and findings are framed as exploratory rather than predictive of confirmed departure.

### Binary Threshold

Collapsing 5 Likert points to binary is standard for binary classification in organisational research. The cost is that a respondent who "Strongly disagrees" is treated the same as one who just "Disagrees." An ordinal or multinomial approach would preserve more information = flagged as a future research direction.

---

## 2. Sample Size Shrinkage

### The Numbers

| Stage | N | % of Raw |
|---|---|---|
| Raw SO 2023 | 89,184 | 100% |
| Full-time employed | ~46,000 | 51.6% |
| After Knowledge_8 filter | ~32,000 | 35.9% |
| After feature dropna | 4,726 | 5.3% |

The modelling set is 5.3% of the raw dataset.

### Assessment

The thesis acknowledges this in Chapter 9.4 ("Modelling N reduced to 4,726 due to Knowledge_1-7 missingness"). This is honest but could be strengthened by a brief demographics comparison between the 4,726 included rows and the excluded majority. Respondents who completed all seven Knowledge items may be more engaged and opinion-formed than average, which is a selection bias worth noting explicitly.

**Recommended addition:** A table comparing age distribution, org size, and remote work split between modelling and excluded rows would address the most sceptical reviewer.

---

## 3. Feature Set Limitations

### Why Only 12 Features

80+ columns were available; 12 were selected by expert judgment grounded in theory. No formal feature selection procedure (RFE, LASSO) is documented. Some potentially important variables (mental health items, frequency of skills learning) may have been available.

**Assessment:** Expert judgment with theoretical grounding is defensible at MBA level. A formal feature selection validation step would strengthen the methodology.

### MgrSatisfaction = Proximity to the Target Variable

`MgrSatisfaction` is constructed from `Knowledge_1` through `Knowledge_7`. The target proxy is `Knowledge_8`.

All eight items (`Knowledge_1-8`) are from the same Likert scale in the SO survey. This creates a proximity concern: items 1-7 (management quality inputs) are conceptually related to item 8 (overall job satisfaction outcome). By using 1-7 to predict 8, the model may partly be learning "people who rated their management poorly also rated their job poorly" = which is theoretically expected but borders on circular.

**Mitigation:** MgrSatisfaction is one of 12 features. TimeSearching (0.4582) edges it out (0.4569). The model is not solely driven by the composite. However, this proximity warrants explicit acknowledgement in the methodology.

**Recommended addition:** A paragraph noting the conceptual distinction: Knowledge_1-7 measure management quality process dimensions (feedback, goal clarity, development support), while Knowledge_8 measures aggregate job outcome satisfaction. These are related but theoretically distinct constructs.

### TimeSearching = Interpretive Ambiguity

High search time could indicate:
- **Interpretation A (used in thesis):** Knowledge friction → frustration → higher attrition risk
- **Interpretation B:** Learning orientation → curiosity → possibly lower risk for growth-oriented workers

The SHAP beeswarm (Figure 5.3) would confirm which direction holds. If high TimeSearching pushes SHAP values rightward (toward AttritionRisk=1), Interpretation A is supported. The thesis should reference this direction explicitly rather than relying only on the magnitude bar chart.

---

## 4. Model Performance Interpretation

### F1=0.505 Supporting Recommendations

An F1 of 0.505 means the model identifies at-risk employees slightly better than half the time. This is sufficient for SHAP-grounded feature importance = the recommendations flow from which features the model relies on, not from its predictive accuracy alone. Even a moderate-performing model's feature rankings can be meaningful when performance exceeds random (AUC=0.663 > 0.5).

**Key distinction to make more prominent in Chapter 8:** Recommendations are derived from SHAP feature importance rankings, not from deploying an automated attrition scoring system. This is a crucial difference.

### XGBoost for SHAP Despite LR Having Better F1

XGBoost achieves F1=0.433 vs Logistic Regression's F1=0.505. Yet SHAP analysis is performed on XGBoost.

**Likely examiner question:** "You used SHAP on XGBoost which has lower F1 than Logistic Regression. Isn't your feature importance based on an inferior model?"

**Available response:** XGBoost captures non-linear feature interactions that Logistic Regression cannot. SHAP TreeExplainer is the efficient and exact method for tree models. LR coefficients are already interpretable without SHAP. The XGBoost SHAP approach is standard practice in HR analytics literature. The thesis should state this justification explicitly in Chapter 3.8.

---

## 5. SHAP Interpretation Risks

### Correlation vs Causation

SHAP explains what the model uses = not causal mechanisms. TimeSearching being the top SHAP predictor means the model relies heavily on it to make predictions. It does not prove that reducing search time causes reduced attrition.

The thesis handles this adequately in Chapter 3.8 and the recommendations are framed as "address knowledge friction environments" rather than "directly reduce TimeSearching." This framing is appropriate and should be maintained.

### MgrSatisfaction Internal Consistency

The seven-item MgrSatisfaction composite was not validated with Cronbach's alpha. Given the conceptual coherence of the seven items, acceptable internal consistency is likely, but "likely" is not "verified."

**Recommended addition:** Note that Cronbach's alpha validation of the MgrSatisfaction composite is recommended before deploying this feature in applied predictive models.

---

## 6. Comparative Analysis Validity

### IBM Is Synthetic

Comparing a real-world dataset (SO 2023) against a synthetic one (IBM) is structurally asymmetric. IBM is used to show what a general-workforce benchmark would indicate, not to claim it predicts real general-workforce attrition. The comparison demonstrates that even a synthetic benchmark omits IT-specific dimensions. This framing is correct and consistently applied.

### Conceptual Mapping

The four convergent predictors require conceptual mapping because variable names differ across datasets:

| SO 2023 Feature | IBM Feature | Mapped Concept |
|---|---|---|
| TimeSearching_enc | WorkLifeBalance + OverTime_enc | Burnout/workload |
| MgrSatisfaction | JobSatisfaction + EnvironmentSatisfaction | Satisfaction |
| Comp_log | MonthlyIncome_log | Compensation |
| YearsCodePro_num | YearsAtCompany | Career stage |

These mappings are theoretically reasonable. The thesis presents them as conceptual alignment, not identical variable comparison = which is the appropriate framing.

---

## 7. Singapore Context

With N=93, the Singapore analysis is explicitly exploratory. The Singapore-specific recommendations draw primarily from IMDA and MOM published reports, supplemented by the directional N=93 comparison. This is stated throughout and is appropriate for the programme context.

The 12.9% vs 38.0% remote work finding is presented descriptively. A chi-square test for proportional difference would be straightforward to add and would provide a statistical basis for the claim.

---

## 8. Genuine Strengths

1. **Honest performance reporting** = No inflation. F1=0.505 reported as moderate with full explanation.
2. **Real IT-specific primary dataset** = SO 2023 vs IBM synthetic directly addresses the documented methodological gap.
3. **SHAP-grounded recommendations** = Each recommendation traceable to a specific SHAP value.
4. **Proxy transparency** = Disclosed prominently in abstract, Chapter 1.6, and Chapter 9.4.
5. **Dual-dataset comparative design** = Empirically grounds the generalisation argument.
6. **Class imbalance discipline** = SMOTE on training only, test set integrity maintained, accuracy correctly deprioritised.
7. **Singapore contextualisation** = Appropriate caveating at N=93; supplements with IMDA/MOM data.

---

## 9. Three Most Important Improvements

**Improvement 1 (High Priority):** Add explicit justification in Chapter 3.8 for using XGBoost for SHAP despite Logistic Regression having higher F1. Explain non-linear interactions, TreeExplainer efficiency, and standard HR analytics practice.

**Improvement 2 (High Priority):** Add a paragraph in Chapter 3 or 4 explicitly acknowledging the conceptual proximity of Knowledge_1-7 (MgrSatisfaction inputs) and Knowledge_8 (target proxy). Explain why the composite measures a theoretically distinct construct from the outcome variable. Recommend Cronbach's alpha validation.

**Improvement 3 (Medium Priority):** Add a demographics comparison table (modelling N=4,726 vs excluded rows) for age, org size, and remote work distribution. This addresses self-selection concerns and strengthens the methodology section.

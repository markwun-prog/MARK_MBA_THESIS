# MARK_MBA_THESIS

**Predicting Attrition Risk Among Technical Knowledge Workers**  
A Comparative Machine Learning Analysis Using IT-Specific Workforce Data and General Workforce Benchmarks

**Programme:** MBA in Data Science = Xaltius × BHSS Switzerland  
**Student:** Tharawun Mark  

---

## Repository Contents

### Documentation

| File | Description |
|---|---|
| `01_Development_Journey.md` | End-to-end development narrative = dataset selection, feature engineering, methodology design, and comparative analysis structure |
| `02_Appendix_B_Technical_Reference.md` | Full technical reference = environment, data sources, proxy construction, feature annotations, model configurations, SMOTE, SHAP methodology, figure guide, reproducibility checklist |
| `03_Thesis_Alignment_Notes.md` | Internal consistency verification = model names, figure references, SHAP rankings, and performance metrics cross-checked against source CSVs |
| `04_Critical_Review_Notes.md` | Methodology critique and improvement notes = proxy validity, sample shrinkage, feature limitations, model performance interpretation, SHAP risks, Singapore evidence |

---

## Key Results

### Primary Dataset: Stack Overflow Annual Developer Survey 2023
- Real-world, IT-specific, N=89,184 raw → N=4,726 modelling set
- Proxy: Knowledge_8 job satisfaction (Mobley 1977 grounding)
- Class distribution: 32.7% AttritionRisk=1

| Model | F1 | AUC-ROC |
|---|---|---|
| Logistic Regression | **0.505** | 0.658 |
| Decision Tree | 0.481 | **0.663** |
| Random Forest | 0.463 | 0.669 |
| XGBoost | 0.433 | 0.640 |

### Benchmark: IBM HR Analytics
- Synthetic, general workforce, N=1,470
- Direct attrition label, 16.1% attrition rate

| Model | F1 | AUC-ROC |
|---|---|---|
| Logistic Regression | **0.412** | 0.698 |
| Decision Tree | 0.286 | 0.589 |
| Random Forest | 0.376 | 0.698 |
| XGBoost | 0.385 | **0.704** |

### Top SHAP Predictors = IT-Specific (XGBoost, SO 2023)

| Rank | Feature | SHAP |
|---|---|---|
| 1 | TimeSearching_enc (knowledge friction) | 0.4582 |
| 2 | MgrSatisfaction (management quality) | 0.4569 |
| 3 | OrgSize_enc (smaller org = higher risk) | 0.3808 |
| 4 | Comp_log (compensation) | 0.1593 |
| 5 | YearsCodePro_num (career stage) | 0.1489 |

---

## Pipeline

The full Python pipeline is available at:
```
/home/hellomyson/Downloads/FinalThesis_package/FInal_Thesis/thesis_pipeline.py
```

To reproduce all results:
1. Download Stack Overflow 2023 survey data → `thesis_data/so2023/survey_results_public.csv`
2. Download IBM HR Analytics CSV → `thesis_data/ibm_hr.csv`
3. Install: `pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost shap`
4. Run: `python3 thesis_pipeline.py`
5. Random seed = 42 = all results are deterministic

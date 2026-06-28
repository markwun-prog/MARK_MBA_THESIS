# Raw Data Sources

This folder contains the raw input datasets required to run `pipeline/thesis_pipeline.py` and reproduce the results in `appendix_b_data/`.

The files are **not committed to GitHub** due to size. Follow the instructions below to download them locally before running the pipeline.

---

## Folder Structure (after download)

```
thesis_data/
├── ibm_hr.csv                        ← IBM HR Analytics dataset
└── so2023/
    └── survey_results_public.csv     ← Stack Overflow Developer Survey 2023
```

---

## Dataset 1 — IBM HR Analytics

| Detail | Info |
|---|---|
| **File** | `thesis_data/ibm_hr.csv` |
| **Rows** | 1,470 |
| **Columns** | 35 |
| **Source** | IBM via GitHub (public domain) |
| **License** | Public / Open |

### Download (pick any one)

**Option A — wget:**
```bash
wget -O thesis_data/ibm_hr.csv \
  "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv"
```

**Option B — curl:**
```bash
curl -L -o thesis_data/ibm_hr.csv \
  "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/data/emp_attrition.csv"
```

**Option C — Kaggle (alternative mirror):**
```bash
# Requires Kaggle account + kaggle CLI configured
kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset
unzip ibm-hr-analytics-attrition-dataset.zip -d thesis_data/
mv thesis_data/WA_Fn-UseC_-HR-Employee-Attrition.csv thesis_data/ibm_hr.csv
```

---

## Dataset 2 — Stack Overflow Developer Survey 2023

| Detail | Info |
|---|---|
| **File** | `thesis_data/so2023/survey_results_public.csv` |
| **Rows** | ~89,000 |
| **Columns** | 84 |
| **Source** | Stack Exchange (official public release) |
| **License** | ODbL (Open Database License) |

### Download

**Option A — wget (official StackExchange GitHub archive, ~152MB):**
```bash
mkdir -p thesis_data/so2023
wget -O thesis_data/so2023/survey_results_public.csv \
  "https://media.githubusercontent.com/media/StackExchange/Survey/refs/heads/main/packages/archive/2023/results.csv"
```

**Option B — curl:**
```bash
mkdir -p thesis_data/so2023
curl -L -o thesis_data/so2023/survey_results_public.csv \
  "https://media.githubusercontent.com/media/StackExchange/Survey/refs/heads/main/packages/archive/2023/results.csv"
```

**Option C — Kaggle (alternative mirror):**
```bash
# Requires Kaggle account + kaggle CLI configured
kaggle datasets download -d stackoverflow/stack-overflow-2023-developers-survey
unzip stack-overflow-2023-developers-survey.zip -d thesis_data/so2023/
```

---

## Running the Pipeline

Once both files are in place:

```bash
# Install dependencies (first time only)
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost shap

# Run the pipeline
python pipeline/thesis_pipeline.py
```

Output will be generated in `thesis_output/` and results match what is already committed in `appendix_b_data/`.

---

## Equation

```
thesis_data/ (source — you download this)
  +
pipeline/thesis_pipeline.py (code — already in repo)
  =
appendix_b_data/ (results — already in repo)
```

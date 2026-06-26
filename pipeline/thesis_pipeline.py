"""
THESIS PIPELINE: Predicting Employee Attrition Among Technical Knowledge Workers
Dataset: Stack Overflow Developer Survey 2023 (primary, IT-specific, real-world)
Benchmark: IBM HR Analytics (synthetic, general workforce)
Author: MBA Data Science Thesis
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, f1_score, precision_score,
                             recall_score, accuracy_score, roc_curve)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import shap
import os

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_DIR   = './thesis_data'
SO_PATH    = f'{DATA_DIR}/so2023/survey_results_public.csv'
IBM_PATH   = f'{DATA_DIR}/ibm_hr.csv'  # confirmed: 1470 rows, 35 cols
OUT_DIR    = './thesis_output'
os.makedirs(OUT_DIR, exist_ok=True)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print("=" * 60)
print("THESIS PIPELINE — START")
print("=" * 60)

# ─────────────────────────────────────────────
# SECTION 1: LOAD AND INSPECT SO 2023
# ─────────────────────────────────────────────
print("\n[1] Loading Stack Overflow 2023 dataset...")
so = pd.read_csv(SO_PATH, low_memory=False)
print(f"    Raw shape: {so.shape}")

# Filter to full-time employed only
so_ft = so[so['Employment'] == 'Employed, full-time'].copy()
print(f"    Full-time employed: {so_ft.shape[0]}")

# ─────────────────────────────────────────────
# PROXY CONSTRUCTION — ATTRITION RISK
# ─────────────────────────────────────────────
# Knowledge_8 = "I'm satisfied with my current job" (5-point Likert)
# AttritionRisk = 1 if Disagree or Strongly disagree (dissatisfied = elevated risk)
# AttritionRisk = 0 if Agree or Strongly agree (satisfied = lower risk)
# Neither agree nor disagree → excluded (ambiguous) OR treated as 0

print("\n[2] Constructing attrition risk proxy from Knowledge_8 (job satisfaction)...")
print("    Knowledge_8 distribution (full-time):")
print(so_ft['Knowledge_8'].value_counts())

# Proxy: dissatisfied = high attrition risk
high_risk    = ['Disagree', 'Strongly disagree']
low_risk     = ['Agree', 'Strongly agree']
neutral      = ['Neither agree nor disagree']

so_model = so_ft[so_ft['Knowledge_8'].isin(high_risk + low_risk)].copy()
so_model['AttritionRisk'] = so_model['Knowledge_8'].apply(
    lambda x: 1 if x in high_risk else 0)

print(f"\n    After removing neutral: {len(so_model)} rows")
print(f"    AttritionRisk=1 (dissatisfied): {so_model['AttritionRisk'].sum()} "
      f"({so_model['AttritionRisk'].mean()*100:.1f}%)")
print(f"    AttritionRisk=0 (satisfied):    {(1-so_model['AttritionRisk']).sum()} "
      f"({(1-so_model['AttritionRisk'].mean())*100:.1f}%)")

# Singapore subgroup
sg = so_model[so_model['Country'] == 'Singapore']
print(f"\n    Singapore subgroup N: {len(sg)}")
print(f"    Singapore AttritionRisk rate: {sg['AttritionRisk'].mean()*100:.1f}%")

# ─────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────
print("\n[3] Feature engineering...")

def encode_ordinal(series, order):
    mapping = {v: i for i, v in enumerate(order)}
    return series.map(mapping)

# YearsCodePro: convert to numeric
def parse_years(val):
    if pd.isna(val): return np.nan
    val = str(val).strip()
    if val == 'Less than 1 year': return 0.5
    if val == 'More than 50 years': return 55
    try: return float(val)
    except: return np.nan

so_model['YearsCodePro_num'] = so_model['YearsCodePro'].apply(parse_years)
so_model['YearsCode_num']    = so_model['YearsCode'].apply(parse_years)

# Remote work encoding
remote_map = {'Remote': 2, 'Hybrid (some remote, some in-person)': 1, 'In-person': 0}
so_model['RemoteWork_enc'] = so_model['RemoteWork'].map(remote_map)

# OrgSize ordinal encoding
org_order = [
    'Just me - I am a freelancer, sole proprietor, etc.',
    '2 to 9 employees', '10 to 19 employees', '20 to 99 employees',
    '100 to 499 employees', '500 to 999 employees',
    '1,000 to 4,999 employees', '5,000 to 9,999 employees',
    '10,000 or more employees'
]
so_model['OrgSize_enc'] = encode_ordinal(so_model['OrgSize'], org_order)

# EdLevel ordinal encoding
ed_order = [
    'Primary/elementary school',
    'Secondary school (e.g. American high school, German Realschule or Gymnasium, etc.)',
    'Some college/university study without earning a degree',
    'Associate degree (A.A., A.S., etc.)',
    "Bachelor's degree (B.A., B.S., B.Eng., etc.)",
    "Master's degree (M.A., M.S., M.Eng., MBA, etc.)",
    'Professional degree (JD, MD, Ph.D, Ed.D, etc.)',
    'Something else'
]
so_model['EdLevel_enc'] = encode_ordinal(so_model['EdLevel'], ed_order)

# Compensation: log transform (ConvertedCompYearly is USD normalized)
so_model['Comp_log'] = np.log1p(so_model['ConvertedCompYearly'])

# Mental health: not in SO 2023 public release — use TimeSearching as burnout proxy
# TimeSearching = time spent searching for answers (high = frustration / low productivity signal)
time_map = {'Less than 15 minutes a day': 0,
            '15-30 minutes a day': 1,
            '30-60 minutes a day': 2,
            '60-120 minutes a day': 3,
            'Over 120 minutes a day': 4}
so_model['TimeSearching_enc'] = so_model['TimeSearching'].map(time_map)

# DevType: is_full_stack (most common high-attrition role from literature)
so_model['Is_FullStack'] = so_model['DevType'].apply(
    lambda x: 1 if (isinstance(x, str) and 'full-stack' in x.lower()) else 0
)

# Programming language: Python user
so_model['Uses_Python'] = so_model['LanguageHaveWorkedWith'].apply(
    lambda x: 1 if (isinstance(x, str) and 'Python' in x) else 0
)

# Manager satisfaction composite (Knowledge_1 to Knowledge_7 = management quality items)
# Encode each: Strongly agree=4, Agree=3, Neither=2, Disagree=1, Strongly disagree=0
likert_map = {'Strongly agree': 4, 'Agree': 3, 'Neither agree nor disagree': 2,
              'Disagree': 1, 'Strongly disagree': 0}
k_cols = [f'Knowledge_{i}' for i in range(1, 8)]
for col in k_cols:
    so_model[f'{col}_enc'] = so_model[col].map(likert_map)
so_model['MgrSatisfaction'] = so_model[[f'{c}_enc' for c in k_cols]].mean(axis=1)

# ICorPM binary
so_model['Is_Manager'] = so_model['ICorPM'].apply(
    lambda x: 1 if x == 'People manager' else 0
)

# Age encoding
age_order = ['Under 18 years old', '18-24 years old', '25-34 years old',
             '35-44 years old', '45-54 years old', '55-64 years old',
             '65 years or older', 'Prefer not to say']
so_model['Age_enc'] = encode_ordinal(so_model['Age'], age_order)

# ─────────────────────────────────────────────
# FEATURE SELECTION
# ─────────────────────────────────────────────
FEATURES = [
    'RemoteWork_enc', 'Comp_log', 'YearsCodePro_num', 'YearsCode_num',
    'OrgSize_enc', 'EdLevel_enc', 'TimeSearching_enc',
    'Is_FullStack', 'Uses_Python', 'MgrSatisfaction',
    'Is_Manager', 'Age_enc'
]
TARGET = 'AttritionRisk'

# Build modelling dataframe — drop rows missing any feature
model_df = so_model[FEATURES + [TARGET]].dropna()
print(f"\n    Modelling rows (after dropping NaN): {len(model_df)}")
print(f"    AttritionRisk=1: {model_df[TARGET].sum()} ({model_df[TARGET].mean()*100:.1f}%)")

X = model_df[FEATURES]
y = model_df[TARGET]

# ─────────────────────────────────────────────
# TRAIN/TEST SPLIT
# ─────────────────────────────────────────────
print("\n[4] Train/test split (80/20, stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
print(f"    Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

# SMOTE on training set only
print("    Applying SMOTE to training set...")
smote = SMOTE(random_state=RANDOM_STATE)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"    After SMOTE — Train: {X_train_sm.shape[0]}, "
      f"class 1: {y_train_sm.sum()} ({y_train_sm.mean()*100:.1f}%)")

# Scale for Logistic Regression
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_sm)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# MODEL TRAINING AND EVALUATION
# ─────────────────────────────────────────────
print("\n[5] Training models...")

results = {}

def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    acc  = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec  = recall_score(y_te, y_pred, zero_division=0)
    f1   = f1_score(y_te, y_pred, zero_division=0)
    auc  = roc_auc_score(y_te, y_prob)
    print(f"    {name:30s} Acc={acc:.3f}  Prec={prec:.3f}  Rec={rec:.3f}  F1={f1:.3f}  AUC={auc:.3f}")
    return {'model': model, 'y_pred': y_pred, 'y_prob': y_prob,
            'Accuracy': acc, 'Precision': prec, 'Recall': rec,
            'F1': f1, 'AUC-ROC': auc}

# 1. Logistic Regression
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE)
results['Logistic Regression'] = evaluate_model(
    'Logistic Regression', lr, X_train_sc, y_train_sm, X_test_sc, y_test)

# 2. Decision Tree
dt = DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=RANDOM_STATE)
results['Decision Tree'] = evaluate_model(
    'Decision Tree', dt, X_train_sm, y_train_sm, X_test, y_test)

# 3. Random Forest
rf = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced',
                             random_state=RANDOM_STATE, n_jobs=-1)
results['Random Forest'] = evaluate_model(
    'Random Forest', rf, X_train_sm, y_train_sm, X_test, y_test)

# 4. XGBoost
scale_pw = (y_train_sm == 0).sum() / (y_train_sm == 1).sum()
xgb_model = xgb.XGBClassifier(
    n_estimators=300, max_depth=6, learning_rate=0.05,
    scale_pos_weight=scale_pw, eval_metric='logloss',
    random_state=RANDOM_STATE, use_label_encoder=False)
results['XGBoost'] = evaluate_model(
    'XGBoost', xgb_model, X_train_sm, y_train_sm, X_test, y_test)

# ─────────────────────────────────────────────
# RESULTS TABLE
# ─────────────────────────────────────────────
print("\n[6] Results summary — Stack Overflow 2023 (IT-Specific Primary Dataset):")
metrics_df = pd.DataFrame({
    model: {k: v for k, v in res.items() if k not in ['model','y_pred','y_prob']}
    for model, res in results.items()
}).T
metrics_df = metrics_df.astype(float).round(3)
print(metrics_df.to_string())
metrics_df.to_csv(f'{OUT_DIR}/so_model_results.csv')

# ─────────────────────────────────────────────
# FIGURE 1: ROC CURVES
# ─────────────────────────────────────────────
print("\n[7] Generating figures...")
fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#2196F3','#FF9800','#4CAF50','#F44336']
for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['AUC-ROC']:.3f})", color=color, lw=2)
ax.plot([0,1],[0,1],'k--', lw=1, label='Random')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('Figure 5.1: ROC Curves — Stack Overflow 2023 (IT-Specific)', fontsize=13)
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig5_1_roc_curves_so.png', dpi=150)
plt.close()
print("    Saved: fig5_1_roc_curves_so.png")

# ─────────────────────────────────────────────
# FIGURE 2: MODEL COMPARISON BAR CHART
# ─────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(results))
width = 0.18
metric_cols = ['Accuracy','Precision','Recall','F1','AUC-ROC']
bar_colors = ['#90CAF9','#FFCC80','#A5D6A7','#EF9A9A','#CE93D8']
for i, (metric, color) in enumerate(zip(metric_cols, bar_colors)):
    vals = [results[m][metric] for m in results]
    ax.bar(x + i*width, vals, width, label=metric, color=color, edgecolor='grey', lw=0.5)
ax.set_xticks(x + width*2)
ax.set_xticklabels(list(results.keys()), fontsize=11)
ax.set_ylim(0, 1.05)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Figure 5.2: Model Performance Comparison — Stack Overflow 2023', fontsize=13)
ax.legend(loc='upper right', fontsize=9)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig5_2_model_comparison_so.png', dpi=150)
plt.close()
print("    Saved: fig5_2_model_comparison_so.png")

# ─────────────────────────────────────────────
# SHAP ANALYSIS (XGBoost — best model)
# ─────────────────────────────────────────────
print("\n[8] SHAP analysis on XGBoost (Stack Overflow)...")
xgb_best = results['XGBoost']['model']
explainer = shap.TreeExplainer(xgb_best)
shap_values = explainer.shap_values(X_test)

# FIGURE 3: SHAP Summary (beeswarm)
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_test, feature_names=FEATURES,
                  plot_type='dot', show=False, max_display=12)
plt.title('Figure 5.3: SHAP Beeswarm — XGBoost (Stack Overflow 2023)', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig5_3_shap_beeswarm_so.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: fig5_3_shap_beeswarm_so.png")

# FIGURE 4: SHAP Bar (mean absolute)
plt.figure(figsize=(9, 6))
shap.summary_plot(shap_values, X_test, feature_names=FEATURES,
                  plot_type='bar', show=False, max_display=12)
plt.title('Figure 5.4: SHAP Feature Importance — XGBoost (Stack Overflow 2023)', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig5_4_shap_bar_so.png', dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: fig5_4_shap_bar_so.png")

# Extract SHAP feature importance ranking
mean_shap = pd.Series(np.abs(shap_values).mean(axis=0), index=FEATURES).sort_values(ascending=False)
print("\n    SHAP Feature Importance Ranking (XGBoost — Stack Overflow 2023):")
for i, (feat, val) in enumerate(mean_shap.items(), 1):
    print(f"    {i:2d}. {feat:35s}  SHAP={val:.4f}")
mean_shap.to_csv(f'{OUT_DIR}/so_shap_importance.csv')

# ─────────────────────────────────────────────
# IBM HR ANALYTICS BENCHMARK
# ─────────────────────────────────────────────
print("\n[9] Loading IBM HR Analytics (benchmark)...")

# Try to download IBM dataset from Kaggle public URL
import urllib.request
# IBM already downloaded to IBM_PATH
print(f"    Using pre-downloaded IBM dataset at {IBM_PATH}")

if os.path.exists(IBM_PATH):
    ibm = pd.read_csv(IBM_PATH)
    print(f"    IBM shape: {ibm.shape}")
    print(f"    IBM columns: {list(ibm.columns)}")

    # Attrition encoding
    ibm['Attrition_enc'] = (ibm['Attrition'] == 'Yes').astype(int)
    print(f"\n    IBM Attrition=Yes: {ibm['Attrition_enc'].sum()} ({ibm['Attrition_enc'].mean()*100:.1f}%)")

    # IBM features
    ibm_features_raw = ['Age','OverTime','MonthlyIncome','JobSatisfaction',
                        'EnvironmentSatisfaction','WorkLifeBalance',
                        'YearsAtCompany','JobRole','Department']
    avail = [f for f in ibm_features_raw if f in ibm.columns]

    ibm_model = ibm[avail + ['Attrition_enc']].copy()
    # Encode OverTime
    if 'OverTime' in ibm_model.columns:
        ibm_model['OverTime_enc'] = (ibm_model['OverTime'] == 'Yes').astype(int)
        ibm_model.drop('OverTime', axis=1, inplace=True)
    # Encode JobRole, Department
    for col in ['JobRole','Department']:
        if col in ibm_model.columns:
            ibm_model[col] = LabelEncoder().fit_transform(ibm_model[col].astype(str))
    # Log monthly income
    if 'MonthlyIncome' in ibm_model.columns:
        ibm_model['MonthlyIncome_log'] = np.log1p(ibm_model['MonthlyIncome'])
        ibm_model.drop('MonthlyIncome', axis=1, inplace=True)

    ibm_model = ibm_model.dropna()
    X_ibm = ibm_model.drop('Attrition_enc', axis=1)
    y_ibm = ibm_model['Attrition_enc']

    Xi_train, Xi_test, yi_train, yi_test = train_test_split(
        X_ibm, y_ibm, test_size=0.2, random_state=RANDOM_STATE, stratify=y_ibm)

    smote_ibm = SMOTE(random_state=RANDOM_STATE)
    Xi_train_sm, yi_train_sm = smote_ibm.fit_resample(Xi_train, yi_train)

    ibm_results = {}
    print("\n    IBM Model Results:")
    lr_ibm = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE)
    scaler_ibm = StandardScaler()
    Xi_train_sc = scaler_ibm.fit_transform(Xi_train_sm)
    Xi_test_sc  = scaler_ibm.transform(Xi_test)
    ibm_results['Logistic Regression'] = evaluate_model(
        'Logistic Regression', lr_ibm, Xi_train_sc, yi_train_sm, Xi_test_sc, yi_test)

    dt_ibm = DecisionTreeClassifier(max_depth=6, class_weight='balanced', random_state=RANDOM_STATE)
    ibm_results['Decision Tree'] = evaluate_model(
        'Decision Tree', dt_ibm, Xi_train_sm, yi_train_sm, Xi_test, yi_test)

    rf_ibm = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight='balanced',
                                    random_state=RANDOM_STATE, n_jobs=-1)
    ibm_results['Random Forest'] = evaluate_model(
        'Random Forest', rf_ibm, Xi_train_sm, yi_train_sm, Xi_test, yi_test)

    scale_ibm = (yi_train_sm==0).sum()/(yi_train_sm==1).sum()
    xgb_ibm = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                  scale_pos_weight=scale_ibm, eval_metric='logloss',
                                  random_state=RANDOM_STATE, use_label_encoder=False)
    ibm_results['XGBoost'] = evaluate_model(
        'XGBoost', xgb_ibm, Xi_train_sm, yi_train_sm, Xi_test, yi_test)

    ibm_metrics = pd.DataFrame({
        m: {k: v for k, v in r.items() if k not in ['model','y_pred','y_prob']}
        for m, r in ibm_results.items()
    }).T.astype(float).round(3)
    print("\n    IBM Results Summary:")
    print(ibm_metrics.to_string())
    ibm_metrics.to_csv(f'{OUT_DIR}/ibm_model_results.csv')

    # FIGURE 5: ROC curves IBM
    fig, ax = plt.subplots(figsize=(8, 6))
    for (name, res), color in zip(ibm_results.items(), colors):
        fpr, tpr, _ = roc_curve(yi_test, res['y_prob'])
        ax.plot(fpr, tpr, label=f"{name} (AUC={res['AUC-ROC']:.3f})", color=color, lw=2)
    ax.plot([0,1],[0,1],'k--', lw=1)
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Figure 5.5: ROC Curves — IBM HR Analytics (General Workforce Benchmark)', fontsize=12)
    ax.legend(loc='lower right')
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig5_5_roc_curves_ibm.png', dpi=150)
    plt.close()
    print("    Saved: fig5_5_roc_curves_ibm.png")

    # SHAP for IBM XGBoost
    explainer_ibm = shap.TreeExplainer(ibm_results['XGBoost']['model'])
    shap_ibm = explainer_ibm.shap_values(Xi_test)
    ibm_feat_names = list(X_ibm.columns)
    mean_shap_ibm = pd.Series(np.abs(shap_ibm).mean(axis=0),
                              index=ibm_feat_names).sort_values(ascending=False)
    print("\n    SHAP Feature Importance — IBM XGBoost:")
    for i, (feat, val) in enumerate(mean_shap_ibm.items(), 1):
        print(f"    {i:2d}. {feat:35s}  SHAP={val:.4f}")
    mean_shap_ibm.to_csv(f'{OUT_DIR}/ibm_shap_importance.csv')

    # FIGURE 6: SHAP IBM bar
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_ibm, Xi_test, feature_names=ibm_feat_names,
                      plot_type='bar', show=False, max_display=12)
    plt.title('Figure 5.6: SHAP Feature Importance — XGBoost (IBM Benchmark)', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'{OUT_DIR}/fig5_6_shap_bar_ibm.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("    Saved: fig5_6_shap_bar_ibm.png")

    # ─────────────────────────────────────────────
    # COMPARATIVE TABLE
    # ─────────────────────────────────────────────
    print("\n[10] Comparative analysis (RQ3)...")
    compare = pd.DataFrame({
        'SO XGBoost': {k: v for k, v in results['XGBoost'].items()
                       if k not in ['model','y_pred','y_prob']},
        'IBM XGBoost': {k: v for k, v in ibm_results['XGBoost'].items()
                        if k not in ['model','y_pred','y_prob']}
    }).T.astype(float).round(3)
    print(compare.to_string())
    compare.to_csv(f'{OUT_DIR}/comparative_results.csv')

else:
    print("    IBM dataset not available. Skipping benchmark analysis.")

# ─────────────────────────────────────────────
# SINGAPORE SUBGROUP DESCRIPTIVE
# ─────────────────────────────────────────────
print("\n[11] Singapore subgroup analysis (descriptive)...")
sg_model = so_model[so_model['Country'] == 'Singapore'].copy()
sg_model['AttritionRisk'] = sg_model['Knowledge_8'].apply(
    lambda x: 1 if x in high_risk else (0 if x in low_risk else np.nan))
sg_model = sg_model.dropna(subset=['AttritionRisk'])
print(f"    Singapore N (after filtering neutral): {len(sg_model)}")
print(f"    Singapore AttritionRisk rate: {sg_model['AttritionRisk'].mean()*100:.1f}%")
print(f"    Global AttritionRisk rate:    {so_model['AttritionRisk'].mean()*100:.1f}%")
sg_remote = sg_model['RemoteWork'].value_counts(normalize=True)*100
print(f"    Singapore RemoteWork distribution:\n{sg_remote.round(1)}")

# FIGURE 7: Singapore vs Global attrition risk
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (grp, data) in zip(axes, [('Global IT (SO 2023)', so_model),
                                    ('Singapore IT (SO 2023)', sg_model)]):
    counts = data['AttritionRisk'].value_counts()
    ax.pie([counts.get(0,0), counts.get(1,0)],
           labels=['Low Risk\n(Satisfied)', 'High Risk\n(Dissatisfied)'],
           autopct='%1.1f%%', colors=['#A5D6A7','#EF9A9A'],
           startangle=90)
    ax.set_title(grp, fontsize=12)
plt.suptitle('Figure 6.1: Attrition Risk Distribution — Global vs Singapore', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/fig6_1_sg_vs_global.png', dpi=150)
plt.close()
print("    Saved: fig6_1_sg_vs_global.png")

print("\n" + "="*60)
print("PIPELINE COMPLETE")
print(f"All outputs saved to: {OUT_DIR}")
print("="*60)

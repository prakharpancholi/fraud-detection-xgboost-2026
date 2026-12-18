
import os, time, json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, cross_val_score)
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix)
import scipy.stats as stats
import optuna
from optuna.samplers import TPESampler

# ---------------- PATHS ----------------
DATA_PATH = 'data/credit_card_fraud_detection_2026.csv'
SAVE_DIR  = 'output/'
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------- PHASE 3: PREPROCESSING ----------------
print("="*60)
print("PHASE 3: PREPROCESSING")
print("="*60)

df = pd.read_csv(DATA_PATH)
df['transaction_datetime'] = pd.to_datetime(df['transaction_datetime'])
df = df.sort_values('transaction_datetime').reset_index(drop=True)

min_date = df['transaction_datetime'].min()
SPLIT_DATE = min_date + pd.DateOffset(months=9)
print(f"Date range: {min_date.date()} to {df['transaction_datetime'].max().date()}")
print(f"Split date: {SPLIT_DATE.date()}")

train_df = df[df['transaction_datetime'] < SPLIT_DATE].copy()
test_df  = df[df['transaction_datetime'] >= SPLIT_DATE].copy()
print(f"Train: {len(train_df):,} rows | Test: {len(test_df):,} rows")
print(f"Train fraud: {train_df['is_fraud'].mean()*100:.2f}% | Test fraud: {test_df['is_fraud'].mean()*100:.2f}%")

DROP_COLS = ['transaction_id','customer_id','card_id','merchant_id',
             'fraud_type','fraud_amount_lost','transaction_datetime']
train_df = train_df.drop(columns=[c for c in DROP_COLS if c in train_df.columns])
test_df  = test_df.drop(columns=[c for c in DROP_COLS if c in test_df.columns])

X_train = train_df.drop('is_fraud', axis=1)
y_train = train_df['is_fraud']
X_test  = test_df.drop('is_fraud', axis=1)
y_test  = test_df['is_fraud']

cat_cols = X_train.select_dtypes(include=['object','category']).columns.tolist()
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
train_enc = encoder.fit_transform(X_train[cat_cols])
test_enc  = encoder.transform(X_test[cat_cols])
enc_cols  = encoder.get_feature_names_out(cat_cols)

X_train = pd.concat([X_train.drop(columns=cat_cols),
                     pd.DataFrame(train_enc, columns=enc_cols, index=X_train.index)], axis=1)
X_test  = pd.concat([X_test.drop(columns=cat_cols),
                     pd.DataFrame(test_enc, columns=enc_cols, index=X_test.index)], axis=1)

print(f"After encoding -> X_train: {X_train.shape} | X_test: {X_test.shape}")
print(f"Nulls: {X_train.isnull().sum().sum() + X_test.isnull().sum().sum()}")
print(f"Imbalance ratio (neg/pos): {(y_train==0).sum()/(y_train==1).sum():.2f}")

X_train.to_csv(f'{SAVE_DIR}X_train.csv', index=False)
X_test.to_csv(f'{SAVE_DIR}X_test.csv', index=False)
y_train.to_csv(f'{SAVE_DIR}y_train.csv', index=False)
y_test.to_csv(f'{SAVE_DIR}y_test.csv', index=False)
print("Phase 3 complete.\n")


# ---------------- PHASE 4: BASELINE ----------------
print("="*60)
print("PHASE 4: BASELINE MODEL")
print("="*60)

baseline_model = XGBClassifier(objective='binary:logistic', random_state=42, n_jobs=-1)
start = time.time()
baseline_model.fit(X_train, y_train)
baseline_time = time.time() - start

y_pred_base = baseline_model.predict(X_test)
y_prob_base = baseline_model.predict_proba(X_test)[:, 1]

baseline_metrics = {
    'model': 'Baseline',
    'accuracy':  accuracy_score(y_test, y_pred_base),
    'precision': precision_score(y_test, y_pred_base),
    'recall':    recall_score(y_test, y_pred_base),
    'f1':        f1_score(y_test, y_pred_base),
    'roc_auc':   roc_auc_score(y_test, y_prob_base),
    'pr_auc':    average_precision_score(y_test, y_prob_base),
    'time':      baseline_time,
}
cm = confusion_matrix(y_test, y_pred_base, labels=[0,1])
baseline_metrics.update({'tn': int(cm[0,0]), 'fp': int(cm[0,1]),
                         'fn': int(cm[1,0]), 'tp': int(cm[1,1])})

print(f"Time: {baseline_time:.2f}s")
for k in ['accuracy','precision','recall','f1','roc_auc','pr_auc']:
    print(f"  {k:12s}: {baseline_metrics[k]:.4f}")
print(f"  TN/FP/FN/TP: {cm[0,0]}/{cm[0,1]}/{cm[1,0]}/{cm[1,1]}")

with open(f'{SAVE_DIR}baseline_results.json', 'w') as f:
    json.dump(baseline_metrics, f, indent=2, default=str)
print("Phase 4 complete.\n")


# ---------------- PHASE 5: TUNING ----------------
print("="*60)
print("PHASE 5: HYPERPARAMETER OPTIMIZATION (OPTIMIZING FOR RECALL)")
print("="*60)

locked_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# ---- 5.1 GRID SEARCH ----
print("\n--- 5.1 Grid Search (Full Grid, Scoring = RECALL) ---")
param_grid = {
    'n_estimators': [100, 300, 500],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7],
    'subsample': [0.6, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'scale_pos_weight': [1, 10, 25,50] # Added 50 for max recall
}

xgb_grid = XGBClassifier(
    objective='binary:logistic',
    random_state=42,
    n_jobs=1,
    eval_metric='aucpr',
    verbosity=0
)

grid_search = GridSearchCV(
    estimator=xgb_grid,
    param_grid=param_grid,
    cv=locked_cv,
    scoring='recall',    # <--- CHANGED TO RECALL
    n_jobs=-1,
    verbose=2,
    return_train_score=False
)

start = time.time()
grid_search.fit(X_train, y_train)
grid_time = time.time() - start
print(f"\nGrid done in {grid_time:.2f}s | Best Recall(CV): {grid_search.best_score_:.4f}")
print(f"Best params: {grid_search.best_params_}")

grid_model = grid_search.best_estimator_
y_pred_grid = grid_model.predict(X_test)
y_prob_grid = grid_model.predict_proba(X_test)[:, 1]
grid_metrics = {
    'model': 'Grid Search',
    'accuracy':  accuracy_score(y_test, y_pred_grid),
    'precision': precision_score(y_test, y_pred_grid),
    'recall':    recall_score(y_test, y_pred_grid),
    'f1':        f1_score(y_test, y_pred_grid),
    'roc_auc':   roc_auc_score(y_test, y_prob_grid),
    'pr_auc':    average_precision_score(y_test, y_prob_grid),
    'time':      grid_time, 'cv_recall': grid_search.best_score_,
    'params': grid_search.best_params_,
}
cm = confusion_matrix(y_test, y_pred_grid, labels=[0,1])
grid_metrics.update({'tn': int(cm[0,0]), 'fp': int(cm[0,1]),
                     'fn': int(cm[1,0]), 'tp': int(cm[1,1])})
with open(f'{SAVE_DIR}grid_results.json', 'w') as f:
    json.dump(grid_metrics, f, indent=2, default=str)

# ---- 5.2 RANDOM SEARCH ----
print("\n--- 5.2 Random Search (Scoring = RECALL) ---")
param_dist = {
    'n_estimators': stats.randint(100, 1000),
    'learning_rate': stats.loguniform(0.001, 0.3),
    'max_depth': stats.randint(3, 12),
    'subsample': stats.uniform(0.5, 0.5),
    'colsample_bytree': stats.uniform(0.5, 0.5),
    'scale_pos_weight': stats.uniform(1, 49)
}

xgb_rand = XGBClassifier(
    objective='binary:logistic',
    random_state=42,
    n_jobs=1,
    eval_metric='aucpr',
    verbosity=0
)

random_search = RandomizedSearchCV(
    estimator=xgb_rand,
    param_distributions=param_dist,
    n_iter=100,
    cv=locked_cv,
    scoring='recall',    # <--- CHANGED TO RECALL
    random_state=42,
    n_jobs=-1,
    verbose=1
)

start = time.time()
random_search.fit(X_train, y_train)
random_time = time.time() - start
print(f"Random done in {random_time:.2f}s | Best Recall(CV): {random_search.best_score_:.4f}")
print(f"Best params: {random_search.best_params_}")

random_model = random_search.best_estimator_
y_pred_random = random_model.predict(X_test)
y_prob_random = random_model.predict_proba(X_test)[:, 1]
random_metrics = {
    'model': 'Random Search',
    'accuracy':  accuracy_score(y_test, y_pred_random),
    'precision': precision_score(y_test, y_pred_random),
    'recall':    recall_score(y_test, y_pred_random),
    'f1':        f1_score(y_test, y_pred_random),
    'roc_auc':   roc_auc_score(y_test, y_prob_random),
    'pr_auc':    average_precision_score(y_test, y_prob_random),
    'time':      random_time, 'cv_recall': random_search.best_score_,
    'params': random_search.best_params_,
}
cm = confusion_matrix(y_test, y_pred_random, labels=[0,1])
random_metrics.update({'tn': int(cm[0,0]), 'fp': int(cm[0,1]),
                       'fn': int(cm[1,0]), 'tp': int(cm[1,1])})
with open(f'{SAVE_DIR}random_results.json', 'w') as f:
    json.dump(random_metrics, f, indent=2, default=str)

# ---- 5.3 BAYESIAN (OPTUNA) ----
print("\n--- 5.3 Bayesian Optimization (Optuna, Scoring = RECALL) ---")
optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'scale_pos_weight': trial.suggest_float('scale_pos_weight', 1.0, 50.0),
        'objective': 'binary:logistic', 'random_state': 42,
        'n_jobs': -1, 'eval_metric': 'aucpr'
    }
    model = XGBClassifier(**params)
    # Changed to recall
    return cross_val_score(model, X_train, y_train, cv=locked_cv, scoring='recall').mean()

sampler = TPESampler(seed=42)
study = optuna.create_study(direction='maximize', sampler=sampler,
                            study_name='xgb_fraud_2026')
start = time.time()
study.optimize(objective, n_trials=100)
bayesian_time = time.time() - start
print(f"Bayesian done in {bayesian_time:.2f}s | Best Recall(CV): {study.best_value:.4f}")
print(f"Best params: {study.best_params}")

bayesian_model = XGBClassifier(objective='binary:logistic', random_state=42,
                               n_jobs=-1, eval_metric='aucpr', **study.best_params)
bayesian_model.fit(X_train, y_train)

y_pred_bayes = bayesian_model.predict(X_test)
y_prob_bayes = bayesian_model.predict_proba(X_test)[:, 1]
bayesian_metrics = {
    'model': 'Bayesian (Optuna)',
    'accuracy':  accuracy_score(y_test, y_pred_bayes),
    'precision': precision_score(y_test, y_pred_bayes),
    'recall':    recall_score(y_test, y_pred_bayes),
    'f1':        f1_score(y_test, y_pred_bayes),
    'roc_auc':   roc_auc_score(y_test, y_prob_bayes),
    'pr_auc':    average_precision_score(y_test, y_prob_bayes),
    'time':      bayesian_time, 'cv_recall': study.best_value,
    'params': study.best_params,
}
cm = confusion_matrix(y_test, y_pred_bayes, labels=[0,1])
bayesian_metrics.update({'tn': int(cm[0,0]), 'fp': int(cm[0,1]),
                         'fn': int(cm[1,0]), 'tp': int(cm[1,1])})
with open(f'{SAVE_DIR}bayesian_results.json', 'w') as f:
    json.dump(bayesian_metrics, f, indent=2, default=str)

# ---- 5.4 COMPARISON ----
print("\n" + "="*60)
print("PHASE 5.4: FINAL COMPARISON (OPTIMIZED FOR RECALL)")
print("="*60)

rows = []
for m in [baseline_metrics, grid_metrics, random_metrics, bayesian_metrics]:
    rows.append({
        'Model': m['model'],
        'Accuracy': m['accuracy'], 'Precision': m['precision'],
        'Recall': m['recall'], 'F1': m['f1'],
        'ROC-AUC': m['roc_auc'], 'PR-AUC': m['pr_auc'],
        'Time(s)': m['time'],
        'TN': m['tn'], 'FP': m['fp'], 'FN': m['fn'], 'TP': m['tp'],
    })
comparison_df = pd.DataFrame(rows).set_index('Model')
print(comparison_df.to_string(float_format=lambda x: f"{x:.4f}"))

comparison_df.to_csv(f'{SAVE_DIR}final_comparison_table.csv')
print(f"\nSaved -> {SAVE_DIR}final_comparison_table.csv")

print(f"\nBayesian vs Grid speedup: {grid_time/bayesian_time:.2f}x faster")
print(f"Bayesian Recall vs Grid Recall: {bayesian_metrics['recall']:.4f} vs {grid_metrics['recall']:.4f}")

print("\nCONFUSION MATRICES")
for m in [baseline_metrics, grid_metrics, random_metrics, bayesian_metrics]:
    print(f"\n{m['model']}:")
    print(f"  {'':15s} {'PredLegit':>10s} {'PredFraud':>10s}")
    print(f"  {'ActualLegit':15s} {m['tn']:>10,} {m['fp']:>10,}")
    print(f"  {'ActualFraud':15s} {m['fn']:>10,} {m['tp']:>10,}")

print("\nALL DONE.")
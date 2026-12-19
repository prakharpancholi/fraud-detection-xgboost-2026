import os, time, json
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix)
import optuna
from optuna.samplers import TPESampler

SAVE_DIR = 'output/'

print("Loading preprocessed data from output/ ...")
X_train = pd.read_csv(f'{SAVE_DIR}X_train.csv')
X_test  = pd.read_csv(f'{SAVE_DIR}X_test.csv')
y_train = pd.read_csv(f'{SAVE_DIR}y_train.csv').squeeze()
y_test  = pd.read_csv(f'{SAVE_DIR}y_test.csv').squeeze()

print(f"X_train: {X_train.shape} | X_test: {X_test.shape}")
print(f"Fraud rate train: {y_train.mean()*100:.2f}% | test: {y_test.mean()*100:.2f}%")

locked_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

optuna.logging.set_verbosity(optuna.logging.WARNING)

def objective(trial):
    params = {
        'n_estimators':     trial.suggest_categorical('n_estimators', [100, 300, 500]),
        'learning_rate':    trial.suggest_categorical('learning_rate', [0.01, 0.05, 0.1]),
        'max_depth':        trial.suggest_categorical('max_depth', [3, 5, 7]),
        'subsample':        trial.suggest_categorical('subsample', [0.6, 0.8, 1.0]),
        'colsample_bytree': trial.suggest_categorical('colsample_bytree', [0.6, 0.8, 1.0]),
        'scale_pos_weight': trial.suggest_categorical('scale_pos_weight', [1, 10, 25, 50]),
        'objective': 'binary:logistic',
        'random_state': 42,
        'n_jobs': -1,
        'eval_metric': 'aucpr'
    }
    model = XGBClassifier(**params)
    return cross_val_score(model, X_train, y_train, cv=locked_cv, scoring='recall').mean()

sampler = TPESampler(seed=42)
study = optuna.create_study(direction='maximize', sampler=sampler,
                            study_name='xgb_fraud_2026_discrete')

print("Starting Discrete Bayesian Optimization (100 trials)...")
start = time.time()
study.optimize(objective, n_trials=100)
bayesian_time = time.time() - start

print(f"\nBayesian done in {bayesian_time:.2f}s | Best Recall(CV): {study.best_value:.4f}")
print(f"Best params: {study.best_params}")

bayesian_model = XGBClassifier(
    objective='binary:logistic',
    random_state=42,
    n_jobs=-1,
    eval_metric='aucpr',
    **study.best_params
)
bayesian_model.fit(X_train, y_train)

y_pred_bayes = bayesian_model.predict(X_test)
y_prob_bayes = bayesian_model.predict_proba(X_test)[:, 1]

bayesian_metrics = {
    'model': 'Bayesian (Optuna Discrete)',
    'accuracy':  accuracy_score(y_test, y_pred_bayes),
    'precision': precision_score(y_test, y_pred_bayes),
    'recall':    recall_score(y_test, y_pred_bayes),
    'f1':        f1_score(y_test, y_pred_bayes),
    'roc_auc':   roc_auc_score(y_test, y_prob_bayes),
    'pr_auc':    average_precision_score(y_test, y_prob_bayes),
    'time':      bayesian_time,
    'cv_recall': study.best_value,
    'params':    study.best_params,
}

cm = confusion_matrix(y_test, y_pred_bayes, labels=[0,1])
bayesian_metrics.update({
    'tn': int(cm[0,0]), 'fp': int(cm[0,1]),
    'fn': int(cm[1,0]), 'tp': int(cm[1,1])
})

with open(f'{SAVE_DIR}bayesian_discrete_results.json', 'w') as f:
    json.dump(bayesian_metrics, f, indent=2, default=str)

print("\nTest set metrics:")
for k in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']:
    print(f"  {k:12s}: {bayesian_metrics[k]:.4f}")
print(f"  TN/FP/FN/TP: {cm[0,0]}/{cm[0,1]}/{cm[1,0]}/{cm[1,1]}")
print(f"\nSaved -> {SAVE_DIR}bayesian_discrete_results.json")
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBClassifier
from sklearn.metrics import (roc_curve, auc, precision_recall_curve, 
                             average_precision_score, confusion_matrix)

# Set plot style
sns.set_theme(style="whitegrid")

# Load the preprocessed data
print("Loading data...")
X_train = pd.read_csv('output/X_train.csv')
X_test = pd.read_csv('output/X_test.csv')
y_train = pd.read_csv('output/y_train.csv').squeeze()
y_test = pd.read_csv('output/y_test.csv').squeeze()

# Load the JSON results
with open('output/baseline_results.json', 'r') as f: baseline = json.load(f)
with open('output/grid_results.json', 'r') as f: grid_res = json.load(f)
with open('output/random_results.json', 'r') as f: rand_res = json.load(f)
with open('output/bayesian_results.json', 'r') as f: bayes_res = json.load(f)

# ---------------------------------------------------------
# 1. CONFUSION MATRIX HEATMAP (Bayesian Model)
# ---------------------------------------------------------
print("Generating Confusion Matrix...")
cm = np.array([[bayes_res['tn'], bayes_res['fp']], 
               [bayes_res['fn'], bayes_res['tp']]])

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Predicted Legit', 'Predicted Fraud'],
            yticklabels=['Actual Legit', 'Actual Fraud'])
plt.title('Confusion Matrix: Bayesian Optimized Model')
plt.tight_layout()
plt.savefig('output/fig_confusion_matrix.png', dpi=300)
plt.show()

# ---------------------------------------------------------
# 2. BAR CHART: RECALL COMPARISON
# ---------------------------------------------------------
print("Generating Recall Comparison...")
models = ['Baseline', 'Grid Search', 'Random Search', 'Bayesian']
recalls = [baseline['recall'], grid_res['recall'], rand_res['recall'], bayes_res['recall']]
colors = ['gray', 'orange', 'green', 'red']

plt.figure(figsize=(8, 5))
bars = plt.bar(models, recalls, color=colors)
plt.title('Recall Comparison: Catching Fraud')
plt.ylabel('Recall Score')
plt.ylim(0, 1.0)

# Add text labels on top of bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.02, f'{yval:.4f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('output/fig_recall_comparison.png', dpi=300)
plt.show()

# ---------------------------------------------------------
# 3. BAR CHART: TIME COMPARISON (Log Scale)
# ---------------------------------------------------------
print("Generating Time Comparison...")
times = [grid_res['time'], rand_res['time'], bayes_res['time']]
models_time = ['Grid Search', 'Random Search', 'Bayesian']

plt.figure(figsize=(8, 5))
bars = plt.bar(models_time, times, color=['orange', 'green', 'red'])
plt.yscale('log') # Log scale because Grid takes 5000s and Bayes takes 1500s
plt.title('Computational Time Comparison (Log Scale)')
plt.ylabel('Time in Seconds (Log Scale)')

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval * 1.1, f'{int(yval)}s', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('output/fig_time_comparison.png', dpi=300)
plt.show()

# ---------------------------------------------------------
# 4. PRECISION-RECALL CURVE (Requires retraining Bayesian model)
# ---------------------------------------------------------
print("Retraining Bayesian model for curves...")
bayes_model = XGBClassifier(objective='binary:logistic', random_state=42, n_jobs=-1, **bayes_res['params'])
bayes_model.fit(X_train, y_train)

y_prob_bayes = bayes_model.predict_proba(X_test)[:, 1]
precision, recall, _ = precision_recall_curve(y_test, y_prob_bayes)
ap = average_precision_score(y_test, y_prob_bayes)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='red', lw=2, label=f'Bayesian PR Curve (AUC = {ap:.4f})')
plt.xlabel('Recall (Fraud Caught)')
plt.ylabel('Precision (Accuracy of Alerts)')
plt.title('Precision-Recall Curve: Bayesian Model')
plt.legend(loc="upper right")
plt.grid(True, linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('output/fig_pr_curve.png', dpi=300)
plt.show()

print("\nAll charts generated and saved to the output folder!")
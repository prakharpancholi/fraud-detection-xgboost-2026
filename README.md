# Credit Card Fraud Detection 2026 — XGBoost Hyperparameter Tuning

## What this project is about
This study compares three hyperparameter optimization techniques — Grid Search, Random Search, and Bayesian Optimization (using Optuna) — to find out which one best maximizes **Recall** in credit card fraud detection.
The core question: Can we catch more frauds without spending hours of compute? The answer turns out to be yes, and Bayesian Optimization is the clear winner.

## Dataset
We use the **Credit Card Fraud Detection Dataset 2026** — 100,000 transactions spanning a full year, with a realistic 2.06% fraud rate. Every feature has a real name and meaning, so we can actually engineer features and explain the model's decisions.
Source: https://www.kaggle.com/datasets/mohankrishnathalla/credit-card-fraud-detection-dataset-2026

## How we set it up
- **Chronological split:** Trained on Jan–Sep 2024, tested on Oct–Dec 2024. No random shuffle — this mirrors real-world deployment where the model predicts future fraud.
- **Categorical encoding:** One-hot encoded 9 categorical features (merchant category, country, device type, etc.).
- **Imbalance handling:** Kept the natural 2.06% fraud rate (no artificial undersampling). Instead, tuned `scale_pos_weight` up to 50 to force the model to care about the minority class.
- **Optimization metric:** Recall — because missing a fraud costs real money, while a false alert can be reviewed by a human.

## What we found
The baseline XGBoost model (default settings) was terrible at catching fraud. It flagged almost nothing, catching only **5.45%** of actual frauds.
All three tuning methods dramatically fixed this:

- **Grid Search** caught **85.27%** of frauds, but took **5,337 seconds** (almost 1.5 hours).
- **Random Search** caught **84.00%** of frauds in **1,269 seconds** (~21 minutes).
- **Bayesian Optimization (Optuna)** caught **86.55%** of frauds in **1,507 seconds** (~25 minutes).

**The headline result:** Bayesian Optimization found the best Recall (86.55%) while running **3.54× faster than Grid Search**. It also beat Random Search on accuracy, proving that smart search beats both brute force and random guessing.
## Why the False Positives are high

When you force a model to maximize Recall, it becomes paranoid and flags lots of legitimate transactions as fraud. That's the trade-off — and it's expected. In a real bank, those flagged transactions would go to a manual review queue or SMS verification, not be blocked outright.

## How to run it
1. Install Python 3.11.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv venv311
   .\venv311\Scripts\Activate.ps1
3. Install dependencies:
   ```powershell
   pip install pandas numpy scikit-learn xgboost optuna scipy matplotlib seaborn
   ```
4. Download the dataset CSV into a `data/` folder.
5. Run the main pipeline:
   ```powershell
   python fraud.py
   ```
   This runs Phases 3–5: preprocessing, baseline, and all three tuning methods. Results save to `output/`.
6. Generate the charts:
   ```powershell
   python visuals.py
   ```

## Environment
- Python 3.11
- XGBoost 3.2.0
- scikit-learn 1.9.1
- Optuna 5.1.0

## What's in the output folder
After running, `output/` contains:
- `final_comparison_table.csv` — the full metrics table for all four models
- `baseline_results.json`, `grid_results.json`, `random_results.json`, `bayesian_results.json` — per-model details
- Four PNG charts: confusion matrix, recall comparison, time comparison, and precision-recall curve

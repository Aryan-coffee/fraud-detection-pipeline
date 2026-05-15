import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, classification_report,
                             confusion_matrix, average_precision_score)
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

print("Loading features...")
X = pd.read_csv('data/X_features.csv')
y = pd.read_csv('data/y_labels.csv').squeeze()

print(f"X shape: {X.shape}")
print(f"Fraud rate: {y.mean()*100:.2f}%")

split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

X_train2, X_val, y_train2, y_val = train_test_split(
    X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)

print(f"Train: {X_train2.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

print("\nApplying SMOTE...")
smote = SMOTE(random_state=42, sampling_strategy=0.3)
X_res, y_res = smote.fit_resample(X_train2, y_train2)
print(f"After SMOTE — Fraud: {y_res.sum()}, Legit: {(y_res==0).sum()}")

print("\nTraining XGBoost model...")
model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    gamma=1,
    reg_alpha=0.1,
    reg_lambda=1,
    scale_pos_weight=30,
    random_state=42,
    use_label_encoder=False,
    eval_metric='auc',
    early_stopping_rounds=50,
    tree_method='hist'
)

model.fit(
    X_res, y_res,
    eval_set=[(X_val, y_val)],
    verbose=100
)

print("\n--- Model Evaluation ---")
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

auc = roc_auc_score(y_test, y_prob)
ap  = average_precision_score(y_test, y_prob)
print(f"AUC-ROC:       {auc:.4f}")
print(f"Avg Precision: {ap:.4f}")
print(f"\n{classification_report(y_test, y_pred, target_names=['Legit','Fraud'])}")

print("\nTop 15 Important Features:")
feat_imp    = pd.Series(model.feature_importances_, index=X.columns)
top_features = feat_imp.nlargest(15)
print(top_features)

print("\nCalculating SHAP values...")
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test.iloc[:500])

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_test.iloc[:500], show=False)
plt.tight_layout()
plt.savefig('logs/shap_summary.png', dpi=150)
print("SHAP plot saved!")

thresholds  = np.arange(0.1, 0.9, 0.05)
best_thresh = 0.5
best_f1     = 0
for t in thresholds:
    from sklearn.metrics import f1_score
    pred_t = (y_prob >= t).astype(int)
    f1 = f1_score(y_test, pred_t)
    if f1 > best_f1:
        best_f1     = f1
        best_thresh = t
print(f"\nBest threshold: {best_thresh:.2f} (F1={best_f1:.4f})")

joblib.dump(model, 'model/xgb_fraud_model.pkl')
joblib.dump({
    'threshold':     best_thresh,
    'feature_names': list(X.columns),
    'auc':           auc
}, 'model/model_config.pkl')

print("\nModel saved successfully!")
print(f"Model file: model/xgb_fraud_model.pkl")
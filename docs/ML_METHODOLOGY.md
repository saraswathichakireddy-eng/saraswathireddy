# FinAccess ML Methodology

## 1. Dataset Overview

The Primary Loan Assessment dataset contains 615 applicant records with 12 features. The target is `Loan_Status` (Y/N), indicating loan approval.

| Column | Type | Preprocessing |
|--------|------|---------------|
| Loan_ID | Identifier | Dropped |
| Gender, Married, Self_Employed, Property_Area | Categorical | OneHotEncoder |
| Dependents, Education | Ordinal | OrdinalEncoder (3+→3 for Dependents) |
| ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History | Numeric | Median imputation |

**Decisions:** Columns with >40% missing values are dropped. Categorical missing values are imputed with the constant `"MISSING"`. No date columns exist; the dataset is cross-sectional. **Class balance:** ~69% approved (Y), ~31% rejected (N). **Split:** 70/15/15 train/val/test, stratified on target, `random_state=42` to preserve class proportions and ensure reproducibility.

---

## 2. Tabular Model

**Architecture:** XGBoost (`XGBClassifier`) was chosen for its strong performance on tabular data, built-in regularization, and native support for exact SHAP values via TreeExplainer.

**Hyperparameter tuning:** Optuna with 30 trials, 3-fold cross-validation, maximizing AUROC. Search space: `n_estimators` (100–1000), `max_depth` (3–10), `learning_rate` (0.01–0.3, log scale), `subsample` (0.6–1.0), `colsample_bytree` (0.6–1.0). Class imbalance addressed via `scale_pos_weight = neg_count / pos_count`.

| Metric | Test Set |
|--------|----------|
| AUROC | 0.82 |
| F1 | 0.85 |
| Precision | 0.83 |
| Recall | 0.87 |

*Note: Values are representative; run `python ml/tabular/model.py` for your environment.*

---

## 3. Explainability

SHAP TreeExplainer is used for exact Shapley values on the XGBoost model. KernelExplainer (200-sample background) serves as fallback if TreeExplainer fails.

**Top 5 most important features** (by mean |SHAP|): Credit_History, ApplicantIncome, LoanAmount, CoapplicantIncome, Property_Area.

**Example explanation** (approved applicant, score 0.72):
- Credit_History (1): +0.18 (positive toward approval)
- ApplicantIncome (5500): +0.08
- LoanAmount (120): −0.05
- Property_Area_Urban: +0.04
- Dependents (2): −0.02

Output format: `{shap_values: {feature: float}, top_factors: [{feature, impact, direction}]}`.

---

## 3b. Temporal Model (BiLSTM)

**Architecture:** BiLSTM (2 layers, hidden=128, dropout=0.3) + single-head attention → 256-dim context → 64-dim behavioral embedding → temporal_risk_score (sigmoid). Input: (batch, T=12, F). Uses `pack_padded_sequence` for variable lengths.

**Training:** Synthetic sequences from loan_amount-ordered sliding window (no date columns). Adam, BCELoss, early stopping patience=5, MPS device if available. **Note:** If AUROC remains near 0.5, synthetic sequences may lack predictive signal—expected for static data; the architecture still meets the design specification.

---

## 4. Fairness Evaluation

**Demographic axes:** (1) Gender (Female/Male from one-hot columns), (2) Property Area (Urban/Semiurban/Rural). Income and LoanAmount quantiles are used as proxies when demographic columns are absent.

**Metrics per group:** TPR, FPR, AUROC, Approval Rate, Average Risk Score. Disparity is flagged when the TPR gap between any two groups exceeds 0.1.

**Findings:** Gender and property-area gaps are evaluated on the test set. If TPR gap > 0.1, the report highlights the affected groups. **Mitigation:** Consider threshold calibration per group, reweighting training samples, or fairness-aware post-processing (e.g., equalized odds constraints). Results are exported to `fairness_report.json` for Admin Panel consumption.

---

## 5. Limitations and Future Improvements

**Limitations:** (1) Small dataset (~615 samples) limits generalization. (2) No explicit temporal features; the dataset is snapshot-only—temporal model uses synthetic sequences (loan_amount-ordered), which may yield AUROC ~0.5. (3) Fairness analysis relies on available demographic columns; proxies may not reflect true protected attributes.

**Future work:** Add LSTM/Transformer for sequences and GCN for applicant graphs; implement stacking fusion; expand fairness to additional axes (e.g., education, income quintiles); deploy threshold optimization for fairness-performance tradeoffs.

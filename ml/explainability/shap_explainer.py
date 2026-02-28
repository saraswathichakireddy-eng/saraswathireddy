"""
FinAccess SHAP Explainer — TreeExplainer with KernelExplainer fallback.

Contractual output: {shap_values: {feature: float}, top_factors: [{feature, impact, direction}]}
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PIPELINE_PATH = Path("data/processed/pipeline.pkl")
DATA_DIR = Path("data/processed")
TARGET_COL = "__target__"


def _load_pipeline(path: Path = PIPELINE_PATH) -> dict:
    """Load saved pipeline components."""
    if not path.exists():
        raise FileNotFoundError(f"Pipeline not found: {path}. Run data pipeline first.")
    return joblib.load(path)


def _preprocess_applicant(
    applicant: dict,
    pipeline_data: dict,
) -> pd.DataFrame:
    """Transform raw applicant dict to model input format (unscaled)."""
    # Build row preserving expected columns
    feature_cols = pipeline_data["feature_cols"]
    numeric_cols = pipeline_data["numeric_cols"]
    ordinal_cols = pipeline_data["ordinal_cols"]
    cat_low_cols = pipeline_data["cat_low_cols"]
    cat_high_cols = pipeline_data.get("cat_high_cols", [])
    numeric_medians = pipeline_data.get("numeric_medians", {})
    ordinal_categories = pipeline_data.get("ordinal_categories", [["0","1","2","3","MISSING"], ["Not Graduate","Graduate","MISSING"]])
    ordinal_encoder = pipeline_data.get("ordinal_encoder")
    onehot_encoder = pipeline_data.get("onehot_encoder")
    target_encoders = pipeline_data.get("target_encoders", {})

    df = pd.DataFrame([applicant])
    for col in feature_cols:
        if col not in df.columns:
            df[col] = np.nan

    df = df[feature_cols].copy()

    # Dependents: 3+ -> 3
    if "Dependents" in df.columns:
        df["Dependents"] = df["Dependents"].astype(str).str.replace("3+", "3").replace("nan", np.nan)

    # Impute
    for c in numeric_cols:
        if c in df.columns and df[c].isnull().any():
            df[c] = df[c].fillna(numeric_medians.get(c, df[c].median()))
    for c in ordinal_cols + cat_low_cols + cat_high_cols:
        if c in df.columns and df[c].isnull().any():
            df[c] = df[c].fillna("MISSING")

    # Ordinal encode
    cols_ord = [c for c in ordinal_cols if c in df.columns]
    if cols_ord and ordinal_encoder is not None:
        for c in cols_ord:
            df[c] = df[c].astype(str).replace("nan", "MISSING")
        df[cols_ord] = ordinal_encoder.transform(df[cols_ord])

    # One-hot encode
    cols_cat = [c for c in cat_low_cols if c in df.columns]
    if cols_cat and onehot_encoder is not None:
        enc = onehot_encoder.transform(df[cols_cat])
        names = onehot_encoder.get_feature_names_out(cols_cat)
        df = df.drop(columns=cols_cat)
        for i, n in enumerate(names):
            df[n] = enc[:, i]

    # Target encode
    for c in cat_high_cols:
        if c in df.columns and c in target_encoders:
            df[c] = target_encoders[c].transform(df[[c]]).squeeze()

    return df


class SHAPExplainer:
    """
    SHAP explainer for TabularModel. Uses TreeExplainer (exact for XGBoost)
    with KernelExplainer fallback on 200-sample background.
    """

    def __init__(
        self,
        model: TabularModel,
        pipeline_path: Path | str = PIPELINE_PATH,
        data_dir: Path | str = DATA_DIR,
    ):
        from ml.tabular.model import TabularModel as _TabularModel

        if not isinstance(model, _TabularModel):
            raise TypeError("model must be a TabularModel instance")
        if model.feature_cols_ is None:
            raise ValueError("TabularModel must have feature_cols_ (load or train with data)")
        if model.model_ is None:
            raise ValueError("TabularModel must be trained. Call train() or load() first.")

        self.model = model
        self.pipeline_path = Path(pipeline_path)
        self.data_dir = Path(data_dir)
        self._pipeline_data = _load_pipeline(self.pipeline_path)
        self._explainer = None
        self._background: pd.DataFrame | None = None
        self._use_kernel = False

        self._init_explainer()

    def _init_explainer(self) -> None:
        """Initialize TreeExplainer or fallback to KernelExplainer."""
        X_train, _, _, _, _, _ = self.model._load_splits()

        try:
            self._explainer = shap.TreeExplainer(self.model.model_, X_train)
            self._background = X_train
            logger.info("Using TreeExplainer (exact Shapley for XGBoost)")
        except Exception as e:
            logger.warning("TreeExplainer failed (%s), falling back to KernelExplainer", e)
            background = X_train.sample(n=min(200, len(X_train)), random_state=42)
            self._explainer = shap.KernelExplainer(
                self.model.predict,
                background,
            )
            self._background = background
            self._use_kernel = True
            logger.info("Using KernelExplainer with 200-sample background")

    def _dict_to_model_input(self, applicant: dict) -> pd.DataFrame:
        """Convert applicant dict to preprocessed DataFrame for model. Handles raw or preprocessed."""
        feat_set = set(self.model.feature_cols_ or [])
        if feat_set and feat_set <= set(applicant.keys()):
            return pd.DataFrame([applicant])[list(self.model.feature_cols_)]
        return _preprocess_applicant(applicant, self._pipeline_data)

    def _shap_values_to_output(
        self,
        shap_vals: np.ndarray,
        feature_names: list[str],
    ) -> dict:
        """Convert SHAP values array to contractual output format."""
        if shap_vals.ndim > 1:
            shap_vals = shap_vals[0] if shap_vals.shape[0] == 1 else shap_vals.sum(axis=0)
        if len(shap_vals) != len(feature_names):
            feature_names = feature_names[: len(shap_vals)]

        shap_dict = {name: float(v) for name, v in zip(feature_names, shap_vals)}

        sorted_items = sorted(
            shap_dict.items(),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:5]
        top_factors = [
            {
                "feature": name,
                "impact": round(float(v), 6),
                "direction": "positive" if v > 0 else "negative",
            }
            for name, v in sorted_items
        ]

        return {
            "shap_values": {k: round(v, 6) for k, v in shap_dict.items()},
            "top_factors": top_factors,
        }

    def explain(self, applicant_dict: dict) -> dict:
        """
        Explain a single applicant. Preprocesses through pipeline, returns:
        {shap_values: {feature_name: float}, top_factors: [{feature, impact, direction}, ...]}
        """
        X = self._dict_to_model_input(applicant_dict)
        X = X[self.model.feature_cols_]

        if self._use_kernel:
            shap_vals = self._explainer.shap_values(X, nsamples=100)
        else:
            shap_vals = self._explainer.shap_values(X)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        feature_names = list(X.columns)
        return self._shap_values_to_output(np.asarray(shap_vals), feature_names)

    def explain_batch(self, df: pd.DataFrame) -> list[dict]:
        """Explain a batch of applicants. df can be raw (pipeline cols) or preprocessed (model cols)."""
        results = []
        feat_set = set(self.model.feature_cols_ or [])
        is_preprocessed = bool(feat_set) and (set(df.columns) - {TARGET_COL}) >= feat_set

        for i in range(len(df)):
            row = df.iloc[i].copy()
            if TARGET_COL in row.index:
                row = row.drop(TARGET_COL)
            applicant = row.to_dict()
            if is_preprocessed:
                X = pd.DataFrame([applicant])[list(self.model.feature_cols_)]
                if self._use_kernel:
                    shap_vals = self._explainer.shap_values(X, nsamples=100)
                else:
                    shap_vals = self._explainer.shap_values(X)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
                out = self._shap_values_to_output(np.asarray(shap_vals), list(X.columns))
                results.append(out)
            else:
                results.append(self.explain(applicant))
        return results

    def save_plot(
        self,
        applicant_dict: dict,
        output_path: Path | str,
    ) -> Path:
        """Save SHAP waterfall plot as PNG (non-interactive)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        X = self._dict_to_model_input(applicant_dict)
        X = X[self.model.feature_cols_]

        if self._use_kernel:
            shap_vals = self._explainer.shap_values(X, nsamples=100)
        else:
            shap_vals = self._explainer.shap_values(X)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        if shap_vals.ndim > 1:
            shap_vals = shap_vals[0]

        base_value = (
            self._explainer.expected_value[1]
            if isinstance(self._explainer.expected_value, (list, np.ndarray))
            else self._explainer.expected_value
        )
        feature_names = list(X.columns)
        values = X.iloc[0].values

        expl = shap.Explanation(
            values=shap_vals,
            base_values=base_value,
            data=values,
            feature_names=feature_names,
        )
        plt.figure(figsize=(10, 8))
        shap.plots.waterfall(expl, show=False)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved waterfall plot to %s", output_path)
        return output_path


def _test_with_val_row() -> None:
    """Quick test with single row from val set. Run pipeline + tabular model first."""
    from ml.tabular.model import TabularModel

    model_path = Path("ml/tabular/xgb_model.pkl")
    if not model_path.exists():
        print("Run pipeline and train tabular model first.")
        return
    model = TabularModel.load(model_path)
    val = pd.read_csv(DATA_DIR / "val_unscaled.csv")

    explainer = SHAPExplainer(model)
    # Test explain_batch with preprocessed val (same cols as model input)
    results = explainer.explain_batch(val.head(1))
    result = results[0]
    assert "shap_values" in result and "top_factors" in result
    assert all("feature" in f and "impact" in f and "direction" in f for f in result["top_factors"])
    assert len(result["top_factors"]) <= 5
    print("shap_values keys:", list(result["shap_values"].keys())[:5])
    print("top_factors:", result["top_factors"])
    applicant = val.iloc[0].drop(TARGET_COL).to_dict()
    explainer.save_plot(applicant, "ml/explainability/sample_waterfall.png")
    print("OK - output structure matches contract")


if __name__ == "__main__":
    _test_with_val_row()

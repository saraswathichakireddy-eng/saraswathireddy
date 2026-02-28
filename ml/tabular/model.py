"""
FinAccess Tabular Model — XGBoost with Optuna tuning.

Loads unscaled splits, handles class imbalance, tunes with Optuna,
evaluates on test, saves model. Use n_trials=10 first to verify, then 30.
"""

import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)

DATA_DIR = Path("data/processed")
MODEL_DIR = Path("ml/tabular")
SAMPLE_OUTPUTS_DIR = Path("sample_outputs")
TARGET_COL = "__target__"
MODEL_VERSION = "tabular-xgb-1.0"
RANDOM_STATE = 42


class TabularModel:
    """
    XGBoost tabular model with Optuna tuning, class imbalance handling,
    and probability-based predictions.
    """

    def __init__(
        self,
        data_dir: Path | str = DATA_DIR,
        model_path: Path | str = MODEL_DIR / "xgb_model.pkl",
        n_trials: int = 30,
        n_folds: int = 3,
    ):
        self.data_dir = Path(data_dir)
        self.model_path = Path(model_path)
        self.n_trials = n_trials
        self.n_folds = n_folds
        self.model_: xgb.XGBClassifier | None = None
        self.best_params_: dict | None = None
        self.scale_pos_weight_: float = 1.0
        self.feature_cols_: list[str] | None = None

    def _load_splits(self) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
        """Load unscaled train, val, test from data/processed/."""
        train = pd.read_csv(self.data_dir / "train_unscaled.csv")
        val = pd.read_csv(self.data_dir / "val_unscaled.csv")
        test = pd.read_csv(self.data_dir / "test_unscaled.csv")

        if TARGET_COL not in train.columns:
            raise ValueError(f"Target column '{TARGET_COL}' not found. Columns: {list(train.columns)}")

        feature_cols = [c for c in train.columns if c != TARGET_COL]
        self.feature_cols_ = feature_cols

        X_train = train[feature_cols]
        y_train = train[TARGET_COL]
        X_val = val[feature_cols]
        y_val = val[TARGET_COL]
        X_test = test[feature_cols]
        y_test = test[TARGET_COL]

        return X_train, y_train, X_val, y_val, X_test, y_test

    def _compute_scale_pos_weight(self, y: pd.Series) -> float:
        """scale_pos_weight = negative_count / positive_count."""
        pos = (y == 1).sum()
        neg = (y == 0).sum()
        if pos == 0:
            return 1.0
        return float(neg) / float(pos)

    def _objective(self, trial: optuna.Trial, X: pd.DataFrame, y: pd.Series) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "scale_pos_weight": self.scale_pos_weight_,
            "random_state": RANDOM_STATE,
            "eval_metric": "auc",
            "use_label_encoder": False,
        }
        clf = xgb.XGBClassifier(**params)
        scores = cross_val_score(
            clf, X, y, cv=self.n_folds, scoring="roc_auc", n_jobs=-1
        )
        return float(scores.mean())

    def tune(self) -> dict:
        """Run Optuna hyperparameter tuning. Returns best params."""
        X_train, y_train, _, _, _, _ = self._load_splits()
        self.scale_pos_weight_ = self._compute_scale_pos_weight(y_train)

        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda t: self._objective(t, X_train, y_train),
            n_trials=self.n_trials,
            show_progress_bar=True,
        )
        self.best_params_ = study.best_params
        return study.best_params

    def train(self) -> "TabularModel":
        """Load data, tune (if needed), train final model on full train set."""
        X_train, y_train, X_val, y_val, X_test, y_test = self._load_splits()
        self.scale_pos_weight_ = self._compute_scale_pos_weight(y_train)

        if self.best_params_ is None:
            self.tune()

        params = {
            **self.best_params_,
            "scale_pos_weight": self.scale_pos_weight_,
            "random_state": RANDOM_STATE,
            "eval_metric": "auc",
            "use_label_encoder": False,
        }
        self.model_ = xgb.XGBClassifier(**params)
        self.model_.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        return self

    def evaluate(self) -> dict:
        """Evaluate on test set. Returns metrics dict."""
        _, _, _, _, X_test, y_test = self._load_splits()
        if self.model_ is None:
            raise RuntimeError("Model not trained. Call train() first.")

        probs = self.predict(X_test)
        preds = (probs >= 0.5).astype(int)

        metrics = {
            "auroc": roc_auc_score(y_test, probs),
            "f1": f1_score(y_test, preds, zero_division=0),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "accuracy": accuracy_score(y_test, preds),
            "confusion_matrix": confusion_matrix(y_test, preds),
        }
        return metrics

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return probability scores for positive class (not binary labels)."""
        if self.model_ is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")
        if isinstance(X, pd.DataFrame) and self.feature_cols_ is not None:
            X = X[self.feature_cols_]
        return self.model_.predict_proba(X)[:, 1].astype(np.float64)

    def save(self, path: Path | str | None = None) -> Path:
        """Save model and metadata to path."""
        path = Path(path) if path is not None else self.model_path
        path.parent.mkdir(parents=True, exist_ok=True)
        obj = {
            "model": self.model_,
            "best_params": self.best_params_,
            "scale_pos_weight": self.scale_pos_weight_,
            "feature_cols": self.feature_cols_,
        }
        joblib.dump(obj, path)
        return path

    @classmethod
    def load(cls, path: Path | str) -> "TabularModel":
        """Load model from path. Returns TabularModel instance."""
        path = Path(path)
        obj = joblib.load(path)
        instance = cls()
        instance.model_ = obj["model"]
        instance.best_params_ = obj.get("best_params")
        instance.scale_pos_weight_ = obj.get("scale_pos_weight", 1.0)
        instance.feature_cols_ = obj.get("feature_cols")
        instance.model_path = path
        return instance

    def export_results(self) -> dict:
        """
        Run inference on full test set, export predictions to sample_outputs/.
        Saves tabular_predictions.json and pipeline.pkl. No arguments required.
        """
        if self.model_ is None:
            raise RuntimeError("Model not trained. Call train() or load() first.")
        import shap

        X_train, _, _, _, X_test, y_test = self._load_splits()
        X_test = X_test[self.feature_cols_] if self.feature_cols_ else X_test

        scores = self.predict(X_test)
        preds = (scores >= 0.5).astype(int)
        test_auroc = float(roc_auc_score(y_test, scores))
        test_f1 = float(f1_score(y_test, preds, zero_division=0))

        try:
            explainer = shap.TreeExplainer(self.model_, X_train)
            shap_vals = explainer.shap_values(X_test)
        except Exception:
            explainer = shap.KernelExplainer(
                self.predict,
                X_train.sample(n=min(200, len(X_train)), random_state=42),
            )
            shap_vals = explainer.shap_values(X_test, nsamples=100)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        if shap_vals.ndim == 3:
            shap_vals = shap_vals[:, :, 1]

        feature_names = list(X_test.columns)
        fi = self.model_.feature_importances_
        feature_importance = {name: float(v) for name, v in zip(feature_names, fi)}

        predictions = []
        for i in range(len(X_test)):
            row_shap = shap_vals[i] if shap_vals.ndim > 1 else shap_vals
            if len(row_shap) != len(feature_names):
                row_shap = row_shap[: len(feature_names)]
            shap_dict = {name: round(float(v), 6) for name, v in zip(feature_names, row_shap)}
            predictions.append({
                "applicant_id": int(i),
                "score": round(float(scores[i]), 6),
                "decision": "approved" if preds[i] == 1 else "rejected",
                "shap_values": shap_dict,
            })

        report = {
            "model_version": MODEL_VERSION,
            "test_auroc": round(test_auroc, 4),
            "test_f1": round(test_f1, 4),
            "predictions": predictions,
            "feature_importance": {k: round(v, 6) for k, v in feature_importance.items()},
            "generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S") + "Z",
        }

        out_dir = SAMPLE_OUTPUTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        json_path = out_dir / "tabular_predictions.json"
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)

        pipeline_src = self.data_dir / "pipeline.pkl"
        pipeline_dst = out_dir / "pipeline.pkl"
        if pipeline_src.exists():
            shutil.copy2(pipeline_src, pipeline_dst)

        print("\n" + "=" * 50)
        print("export_results() complete")
        print("=" * 50)
        print(f"  tabular_predictions.json: {json_path.resolve()}")
        print(f"  pipeline.pkl:             {pipeline_dst.resolve()}")
        print(f"  test_auroc: {test_auroc:.4f}  test_f1: {test_f1:.4f}")
        print("=" * 50)
        return report


def main() -> None:
    """Train, evaluate, save tabular model."""
    model = TabularModel(n_trials=30)  # Use 10 first to verify, then 30
    print("Training tabular model (Optuna tuning + XGBoost)...")
    model.train()
    metrics = model.evaluate()

    print("\n" + "=" * 50)
    print("Test Set Evaluation")
    print("=" * 50)
    print(f"AUROC:      {metrics['auroc']:.4f}")
    print(f"F1:         {metrics['f1']:.4f}")
    print(f"Precision:  {metrics['precision']:.4f}")
    print(f"Recall:     {metrics['recall']:.4f}")
    print(f"Accuracy:   {metrics['accuracy']:.4f}")
    print(f"\nConfusion Matrix:\n{metrics['confusion_matrix']}")
    print("=" * 50)

    model.save()
    print(f"Model saved to {model.model_path}")

    model.export_results()


if __name__ == "__main__":
    main()

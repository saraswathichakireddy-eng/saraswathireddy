"""
FinAccess Fairness Evaluator — TPR/FPR/AUROC by demographic group.

Evaluates across Gender and Urban/Rural axes (or quantile proxies).
Output structure matches Admin Panel interface contract.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

REPORT_PATH = Path("ml/explainability/fairness_report.json")
FAIRNESS_THRESHOLD = 0.1
APPROVAL_THRESHOLD = 0.5  # risk score < 0.5 = approval


class FairnessEvaluator:
    """
    Evaluates model fairness across demographic axes. Computes TPR, FPR, AUROC,
    Approval Rate, Avg Risk Score per group. Flags TPR gaps > threshold.
    """

    # Column patterns for auto-detection (encoded form)
    GENDER_PATTERNS = ("Gender_", "gender_")
    AREA_PATTERNS = ("Property_Area_", "property_area_", "Urban", "Rural")
    INCOME_PROXY = "ApplicantIncome"
    LOAN_AMOUNT_PROXY = "LoanAmount"

    def __init__(
        self,
        model: "TabularModel",
        X_test: pd.DataFrame,
        y_test: pd.Series | np.ndarray,
        *,
        gender_col: str | list[tuple[str, str]] | None = None,
        area_col: str | list[tuple[str, str]] | None = None,
        fairness_threshold: float = FAIRNESS_THRESHOLD,
        approval_threshold: float = APPROVAL_THRESHOLD,
    ):
        """
        Args:
            model: Trained TabularModel.
            X_test: Test features (model input format, aligned with y_test).
            y_test: True labels (1 = positive/approved, 0 = negative).
            gender_col: Column name for gender, or list of (onehot_col, group_name)
                        for one-hot. None = auto-detect or use income quantile.
            area_col: Column name for area, or list of (onehot_col, group_name).
                      None = auto-detect or use loan_amount quantile.
            fairness_threshold: Max allowed TPR gap between groups (default 0.1).
            approval_threshold: Risk score < this = approval (default 0.5).
        """
        from ml.tabular.model import TabularModel as _TabularModel

        if not isinstance(model, _TabularModel):
            raise TypeError("model must be a TabularModel instance")
        if model.model_ is None:
            raise ValueError("TabularModel must be trained.")

        self.model = model
        self.X_test = X_test
        self.y_test = pd.Series(y_test).reset_index(drop=True)
        self.fairness_threshold = fairness_threshold
        self.approval_threshold = approval_threshold
        self.gender_col = gender_col
        self.area_col = area_col

        self._scores: np.ndarray | None = None
        self._preds: np.ndarray | None = None
        self._axis1_groups: pd.Series | None = None
        self._axis2_groups: pd.Series | None = None
        self._report: dict | None = None

    def _get_scores_and_preds(self) -> tuple[np.ndarray, np.ndarray]:
        if self._scores is None:
            feat_cols = self.model.feature_cols_
            X = self.X_test[self.model.feature_cols_] if feat_cols and isinstance(self.X_test, pd.DataFrame) else self.X_test
            self._scores = self.model.predict(X)
            self._preds = (self._scores >= self.approval_threshold).astype(int)
        return self._scores, self._preds

    def _get_axis1_groups(self) -> pd.Series:
        """Axis 1: Gender or income quantile proxy."""
        if self._axis1_groups is not None:
            return self._axis1_groups
        X = self.X_test

        if self.gender_col is not None:
            if isinstance(self.gender_col, str) and self.gender_col in X.columns:
                self._axis1_groups = X[self.gender_col].astype(str)
            elif isinstance(self.gender_col, list):
                arr = np.full(len(X), "Unknown")
                for col, name in self.gender_col:
                    if col in X.columns and X[col].fillna(0).abs().sum() > 0:
                        arr[X[col] > 0.5] = name
                self._axis1_groups = pd.Series(arr, index=X.index)
            else:
                self._axis1_groups = self._income_quantile_proxy()
        else:
            for pat in self.GENDER_PATTERNS:
                cols = [c for c in X.columns if c.startswith(pat)]
                if cols:
                    arr = np.full(len(X), "Unknown")
                    for c in cols:
                        gname = c.replace(pat, "").replace("_", " ").title()
                        arr[X[c].fillna(0) > 0.5] = gname
                    self._axis1_groups = pd.Series(arr, index=X.index)
                    break
            if self._axis1_groups is None:
                self._axis1_groups = self._income_quantile_proxy()
        return self._axis1_groups

    def _get_axis2_groups(self) -> pd.Series:
        """Axis 2: Urban/Rural or loan_amount quantile proxy."""
        if self._axis2_groups is not None:
            return self._axis2_groups
        X = self.X_test

        if self.area_col is not None:
            if isinstance(self.area_col, str) and self.area_col in X.columns:
                self._axis2_groups = X[self.area_col].astype(str)
            elif isinstance(self.area_col, list):
                arr = np.full(len(X), "Unknown")
                for col, name in self.area_col:
                    if col in X.columns and X[col].fillna(0).abs().sum() > 0:
                        arr[X[col] > 0.5] = name
                self._axis2_groups = pd.Series(arr, index=X.index)
            else:
                self._axis2_groups = self._loan_amount_quantile_proxy()
        else:
            for pat in self.AREA_PATTERNS:
                cols = [c for c in X.columns if pat in c or c == pat]
                if cols:
                    arr = np.full(len(X), "Unknown")
                    for c in cols:
                        mask = X[c].fillna(0) > 0.5
                        if "Semiurban" in c:
                            arr[mask] = "Semiurban"
                        elif "Urban" in c:
                            arr[mask] = "Urban"
                        elif "Rural" in c:
                            arr[mask] = "Rural"
                    self._axis2_groups = pd.Series(arr, index=X.index)
                    if (self._axis2_groups != "Unknown").any():
                        break
            if self._axis2_groups is None or (self._axis2_groups == "Unknown").all():
                self._axis2_groups = self._loan_amount_quantile_proxy()
        return self._axis2_groups

    def _income_quantile_proxy(self) -> pd.Series:
        col = self.INCOME_PROXY
        if col not in self.X_test.columns:
            for c in self.X_test.columns:
                if "income" in c.lower():
                    col = c
                    break
        if col in self.X_test.columns:
            q = pd.qcut(self.X_test[col].fillna(0), q=3, labels=["Low", "Medium", "High"], duplicates="drop")
            return q.astype(str)
        return pd.Series(["All"] * len(self.X_test), index=self.X_test.index)

    def _loan_amount_quantile_proxy(self) -> pd.Series:
        col = self.LOAN_AMOUNT_PROXY
        if col not in self.X_test.columns:
            for c in self.X_test.columns:
                if "loan" in c.lower() and "amount" in c.lower():
                    col = c
                    break
        if col in self.X_test.columns:
            q = pd.qcut(self.X_test[col].fillna(0), q=3, labels=["Low", "Medium", "High"], duplicates="drop")
            return q.astype(str)
        return pd.Series(["All"] * len(self.X_test), index=self.X_test.index)

    def _compute_group_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        scores: np.ndarray,
        mask: np.ndarray,
    ) -> dict:
        yt, yp, sc = y_true[mask], y_pred[mask], scores[mask]
        n = mask.sum()
        if n == 0:
            return {"n": 0, "tpr": 0.0, "fpr": 0.0, "auroc": 0.0, "approval_rate": 0.0, "avg_risk_score": 0.0}
        tp = ((yt == 1) & (yp == 1)).sum()
        fn = ((yt == 1) & (yp == 0)).sum()
        fp = ((yt == 0) & (yp == 1)).sum()
        tn = ((yt == 0) & (yp == 0)).sum()
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        approval_rate = (yp == 1).mean()
        avg_risk = float(sc.mean())
        try:
            auroc = float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(yt, sc))
        except Exception:
            auroc = 0.0
        return {
            "n": int(n),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "auroc": round(auroc, 4),
            "approval_rate": round(approval_rate, 4),
            "avg_risk_score": round(avg_risk, 4),
        }

    def _evaluate_axis(
        self,
        groups: pd.Series,
        axis_name: str,
    ) -> tuple[dict, bool, str]:
        scores, preds = self._get_scores_and_preds()
        y_true = self.y_test.values
        group_names = groups.astype(str).unique()
        group_names = [g for g in group_names if g and g != "Unknown" and g != "nan"][:10]
        if not group_names:
            group_names = list(groups.astype(str).value_counts().head(5).index) or ["All"]

        group_metrics = {}
        for g in group_names:
            mask = (groups == g).values
            group_metrics[g] = self._compute_group_metrics(y_true, preds, scores, mask)

        tprs = [group_metrics[g]["tpr"] for g in group_names]
        tpr_gap = max(tprs) - min(tprs) if tprs else 0.0
        disparity = tpr_gap > self.fairness_threshold
        detail = (
            f"TPR gap of {tpr_gap:.3f} between groups exceeds threshold {self.fairness_threshold}"
            if disparity
            else f"TPR gap {tpr_gap:.3f} within threshold {self.fairness_threshold}"
        )

        axis_result = {
            "name": axis_name,
            "groups": group_metrics,
            "disparity_detected": disparity,
            "disparity_details": detail,
            "tpr_gap": round(tpr_gap, 4),
        }
        return axis_result, disparity, detail

    def evaluate(self) -> dict:
        """Run full fairness evaluation. Returns report dict."""
        a1 = self._get_axis1_groups()
        a2 = self._get_axis2_groups()

        axis1, disp1, _ = self._evaluate_axis(a1, "gender")
        axis2, disp2, _ = self._evaluate_axis(a2, "property_area")

        axes_array = [
            {**axis1, "id": "axis_1"},
            {**axis2, "id": "axis_2"},
        ]
        self._report = {
            "axis_1": axis1,
            "axis_2": axis2,
            "axes": axes_array,
            "fairness_threshold": self.fairness_threshold,
            "approval_threshold": self.approval_threshold,
            "overall_disparity_detected": disp1 or disp2,
            "generated_at": datetime.utcnow().isoformat() + "Z",
        }
        return self._report

    def export_json(self, path: Path | str = REPORT_PATH) -> Path:
        """Export report to JSON. Path defaults to ml/explainability/fairness_report.json."""
        if self._report is None:
            self.evaluate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self._report, f, indent=2)
        logger.info("Exported fairness report to %s", path)
        return path

    def print_summary(self) -> None:
        """Print human-readable summary table to stdout."""
        if self._report is None:
            self.evaluate()
        r = self._report
        print("\n" + "=" * 70)
        print("FAIRNESS EVALUATION SUMMARY")
        print("=" * 70)
        for key in ("axis_1", "axis_2"):
            ax = r[key]
            print(f"\n--- {ax['name'].upper()} ---")
            print(f"Disparity detected: {ax['disparity_detected']} ({ax['disparity_details']})")
            print("-" * 50)
            rows = []
            for g, m in ax["groups"].items():
                rows.append([g, m["n"], m["tpr"], m["fpr"], m["auroc"], m["approval_rate"], m["avg_risk_score"]])
            if rows:
                fmt = "{:<12} {:>6} {:>8} {:>8} {:>8} {:>12} {:>12}"
                print(fmt.format("Group", "N", "TPR", "FPR", "AUROC", "Approval%", "AvgRisk"))
                for row in rows:
                    print(fmt.format(str(row[0]), row[1], f"{row[2]:.3f}", f"{row[3]:.3f}", f"{row[4]:.3f}", f"{row[5]:.2%}", f"{row[6]:.3f}"))
        print("\n" + "=" * 70)
        print(f"Overall disparity: {r['overall_disparity_detected']}")
        print("=" * 70)

    def plot_fairness(self, output_path: Path | str) -> Path:
        """Save grouped bar chart comparing metrics across groups."""
        if self._report is None:
            self.evaluate()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(2, 1, figsize=(12, 10))
        for idx, key in enumerate(["axis_1", "axis_2"]):
            ax_plt = axes[idx]
            ax = self._report[key]
            groups = list(ax["groups"].keys())
            metrics = ["tpr", "fpr", "auroc", "approval_rate"]
            x = np.arange(len(groups))
            width = 0.2

            for i, m in enumerate(metrics):
                vals = [ax["groups"][g][m] for g in groups]
                ax_plt.bar(x + i * width, vals, width, label=m.replace("_", " ").title())

            ax_plt.set_xlabel("Group")
            ax_plt.set_ylabel("Rate")
            ax_plt.set_title(f"{ax['name'].title()} (disparity: {ax['disparity_detected']})")
            ax_plt.set_xticks(x + width * 1.5)
            ax_plt.set_xticklabels(groups)
            ax_plt.legend(loc="upper right", fontsize=8)
            ax_plt.set_ylim(0, 1.05)
            ax_plt.axhline(y=self.fairness_threshold, color="gray", linestyle="--", alpha=0.5)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info("Saved fairness plot to %s", output_path)
        return output_path


def main() -> None:
    """Run fairness evaluation on test set."""
    from ml.tabular.model import TabularModel

    model_path = Path("ml/tabular/xgb_model.pkl")
    data_dir = Path("data/processed")
    if not model_path.exists():
        print("Train tabular model first.")
        return
    if not (data_dir / "test_unscaled.csv").exists():
        print("Run pipeline first to create test split.")
        return

    model = TabularModel.load(model_path)
    test = pd.read_csv(data_dir / "test_unscaled.csv")
    X_test = test.drop(columns=["__target__"])
    y_test = test["__target__"]

    evaluator = FairnessEvaluator(model, X_test, y_test)
    evaluator.evaluate()
    evaluator.export_json()
    evaluator.print_summary()
    evaluator.plot_fairness("ml/explainability/fairness_plot.png")


if __name__ == "__main__":
    main()

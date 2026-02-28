"""
FinAccess Fusion Model — Stacking meta-learner or fixed weighted average.

Combines tabular, temporal, relational scores. Fallback to fixed weights if stacking overfits.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
except ImportError:
    LogisticRegression = roc_auc_score = None

DATA_DIR = Path("data/processed")
TABULAR_PATH = Path("ml/tabular/xgb_model.pkl")
TEMPORAL_PATH = Path("ml/temporal/lstm_model.pt")
GRAPH_PATH = Path("ml/graph/gcn_model.pt")
GRAPH_DATA_PATH = Path("ml/graph/graph_data.pt")
SEQ_PATH = Path("data/processed/sequences.pt")
META_PATH = Path("ml/fusion/meta_model.pkl")
TARGET_COL = "__target__"
FIXED_WEIGHTS = {"tabular": 0.4, "temporal": 0.35, "relational": 0.25}


def _load_splits() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train = pd.read_csv(DATA_DIR / "train_unscaled.csv")
    val = pd.read_csv(DATA_DIR / "val_unscaled.csv")
    test = pd.read_csv(DATA_DIR / "test_unscaled.csv")
    X_train = train.drop(columns=[TARGET_COL])
    y_train = train[TARGET_COL]
    X_val = val.drop(columns=[TARGET_COL])
    y_val = val[TARGET_COL]
    X_test = test.drop(columns=[TARGET_COL])
    y_test = test[TARGET_COL]
    return X_train, y_train, X_val, y_val, X_test, y_test


def _get_orig_to_seq() -> np.ndarray:
    """Map original combined row index -> sequence index (loan_amount sorted)."""
    dfs = [pd.read_csv(DATA_DIR / "train_unscaled.csv")]
    for name in ("val_unscaled", "test_unscaled"):
        p = DATA_DIR / f"{name}.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    combined = pd.concat(dfs, ignore_index=True)
    loan_col = "LoanAmount" if "LoanAmount" in combined.columns else combined.columns[0]
    orig_indices = combined.sort_values(loan_col).index.values
    orig_to_seq = np.empty(len(combined), dtype=np.int64)
    for seq, orig in enumerate(orig_indices):
        orig_to_seq[orig] = seq
    return orig_to_seq


def _get_predictions() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (tabular_val, temporal_val, relational_val, tabular_test, temporal_test, relational_test, y_val, y_test)."""
    X_train, y_train, X_val, y_val, X_test, y_test = _load_splits()
    n_train, n_val, n_test = len(X_train), len(X_val), len(X_test)
    val_idx = np.arange(n_train, n_train + n_val)
    test_idx = np.arange(n_train + n_val, n_train + n_val + n_test)

    tabular_val = tabular_test = None
    if TABULAR_PATH.exists():
        from ml.tabular.model import TabularModel
        tm = TabularModel.load(TABULAR_PATH)
        tabular_val = tm.predict(X_val)
        tabular_test = tm.predict(X_test)

    temporal_val = temporal_test = None
    if TEMPORAL_PATH.exists() and SEQ_PATH.exists():
        from ml.temporal.model import TemporalModel
        data = torch.load(SEQ_PATH, weights_only=False)
        seqs, lengths = data["sequences"], data["lengths"]
        orig_to_seq = _get_orig_to_seq()
        temporal_model = TemporalModel.load(TEMPORAL_PATH)
        out = temporal_model.predict(seqs, lengths)
        if isinstance(out, dict):
            temporal_all = np.array([out["temporal_risk_score"]])
        else:
            temporal_all = np.array([o["temporal_risk_score"] for o in out])
        temporal_val = temporal_all[orig_to_seq[val_idx]]
        temporal_test = temporal_all[orig_to_seq[test_idx]]

    relational_val = relational_test = None
    if GRAPH_PATH.exists() and GRAPH_DATA_PATH.exists():
        from ml.graph.model import GraphModel
        from torch_geometric.data import Data
        gdata = torch.load(GRAPH_DATA_PATH, weights_only=False)
        gm = GraphModel.load(GRAPH_PATH)
        pyg = Data(x=gdata["node_features"], edge_index=gdata["edge_index"], edge_attr=gdata.get("edge_weight"))
        out = gm.predict(pyg)
        scores = out["relational_risk_score"]
        if isinstance(scores, list):
            scores = np.array(scores)
        else:
            scores = np.array([scores])
        relational_val = scores[val_idx]
        relational_test = scores[test_idx]

    return tabular_val, temporal_val, relational_val, tabular_test, temporal_test, relational_test, y_val.values, y_test.values


class FusionModel:
    """
    Combines tabular, temporal, relational scores. Stacking or fixed weights.
    """

    def __init__(self, use_fixed: bool = False):
        self.use_fixed = use_fixed
        self.meta_learner_ = None
        self.weights_ = dict(FIXED_WEIGHTS)

    def combine(
        self,
        tabular_score: float,
        temporal_score: float,
        relational_score: float,
    ) -> float:
        """Return final_score in [0, 1] — risk score (higher = more likely reject)."""
        if self.use_fixed or self.meta_learner_ is None:
            approval = (
                self.weights_["tabular"] * tabular_score
                + self.weights_["temporal"] * temporal_score
                + self.weights_["relational"] * relational_score
            )
            return 1.0 - approval
        X = np.array([[tabular_score, temporal_score, relational_score]], dtype=np.float32)
        approval_prob = float(self.meta_learner_.predict_proba(X)[0, 1])
        return 1.0 - approval_prob

    def get_decision(self, final_score: float) -> str:
        """APPROVE if risk <0.35, REVIEW if <0.65, else REJECT."""
        if final_score < 0.35:
            return "APPROVE"
        if final_score < 0.65:
            return "REVIEW"
        return "REJECT"

    def get_model_weights(self) -> dict:
        """Return learned or fixed contribution weights."""
        if self.use_fixed or self.meta_learner_ is None:
            return dict(self.weights_)
        coef = np.abs(self.meta_learner_.coef_[0])
        total = coef.sum()
        if total <= 0:
            return dict(FIXED_WEIGHTS)
        return {
            "tabular": float(coef[0] / total),
            "temporal": float(coef[1] / total),
            "relational": float(coef[2] / total),
        }

    def save(self, path: Path | str = META_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "meta_learner": self.meta_learner_,
            "weights": self.weights_,
            "use_fixed": self.use_fixed,
        }, path)
        return path

    @classmethod
    def load(cls, path: Path | str = META_PATH) -> "FusionModel":
        path = Path(path)
        obj = joblib.load(path)
        m = cls(use_fixed=obj.get("use_fixed", False))
        m.meta_learner_ = obj.get("meta_learner")
        m.weights_ = obj.get("weights", FIXED_WEIGHTS)
        return m


def fit_fusion() -> FusionModel:
    """Fit stacking meta-learner or fall back to fixed weights. Returns FusionModel."""
    tv, tev, rv, tt, tet, rt, y_val, y_test = _get_predictions()

    if tv is not None:
        tv = np.asarray(tv)
    else:
        tv = np.zeros(len(y_val))
    if tev is not None:
        tev = np.asarray(tev)
    else:
        tev = np.zeros(len(y_val))
    if rv is not None:
        rv = np.asarray(rv)
    else:
        rv = np.zeros(len(y_val))

    X_val = np.column_stack([tv, tev, rv])
    y_val = np.asarray(y_val, dtype=np.float64)

    def _auroc(y, p):
        if p is None or (np.unique(p).size < 2):
            return 0.5
        try:
            return float(roc_auc_score(y, p))
        except Exception:
            return 0.5

    auroc_tab = _auroc(y_val, tv)
    auroc_tem = _auroc(y_val, tev)
    auroc_rel = _auroc(y_val, rv)

    model = FusionModel()
    if LogisticRegression is None:
        raise ImportError("scikit-learn required for stacking meta-learner")
    model.meta_learner_ = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    model.meta_learner_.fit(X_val, y_val)
    stack_pred = model.meta_learner_.predict_proba(X_val)[:, 1]
    auroc_stack = float(roc_auc_score(y_val, stack_pred))

    best_individual = max(auroc_tab, auroc_tem, auroc_rel)
    if auroc_stack < best_individual:
        model.use_fixed = True
        model.meta_learner_ = None
        model.weights_ = dict(FIXED_WEIGHTS)
        print("Stacking AUROC < best individual → using fixed weights (0.4, 0.35, 0.25)")

    return model


def evaluate_and_print(model: FusionModel) -> None:
    """Print comparison table: individual vs fusion AUROC on test set."""
    tv, tev, rv, tt, tet, rt, y_val, y_test = _get_predictions()
    n_test = len(y_test)

    if tt is None:
        tt = np.zeros(n_test)
    else:
        tt = np.asarray(tt)
    if tet is None:
        tet = np.zeros(n_test)
    else:
        tet = np.asarray(tet)
    if rt is None:
        rt = np.zeros(n_test)
    else:
        rt = np.asarray(rt)

    y_test = np.asarray(y_test, dtype=np.float64)

    def _auroc(y, p):
        if p is None or (np.unique(p).size < 2):
            return 0.5
        try:
            return float(roc_auc_score(y, p))
        except Exception:
            return 0.5

    auroc_tab = _auroc(y_test, tt)
    auroc_tem = _auroc(y_test, tet)
    auroc_rel = _auroc(y_test, rt)

    fusion_scores = np.array([
        model.combine(float(tt[i]), float(tet[i]), float(rt[i]))
        for i in range(n_test)
    ])
    approval_scores = 1.0 - fusion_scores
    try:
        auroc_fusion = float(roc_auc_score(y_test, approval_scores))
    except Exception:
        auroc_fusion = 0.5

    print("\n" + "=" * 55)
    print("Model Comparison (Test Set AUROC)")
    print("=" * 55)
    print(f"  {'Model':<20} {'AUROC':<10}")
    print("  " + "-" * 30)
    print(f"  {'Tabular (XGBoost)':<20} {auroc_tab:.4f}")
    print(f"  {'Temporal (BiLSTM)':<20} {auroc_tem:.4f}")
    print(f"  {'Relational (GCN)':<20} {auroc_rel:.4f}")
    print(f"  {'Fusion (stacking/fixed)':<20} {auroc_fusion:.4f}")
    print("=" * 55)
    print(f"  Weights: {model.get_model_weights()}")


def main() -> None:
    """Fit fusion model, save, print comparison."""
    print("Fitting fusion model...")
    model = fit_fusion()
    model.save()
    print(f"Saved to {META_PATH}")
    evaluate_and_print(model)


if __name__ == "__main__":
    main()

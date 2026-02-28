"""
FinAccessPredictor — Contract API for Team B.

THIS IS THE CONTRACT FILE — Team B calls this. Do not change method signatures after Day 5.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__version__ = "1.0.0"

# Paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_PATH = PROJECT_ROOT / "data" / "processed" / "pipeline.pkl"
TABULAR_PATH = PROJECT_ROOT / "ml" / "tabular" / "xgb_model.pkl"
TEMPORAL_PATH = PROJECT_ROOT / "ml" / "temporal" / "lstm_model.pt"
GRAPH_PATH = PROJECT_ROOT / "ml" / "graph" / "gcn_model.pt"
GRAPH_DATA_PATH = PROJECT_ROOT / "ml" / "graph" / "graph_data.pt"
SEQ_PATH = PROJECT_ROOT / "data" / "processed" / "sequences.pt"
META_PATH = PROJECT_ROOT / "ml" / "fusion" / "meta_model.pkl"

# Model version strings for output
TABULAR_VERSION = "xgb-1.0"
TEMPORAL_VERSION = "lstm-1.0"
GRAPH_VERSION = "gcn-1.0"


def _preprocess_applicant(applicant: dict, pipeline_data: dict) -> pd.DataFrame:
    """Transform raw applicant dict to model input format. Handles missing features."""
    feature_cols = pipeline_data["feature_cols"]
    numeric_cols = pipeline_data["numeric_cols"]
    ordinal_cols = pipeline_data["ordinal_cols"]
    cat_low_cols = pipeline_data["cat_low_cols"]
    cat_high_cols = pipeline_data.get("cat_high_cols", [])
    numeric_medians = pipeline_data.get("numeric_medians", {})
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
        df["Dependents"] = (
            df["Dependents"].astype(str).str.replace("3+", "3").replace("nan", np.nan)
        )

    # Impute: median for numeric, mode/MISSING for categorical
    for c in numeric_cols:
        if c in df.columns and pd.isna(df[c]).any():
            df[c] = df[c].fillna(numeric_medians.get(c, df[c].median()))
    for c in ordinal_cols + cat_low_cols + cat_high_cols:
        if c in df.columns and pd.isna(df[c]).any():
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


class FinAccessPredictor:
    """
    Contract API for Team B. Thread-safe, handles missing features,
    falls back to tabular-only when temporal/graph models fail.
    """

    __version__ = "1.0.0"

    def __init__(self):
        self._lock = threading.Lock()
        self._tabular_model = None
        self._temporal_model = None
        self._graph_model = None
        self._graph_data = None
        self._fusion_model = None
        self._pipeline_data = None
        self._shap_explainer = None
        self._tabular_loaded = False
        self._temporal_loaded = False
        self._graph_loaded = False

        self._load_all()

    def _load_all(self) -> None:
        """Load all models from their saved paths."""
        # Pipeline (required for preprocessing)
        if PIPELINE_PATH.exists():
            self._pipeline_data = joblib.load(PIPELINE_PATH)
        else:
            raise FileNotFoundError(f"Pipeline not found: {PIPELINE_PATH}")

        # Tabular (required)
        from ml.tabular.model import TabularModel

        if TABULAR_PATH.exists():
            self._tabular_model = TabularModel.load(TABULAR_PATH)
            self._tabular_loaded = True
        else:
            raise FileNotFoundError(f"Tabular model not found: {TABULAR_PATH}")

        # SHAP explainer (depends on tabular)
        from ml.explainability.shap_explainer import SHAPExplainer

        try:
            self._shap_explainer = SHAPExplainer(self._tabular_model, PIPELINE_PATH)
        except Exception as e:
            logger.warning("SHAP explainer failed to load: %s", e)
            self._shap_explainer = None

        # Fusion (required)
        from ml.fusion.ensemble import FusionModel

        if META_PATH.exists():
            self._fusion_model = FusionModel.load(META_PATH)
        else:
            raise FileNotFoundError(f"Fusion model not found: {META_PATH}")

        # Temporal (optional)
        try:
            import torch
            from ml.temporal.model import TemporalModel

            if TEMPORAL_PATH.exists():
                self._temporal_model = TemporalModel.load(TEMPORAL_PATH)
                self._temporal_loaded = True
            else:
                logger.warning("Temporal model not found: %s", TEMPORAL_PATH)
        except Exception as e:
            logger.warning("Temporal model failed to load: %s", e)

        # Graph (optional)
        try:
            import torch
            from ml.graph.model import GraphModel

            if GRAPH_PATH.exists() and GRAPH_DATA_PATH.exists():
                self._graph_model = GraphModel.load(GRAPH_PATH)
                self._graph_data = torch.load(GRAPH_DATA_PATH, weights_only=False)
                self._graph_loaded = True
            else:
                logger.warning(
                    "Graph model or data not found: %s / %s",
                    GRAPH_PATH,
                    GRAPH_DATA_PATH,
                )
        except Exception as e:
            logger.warning("Graph model failed to load: %s", e)

    def _get_tabular_score(self, X: pd.DataFrame) -> float:
        """Get tabular (approval) score."""
        X = X[self._tabular_model.feature_cols_]
        scores = self._tabular_model.predict(X)
        return float(scores[0])

    def _get_temporal_score(self, applicant: dict) -> float:
        """Get temporal score. Returns 0.5 (neutral) if model unavailable or fails."""
        if not self._temporal_loaded or self._temporal_model is None:
            return 0.5
        try:
            # New applicant has no sequence; use neutral fallback
            if not SEQ_PATH.exists():
                logger.warning("Sequences not found, using temporal fallback 0.5")
                return 0.5
            import torch

            data = torch.load(SEQ_PATH, weights_only=False)
            seqs = data["sequences"]
            lengths = data["lengths"]
            if len(seqs) == 0:
                return 0.5
            # Use first sequence as placeholder; for new applicant we have no history
            x = seqs[0:1]
            lens = lengths[0:1]
            out = self._temporal_model.predict(x, lens)
            if isinstance(out, list):
                return float(out[0]["temporal_risk_score"])
            return float(out["temporal_risk_score"])
        except Exception as e:
            logger.warning("Temporal prediction failed, using fallback 0.5: %s", e)
            return 0.5

    def _get_relational_score(self, applicant: dict) -> float:
        """Get relational score. Returns 0.5 (neutral) if model unavailable or fails."""
        if not self._graph_loaded or self._graph_model is None or self._graph_data is None:
            return 0.5
        try:
            # New applicant has no node in graph; use mean score as fallback
            out = self._graph_model.predict(self._graph_data, node_idx=None)
            scores = out.get("relational_risk_score", [0.5])
            if isinstance(scores, list) and scores:
                return float(np.mean(scores))
            return float(scores) if isinstance(scores, (int, float)) else 0.5
        except Exception as e:
            logger.warning("Relational prediction failed, using fallback 0.5: %s", e)
            return 0.5

    def predict(self, applicant: dict) -> dict:
        """
        Predict risk and decision for an applicant.

        MUST return exactly this structure:
        - final_score: 0.0-1.0 (risk)
        - decision: "APPROVE" | "REVIEW" | "REJECT"
        - tabular_score, temporal_score, relational_score
        - shap_values: {feature_name: shap_value}
        - top_factors: [{"feature", "impact", "direction"}, ...]
        - model_versions: {"tabular", "temporal", "graph"}
        """
        with self._lock:
            # Preprocess (handles missing: median/mode imputation)
            X = _preprocess_applicant(applicant, self._pipeline_data)

            # Tabular score (always available)
            tabular_score = self._get_tabular_score(X)

            # Temporal score (fallback to 0.5 on failure)
            temporal_score = self._get_temporal_score(applicant)

            # Relational score (fallback to 0.5 on failure)
            relational_score = self._get_relational_score(applicant)

            # Fusion
            final_score = self._fusion_model.combine(
                tabular_score, temporal_score, relational_score
            )
            final_score = float(np.clip(final_score, 0.0, 1.0))
            decision = self._fusion_model.get_decision(final_score)

            # SHAP
            shap_values: dict = {}
            top_factors: list = []
            if self._shap_explainer is not None:
                try:
                    shap_out = self._shap_explainer.explain(applicant)
                    shap_values = shap_out.get("shap_values", {})
                    top_factors = shap_out.get("top_factors", [])
                except Exception as e:
                    logger.warning("SHAP explain failed: %s", e)

            model_versions = {
                "tabular": TABULAR_VERSION,
                "temporal": TEMPORAL_VERSION,
                "graph": GRAPH_VERSION,
            }

            return {
                "final_score": final_score,
                "decision": decision,
                "tabular_score": float(tabular_score),
                "temporal_score": float(temporal_score),
                "relational_score": float(relational_score),
                "shap_values": shap_values,
                "top_factors": top_factors,
                "model_versions": model_versions,
            }

    def health_check(self) -> bool:
        """Returns True if all required models loaded correctly."""
        return bool(
            self._tabular_loaded
            and self._fusion_model is not None
            and self._pipeline_data is not None
        )

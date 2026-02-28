"""
FinAccessPredictorMock — Same interface as FinAccessPredictor, random outputs.

For Team B to use before Day 5 when models are not yet available.
"""

from __future__ import annotations

import random

__version__ = "1.0.0"


class FinAccessPredictorMock:
    """
    Mock predictor with identical interface to FinAccessPredictor.
    Returns random outputs for testing /integration before Day 5.
    """

    __version__ = "1.0.0"

    def __init__(self, seed: int | None = None) -> None:
        if seed is not None:
            random.seed(seed)

    def predict(self, applicant: dict) -> dict:
        """
        Return random prediction with same structure as FinAccessPredictor.predict().
        """
        final_score = round(random.uniform(0.0, 1.0), 6)
        if final_score < 0.35:
            decision = "APPROVE"
        elif final_score < 0.65:
            decision = "REVIEW"
        else:
            decision = "REJECT"

        tabular_score = round(random.uniform(0.0, 1.0), 6)
        temporal_score = round(random.uniform(0.0, 1.0), 6)
        relational_score = round(random.uniform(0.0, 1.0), 6)

        # Random SHAP-like features from applicant keys or dummy names
        feature_names = list(applicant.keys())[:8] if applicant else ["LoanAmount", "ApplicantIncome", "Credit_History"]
        shap_values: dict[str, float] = {
            k: round(random.uniform(-0.2, 0.2), 6) for k in feature_names
        }

        top_factors = [
            {
                "feature": k,
                "impact": round(v, 6),
                "direction": "positive" if v > 0 else "negative",
            }
            for k, v in sorted(
                shap_values.items(), key=lambda x: abs(x[1]), reverse=True
            )[:5]
        ]

        model_versions = {
            "tabular": "xgb-1.0",
            "temporal": "lstm-1.0",
            "graph": "gcn-1.0",
        }

        return {
            "final_score": final_score,
            "decision": decision,
            "tabular_score": tabular_score,
            "temporal_score": temporal_score,
            "relational_score": relational_score,
            "shap_values": shap_values,
            "top_factors": top_factors,
            "model_versions": model_versions,
        }

    def health_check(self) -> bool:
        """Always returns True — mock has no dependencies."""
        return True

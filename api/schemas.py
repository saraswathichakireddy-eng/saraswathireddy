from typing import Dict, Any, Optional
from datetime import datetime
from uuid import UUID
from pydantic import BaseModel, Field

class UserCreate(BaseModel):
    email: str
    password: str
    role: str = "applicant"

class UserLogin(BaseModel):
    email: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class UserResponse(BaseModel):
    id: UUID
    email: str
    role: str
    created_at: datetime
    
    class Config:
        from_attributes = True

class ApplicantInput(BaseModel):
    # Features dict with at least 10 loan-related fields
    features: Dict[str, Any] = Field(
        ...,
        description="Dictionary of features for the loan applicant",
        json_schema_extra={
            "example": {
                "age": 35,
                "income": 85000,
                "loan_amount": 250000,
                "loan_term": 360,
                "credit_score": 720,
                "employment_years": 8,
                "existing_loans": 2,
                "monthly_expenses": 3500,
                "property_value": 300000,
                "education_level": 16
            }
        }
    )

class PredictionResponse(BaseModel):
    id: UUID
    applicant_id: UUID
    final_score: float
    decision: str
    tabular_score: Optional[float] = None
    temporal_score: Optional[float] = None
    relational_score: Optional[float] = None
    shap_json: Optional[Dict[str, Any]] = None
    top_factors_json: Optional[Dict[str, Any]] = None
    model_versions: Optional[Dict[str, Any]] = None
    processing_time_ms: Optional[float] = None
    created_at: datetime
    shap_values: Optional[Dict[str, Any]] = None # Explicitly requested dict alias for shap_json

    class Config:
        from_attributes = True

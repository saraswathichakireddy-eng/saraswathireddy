import uuid
from datetime import datetime
from sqlalchemy import Column, String, Float, DateTime, ForeignKey, Text, JSON
from sqlalchemy.orm import relationship
from sqlalchemy.dialects.postgresql import UUID

from db.database import Base

class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(50), default="applicant")  # 'applicant' or 'admin'
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    # Relationships
    applicants = relationship("Applicant", back_populates="user", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<User(email='{self.email}', role='{self.role}')>"

class Applicant(Base):
    __tablename__ = "applicants"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), index=True, nullable=True)
    features_json = Column(JSON, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    # Relationships
    user = relationship("User", back_populates="applicants")
    predictions = relationship("Prediction", back_populates="applicant", cascade="all, delete-orphan")

    def __repr__(self):
        return f"<Applicant(id='{self.id}', user_id='{self.user_id}')>"

class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    applicant_id = Column(UUID(as_uuid=True), ForeignKey("applicants.id"), index=True, nullable=False)
    
    final_score = Column(Float, nullable=False)
    decision = Column(String(50), nullable=False)
    
    tabular_score = Column(Float, nullable=True)
    temporal_score = Column(Float, nullable=True)
    relational_score = Column(Float, nullable=True)
    
    shap_json = Column(JSON, nullable=True)
    top_factors_json = Column(JSON, nullable=True)
    model_versions = Column(JSON, nullable=True)
    
    processing_time_ms = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    # Relationships
    applicant = relationship("Applicant", back_populates="predictions")

    def __repr__(self):
        return f"<Prediction(decision='{self.decision}', final_score={self.final_score})>"

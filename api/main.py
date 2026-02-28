from typing import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging

from fastapi import FastAPI, APIRouter
from fastapi.middleware.cors import CORSMiddleware

from db.database import init_db
from ml.predictor_mock import PredictorMock

logger = logging.getLogger("uvicorn.error")

# Global dict to hold loaded models
models = {}

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    logger.info("Initializing DB tables...")
    await init_db()
    
    logger.info("Loading predictor model...")
    models["predictor"] = PredictorMock()
    
    logger.info("Application started successfully.")
    yield
    
    logger.info("Shutting down application...")
    models.clear()

app = FastAPI(title="Loan Risk Assessment API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Placeholder routers to include
from api.routes.auth import router as auth_router
predict_router = APIRouter(prefix="/predict", tags=["Predict"])
admin_router = APIRouter(prefix="/admin", tags=["Admin"])

app.include_router(auth_router, prefix="/auth")
app.include_router(predict_router)
app.include_router(admin_router)

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "models_loaded": "predictor" in models and models["predictor"] is not None
    }

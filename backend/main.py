"""
SentinelX Neural Engine API - Server Entry Point
Modular FastAPI service for real-time deepfake detection, forensic analysis, and JWT authentication.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.db.mongodb import close_db, init_db
from backend.ml.detector import detector
from backend.routes.auth import router as auth_router
from backend.routes.forensics import router as forensics_router
from backend.routes.predict import router as predict_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application startup and shutdown events."""
    print("[SentinelX Server] Initializing database and services...")
    init_db()
    yield
    print("[SentinelX Server] Shutting down database connections...")
    close_db()


app = FastAPI(
    title="SentinelX Deepfake Detection Suite API",
    description="High-precision Xception-based deepfake detection & forensics engine",
    version="4.5.0",
    lifespan=lifespan,
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Attach Modular Sub-Routers
app.include_router(auth_router)
app.include_router(predict_router)
app.include_router(forensics_router)


@app.get("/")
def health_check():
    """Health check and engine status."""
    return {
        "status": "online",
        "service": "SentinelX Neural Engine",
        "version": "4.5.0",
        "model": detector.model_name,
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)

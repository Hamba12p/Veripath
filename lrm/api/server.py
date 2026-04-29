"""
LRM FastAPI Server
Endpoints:
  POST /api/v1/events          — report a road anomaly
  GET  /api/v1/events/nearby   — get anomalies near a location
  GET  /api/v1/health          — health check
  POST /api/v1/auth/token      — issue JWT (dev token)
  GET  /docs                   — auto-generated interactive Swagger UI
"""
import hashlib
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from pydantic import BaseModel, Field

from lrm.storage.road_store import RoadAnomalyStore

logger = logging.getLogger(__name__)

JWT_SECRET  = os.getenv("LRM_JWT_SECRET", "dev-secret-change-me")
JWT_ALGO    = "HS256"
JWT_EXPIRY  = int(os.getenv("LRM_JWT_EXPIRY_HOURS", "720"))

store     = RoadAnomalyStore()
scheduler = AsyncIOScheduler()
bearer    = HTTPBearer(auto_error=False)


# ── Lifecycle ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await store.connect()
    scheduler.add_job(store.run_decay_job, "interval", hours=1)
    scheduler.start()
    logger.info("LRM API ready")
    yield
    scheduler.shutdown()
    await store.close()

app = FastAPI(
    title="LRM — Living Road Memory API",
    description="Crowd-sourced road anomaly reporting for EIDS Project 03",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Auth ──────────────────────────────────────────────────────────────────────

class TokenRequest(BaseModel):
    device_id: str
    secret:    str = "eids-dev"   # trivial dev gate

def _issue_token(device_id: str) -> str:
    payload = {
        "sub": device_id,
        "exp": datetime.utcnow() + timedelta(hours=JWT_EXPIRY),
        "iat": datetime.utcnow(),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGO)

def _verify_token(creds: HTTPAuthorizationCredentials = Depends(bearer)) -> str:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing token")
    try:
        payload = jwt.decode(creds.credentials, JWT_SECRET, algorithms=[JWT_ALGO])
        return payload["sub"]
    except JWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid token")

@app.post("/api/v1/auth/token", tags=["Auth"])
async def get_token(req: TokenRequest):
    if req.secret != "eids-dev":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Bad secret")
    token = _issue_token(req.device_id)
    return {"access_token": token, "token_type": "bearer", "expires_hours": JWT_EXPIRY}


# ── Event reporting ────────────────────────────────────────────────────────────

class EventIn(BaseModel):
    latitude:     float = Field(..., ge=-90,  le=90,  example=-0.3136)
    longitude:    float = Field(..., ge=-180, le=180, example=32.5811)
    anomaly_type: str   = Field(..., example="pothole")
    severity:     int   = Field(2,  ge=1, le=5)
    confidence:   float = Field(0.8, ge=0.0, le=1.0)
    z_axis_peak_g:float = Field(0.0, ge=0.0)
    speed_kmh:    float = Field(0.0, ge=0.0)

class EventOut(BaseModel):
    anomaly_id: str
    status:     str
    message:    str


@app.post("/api/v1/events", response_model=EventOut, tags=["Events"])
async def report_event(
    event:     EventIn,
    device_id: str = Depends(_verify_token),
):
    vehicle_hash = hashlib.sha256(device_id.encode()).hexdigest()[:16]
    anomaly_id   = await store.upsert(
        lat          = event.latitude,
        lon          = event.longitude,
        anomaly      = event.dict(),
        vehicle_hash = vehicle_hash,
        speed_kmh    = event.speed_kmh,
    )
    if anomaly_id is None:
        # No DB — return mock success for demo
        anomaly_id = "no-db-demo-id"

    return EventOut(
        anomaly_id = anomaly_id,
        status     = "created",
        message    = f"{event.anomaly_type} logged at ({event.latitude:.4f}, {event.longitude:.4f})",
    )


# ── Nearby query ──────────────────────────────────────────────────────────────

@app.get("/api/v1/events/nearby", tags=["Events"])
async def nearby_events(
    lat:      float = -0.3136,
    lon:      float = 32.5811,
    radius_m: float = 500,
    device_id: str  = Depends(_verify_token),
):
    anomalies = await store.nearby(lat, lon, radius_m)
    return {
        "count":     len(anomalies),
        "radius_m":  radius_m,
        "anomalies": anomalies,
    }


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/api/v1/health", tags=["System"])
async def health():
    return {
        "status": "ok",
        "time":   datetime.utcnow().isoformat(),
        "db":     store._pool is not None,
    }

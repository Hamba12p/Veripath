# EIDS + LRM Suite — Project 03

**Emotional Intelligence Driving System & Living Road Memory**

---

## SCC Architecture Rationale

The system's automorphism group **Aut(X)** is the `StreamPipeline` transform:
every sensor subsystem (camera, audio, accelerometer, GPS) is an orbit of:

```
(source: AsyncGenerator) → (process: Callable) → (emit: Callable)
```

Burnside compression reduces N unique pipeline implementations to ONE `BasePipeline`
base class + N lightweight orbit subclasses. The residual (asymmetric) components —
FusionEngine, FatigueCascade, PostGISStore, AdaptiveResponseMatrix — are handled
separately as they carry unique state or cross-pipeline logic.

**Phase Transition Principle**: a `StateBuffer` sits at the sensing↔inference boundary,
decoupling sensor timing from inference timing.

---

## What Works Right Now (No GPU, No Hardware, No Flutter)

| Component | Status | Notes |
|-----------|--------|-------|
| FaceMesh landmark extraction | ✅ Full | MediaPipe on CPU, 30fps |
| Rule-based emotion classifier | ✅ Full | EAR, brow, mouth geometry |
| Voice stress detector | ✅ Full | Energy + ZCR, no SpeechBrain |
| Fusion engine | ✅ Full | Weighted softmax |
| Adaptive Response Matrix | ✅ Full | Console output |
| Fatigue Cascade (5-level) | ✅ Full | State machine |
| OBD-II bridge | ✅ Simulated | Realistic fake data |
| LRM accelerometer | ✅ Simulated | Keyboard-triggered potholes |
| LRM anomaly detector | ✅ Full | Sliding window + classifier |
| FastAPI LRM server | ✅ Full | All 3 endpoints + PostGIS |
| WebSocket EIDS server | ✅ Full | Flutter-compatible protocol |
| PostGIS schema | ✅ Full | Spatial dedup, decay job |
| SQLite mood log | ✅ Full | Local session storage |
| Docker Compose | ✅ Full | PostGIS + pgAdmin |

---

## Quick Start

```bash
# 1. Environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Database (Docker required)
docker-compose up -d postgres

# 3. Copy env
cp .env.example .env

# 4. Run EIDS demo (webcam + mic)
python scripts/demo_face.py

# 5. Run full EIDS system
python -m eids.main

# 6. Run LRM API server
uvicorn lrm.api.server:app --reload --port 8000
# Docs: http://localhost:8000/docs

# 7. Simulate a drive (LRM pothole reporting)
python scripts/simulate_drive.py

# 8. Test WebSocket (Flutter mock)
python scripts/ws_test_client.py

# 9. Run tests
pytest eids/tests/ lrm/tests/ -v
```

---

## Stack

- Python 3.11+ · MediaPipe · OpenCV · PyAudio · FastAPI · PostGIS · asyncio · SQLite

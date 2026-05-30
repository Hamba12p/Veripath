<div align="center">

# 🚗 EIDS + LRM Suite — Project 03

**Emotional Intelligence Driving System & Living Road Memory**

*The car reads you. The road remembers everything.*

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Flutter](https://img.shields.io/badge/Flutter-3.x-02569B?style=for-the-badge&logo=flutter&logoColor=white)](https://flutter.dev)
[![PostGIS](https://img.shields.io/badge/PostGIS-3.x-336791?style=for-the-badge&logo=postgresql&logoColor=white)](https://postgis.net)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-FaceMesh-FF6F00?style=for-the-badge&logo=google&logoColor=white)](https://mediapipe.dev)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Status](https://img.shields.io/badge/Status-MVP%20Active-brightgreen?style=for-the-badge)]()

</div>

---

## 📖 Overview

**EIDS + LRM** is a dual-system vehicle intelligence platform that addresses a critical gap in modern automotive technology:

- **EIDS (Emotional Intelligence Driving System)** — A real-time, multi-modal AI that continuously monitors the driver's emotional and physiological state through facial micro-expression analysis, voice stress detection, and OBD-II vehicle telemetry — dynamically adjusting vehicle behaviour in response.

- **LRM (Living Road Memory)** — A crowd-sourced, geospatially-indexed road intelligence layer that uses accelerometer data, GPS tagging, and anomaly classification to build a persistent, living memory of road conditions and hazards — available to every driver before they encounter them.

> **Why this matters:** Over 20% of road fatalities are attributed to driver fatigue alone. Modern ADAS systems respond to the road — they are entirely blind to the driver's internal state. EIDS changes that. LRM turns every vehicle into a road-condition sensor, building collective intelligence that benefits every driver.

---

## ✅ Current Build Status

> Fully functional on CPU — no GPU, no physical vehicle hardware, no Flutter required for core demo.

| Component | Status | Notes |
|---|---|---|
| FaceMesh landmark extraction | ✅ Working | MediaPipe on CPU, 30fps |
| Rule-based emotion classifier | ✅ Working | EAR, brow, mouth geometry |
| Voice stress detector | ✅ Working | Energy + ZCR analysis |
| Fusion engine | ✅ Working | Weighted softmax |
| Adaptive Response Matrix | ✅ Working | Console + WebSocket output |
| Fatigue Cascade (5-level) | ✅ Working | Full state machine |
| OBD-II bridge | ✅ Simulated | Realistic vehicle data simulation |
| LRM accelerometer | ✅ Simulated | Keyboard-triggered pothole events |
| LRM anomaly detector | ✅ Working | Sliding window + classifier |
| FastAPI LRM server | ✅ Working | All 3 endpoints + PostGIS |
| WebSocket EIDS server | ✅ Working | Flutter-compatible protocol |
| PostGIS schema | ✅ Working | Spatial dedup + decay job |
| SQLite mood log | ✅ Working | Local session storage |
| Docker Compose | ✅ Working | PostGIS + pgAdmin |

---

## 🏗️ Architecture

The EIDS + LRM suite follows a **layered, edge-first architecture**. All safety-critical inference runs locally on-device. The cloud layer exists solely for LRM crowd aggregation — and receives only anonymised GPS-tagged events, never driver identity or biometric data.

```
┌─────────────────────────────────────────────────────────────────────┐
│                          ACCESS LAYER                               │
│  [Webcam / CSI Camera]  [Microphone]  [OBD-II USB]  [Accelerometer]│
└─────────────┬───────────────┬──────────────┬──────────────┬─────────┘
              ▼               ▼              ▼              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         EIDS ML CORE                                │
│                                                                     │
│  [OpenCV Frame Capture @ 30fps]                                     │
│          │                                                          │
│          ▼                                                          │
│  [MediaPipe FaceMesh → 468 Landmarks]                               │
│          │                                                          │
│          ▼                                                          │
│  [3-second Rolling Window Buffer]                                   │
│          │                      [PyAudio 16kHz Stream]              │
│          ▼                              │                           │
│  [CNN+LSTM Emotion Classifier]          ▼                           │
│          │               [SpeechBrain VAD → ECAPA-TDNN]             │
│          └──────────────────────┬───────────────────────┘           │
│                                 ▼                                   │
│                    [Weighted Fusion Engine]                         │
│                         (face + voice)                              │
│                                 │                                   │
│           ┌─────────────────────┼─────────────────────┐             │
│           ▼                     ▼                     ▼             │
│  [Fatigue Cascade]   [Adaptive Response Matrix]  [Mood Drive Log]  │
│  (5-level FSM)        (Tier 1 / 2 / 3)          (SQLite local)     │
│           │                     │                                   │
│           ▼                     ▼                                   │
│  [Flutter WebSocket Push]  [Vehicle CAN Bus / OBD-II Commands]     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                         LRM CORE                                    │
│                                                                     │
│  [Accelerometer @ 100Hz] ──► [Sliding Window Anomaly Detector]      │
│                                        │                            │
│                          ┌─────────────┴──────────────┐             │
│                          │ Spike > 2.5g?               │            │
│                          ▼                             ▼            │
│               [Road Event Classifier]        [Continue monitoring]  │
│           (pothole / bump / railway / debris)                       │
│                          │                                          │
│                          ▼                                          │
│               [GPS Tag + Confidence Score]                          │
│                          │                                          │
│               [Anonymisation Layer]  ←── SHA-256 device hash        │
│                          │                                          │
│              ┌───────────┴───────────┐                              │
│              ▼                       ▼                              │
│   [Local PostGIS DB]      [FastAPI LRM Server]                      │
│   (immediate access)      (crowd aggregation)                       │
│              │                       │                              │
│              ▼                       ▼                              │
│   [Flutter Map View]      [Decay + Dedup Job]                       │
│   (hazard warnings)       (runs every 6 hours)                      │
└─────────────────────────────────────────────────────────────────────┘
```

### SCC Architecture Rationale

The system's automorphism group **Aut(X)** is the `StreamPipeline` transform — every sensor subsystem (camera, audio, accelerometer, GPS) is an orbit of:

```
(source: AsyncGenerator) → (process: Callable) → (emit: Callable)
```

**Burnside compression** reduces N unique pipeline implementations to ONE `BasePipeline` base class + N lightweight orbit subclasses. Residual asymmetric components — `FusionEngine`, `FatigueCascade`, `PostGISStore`, `AdaptiveResponseMatrix` — are handled separately as they carry unique state or cross-pipeline logic.

A `StateBuffer` sits at the sensing↔inference boundary, decoupling sensor timing from inference timing.

---

## 🧠 EIDS — Feature Deep Dive

### Micro-Expression Engine
- **468 facial landmarks** extracted at 30fps via MediaPipe FaceMesh
- Custom **CNN+LSTM hybrid** — CNN extracts spatial features per frame; LSTM captures temporal emotion dynamics across a 3-second rolling window
- Classifies **8 emotional states**: calm, focused, stressed, angry, fatigued, distracted, fearful, neutral
- Outputs: emotion class + confidence score (0.0–1.0) + arousal/valence coordinates
- **Edge case handling**: glasses detection via IR reflection fallback; head-turned >30° holds last known state for up to 5 seconds

### Voice Stress Analyzer
- Continuous microphone analysis on **2-second audio chunks** at 16kHz
- Features: **MFCCs (40 coefficients)**, pitch (F0) via CREPE, speaking rate, jitter/shimmer
- Passenger speech distinguished via camera-based **lip movement synchronisation check**
- VAD filter suppresses radio and navigation audio

### Adaptive Response Matrix

| Emotional State | Tier 1 (Ambient) | Tier 2–3 (Active / Intervention) |
|---|---|---|
| **Stressed** | Warm amber lighting; +15% music volume | Calm Route suggestion; reduced max acceleration |
| **Angry** | Drop music tempo; switch to instrumental | 70% acceleration limiter; haptic steering pulse |
| **Fatigued** | Increased ventilation; raise volume | Seat vibration alert; lane-keep pre-activate; rest stop route |
| **Distracted** | Mute non-emergency audio; HUD illumination | Gentle brake pre-charge; reduce following distance tolerance |
| **Fearful** | Increase following distance buffer | Hazard lights if sustained; alert emergency contact |
| **Calm / Focused** | No adjustment; log baseline | Sport mode available on request |

### Fatigue Cascade — 5-Level Escalation

```
Level 1 (>0.40): Ventilation + energizing playlist
Level 2 (>0.60, 60s): Seat pulse + audio notification
Level 3 (>0.75, 120s): Lane-keep assist + rest stop route pushed to app
Level 4 (microsleep >500ms): Emergency audio alert + brake pre-charge + hazards
Level 5 (no response to L4 within 3s): Gradual deceleration → safe stop → SOS
```

---

## 🗺️ LRM — Feature Deep Dive

### Road Scar Memory (Anomaly Detection)
- **100Hz accelerometer sampling** with adaptive threshold baseline per vehicle/tyre type
- Classifies 4 road event types:
  - `pothole` — sharp Z-axis spike >2.5g
  - `speed_bump` — gradual rise/fall signature
  - `railway_crossing` — double-spike signature
  - `road_debris` — asymmetric single-wheel event
- GPS-tagged with ±3m accuracy; **10m spatial deduplication** via PostGIS
- Approaching drivers warned **50m before** tagged anomaly

### Crowd Hazard Feed
- Hazard confirmed after **3+ independent observations** within 48 hours
- **Decay function**: confidence reduces 20% per 24 hours without reconfirmation
- Priority ranking: `severity × observation_count / age_hours`

### Mood Drive Log (On-Device Only)
- Weekly emotional driving analytics — **never transmitted**, stored locally only
- Metrics: avg stress per route segment, emotional variability index, fatigue onset time, calm-drive %
- Plain-English insights generated from session aggregates

---

## 🗄️ Data Models

<details>
<summary><strong>EIDS Schema (PostgreSQL)</strong></summary>

```sql
CREATE TABLE emotion_sessions (
  id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_start    TIMESTAMPTZ NOT NULL,
  session_end      TIMESTAMPTZ,
  vehicle_id       VARCHAR(64) NOT NULL,
  total_frames     INTEGER DEFAULT 0,
  created_at       TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE emotion_events (
  id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id       UUID REFERENCES emotion_sessions(id) ON DELETE CASCADE,
  timestamp        TIMESTAMPTZ NOT NULL,
  emotion_class    VARCHAR(20) NOT NULL,
  confidence       FLOAT NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
  arousal          FLOAT,
  valence          FLOAT,
  face_visible     BOOLEAN DEFAULT TRUE,
  voice_active     BOOLEAN DEFAULT FALSE,
  vehicle_speed_kmh FLOAT,
  response_tier    SMALLINT CHECK (response_tier BETWEEN 0 AND 5),
  response_actions JSONB,
  source_weights   JSONB  -- e.g. {"face": 0.7, "voice": 0.3}
);
```
</details>

<details>
<summary><strong>LRM Schema (PostGIS)</strong></summary>

```sql
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE road_anomalies (
  id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  location         GEOGRAPHY(POINT, 4326) NOT NULL,
  anomaly_type     VARCHAR(30) NOT NULL,
  severity         SMALLINT DEFAULT 2 CHECK (severity BETWEEN 1 AND 5),
  observation_count INTEGER DEFAULT 1,
  confidence       FLOAT NOT NULL DEFAULT 0.5,
  first_seen       TIMESTAMPTZ DEFAULT NOW(),
  last_confirmed   TIMESTAMPTZ DEFAULT NOW(),
  expires_at       TIMESTAMPTZ,
  road_speed_kmh   FLOAT,
  z_axis_peak_g    FLOAT,
  is_confirmed     BOOLEAN DEFAULT FALSE,
  is_active        BOOLEAN DEFAULT TRUE,
  road_name        VARCHAR(255),
  raw_metadata     JSONB
);

-- Spatial index for fast proximity queries
CREATE INDEX idx_anomaly_location ON road_anomalies USING GIST(location);

-- Nearby anomaly query (example — 200m radius)
-- SELECT * FROM road_anomalies
-- WHERE ST_DWithin(location, ST_MakePoint(lng, lat)::geography, 200)
--   AND is_active = TRUE
-- ORDER BY ST_Distance(location, ST_MakePoint(lng, lat)::geography);
```
</details>

<details>
<summary><strong>Mood Drive Log (SQLite — local only)</strong></summary>

```sql
CREATE TABLE drive_sessions (
  id                   TEXT PRIMARY KEY,
  date                 TEXT NOT NULL,
  start_time           TEXT NOT NULL,
  end_time             TEXT,
  distance_km          REAL,
  avg_stress           REAL,
  avg_fatigue          REAL,
  calm_pct             REAL,
  distraction_events   INTEGER DEFAULT 0,
  fatigue_cascade_level INTEGER DEFAULT 0,
  route_summary        TEXT,
  notes                TEXT
);
```
</details>

---

## 🌐 API Reference

### LRM FastAPI Endpoints

**Base URL:** `http://localhost:8000` | **Docs:** `http://localhost:8000/docs`

#### `POST /api/v1/events` — Report Road Anomaly
```json
{
  "vehicle_hash": "sha256_of_device_id",
  "latitude": -0.3136,
  "longitude": 32.5811,
  "anomaly_type": "pothole",
  "confidence": 0.87,
  "severity": 3,
  "z_axis_peak_g": 3.2,
  "road_speed_kmh": 45.0,
  "timestamp": "2026-04-07T14:23:11Z"
}
```

#### `GET /api/v1/events/nearby` — Fetch Nearby Anomalies
```
GET /api/v1/events/nearby?lat=-0.3136&lng=32.5811&radius=500&types=pothole,flooding
```

#### `GET /api/v1/hazards/geojson` — Mapbox GeoJSON Feed
```
GET /api/v1/hazards/geojson?bbox=32.5,-0.4,32.7,-0.2
```
Returns a `FeatureCollection` for direct Mapbox GL layer consumption.

### EIDS WebSocket Interface

**Endpoint:** `ws://localhost:8765`

```json
// EIDS → Flutter: state update (every 1 second)
{
  "type": "state_update",
  "timestamp": "2026-04-07T14:23:11Z",
  "emotion": { "class": "stressed", "confidence": 0.78, "arousal": 0.7, "valence": -0.4 },
  "response_tier": 1,
  "active_responses": ["dim_lights", "increase_ventilation"],
  "fatigue_level": 0,
  "face_visible": true
}

// EIDS → Flutter: fatigue alert
{
  "type": "fatigue_alert",
  "level": 3,
  "message": "Fatigue detected. Rest recommended within 20 minutes.",
  "rest_stop_lat": -0.3200,
  "rest_stop_lng": 32.5900,
  "rest_stop_name": "Bugolobi Service Station"
}

// Flutter → EIDS: driver acknowledgement
{
  "type": "acknowledge",
  "alert_id": "uuid",
  "action": "taking_break"
}
```

---

## ⚡ Quick Start

```bash
# 1. Clone and set up environment
git clone https://github.com/your-username/eids-lrm-suite.git
cd eids-lrm-suite
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Start the database
docker-compose up -d postgres

# 3. Configure environment
cp .env.example .env
# Edit .env with your values

# 4. Run EIDS face demo (webcam + mic)
python scripts/demo_face.py

# 5. Run full EIDS system
python -m eids.main

# 6. Run LRM API server
uvicorn lrm.api.server:app --reload --port 8000
# Interactive docs: http://localhost:8000/docs

# 7. Simulate a drive (pothole reporting)
python scripts/simulate_drive.py

# 8. Test WebSocket (Flutter mock client)
python scripts/ws_test_client.py

# 9. Run test suite
pytest eids/tests/ lrm/tests/ -v
```

---

## 📁 Project Structure

```
eids_lrm/
├── README.md
├── docker-compose.yml
├── .env.example
│
├── eids/                          # Emotional Intelligence Driving System
│   ├── main.py                    # Entry point: starts all pipelines
│   ├── config.py                  # Constants, thresholds, model paths
│   ├── camera/
│   │   ├── capture.py             # OpenCV frame capture thread
│   │   ├── face_mesh.py           # MediaPipe FaceMesh landmark extractor
│   │   └── face_features.py       # Euclidean landmark distance feature builder
│   ├── audio/
│   │   ├── capture.py             # PyAudio microphone stream
│   │   ├── vad.py                 # Voice activity detection filter
│   │   └── stress_detector.py     # ECAPA-TDNN voice stress pipeline
│   ├── models/
│   │   ├── emotion_classifier.py  # CNN+LSTM emotion model
│   │   ├── fusion_engine.py       # Weighted softmax fusion (face + voice)
│   │   └── weights/               # Pre-trained model weights (gitignored)
│   ├── response/
│   │   ├── matrix.py              # Adaptive Response Matrix rule engine
│   │   ├── vehicle_bridge.py      # OBD-II command sender
│   │   ├── flutter_notifier.py    # FCM push notifications
│   │   └── fatigue_cascade.py     # 5-level fatigue escalation FSM
│   ├── storage/
│   │   ├── session_store.py       # SQLite emotion session writer
│   │   └── mood_log.py            # Weekly summary computation
│   └── tests/
│
├── lrm/                           # Living Road Memory
│   ├── main.py
│   ├── sensors/
│   │   ├── accelerometer.py       # Accelerometer stream reader
│   │   ├── gps_tracker.py         # GPS coordinate poller
│   │   └── anomaly_detector.py    # Sliding window anomaly pipeline
│   ├── classifier/
│   │   └── road_event_classifier.py
│   ├── storage/
│   │   ├── postgis_store.py       # Geospatial PostGIS writer
│   │   └── anonymizer.py          # SHA-256 device ID hashing
│   ├── api/
│   │   ├── server.py              # FastAPI app
│   │   ├── routers/
│   │   │   ├── events.py          # POST /events, GET /events/nearby
│   │   │   ├── hazards.py         # GET /hazards/geojson
│   │   │   └── health.py
│   │   ├── schemas.py             # Pydantic models
│   │   └── decay_job.py           # APScheduler confidence decay cron
│   └── tests/
│
├── flutter_app/                   # Driver Companion App
│   └── lib/
│       ├── services/
│       │   ├── eids_websocket.dart
│       │   └── lrm_api.dart
│       └── screens/
│           ├── dashboard.dart
│           ├── map_view.dart
│           └── mood_log.dart
│
├── training/                      # ML Model Training Pipeline
│   ├── emotion_model/             # AffectNet + RAF-DB training
│   └── road_classifier/
│
├── infrastructure/
│   ├── Dockerfile.eids
│   ├── Dockerfile.lrm
│   ├── nginx.conf
│   └── postgres/init.sql
│
└── scripts/
    ├── demo_face.py
    ├── simulate_drive.py
    └── ws_test_client.py
```

---

## 🛠️ Tech Stack

| Layer | Technology | Why |
|---|---|---|
| **ML / Vision** | MediaPipe FaceMesh | 468-point landmark model at 30fps on CPU — no GPU required |
| **Emotion Model** | TensorFlow 2.x (CNN+LSTM) | Keras rapid iteration; TFLite path for edge deployment |
| **Voice Stress** | SpeechBrain ECAPA-TDNN | State-of-the-art speaker/emotion representation pre-trained encoder |
| **Camera** | OpenCV | Industry standard; supports USB and CSI interfaces |
| **Audio** | PyAudio | Cross-platform 16kHz mono stream required by SpeechBrain |
| **Vehicle Data** | python-OBD (ELM327) | Mature library; covers speed, RPM, throttle from any OBD-II port |
| **API Backend** | FastAPI | Async by default; auto-generates OpenAPI docs |
| **Geospatial DB** | PostgreSQL 15 + PostGIS | Gold standard for geospatial queries; native GEOGRAPHY type |
| **Real-time** | WebSocket (asyncio) | Low-latency EIDS → Flutter state streaming |
| **Mobile App** | Flutter + Dart | Single codebase Android + iOS; FCM built-in |
| **Map Layer** | Mapbox GL | Custom GeoJSON layers; offline map support |
| **Scheduling** | APScheduler | Lightweight decay cron; no Redis dependency for MVP |
| **Containers** | Docker + Compose | Reproducible PostGIS + API + EIDS isolation |
| **Local Storage** | SQLite + Hive | Zero-server mood logs (SQLite) + Flutter persistence (Hive) |
| **Production Edge** | NVIDIA Jetson Orin | TensorRT-optimised inference for in-vehicle deployment |
| **Production CAN** | C++ layer | Deterministic <1ms response for CAN bus vehicle commands |

---

## 🔒 Security & Privacy

### Biometric Data Protection
- Raw video frames are **never stored, transmitted, or cached** — landmark computation and inference are fully in-process
- Emotion event logs encrypted at rest with **AES-256 / SQLCipher**; key derived from device secure enclave
- Voice audio: 2-second buffers processed in memory and **immediately discarded**
- Driver can **securely purge all EIDS data** at any time (VACUUM + overwrite)

### LRM Anonymisation
- Vehicle identity is **never transmitted**; device ID is SHA-256 hashed before any data leaves the device
- GPS coordinates **rounded to 5 decimal places** (~1m precision) to prevent precise route tracking
- The LRM server has no mechanism to correlate reports across vehicles

### API Security
- All endpoints require **device-scoped JWT** (bound to anonymised vehicle hash)
- **Rate limiting**: 100 event reports per device per hour
- All traffic over HTTPS / TLS 1.3

### Emergency Autonomy Bridge Safeguards
- Tier 5 autonomous deceleration requires: Tier 4 alert → no driver response for 3 seconds
- CAN bus commands restricted to a pre-approved whitelist: deceleration, hazard lights, lane assist enable
- **Engine cut-off and full brake commands are explicitly prohibited**

---

## 🗺️ Roadmap

- [x] MediaPipe FaceMesh + rule-based emotion classifier
- [x] Voice stress detector (energy + ZCR)
- [x] Fusion engine + Adaptive Response Matrix
- [x] Fatigue Cascade (5-level FSM)
- [x] FastAPI LRM server + PostGIS schema
- [x] WebSocket EIDS server (Flutter-compatible)
- [x] OBD-II + accelerometer simulation
- [ ] CNN+LSTM emotion model (AffectNet / RAF-DB training)
- [ ] SpeechBrain ECAPA-TDNN full integration
- [ ] Flutter companion app (Dashboard + LRM Map + Mood Log)
- [ ] Mapbox GeoJSON hazard layer
- [ ] FCM push notification pipeline
- [ ] NVIDIA Jetson edge deployment
- [ ] C++ CAN bus integration layer
- [ ] Public LRM crowd aggregation server

---

## 🧪 Running Tests

```bash
# Full test suite
pytest eids/tests/ lrm/tests/ -v

# EIDS tests only
pytest eids/tests/ -v

# LRM tests only
pytest lrm/tests/ -v

# With coverage
pytest eids/tests/ lrm/tests/ --cov=eids --cov=lrm --cov-report=html
```

---

## ⚙️ Environment Configuration

```env
# Database
DATABASE_URL=postgresql://eids_user:password@localhost:5432/eids_lrm

# LRM API
LRM_API_HOST=0.0.0.0
LRM_API_PORT=8000
LRM_JWT_SECRET=your-256-bit-secret
LRM_JWT_EXPIRY_HOURS=720

# EIDS WebSocket
EIDS_WS_PORT=8765
EIDS_CAMERA_INDEX=0
EIDS_AUDIO_DEVICE_INDEX=0

# OBD-II
OBD_PORT=/dev/ttyUSB0
OBD_BAUD=9600

# Mapbox
MAPBOX_ACCESS_TOKEN=pk.eyJ1...

# Firebase
FCM_SERVER_KEY=AAAA...

# Model Paths
EMOTION_MODEL_PATH=eids/models/weights/emotion_cnn_lstm.h5
VOICE_MODEL_PATH=eids/models/weights/voice_stress.pt

# LRM Tuning
POTHOLE_THRESHOLD_G=2.5
DEDUP_RADIUS_M=10
HAZARD_EXPIRY_HOURS=168
OBSERVATION_CONFIRM_COUNT=3
```

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

**EIDS + LRM Suite** — Project 03 | Solo Developer | April 2026

*Built with Python · MediaPipe · FastAPI · PostGIS · Flutter*

</div>
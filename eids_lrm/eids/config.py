"""
EIDS config — all constants, thresholds, model paths.
Load from .env automatically.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ─── Camera ───────────────────────────────────────────────────────────────────
CAMERA_INDEX        = int(os.getenv("EIDS_CAMERA_INDEX", "0"))
CAMERA_WIDTH        = 640
CAMERA_HEIGHT       = 480
CAMERA_FPS          = 30
FACE_WINDOW_SECONDS = 3          # rolling emotion window
FACE_DECAY_ALPHA    = 0.15       # EMA smoothing

# ─── Audio ────────────────────────────────────────────────────────────────────
AUDIO_DEVICE_INDEX  = int(os.getenv("EIDS_AUDIO_DEVICE_INDEX", "0"))
AUDIO_SAMPLE_RATE   = int(os.getenv("EIDS_AUDIO_SAMPLE_RATE", "16000"))
AUDIO_CHUNK_SIZE    = 1024
AUDIO_WINDOW_SEC    = 2.0        # analysis window

# ─── Landmark indices (MediaPipe FaceMesh 468-point model) ────────────────────
# Eye landmarks
LEFT_EYE_TOP        = 159
LEFT_EYE_BOTTOM     = 145
LEFT_EYE_LEFT       = 33
LEFT_EYE_RIGHT      = 133
RIGHT_EYE_TOP       = 386
RIGHT_EYE_BOTTOM    = 374
RIGHT_EYE_LEFT      = 362
RIGHT_EYE_RIGHT     = 263

# Brow landmarks
LEFT_BROW_INNER     = 107
LEFT_BROW_OUTER     = 66
RIGHT_BROW_INNER    = 336
RIGHT_BROW_OUTER    = 296

# Mouth landmarks
MOUTH_TOP           = 13
MOUTH_BOTTOM        = 14
MOUTH_LEFT          = 61
MOUTH_RIGHT         = 291

# Nose bridge (reference for brow-eye distance)
NOSE_BRIDGE         = 6

# ─── Emotion thresholds (rule-based classifier) ───────────────────────────────
EAR_FATIGUE_LOW     = 0.20       # eye aspect ratio below this = fatigue
EAR_FATIGUE_BLINK   = 0.15       # below this for >500ms = microsleep
BROW_STRESS_HIGH    = 0.045      # brow compression normalised ratio
MOUTH_FEAR_OPEN     = 0.06       # mouth openness normalised ratio
HEAD_DISTRACT_DEG   = 30.0       # head yaw above this = distracted

# ─── Fusion weights (face vs voice) ──────────────────────────────────────────
FACE_WEIGHT         = 0.70
VOICE_WEIGHT        = 0.30

# ─── Fatigue cascade timings ─────────────────────────────────────────────────
FATIGUE_L2_SUSTAIN  = 60         # seconds at level ≥0.6 → L2
FATIGUE_L3_SUSTAIN  = 120        # seconds at level ≥0.75 → L3
FATIGUE_L4_BLINK_MS = 500        # eye closed ms → microsleep
FATIGUE_L5_WAIT     = 3          # seconds no response → L5

# ─── OBD-II ───────────────────────────────────────────────────────────────────
OBD_PORT            = os.getenv("OBD_PORT", "/dev/ttyUSB0")
OBD_BAUD            = int(os.getenv("OBD_BAUD", "9600"))
OBD_SIMULATE        = os.getenv("OBD_SIMULATE", "true").lower() == "true"

# ─── WebSocket ────────────────────────────────────────────────────────────────
WS_HOST             = os.getenv("EIDS_WS_HOST", "0.0.0.0")
WS_PORT             = int(os.getenv("EIDS_WS_PORT", "8765"))

# ─── Database ─────────────────────────────────────────────────────────────────
DATABASE_URL        = os.getenv("DATABASE_URL", "postgresql://eids_user:eids_pass@localhost:5432/eids_lrm")
SQLITE_PATH         = "eids_mood_log.db"

# ─── Model paths ──────────────────────────────────────────────────────────────
EMOTION_MODEL_PATH  = os.getenv("EMOTION_MODEL_PATH", "eids/models/weights/emotion_cnn_lstm.h5")
VOICE_MODEL_PATH    = os.getenv("VOICE_MODEL_PATH",   "eids/models/weights/voice_stress.pt")

# ─── Emotion classes ──────────────────────────────────────────────────────────
EMOTIONS = ["calm", "focused", "stressed", "angry", "fatigued", "distracted", "fearful", "neutral"]

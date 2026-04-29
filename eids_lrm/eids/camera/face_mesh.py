"""
FaceMeshPipeline
- Extracts 468 3-D landmarks via MediaPipe FaceMesh
- Computes EAR (eye aspect ratio), brow compression, mouth openness, head yaw
- Emits structured emotion dict every frame
"""
import asyncio
import math
import time
import logging
from typing import Any, AsyncGenerator, Optional

import cv2
import mediapipe as mp
import numpy as np

from eids.camera import BasePipeline
from eids.config import (
    CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS,
    LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_EYE_LEFT, LEFT_EYE_RIGHT,
    RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_EYE_LEFT, RIGHT_EYE_RIGHT,
    LEFT_BROW_INNER, LEFT_BROW_OUTER, RIGHT_BROW_INNER, RIGHT_BROW_OUTER,
    MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT, NOSE_BRIDGE,
    EAR_FATIGUE_LOW, EAR_FATIGUE_BLINK, BROW_STRESS_HIGH, MOUTH_FEAR_OPEN,
    HEAD_DISTRACT_DEG, FACE_DECAY_ALPHA,
)

logger = logging.getLogger(__name__)

mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_styles    = mp.solutions.drawing_styles


def _dist(p1, p2) -> float:
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)


def _ear(top, bottom, left, right, lm) -> float:
    """Eye Aspect Ratio: vertical / horizontal eye opening."""
    v = _dist(lm[top], lm[bottom])
    h = _dist(lm[left], lm[right])
    return v / (h + 1e-6)


def _brow_compression(inner_l, inner_r, nose, lm) -> float:
    """Normalised inner-brow to nose-bridge compression (stress/anger indicator)."""
    mid_brow_x = (lm[inner_l].x + lm[inner_r].x) / 2
    mid_brow_y = (lm[inner_l].y + lm[inner_r].y) / 2
    return math.sqrt((mid_brow_x - lm[nose].x)**2 + (mid_brow_y - lm[nose].y)**2)


def _mouth_open(top, bottom, left, right, lm) -> float:
    """Normalised mouth opening."""
    v = _dist(lm[top], lm[bottom])
    h = _dist(lm[left], lm[right])
    return v / (h + 1e-6)


def _head_yaw(lm, w, h) -> float:
    """Rough head yaw in degrees via nose-tip vs face-centre offset."""
    nose_tip   = lm[1]
    left_cheek = lm[234]
    right_cheek= lm[454]
    face_centre_x = (left_cheek.x + right_cheek.x) / 2
    yaw = (nose_tip.x - face_centre_x) / (right_cheek.x - left_cheek.x + 1e-6)
    return yaw * 90.0


def classify_emotion(ear: float, brow: float, mouth: float, yaw: float, eye_closed_ms: float) -> dict:
    """Rule-based classifier using landmark geometry (no model weights needed)."""
    scores = {
        "calm":        0.0,
        "focused":     0.0,
        "stressed":    0.0,
        "angry":       0.0,
        "fatigued":    0.0,
        "distracted":  0.0,
        "fearful":     0.0,
        "neutral":     0.0,
    }

    # Fatigue / microsleep
    if eye_closed_ms > 500:
        scores["fatigued"] += 0.9
    elif ear < EAR_FATIGUE_LOW:
        scores["fatigued"] += 0.6

    # Distracted (head turn)
    if abs(yaw) > HEAD_DISTRACT_DEG:
        scores["distracted"] += 0.7 + min(abs(yaw) / 90.0, 0.3)

    # Stress / anger (brow compression)
    if brow < BROW_STRESS_HIGH:
        scores["stressed"] += 0.6
        scores["angry"]    += 0.4

    # Fear (wide eyes + open mouth)
    if ear > 0.35 and mouth > MOUTH_FEAR_OPEN:
        scores["fearful"] += 0.7

    # Focused
    if EAR_FATIGUE_LOW < ear < 0.35 and brow > BROW_STRESS_HIGH and abs(yaw) < 10:
        scores["focused"] += 0.65

    # Calm baseline
    if all(v < 0.3 for k, v in scores.items() if k not in ("calm", "neutral")):
        scores["calm"]    += 0.5
        scores["neutral"] += 0.3

    total = sum(scores.values()) or 1.0
    probs = {k: v / total for k, v in scores.items()}
    dominant = max(probs, key=probs.get)
    return {"emotion": dominant, "confidence": probs[dominant], "scores": probs}


class FaceMeshPipeline(BasePipeline):

    def __init__(self):
        super().__init__("FaceMesh")
        self._cap     = None
        self._mesh    = None
        self._eye_closed_since: Optional[float] = None
        self._ema     = {}   # EMA smoothed scores

    async def _setup(self) -> None:
        self._cap = cv2.VideoCapture(CAMERA_INDEX)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self._cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
        self._mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        if not self._cap.isOpened():
            raise RuntimeError("Cannot open camera")
        logger.info("[FaceMesh] camera opened")

    async def _read(self) -> AsyncGenerator[Any, None]:
        loop = asyncio.get_event_loop()
        while self._running:
            ret, frame = await loop.run_in_executor(None, self._cap.read)
            if not ret:
                await asyncio.sleep(0.01)
                continue
            yield frame
            await asyncio.sleep(1 / CAMERA_FPS)

    async def _process(self, raw: Any) -> Optional[dict]:
        frame = raw
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._mesh.process(rgb)

        if not result.multi_face_landmarks:
            return {"emotion": "unknown", "confidence": 0.0, "face_visible": False,
                    "scores": {}, "metrics": {}}

        lm = result.multi_face_landmarks[0].landmark

        # Compute geometric features
        left_ear  = _ear(LEFT_EYE_TOP,  LEFT_EYE_BOTTOM,  LEFT_EYE_LEFT,  LEFT_EYE_RIGHT,  lm)
        right_ear = _ear(RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_EYE_LEFT, RIGHT_EYE_RIGHT, lm)
        ear       = (left_ear + right_ear) / 2.0
        brow      = _brow_compression(LEFT_BROW_INNER, RIGHT_BROW_INNER, NOSE_BRIDGE, lm)
        mouth     = _mouth_open(MOUTH_TOP, MOUTH_BOTTOM, MOUTH_LEFT, MOUTH_RIGHT, lm)
        yaw       = _head_yaw(lm, CAMERA_WIDTH, CAMERA_HEIGHT)

        # Eye-closed duration tracking
        now = time.time()
        if ear < EAR_FATIGUE_BLINK:
            if self._eye_closed_since is None:
                self._eye_closed_since = now
            eye_closed_ms = (now - self._eye_closed_since) * 1000
        else:
            self._eye_closed_since = None
            eye_closed_ms = 0.0

        result_dict = classify_emotion(ear, brow, mouth, yaw, eye_closed_ms)

        # EMA smoothing
        for k, v in result_dict["scores"].items():
            self._ema[k] = FACE_DECAY_ALPHA * v + (1 - FACE_DECAY_ALPHA) * self._ema.get(k, v)

        dominant = max(self._ema, key=self._ema.get)

        return {
            "emotion":      dominant,
            "confidence":   self._ema[dominant],
            "scores":       dict(self._ema),
            "face_visible": True,
            "metrics": {
                "ear":          round(ear, 4),
                "brow":         round(brow, 4),
                "mouth":        round(mouth, 4),
                "head_yaw":     round(yaw, 2),
                "eye_closed_ms":round(eye_closed_ms, 1),
            },
        }

    async def _teardown(self) -> None:
        if self._cap:
            self._cap.release()
        if self._mesh:
            self._mesh.close()
        cv2.destroyAllWindows()
        logger.info("[FaceMesh] released")

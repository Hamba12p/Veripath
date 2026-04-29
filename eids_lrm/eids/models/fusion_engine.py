"""
FusionEngine
- Merges face emotion scores + voice stress scores + OBD context
- Outputs a single unified EmotionState per tick
- Uses configurable weights; adjusts dynamically if a modality is unavailable
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from eids.config import FACE_WEIGHT, VOICE_WEIGHT, EMOTIONS

logger = logging.getLogger(__name__)


@dataclass
class EmotionState:
    timestamp:    float
    emotion:      str
    confidence:   float
    arousal:      float                  # 0–1
    valence:      float                  # 0–1 (0=negative, 1=positive)
    scores:       dict[str, float] = field(default_factory=dict)
    face_visible: bool  = True
    voice_active: bool  = False
    speed_kmh:    float = 0.0
    rpm:          int   = 0
    source_weights: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "timestamp":    self.timestamp,
            "emotion":      self.emotion,
            "confidence":   round(self.confidence, 4),
            "arousal":      round(self.arousal, 4),
            "valence":      round(self.valence, 4),
            "scores":       {k: round(v, 4) for k, v in self.scores.items()},
            "face_visible": self.face_visible,
            "voice_active": self.voice_active,
            "speed_kmh":    self.speed_kmh,
            "rpm":          self.rpm,
            "source_weights": self.source_weights,
        }


# Arousal / valence lookup per emotion class
_AFFECT = {
    "calm":       (0.2, 0.7),
    "focused":    (0.5, 0.6),
    "stressed":   (0.8, 0.3),
    "angry":      (0.9, 0.1),
    "fatigued":   (0.1, 0.4),
    "distracted": (0.5, 0.5),
    "fearful":    (0.9, 0.2),
    "neutral":    (0.3, 0.5),
    "unknown":    (0.3, 0.5),
}


class FusionEngine:

    def __init__(self):
        self._face_w  = FACE_WEIGHT
        self._voice_w = VOICE_WEIGHT
        self._last    = None

    def fuse(
        self,
        face:  Optional[dict],
        audio: Optional[dict],
        obd:   Optional[dict],
    ) -> EmotionState:
        """Produce a single EmotionState from the latest sensor readings."""

        face_scores  = (face  or {}).get("scores", {})
        face_visible = (face  or {}).get("face_visible", False)
        voice_active = audio is not None and (audio.get("voice_silent", 1.0) < 0.7)

        # Build unified emotion probability vector
        fused = {e: 0.0 for e in EMOTIONS}

        f_w = self._face_w  if face_visible else 0.0
        v_w = self._voice_w if voice_active  else 0.0
        total_w = f_w + v_w or 1.0  # prevent div-by-zero

        for e in EMOTIONS:
            face_score  = face_scores.get(e, 0.0) * f_w
            # Map voice stress onto emotion axes
            if audio:
                vs = audio.get("voice_stress", 0.0)
                vc = audio.get("voice_calm",   0.0)
                voice_contrib = {
                    "calm":       vc * 0.6,
                    "focused":    vc * 0.4,
                    "stressed":   vs * 0.7,
                    "angry":      vs * 0.3,
                    "fatigued":   0.0,
                    "distracted": 0.0,
                    "fearful":    vs * 0.2,
                    "neutral":    vc * 0.2,
                }.get(e, 0.0) * v_w
            else:
                voice_contrib = 0.0

            fused[e] = (face_score + voice_contrib) / total_w

        # Normalise
        total = sum(fused.values()) or 1.0
        fused = {k: v / total for k, v in fused.items()}

        dominant   = max(fused, key=fused.get)
        confidence = fused[dominant]
        arousal, valence = _AFFECT.get(dominant, (0.3, 0.5))

        # Modulate arousal by speed
        speed = (obd or {}).get("speed_kmh", 0.0)
        if speed > 100:
            arousal = min(1.0, arousal + 0.15)

        state = EmotionState(
            timestamp    = time.time(),
            emotion      = dominant,
            confidence   = confidence,
            arousal      = arousal,
            valence      = valence,
            scores       = fused,
            face_visible = face_visible,
            voice_active = voice_active,
            speed_kmh    = speed,
            rpm          = int((obd or {}).get("rpm", 0)),
            source_weights = {
                "face":  round(f_w / total_w, 3),
                "voice": round(v_w / total_w, 3),
            },
        )
        self._last = state
        return state

    @property
    def last_state(self) -> Optional[EmotionState]:
        return self._last

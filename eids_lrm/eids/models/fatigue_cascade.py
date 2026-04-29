"""
FatigueCascade — 5-level escalating intervention state machine.

Level 0  — Normal operation
Level 1  — Mild alert (soft chime / HUD colour change)
Level 2  — Moderate alert (verbal prompt)
Level 3  — Urgent alert (seat vibration / loud chime)
Level 4  — Microsleep detected (emergency brake pre-load + emergency audio)
Level 5  — No response (pull-over demand)
"""
import asyncio
import logging
import time
from enum import IntEnum
from typing import Callable, Optional

from eids.config import (
    FATIGUE_L2_SUSTAIN, FATIGUE_L3_SUSTAIN,
    FATIGUE_L4_BLINK_MS, FATIGUE_L5_WAIT,
)

logger = logging.getLogger(__name__)


class FatigueLevel(IntEnum):
    NORMAL      = 0
    MILD        = 1
    MODERATE    = 2
    URGENT      = 3
    MICROSLEEP  = 4
    PULLOVER    = 5


_LEVEL_LABELS = {
    FatigueLevel.NORMAL:     "Normal",
    FatigueLevel.MILD:       "Mild fatigue detected",
    FatigueLevel.MODERATE:   "Moderate fatigue — please stay alert",
    FatigueLevel.URGENT:     "URGENT: Take a break soon",
    FatigueLevel.MICROSLEEP: "⚠ MICROSLEEP DETECTED — danger",
    FatigueLevel.PULLOVER:   "🚨 PULL OVER IMMEDIATELY",
}


class FatigueCascade:

    def __init__(self, on_level_change: Optional[Callable] = None):
        self._level          = FatigueLevel.NORMAL
        self._level_since    = time.time()
        self._l2_start:      Optional[float] = None
        self._l3_start:      Optional[float] = None
        self._response_timer:Optional[float] = None
        self._cb             = on_level_change or (lambda lvl, msg: None)

    def _set_level(self, level: FatigueLevel) -> None:
        if level != self._level:
            self._level       = level
            self._level_since = time.time()
            msg = _LEVEL_LABELS[level]
            logger.warning(f"[FatigueCascade] → {level.name}: {msg}")
            self._cb(int(level), msg)

    def update(
        self,
        fatigue_score:  float,   # 0–1 from fusion engine
        eye_closed_ms:  float,   # from face metrics
        driver_acknowledged: bool = False,
    ) -> dict:
        """
        Drive the state machine with latest readings.
        Returns current level + recommended actions.
        """
        now = time.time()

        # Driver acknowledged → reset below URGENT
        if driver_acknowledged and self._level <= FatigueLevel.URGENT:
            self._set_level(FatigueLevel.NORMAL)
            self._l2_start = None
            self._l3_start = None
            self._response_timer = None

        # Microsleep
        if eye_closed_ms >= FATIGUE_L4_BLINK_MS:
            self._response_timer = now
            self._set_level(FatigueLevel.MICROSLEEP)

        # Level 5: no response after microsleep alert
        elif (
            self._level == FatigueLevel.MICROSLEEP
            and self._response_timer
            and now - self._response_timer > FATIGUE_L5_WAIT
        ):
            self._set_level(FatigueLevel.PULLOVER)

        # Level 3: sustained high fatigue
        elif fatigue_score >= 0.75:
            if self._l3_start is None:
                self._l3_start = now
            elif now - self._l3_start >= FATIGUE_L3_SUSTAIN:
                self._set_level(FatigueLevel.URGENT)
            elif self._level < FatigueLevel.MODERATE:
                self._set_level(FatigueLevel.MODERATE)

        # Level 2: sustained moderate fatigue
        elif fatigue_score >= 0.60:
            self._l3_start = None
            if self._l2_start is None:
                self._l2_start = now
            elif now - self._l2_start >= FATIGUE_L2_SUSTAIN:
                self._set_level(FatigueLevel.MODERATE)
            elif self._level < FatigueLevel.MILD:
                self._set_level(FatigueLevel.MILD)

        # Level 1
        elif fatigue_score >= 0.40:
            self._l2_start = None
            self._l3_start = None
            if self._level == FatigueLevel.NORMAL:
                self._set_level(FatigueLevel.MILD)

        # Recovery
        else:
            self._l2_start = None
            self._l3_start = None
            if self._level == FatigueLevel.MILD:
                self._set_level(FatigueLevel.NORMAL)

        return {
            "fatigue_level":   int(self._level),
            "fatigue_label":   _LEVEL_LABELS[self._level],
            "actions":         _recommended_actions(self._level),
            "level_duration_s": round(now - self._level_since, 1),
        }


def _recommended_actions(level: FatigueLevel) -> list[str]:
    return {
        FatigueLevel.NORMAL:    [],
        FatigueLevel.MILD:      ["soft_chime", "hud_amber"],
        FatigueLevel.MODERATE:  ["verbal_prompt", "hud_orange", "reduce_media_volume"],
        FatigueLevel.URGENT:    ["loud_chime", "seat_vibration", "hud_red", "suggest_stop"],
        FatigueLevel.MICROSLEEP:["emergency_audio", "brake_preload", "hazard_lights"],
        FatigueLevel.PULLOVER:  ["emergency_audio", "pull_over_demand", "hazard_lights", "call_emergency"],
    }.get(level, [])

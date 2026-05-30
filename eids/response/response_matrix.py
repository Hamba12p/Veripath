"""
AdaptiveResponseMatrix
- Maps EmotionState → ranked set of driver interventions
- Respects driving context (speed, fatigue level, time of day)
- Outputs to console for now; extensible to hardware actuators / Flutter push
"""
import logging
import time
from dataclasses import dataclass
from typing import Optional

from eids.models.fusion_engine import EmotionState

logger = logging.getLogger(__name__)

# ── Response tiers ────────────────────────────────────────────────────────────
# 0 = no action · 1 = informational · 2 = prompt · 3 = alert · 4 = urgent · 5 = emergency

_MATRIX = {
    #  emotion        : (tier, [actions])
    "calm":        (0, []),
    "focused":     (0, []),
    "neutral":     (0, []),
    "fatigued":    (3, ["play_alert_chime", "suggest_break", "reduce_media_vol"]),
    "distracted":  (2, ["attention_prompt", "hud_warning"]),
    "stressed":    (2, ["play_calming_audio", "hud_amber", "suggest_breathing"]),
    "angry":       (3, ["play_calming_audio", "hud_orange", "reduce_speed_suggest"]),
    "fearful":     (3, ["verbal_reassurance", "hud_amber", "hazard_check"]),
    "unknown":     (1, ["face_check_prompt"]),
}

# Speed-based modifiers
_SPEED_MODIFIER = {
    (0,   30):  0,    # slow / parked → reduce urgency
    (30,  80):  0,    # urban — normal
    (80,  120): 1,    # highway — bump tier +1
    (120, 999): 2,    # dangerous speed — bump tier +2
}


@dataclass
class Response:
    tier:    int
    actions: list[str]
    emotion: str
    context: dict


class AdaptiveResponseMatrix:

    def __init__(self):
        self._last_response_time: dict[str, float] = {}
        self._cooldown = 30.0   # seconds between repeated same responses

    def evaluate(self, state: EmotionState, fatigue_cascade: Optional[dict] = None) -> Response:
        base_tier, actions = _MATRIX.get(state.emotion, (1, []))

        # Speed modifier
        speed = state.speed_kmh
        speed_bump = 0
        for (lo, hi), bump in _SPEED_MODIFIER.items():
            if lo <= speed < hi:
                speed_bump = bump
                break

        tier = min(5, base_tier + speed_bump)

        # Fatigue cascade overrides
        if fatigue_cascade:
            f_level = fatigue_cascade.get("fatigue_level", 0)
            if f_level >= 4:
                tier    = 5
                actions = fatigue_cascade.get("actions", actions)
            elif f_level >= 3:
                tier    = max(tier, 4)
                actions = list(set(actions + fatigue_cascade.get("actions", [])))

        # Apply cooldown — don't spam the same action
        now = time.time()
        actions = [
            a for a in actions
            if now - self._last_response_time.get(a, 0) > self._cooldown
        ]
        for a in actions:
            self._last_response_time[a] = now

        resp = Response(
            tier    = tier,
            actions = actions,
            emotion = state.emotion,
            context = {
                "confidence": state.confidence,
                "speed_kmh":  state.speed_kmh,
                "arousal":    state.arousal,
            },
        )

        if tier >= 2:
            self._print_response(resp)

        return resp

    def _print_response(self, r: Response) -> None:
        tier_icons = {0: "[OK]", 1: "[i]", 2: "[!]", 3: "[*]", 4: "[X]", 5: "[!]"}
        icon = tier_icons.get(r.tier, "[?]")
        print(
            f"\n{icon} EIDS Response | Tier {r.tier} | {r.emotion.upper()} "
            f"(conf={r.context['confidence']:.2f}, speed={r.context['speed_kmh']:.0f}km/h)"
        )
        if r.actions:
            print(f"   Actions: {', '.join(r.actions)}")

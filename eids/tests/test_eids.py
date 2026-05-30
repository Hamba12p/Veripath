"""
EIDS Test Suite
Run: pytest eids/tests/ -v
"""
import asyncio
import sys
import time
sys.path.insert(0, ".")

import pytest

from eids.camera.face_mesh import classify_emotion, _ear
from eids.models.fusion_engine import FusionEngine, EmotionState
from eids.models.fatigue_cascade import FatigueCascade, FatigueLevel
from eids.response.response_matrix import AdaptiveResponseMatrix


# ── Emotion classifier tests ──────────────────────────────────────────────────

class TestClassifyEmotion:

    def test_calm(self):
        r = classify_emotion(ear=0.30, brow=0.06, mouth=0.02, yaw=5.0, eye_closed_ms=0)
        assert r["emotion"] in ("calm", "neutral", "focused")

    def test_fatigued_low_ear(self):
        r = classify_emotion(ear=0.17, brow=0.05, mouth=0.03, yaw=3.0, eye_closed_ms=0)
        assert r["emotion"] == "fatigued"

    def test_microsleep(self):
        r = classify_emotion(ear=0.10, brow=0.05, mouth=0.02, yaw=2.0, eye_closed_ms=600)
        assert r["emotion"] == "fatigued"
        assert r["confidence"] > 0.5

    def test_distracted_head_turn(self):
        r = classify_emotion(ear=0.28, brow=0.06, mouth=0.02, yaw=45.0, eye_closed_ms=0)
        assert r["emotion"] == "distracted"

    def test_stressed_brow_compression(self):
        r = classify_emotion(ear=0.28, brow=0.02, mouth=0.02, yaw=5.0, eye_closed_ms=0)
        assert r["emotion"] in ("stressed", "angry")

    def test_fearful_wide_eyes_open_mouth(self):
        r = classify_emotion(ear=0.40, brow=0.06, mouth=0.08, yaw=3.0, eye_closed_ms=0)
        assert r["emotion"] == "fearful"

    def test_scores_sum_to_one(self):
        r = classify_emotion(0.28, 0.05, 0.03, 5.0, 0)
        total = sum(r["scores"].values())
        assert abs(total - 1.0) < 1e-6

    def test_all_emotions_in_scores(self):
        r = classify_emotion(0.28, 0.05, 0.03, 5.0, 0)
        for e in ["calm", "focused", "stressed", "angry", "fatigued", "distracted", "fearful", "neutral"]:
            assert e in r["scores"]


# ── Fusion engine tests ───────────────────────────────────────────────────────

class TestFusionEngine:

    def test_fuse_face_only(self):
        engine = FusionEngine()
        face = {
            "emotion": "stressed", "confidence": 0.8, "face_visible": True,
            "scores": {"calm":0.05,"focused":0.05,"stressed":0.60,"angry":0.10,
                       "fatigued":0.05,"distracted":0.05,"fearful":0.05,"neutral":0.05}
        }
        state = engine.fuse(face, None, None)
        assert isinstance(state, EmotionState)
        assert state.emotion in ("stressed", "angry")
        assert 0.0 <= state.confidence <= 1.0

    def test_fuse_no_face(self):
        engine = FusionEngine()
        state = engine.fuse(None, None, None)
        assert state.emotion in ("calm", "neutral", "unknown")

    def test_arousal_elevated_at_speed(self):
        engine = FusionEngine()
        face = {
            "emotion": "stressed", "confidence": 0.8, "face_visible": True,
            "scores": {"calm":0.05,"focused":0.05,"stressed":0.60,"angry":0.10,
                       "fatigued":0.05,"distracted":0.05,"fearful":0.05,"neutral":0.05}
        }
        state = engine.fuse(face, None, {"speed_kmh": 120, "rpm": 4000})
        assert state.arousal >= 0.7

    def test_state_to_dict(self):
        engine = FusionEngine()
        state = engine.fuse(None, None, None)
        d = state.to_dict()
        for key in ["timestamp", "emotion", "confidence", "arousal", "valence", "scores"]:
            assert key in d


# ── Fatigue cascade tests ─────────────────────────────────────────────────────

class TestFatigueCascade:

    def test_normal_no_fatigue(self):
        fc = FatigueCascade()
        r = fc.update(0.1, 0.0)
        assert r["fatigue_level"] == FatigueLevel.NORMAL

    def test_mild_on_moderate_score(self):
        fc = FatigueCascade()
        r = fc.update(0.50, 0.0)
        assert r["fatigue_level"] == FatigueLevel.MILD

    def test_microsleep_triggers_l4(self):
        fc = FatigueCascade()
        r = fc.update(0.90, 600.0)   # 600ms eye closed → microsleep
        assert r["fatigue_level"] == FatigueLevel.MICROSLEEP
        assert "emergency_audio" in r["actions"]

    def test_acknowledgement_resets(self):
        fc = FatigueCascade()
        fc.update(0.80, 0.0)
        fc.update(0.80, 0.0)
        r = fc.update(0.30, 0.0, driver_acknowledged=True)
        assert r["fatigue_level"] == FatigueLevel.NORMAL

    def test_actions_list_for_all_levels(self):
        from eids.models.fatigue_cascade import _recommended_actions, FatigueLevel
        for level in FatigueLevel:
            actions = _recommended_actions(level)
            assert isinstance(actions, list)


# ── Response matrix tests ─────────────────────────────────────────────────────

class TestResponseMatrix:

    def _make_state(self, emotion="calm", speed=50.0, confidence=0.8) -> EmotionState:
        return EmotionState(
            timestamp=time.time(), emotion=emotion, confidence=confidence,
            arousal=0.3, valence=0.6, scores={}, speed_kmh=speed, rpm=2000,
        )

    def test_calm_no_actions(self):
        rm = AdaptiveResponseMatrix()
        state = self._make_state("calm")
        resp = rm.evaluate(state)
        assert resp.tier == 0
        assert resp.actions == []

    def test_fatigue_triggers_actions(self):
        rm = AdaptiveResponseMatrix()
        state = self._make_state("fatigued")
        resp = rm.evaluate(state)
        assert resp.tier >= 3
        assert len(resp.actions) > 0

    def test_high_speed_bumps_tier(self):
        rm = AdaptiveResponseMatrix()
        state_slow = self._make_state("stressed", speed=40)
        state_fast = self._make_state("stressed", speed=120)
        r_slow = rm.evaluate(state_slow)
        r_fast = rm.evaluate(state_fast)
        assert r_fast.tier >= r_slow.tier

    def test_emergency_cascade_override(self):
        rm = AdaptiveResponseMatrix()
        state = self._make_state("calm")
        cascade = {"fatigue_level": 4, "actions": ["emergency_audio", "brake_preload"]}
        resp = rm.evaluate(state, cascade)
        assert resp.tier == 5

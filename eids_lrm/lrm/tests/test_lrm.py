"""
LRM Test Suite
Run: pytest lrm/tests/ -v
"""
import asyncio
import sys
import time
sys.path.insert(0, ".")

import pytest

from lrm.classifier.anomaly_classifier import AnomalyClassifier


class TestAnomalyClassifier:

    def _feed_n(self, clf, z_g: float, n: int = 25):
        """Feed n samples and return the last non-None result or None."""
        result = None
        for _ in range(n):
            r = clf.feed({"z_g": z_g, "timestamp": time.time(), "simulated": True})
            if r is not None:
                result = r
        return result

    def test_no_detection_on_low_g(self):
        clf = AnomalyClassifier()
        result = self._feed_n(clf, 0.1, n=25)
        assert result is None

    def test_pothole_detected_on_high_g(self):
        clf = AnomalyClassifier()
        # Fill window with background noise
        for _ in range(19):
            clf.feed({"z_g": 0.05, "timestamp": time.time(), "simulated": True})
        # Spike
        result = clf.feed({"z_g": 3.8, "timestamp": time.time(), "simulated": True})
        assert result is not None
        assert result["anomaly_type"] == "pothole"
        assert result["severity"] >= 3
        assert result["confidence"] >= 0.6

    def test_speedbump_detected(self):
        clf = AnomalyClassifier()
        for _ in range(19):
            clf.feed({"z_g": 0.05, "timestamp": time.time(), "simulated": True})
        result = clf.feed({"z_g": 1.7, "timestamp": time.time(), "simulated": True})
        assert result is not None
        assert result["anomaly_type"] in ("speedbump", "pothole")

    def test_cooldown_prevents_double_detection(self):
        clf = AnomalyClassifier()
        detections = 0
        for i in range(50):
            r = clf.feed({"z_g": 3.5 if i % 5 == 0 else 0.05, "timestamp": time.time(), "simulated": True})
            if r is not None:
                detections += 1
        # Should only detect once due to cooldown
        assert detections <= 2

    def test_confidence_between_0_and_1(self):
        clf = AnomalyClassifier()
        for _ in range(19):
            clf.feed({"z_g": 0.05, "timestamp": time.time(), "simulated": True})
        result = clf.feed({"z_g": 4.5, "timestamp": time.time(), "simulated": True})
        if result:
            assert 0.0 <= result["confidence"] <= 1.0

    def test_severity_between_1_and_5(self):
        clf = AnomalyClassifier()
        for _ in range(19):
            clf.feed({"z_g": 0.05, "timestamp": time.time(), "simulated": True})
        result = clf.feed({"z_g": 5.0, "timestamp": time.time(), "simulated": True})
        if result:
            assert 1 <= result["severity"] <= 5

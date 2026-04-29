"""
AnomalyClassifier
- Maintains a rolling window of G-force samples
- Detects potholes, speed bumps, debris via threshold + pattern analysis
- Applies confidence scoring based on spike shape
"""
import logging
import time
from collections import deque
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# G-force thresholds per anomaly type
_THRESHOLDS = {
    "pothole":   2.5,
    "speedbump": 1.5,
    "debris":    1.2,
}
_WINDOW      = 20    # samples at 20Hz = 1 second
_COOLDOWN    = 3.0   # seconds between same-spot detections


class AnomalyClassifier:

    def __init__(self, threshold_g: float = 2.5):
        self._threshold  = threshold_g
        self._window:    deque[float] = deque(maxlen=_WINDOW)
        self._last_event: Optional[float] = None

    def feed(self, sample: dict) -> Optional[dict]:
        """
        Feed one accelerometer sample.
        Returns anomaly dict if spike detected, else None.
        """
        z = sample.get("z_g", 0.0)
        self._window.append(z)

        if len(self._window) < _WINDOW:
            return None

        now = time.time()
        if self._last_event and now - self._last_event < _COOLDOWN:
            return None

        arr  = np.array(self._window)
        peak = float(arr.max())

        if peak < _THRESHOLDS["speedbump"]:
            return None

        self._last_event = now

        # Classify by peak amplitude
        if peak >= _THRESHOLDS["pothole"]:
            anomaly_type = "pothole"
            severity     = min(5, int((peak - 2.5) / 0.5) + 3)
            confidence   = min(0.95, 0.60 + (peak - 2.5) * 0.10)
        elif peak >= _THRESHOLDS["speedbump"]:
            # Speed bumps have a smoother rise vs sharp pothole spikes
            rise_steepness = float(np.diff(arr).max())
            if rise_steepness > 0.5:
                anomaly_type = "pothole"
            else:
                anomaly_type = "speedbump"
            severity   = 2
            confidence = 0.70
        else:
            anomaly_type = "debris"
            severity     = 1
            confidence   = 0.50

        return {
            "anomaly_type":  anomaly_type,
            "severity":      severity,
            "confidence":    round(confidence, 3),
            "z_axis_peak_g": round(peak, 4),
            "detected_at":   now,
        }

"""
AudioPipeline
- Captures mic audio via PyAudio
- Extracts energy (RMS), Zero-Crossing Rate, spectral centroid
- Rule-based stress classifier — no SpeechBrain, no model weights
"""
import asyncio
import logging
import time
from typing import Any, AsyncGenerator, Optional

import numpy as np

from eids.camera import BasePipeline
from eids.config import (
    AUDIO_DEVICE_INDEX, AUDIO_SAMPLE_RATE, AUDIO_CHUNK_SIZE, AUDIO_WINDOW_SEC,
)

logger = logging.getLogger(__name__)

# Lazy import PyAudio so absence doesn't crash the whole system
try:
    import pyaudio
    _PYAUDIO_AVAILABLE = True
except ImportError:
    _PYAUDIO_AVAILABLE = False
    logger.warning("[Audio] PyAudio not available — will use silence-fill mode")


def _zcr(signal: np.ndarray) -> float:
    """Zero-crossing rate: proxy for pitch / speech activity."""
    return float(np.mean(np.abs(np.diff(np.sign(signal)))) / 2)


def _rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(signal.astype(np.float32) ** 2)))


def _spectral_centroid(signal: np.ndarray, sr: int) -> float:
    """Spectral centre of mass — elevated in stressed/high-arousal speech."""
    freqs  = np.fft.rfftfreq(len(signal), d=1.0 / sr)
    magnitudes = np.abs(np.fft.rfft(signal.astype(np.float32)))
    total  = magnitudes.sum()
    if total < 1e-6:
        return 0.0
    return float(np.sum(freqs * magnitudes) / total)


def classify_voice(rms: float, zcr: float, centroid: float) -> dict:
    """
    Heuristic voice-stress classifier.
    Thresholds calibrated for 16kHz int16 mic input.
    """
    stress_score   = 0.0
    calm_score     = 0.0
    silent_score   = 0.0

    if rms < 200:
        silent_score = 0.9
    else:
        # High energy + high ZCR + high centroid → stressed
        if rms > 3000:
            stress_score += 0.5
        if zcr > 0.15:
            stress_score += 0.3
        if centroid > 2500:
            stress_score += 0.2
        calm_score = max(0.0, 1.0 - stress_score)

    total = stress_score + calm_score + silent_score or 1.0
    return {
        "voice_stress":   stress_score / total,
        "voice_calm":     calm_score   / total,
        "voice_silent":   silent_score / total,
        "metrics": {
            "rms":      round(rms, 2),
            "zcr":      round(zcr, 4),
            "centroid": round(centroid, 2),
        },
    }


class AudioPipeline(BasePipeline):

    def __init__(self):
        super().__init__("Audio")
        self._pa      = None
        self._stream  = None
        self._buf: list[np.ndarray] = []
        self._window_samples = int(AUDIO_SAMPLE_RATE * AUDIO_WINDOW_SEC)

    async def _setup(self) -> None:
        if not _PYAUDIO_AVAILABLE:
            logger.warning("[Audio] running in silent-fill mode")
            return
        self._pa = pyaudio.PyAudio()
        try:
            self._stream = self._pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=AUDIO_SAMPLE_RATE,
                input=True,
                input_device_index=AUDIO_DEVICE_INDEX,
                frames_per_buffer=AUDIO_CHUNK_SIZE,
            )
            logger.info("[Audio] microphone opened")
        except OSError as e:
            logger.warning(f"[Audio] mic open failed ({e}) — silent-fill mode")
            self._stream = None

    async def _read(self) -> AsyncGenerator[Any, None]:
        loop = asyncio.get_event_loop()
        if not _PYAUDIO_AVAILABLE or self._stream is None:
            # Emit silence at 10 Hz for pipeline continuity
            while self._running:
                yield np.zeros(AUDIO_CHUNK_SIZE, dtype=np.int16)
                await asyncio.sleep(0.1)
            return

        while self._running:
            data = await loop.run_in_executor(
                None, self._stream.read, AUDIO_CHUNK_SIZE, False
            )
            yield np.frombuffer(data, dtype=np.int16)
            await asyncio.sleep(0.0)

    async def _process(self, raw: Any) -> Optional[dict]:
        self._buf.append(raw)
        total = sum(len(c) for c in self._buf)
        if total < self._window_samples:
            return None
        # Keep only the most recent window
        window = np.concatenate(self._buf)[-self._window_samples:]
        self._buf = []

        rms      = _rms(window)
        zcr      = _zcr(window)
        centroid = _spectral_centroid(window, AUDIO_SAMPLE_RATE)

        return classify_voice(rms, zcr, centroid)

    async def _teardown(self) -> None:
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._pa:
            self._pa.terminate()
        logger.info("[Audio] released")

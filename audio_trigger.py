"""Audio-Visual Edge Fusion gate: detects shouting, desk thuds, and whispered chatter
to wake up high-FPS video + ST-GNN + VLM analysis only when needed (saving edge GPU/CPU).

Gracefully operates without crashing when no microphone / `sounddevice` package is present.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class AudioSnapshot:
    """Latest edge audio feature readout & anomaly classification."""

    available: bool = False
    rms_db: float = -60.0
    spectral_centroid_hz: float = 0.0
    zcr: float = 0.0
    anomaly_type: str = "none"  # "none", "shout", "desk_thud", "whisper_chatter"
    anomaly_score: float = 0.0
    awake: bool = False


def classify_audio_chunk(
    samples: np.ndarray,
    sample_rate: int = 16000,
    *,
    shout_db_thresh: float = -22.0,
    thud_db_thresh: float = -24.0,
    whisper_db_low: float = -46.0,
    whisper_db_high: float = -28.0,
) -> tuple[float, float, float, str, float]:
    """Compute (rms_db, centroid_hz, zcr, anomaly_type, anomaly_score) from mono float32 audio."""
    if samples.size == 0:
        return -60.0, 0.0, 0.0, "none", 0.0

    sig = np.asarray(samples, dtype=np.float32).reshape(-1)
    rms = float(np.sqrt(np.mean(sig * sig) + 1e-12))
    rms_db = float(20.0 * np.log10(max(rms, 1e-6)))

    # Zero-crossing rate
    signs = np.signbit(sig)
    zcr = float(np.mean(signs[1:] != signs[:-1])) if sig.size > 1 else 0.0

    # Spectral centroid (Hz)
    mag = np.abs(np.fft.rfft(sig * np.hanning(sig.size)))
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / max(1, sample_rate))
    mag_sum = float(np.sum(mag))
    centroid_hz = float(np.sum(freqs * mag) / mag_sum) if mag_sum > 1e-9 else 0.0

    anomaly_type = "none"
    anomaly_score = 0.0

    # Low-frequency impulse = desk thud / chair slam / door bang
    if rms_db >= thud_db_thresh and centroid_hz <= 450.0:
        anomaly_type = "desk_thud"
        anomaly_score = min(1.0, (rms_db - thud_db_thresh + 6.0) / 18.0)
    # Loud mid/high-band vocal energy = shouting / screaming / commotion
    elif rms_db >= shout_db_thresh and centroid_hz > 450.0:
        anomaly_type = "shout"
        anomaly_score = min(1.0, (rms_db - shout_db_thresh + 6.0) / 18.0)
    # Soft high-ZCR sibilant energy = whispered chatter during exam
    elif whisper_db_low <= rms_db <= whisper_db_high and zcr >= 0.14 and centroid_hz >= 1400.0:
        anomaly_type = "whisper_chatter"
        anomaly_score = min(0.85, 0.45 + (zcr - 0.14) * 2.5)

    return round(rms_db, 1), round(centroid_hz, 0), round(zcr, 3), anomaly_type, round(anomaly_score, 2)


class AudioVisualGate:
    """Optional microphone listener that wakes the high-FPS video pipeline on anomalies."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        sample_rate: int = 16000,
        chunk_seconds: float = 0.25,
        wake_hold_seconds: float = 6.0,
        motion_wake_threshold: float = 3.5,
    ) -> None:
        self.enabled = enabled
        self.sample_rate = sample_rate
        self.chunk_size = max(256, int(sample_rate * chunk_seconds))
        self.wake_hold_seconds = wake_hold_seconds
        self.motion_wake_threshold = motion_wake_threshold

        self._lock = threading.Lock()
        self._snapshot = AudioSnapshot(available=False)
        self._wake_until: float = 0.0
        self._stream: Optional[object] = None
        self._running = False

    def start(self) -> bool:
        """Attempt to open the system microphone via `sounddevice` if installed."""
        if not self.enabled:
            return False
        try:
            import sounddevice as sd

            def _cb(indata, frames, time_info, status) -> None:  # type: ignore[no-untyped-def]
                del frames, time_info, status
                self.ingest_audio_chunk(indata[:, 0])

            self._stream = sd.InputStream(
                channels=1,
                samplerate=self.sample_rate,
                blocksize=self.chunk_size,
                dtype="float32",
                callback=_cb,
            )
            self._stream.start()  # type: ignore[attr-defined]
            self._running = True
            with self._lock:
                self._snapshot.available = True
            return True
        except Exception:
            self._running = False
            with self._lock:
                self._snapshot.available = False
            return False

    def ingest_audio_chunk(self, samples: np.ndarray, now: float | None = None) -> AudioSnapshot:
        """Process a mono audio chunk (used by live mic or automated unit tests)."""
        ts = now if now is not None else time.monotonic()
        rms_db, centroid, zcr, atype, ascore = classify_audio_chunk(samples, self.sample_rate)
        with self._lock:
            if atype != "none":
                self._wake_until = max(self._wake_until, ts + self.wake_hold_seconds)
            self._snapshot = AudioSnapshot(
                available=True,
                rms_db=rms_db,
                spectral_centroid_hz=centroid,
                zcr=zcr,
                anomaly_type=atype,
                anomaly_score=ascore,
                awake=(ts < self._wake_until),
            )
            return self._snapshot

    def is_awake(
        self,
        *,
        motion_score: float,
        has_urgent_visual: bool = False,
        now: float | None = None,
    ) -> tuple[bool, AudioSnapshot]:
        """Return True if full high-FPS video+ST-GNN pipeline should run on this frame."""
        ts = now if now is not None else time.monotonic()
        with self._lock:
            if has_urgent_visual or motion_score >= self.motion_wake_threshold:
                self._wake_until = max(self._wake_until, ts + self.wake_hold_seconds)
            awake = ts < self._wake_until
            snap = AudioSnapshot(
                available=self._snapshot.available,
                rms_db=self._snapshot.rms_db,
                spectral_centroid_hz=self._snapshot.spectral_centroid_hz,
                zcr=self._snapshot.zcr,
                anomaly_type=self._snapshot.anomaly_type,
                anomaly_score=self._snapshot.anomaly_score,
                awake=awake,
            )
        return awake, snap

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()  # type: ignore[attr-defined]
                self._stream.close()  # type: ignore[attr-defined]
            except Exception:
                pass
            self._stream = None

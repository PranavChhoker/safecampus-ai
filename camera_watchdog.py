"""Camera Tamper & Offline Watchdog: detects black/covered lens, spray/blur occlusion,
frozen frame stream, and prolonged camera disconnect (>15s).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class WatchdogAlert:
    """Alert returned when camera health fails or tampering is detected."""

    kind: str  # "blackout", "tamper_blur", "frozen", "offline"
    reason: str
    luma_mean: float = 0.0
    sharpness: float = 0.0


class CameraWatchdog:
    """Stateful monitor checking camera feed integrity & availability."""

    def __init__(
        self,
        *,
        offline_seconds: float = 15.0,
        blackout_luma_thresh: float = 12.0,
        blackout_std_thresh: float = 8.0,
        blur_ratio_thresh: float = 0.15,
        tamper_hold_seconds: float = 2.0,
        alert_cooldown_seconds: float = 30.0,
    ) -> None:
        self.offline_seconds = float(offline_seconds)
        self.blackout_luma_thresh = float(blackout_luma_thresh)
        self.blackout_std_thresh = float(blackout_std_thresh)
        self.blur_ratio_thresh = float(blur_ratio_thresh)
        self.tamper_hold_seconds = float(tamper_hold_seconds)
        self.alert_cooldown_seconds = float(alert_cooldown_seconds)

        self._baseline_sharpness: float | None = None
        self._last_frame_ts: float = 0.0
        self._last_frame_hash: str = ""
        self._frozen_since: float | None = None
        self._tamper_since: float | None = None
        self._last_alert_at: float = -1e9

    def _can_emit(self, now: float) -> bool:
        if now - self._last_alert_at >= self.alert_cooldown_seconds:
            self._last_alert_at = now
            return True
        return False

    def check_offline(self, now: float) -> WatchdogAlert | None:
        """Call when stream.read() fails or times out."""
        if self._last_frame_ts == 0.0:
            self._last_frame_ts = now
            return None
        gap = now - self._last_frame_ts
        if gap >= self.offline_seconds and self._can_emit(now):
            return WatchdogAlert(
                kind="offline",
                reason=f"Camera offline / disconnected for {gap:.1f}s",
            )
        return None

    def inspect_frame(self, frame: np.ndarray, now: float) -> WatchdogAlert | None:
        """Inspect a live frame for lens cover/blackout, blur/spray tamper, or frozen image."""
        self._last_frame_ts = now
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = cv2.resize(gray, (160, 120))

        luma_mean = float(np.mean(small))
        luma_std = float(np.std(small))
        sharpness = float(cv2.Laplacian(small, cv2.CV_64F).var())

        # Frozen-frame check (identical downsampled bytes)
        digest = hashlib.md5(small.tobytes()).hexdigest()
        if digest == self._last_frame_hash:
            if self._frozen_since is None:
                self._frozen_since = now
            elif now - self._frozen_since >= self.offline_seconds and self._can_emit(now):
                return WatchdogAlert(
                    kind="frozen",
                    reason=f"Camera feed frozen (identical frame for {now - self._frozen_since:.1f}s)",
                    luma_mean=round(luma_mean, 1),
                    sharpness=round(sharpness, 1),
                )
        else:
            self._last_frame_hash = digest
            self._frozen_since = None

        # Blackout / covered lens
        if luma_mean <= self.blackout_luma_thresh and luma_std <= self.blackout_std_thresh:
            if self._tamper_since is None:
                self._tamper_since = now
            elif now - self._tamper_since >= self.tamper_hold_seconds and self._can_emit(now):
                return WatchdogAlert(
                    kind="blackout",
                    reason=f"Camera blackout or lens covered (luma={luma_mean:.1f}, std={luma_std:.1f})",
                    luma_mean=round(luma_mean, 1),
                    sharpness=round(sharpness, 1),
                )
            return None

        # Learn normal sharpness baseline gradually when un-tampered
        if self._baseline_sharpness is None:
            if sharpness >= 20.0:
                self._baseline_sharpness = sharpness
        elif sharpness >= self._baseline_sharpness * 0.5:
            self._baseline_sharpness = 0.96 * self._baseline_sharpness + 0.04 * sharpness

        # Sudden severe blur / spray paint occlusion
        if (
            self._baseline_sharpness is not None
            and self._baseline_sharpness >= 30.0
            and sharpness < self._baseline_sharpness * self.blur_ratio_thresh
        ):
            if self._tamper_since is None:
                self._tamper_since = now
            elif now - self._tamper_since >= self.tamper_hold_seconds and self._can_emit(now):
                return WatchdogAlert(
                    kind="tamper_blur",
                    reason=(
                        f"Possible camera lens occlusion/spray "
                        f"(sharpness={sharpness:.1f} vs baseline={self._baseline_sharpness:.1f})"
                    ),
                    luma_mean=round(luma_mean, 1),
                    sharpness=round(sharpness, 1),
                )
            return None

        self._tamper_since = None
        return None

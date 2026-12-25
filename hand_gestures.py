"""MediaPipe 21-Landmark Hand & Finger-Gesture Cheating Signal Detector.

Detects sustained exam signaling gestures that body-only 17-keypoint YOLO-Pose cannot see:
  - MCQ option finger counting: 1, 2 (V/peace), 3, 4, or 5 extended fingers
  - OK sign (thumb-index circle + 3 fingers extended)
  - Sideways point (pointing left/right toward a neighbor's sheet)
  - Thumbs up / thumbs down confirmation signal

Uses MediaPipe Tasks API (`mediapipe.tasks.python.vision.HandLandmarker`, compatible with 0.10.33+).
Pure geometric rotation-invariant classification (`tip_dist > pip_dist * ratio`) keeps tests
deterministic and CPU latency low (~17ms amortized when sampled every 3rd frame).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

# Standard MediaPipe 21-point hand skeleton connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # pinky + palm
)

_GESTURE_HUMAN: dict[str, str] = {
    "1_finger": "1 finger raised (MCQ Option A / pointer signal)",
    "2_fingers": "2 fingers / V-sign (MCQ Option B signal)",
    "3_fingers": "3 fingers raised (MCQ Option C signal)",
    "4_fingers": "4 fingers raised (MCQ Option D signal)",
    "open_palm": "5 fingers / open palm (signal / stop cue)",
    "ok_sign": "OK hand sign (thumb-index circle confirmation)",
    "sideways_point": "Sideways finger point (pointing toward neighbor/sheet)",
    "thumbs_signal": "Thumbs up/down confirmation signal",
}


@dataclass
class HandObservation:
    """Single detected hand with pixel landmarks, ROI box, and raw classified gesture."""

    landmarks_px: list[tuple[int, int]]
    roi_box: tuple[float, float, float, float]
    gesture: str  # "none" or one of _GESTURE_HUMAN keys
    extended_count: int
    hold_seconds: float = 0.0


@dataclass
class HandSignalEvent:
    """Sustained exam-signaling gesture event promoted to Stage-1/Stage-2 VLM."""

    gesture: str
    reason: str
    score: float
    roi_box: tuple[float, float, float, float]
    hold_seconds: float


@dataclass
class HandGestureSnapshot:
    """Per-frame summary of visible hands and any newly triggered signaling event."""

    hands: list[HandObservation] = field(default_factory=list)
    active_label: str = "none"
    active_hold_seconds: float = 0.0
    event: HandSignalEvent | None = None


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def classify_hand_landmarks(
    pts: Sequence[tuple[float, float]],
) -> tuple[str, int]:
    """Classify 21 normalized (x, y) hand landmarks into an exam signaling gesture.

    Rotation-invariant: checks whether each fingertip sits farther from the wrist/palm
    than its middle knuckle (PIP), rather than fragile upright-only `y_tip < y_pip`.
    """
    if len(pts) < 21:
        return "none", 0

    wrist = pts[0]
    palm_size = max(1e-4, _dist(wrist, pts[9]))

    # Index(8/6), Middle(12/10), Ring(16/14), Pinky(20/18)
    finger_specs = ((8, 6), (12, 10), (16, 14), (20, 18))
    ext: list[bool] = []
    for tip_i, pip_i in finger_specs:
        d_tip = _dist(wrist, pts[tip_i])
        d_pip = _dist(wrist, pts[pip_i])
        ext.append(d_tip > d_pip * 1.14 and (d_tip - d_pip) > 0.14 * palm_size)

    idx_ext, mid_ext, rng_ext, pnk_ext = ext
    four_count = sum(ext)

    # Thumb extension measured relative to index MCP (landmark 5) and pinky MCP (landmark 17)
    d_thumb_to_idx_mcp = _dist(pts[4], pts[5])
    d_thumb_ip_to_idx_mcp = _dist(pts[3], pts[5])
    d_thumb_to_pnk_mcp = _dist(pts[4], pts[17])
    d_thumb_ip_to_pnk_mcp = _dist(pts[3], pts[17])
    thumb_ext = (
        d_thumb_to_pnk_mcp > d_thumb_ip_to_pnk_mcp * 1.10
        and d_thumb_to_idx_mcp > max(d_thumb_ip_to_idx_mcp * 1.05, 0.42 * palm_size)
    )

    total_ext = four_count + (1 if thumb_ext else 0)

    # 1. OK sign: thumb tip pinched close to index tip while remaining 3 fingers extended
    pinch_dist = _dist(pts[4], pts[8])
    if pinch_dist <= 0.36 * palm_size and mid_ext and rng_ext and pnk_ext:
        return "ok_sign", total_ext

    # 2. Thumbs up/down: only thumb clearly extended, all 4 fingers curled
    if thumb_ext and four_count == 0:
        return "thumbs_signal", 1

    # 3. Sideways point: only index extended, pointing strongly horizontally
    if idx_ext and not mid_ext and not rng_ext and not pnk_ext:
        dx = abs(pts[8][0] - pts[5][0])
        dy = abs(pts[8][1] - pts[5][1])
        if dx >= max(0.35 * palm_size, 1.35 * dy):
            return "sideways_point", 1
        return "1_finger", 1

    # 4. Exact MCQ finger counts (2..5)
    if four_count == 2 and idx_ext and mid_ext and not rng_ext and not pnk_ext:
        return "2_fingers", 2
    if four_count == 3:
        return "3_fingers", 3
    if four_count == 4 and not thumb_ext:
        return "4_fingers", 4
    if four_count == 4 and thumb_ext:
        return "open_palm", 5

    # Closed fist / pen-holding grip / partial curl -> neutral
    return "none", total_ext


class HandGestureDetector:
    """Real-time MediaPipe 21-point hand-gesture cheating signal detector with hold debounce."""

    def __init__(
        self,
        *,
        model_path: str | Path = DEFAULT_HAND_MODEL_PATH,
        hold_seconds: float = 0.85,
        event_cooldown_seconds: float = 4.0,
        max_hands: int = 4,
        min_confidence: float = 0.45,
    ) -> None:
        self.model_path = Path(model_path)
        self.hold_seconds = float(hold_seconds)
        self.event_cooldown_seconds = float(event_cooldown_seconds)
        self.max_hands = int(max_hands)
        self.min_confidence = float(min_confidence)

        self._landmarker: Any = None
        self._mp: Any = None
        self._available = False
        self._last_snapshot = HandGestureSnapshot()
        self._gesture_since: dict[str, float] = {}
        self._last_seen_at: dict[str, float] = {}
        self._last_fired_at: dict[str, float] = {}

        self._init_landmarker()

    @property
    def available(self) -> bool:
        return self._available

    def _init_landmarker(self) -> None:
        if not self.model_path.exists():
            return
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision

            opts = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=self.max_hands,
                min_hand_detection_confidence=self.min_confidence,
                min_hand_presence_confidence=self.min_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(opts)
            self._mp = mp
            self._available = True
        except Exception:
            self._available = False

    def close(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    @property
    def last_snapshot(self) -> HandGestureSnapshot:
        return self._last_snapshot

    def update_from_observations(
        self,
        observations: list[HandObservation],
        *,
        now: float,
    ) -> HandGestureSnapshot:
        """Apply temporal hold debounce & per-gesture cooldown to raw hand classifications."""
        seen_now: set[str] = set()
        top_label = "none"
        top_hold = 0.0
        fired_event: HandSignalEvent | None = None

        for obs in observations:
            g = obs.gesture
            if g == "none":
                continue
            seen_now.add(g)
            self._last_seen_at[g] = now
            since = self._gesture_since.setdefault(g, now)
            hold = max(0.0, now - since)
            obs.hold_seconds = round(hold, 2)
            if hold >= top_hold:
                top_hold = hold
                top_label = g

            last_fired = self._last_fired_at.get(g, -1e9)
            if (
                fired_event is None
                and hold >= self.hold_seconds
                and (now - last_fired) >= self.event_cooldown_seconds
            ):
                self._last_fired_at[g] = now
                self._gesture_since.pop(g, None)
                desc = _GESTURE_HUMAN.get(g, g)
                fired_event = HandSignalEvent(
                    gesture=g,
                    reason=f"Suspicious finger gesture: {desc} held {hold:.1f}s",
                    score=0.76,
                    roi_box=obs.roi_box,
                    hold_seconds=round(hold, 2),
                )

        # Allow brief 0.45s gap across skipped frames before resetting hold timer
        for g in list(self._gesture_since.keys()):
            if g not in seen_now and (now - self._last_seen_at.get(g, 0.0)) > 0.45:
                self._gesture_since.pop(g, None)

        snap = HandGestureSnapshot(
            hands=observations,
            active_label=top_label,
            active_hold_seconds=round(top_hold, 2),
            event=fired_event,
        )
        self._last_snapshot = snap
        return snap

    def detect(self, frame_bgr: np.ndarray, *, now: float) -> HandGestureSnapshot:
        """Run MediaPipe 21-point hand detection on a clean BGR frame."""
        if not self._available or self._landmarker is None or self._mp is None:
            return HandGestureSnapshot()

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_img)

        observations: list[HandObservation] = []
        for lm_list in result.hand_landmarks or []:
            pts_norm = [(float(lm.x), float(lm.y)) for lm in lm_list]
            pts_px = [(int(round(lm.x * w)), int(round(lm.y * h))) for lm in lm_list]
            xs = [p[0] for p in pts_px]
            ys = [p[1] for p in pts_px]
            pad = max(18, int(0.25 * max(max(xs) - min(xs), max(ys) - min(ys))))
            roi = (
                float(max(0, min(xs) - pad)),
                float(max(0, min(ys) - pad)),
                float(min(w, max(xs) + pad)),
                float(min(h, max(ys) + pad)),
            )
            gesture, ext_cnt = classify_hand_landmarks(pts_norm)
            observations.append(
                HandObservation(
                    landmarks_px=pts_px,
                    roi_box=roi,
                    gesture=gesture,
                    extended_count=ext_cnt,
                )
            )
        return self.update_from_observations(observations, now=now)


def draw_hand_overlays(frame: np.ndarray, snapshot: HandGestureSnapshot) -> np.ndarray:
    """Render crisp 21-point hand landmarks and live gesture cue pills."""
    if not snapshot.hands:
        return frame
    for obs in snapshot.hands:
        col = (0, 220, 255) if obs.gesture != "none" else (148, 163, 184)
        for u, v in HAND_CONNECTIONS:
            if u < len(obs.landmarks_px) and v < len(obs.landmarks_px):
                cv2.line(frame, obs.landmarks_px[u], obs.landmarks_px[v], col, 2, cv2.LINE_AA)
        for pt in obs.landmarks_px:
            cv2.circle(frame, pt, 3, (255, 255, 255) if obs.gesture != "none" else col, -1)
        if obs.gesture != "none":
            x1, y1 = int(obs.roi_box[0]), int(obs.roi_box[1])
            label = f"GESTURE: {obs.gesture.upper()} ({obs.hold_seconds:.1f}s)"
            ty = max(66, y1 - 6)
            cv2.rectangle(frame, (x1, ty - 15), (min(frame.shape[1] - 4, x1 + len(label) * 8 + 8), ty + 4), (15, 23, 42), -1)
            cv2.putText(frame, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 220, 255), 1, cv2.LINE_AA)
    return frame

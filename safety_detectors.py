"""High-impact school safety detectors:
1) Crowd-Circle Pre-Fight Detector (catches occluded fights surrounded by 4+ bystanders).
2) Medical Fall / Collapse Detector (flags a student down and motionless >5s).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from detectors import KP_LEFT_HIP, KP_NOSE, KP_RIGHT_HIP, TrackedPerson


@dataclass
class SafetyEvent:
    """High-priority safety alert emitted by Crowd-Circle or Medical Fall detector."""

    kind: str  # "crowd_circle" or "medical_distress"
    reason: str
    score: float
    track_ids: list[int]
    roi_box: tuple[float, float, float, float]


def _angular_span_deg(angles_rad: list[float]) -> float:
    """Return total angular coverage around a centroid (360 minus largest gap)."""
    if len(angles_rad) < 3:
        return 0.0
    sorted_a = sorted((a + 2.0 * np.pi) % (2.0 * np.pi) for a in angles_rad)
    gaps = [sorted_a[i + 1] - sorted_a[i] for i in range(len(sorted_a) - 1)]
    gaps.append((2.0 * np.pi - sorted_a[-1]) + sorted_a[0])
    max_gap = max(gaps)
    return float(np.degrees(max(0.0, 2.0 * np.pi - max_gap)))


def _is_collapsed_pose(
    track: TrackedPerson,
    conf_min: float = 0.25,
    frame_width: int = 0,
    frame_height: int = 0,
) -> bool:
    bw = max(1.0, track.box[2] - track.box[0])
    bh = max(1.0, track.box[3] - track.box[1])
    # Guard against close-up seated webcam crops where head+shoulders span wide across bottom edge
    if frame_width > 0 and frame_height > 0:
        box_area_ratio = (bw * bh) / float(frame_width * frame_height)
        if box_area_ratio >= 0.38 and track.box[3] >= frame_height * 0.92:
            # Only treat as fallen if nose actually collapsed down to hip level
            if track.pose is not None and track.pose.shape[0] >= 13:
                nose = track.pose[KP_NOSE]
                hips = [float(track.pose[i][1]) for i in (KP_LEFT_HIP, KP_RIGHT_HIP) if track.pose[i][2] >= conf_min]
                if nose[2] >= conf_min and hips:
                    return abs(float(nose[1]) - sum(hips) / len(hips)) <= 0.18 * max(bw, bh)
            return False
    if (bw / bh) >= 1.25:
        return True
    if track.pose is not None and track.pose.shape[0] >= 13:
        nose = track.pose[KP_NOSE]
        lh, rh = track.pose[KP_LEFT_HIP], track.pose[KP_RIGHT_HIP]
        hips_y = [float(p[1]) for p in (lh, rh) if p[2] >= conf_min]
        if nose[2] >= conf_min and hips_y:
            hip_y = sum(hips_y) / len(hips_y)
            if abs(float(nose[1]) - hip_y) <= 0.18 * max(bw, bh):
                return True
    return False


class SafetyPrecursorDetector:
    """Detects crowd-ring fight occlusion and prolonged motionless falls/collapses."""

    def __init__(
        self,
        *,
        crowd_min_people: int = 4,
        crowd_radius_ratio: float = 0.30,
        crowd_min_span_deg: float = 190.0,
        crowd_hold_seconds: float = 0.8,
        fall_hold_seconds: float = 5.0,
        fall_motionless_speed: float = 0.06,
        enable_crowd_circle: bool = True,
    ) -> None:
        self.crowd_min_people = max(4, int(crowd_min_people))
        self.crowd_radius_ratio = float(crowd_radius_ratio)
        self.crowd_min_span_deg = float(crowd_min_span_deg)
        self.crowd_hold_seconds = float(crowd_hold_seconds)
        self.fall_hold_seconds = float(fall_hold_seconds)
        self.fall_motionless_speed = float(fall_motionless_speed)
        self.enable_crowd_circle = bool(enable_crowd_circle)

        self._crowd_since: float | None = None
        self._collapsed_since: dict[int, float] = {}
        self._baseline_height: dict[int, float] = {}

    def evaluate(
        self,
        tracks: Sequence[TrackedPerson],
        *,
        frame_width: int,
        frame_height: int = 0,
        now: float,
    ) -> SafetyEvent | None:
        fw = max(1.0, float(frame_width))
        active_ids = {t.track_id for t in tracks}
        self._collapsed_since = {
            k: v for k, v in self._collapsed_since.items() if k in active_ids
        }
        self._baseline_height = {
            k: v for k, v in self._baseline_height.items() if k in active_ids
        }

        # 1. Medical Fall / Collapse Detection (single person down + motionless >5s)
        for t in tracks:
            prev_h = self._baseline_height.get(t.track_id, t.height)
            if t.height > prev_h:
                self._baseline_height[t.track_id] = t.height
                prev_h = t.height
            else:
                self._baseline_height.setdefault(t.track_id, t.height)

            dropped_sharply = (
                t.height_drop_ratio >= 0.30
                or (prev_h > 40.0 and (t.height / prev_h) <= 0.62)
            )
            collapsed = dropped_sharply or _is_collapsed_pose(
                t, frame_width=frame_width, frame_height=frame_height
            )
            motionless = (
                t.speed_norm <= self.fall_motionless_speed
                and t.wrist_speed_ema <= 0.14
            )
            if collapsed and motionless:
                since = self._collapsed_since.get(t.track_id)
                if since is None:
                    self._collapsed_since[t.track_id] = now
                elif now - since >= self.fall_hold_seconds:
                    self._collapsed_since.pop(t.track_id, None)
                    return SafetyEvent(
                        kind="medical_distress",
                        reason=(
                            f"Medical fall/collapse alert: person #{t.track_id} "
                            f"down and motionless for {now - since:.1f}s"
                        ),
                        score=0.92,
                        track_ids=[t.track_id],
                        roi_box=t.box,
                    )
            else:
                self._collapsed_since.pop(t.track_id, None)

        # 2. Crowd-Circle Pre-Fight Detector (4+ converging in tight ring around center)
        if not self.enable_crowd_circle:
            self._crowd_since = None
            return None
        if len(tracks) >= self.crowd_min_people:
            xs = [t.center[0] for t in tracks]
            ys = [t.center[1] for t in tracks]
            cx, cy = float(np.median(xs)), float(np.median(ys))
            max_rad = fw * self.crowd_radius_ratio

            ring_members = [
                t for t in tracks
                if float(np.hypot(t.center[0] - cx, t.center[1] - cy)) <= max_rad
            ]
            if len(ring_members) >= self.crowd_min_people:
                angles = [
                    float(np.arctan2(t.center[1] - cy, t.center[0] - cx))
                    for t in ring_members
                ]
                span_deg = _angular_span_deg(angles)

                # Count members facing or moving radially inward toward the ring center
                inward_count = 0
                for t in ring_members:
                    rx, ry = cx - t.center[0], cy - t.center[1]
                    rnorm = float(np.hypot(rx, ry))
                    if rnorm < 1.0:
                        inward_count += 1
                        continue
                    dot_vel = t.velocity[0] * (rx / rnorm) + t.velocity[1] * (ry / rnorm)
                    if dot_vel >= -10.0:
                        inward_count += 1

                if span_deg >= self.crowd_min_span_deg and inward_count >= self.crowd_min_people - 1:
                    if self._crowd_since is None:
                        self._crowd_since = now
                    elif now - self._crowd_since >= self.crowd_hold_seconds:
                        self._crowd_since = None
                        roi = (
                            min(t.box[0] for t in ring_members),
                            min(t.box[1] for t in ring_members),
                            max(t.box[2] for t in ring_members),
                            max(t.box[3] for t in ring_members),
                        )
                        return SafetyEvent(
                            kind="crowd_circle",
                            reason=(
                                f"Crowd-circle pre-fight formation: {len(ring_members)} students "
                                f"converging around occluded center (span={span_deg:.0f}°)"
                            ),
                            score=0.84,
                            track_ids=[t.track_id for t in ring_members],
                            roi_box=roi,
                        )
                    return None
        self._crowd_since = None
        return None


def draw_safety_overlay(frame: np.ndarray, event: SafetyEvent | None) -> np.ndarray:
    if event is None:
        return frame
    col = (255, 0, 128) if event.kind == "medical_distress" else (0, 69, 255)
    x1, y1, x2, y2 = [int(round(v)) for v in event.roi_box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), col, 3, cv2.LINE_AA)
    cv2.putText(
        frame,
        event.kind.upper(),
        (x1 + 4, max(62, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        col,
        2,
        cv2.LINE_AA,
    )
    return frame

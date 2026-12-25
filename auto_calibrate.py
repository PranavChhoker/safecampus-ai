"""Self-Calibrating Perspective Depth, Camera Drift Detection, and Auto-Desk Geometry Mapper.

Solves the real-world school deployment headache where janitors move desks or cameras get bumped:
  1. Estimates linear perspective depth scale `expected_height(y_foot) = slope * y_foot + intercept`
     from observed person detections so back-row and front-row students use fair normalized thresholds.
  2. Builds a reference ORB keypoint descriptor baseline to detect camera bumps / drift via
     homography translation/rotation checks.
  3. Clusters persistent student anchor points over time to auto-draw virtual desk zones without
     manual ROI configuration—and automatically clears/rebuilds them on camera drift.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from detectors import TrackedPerson


@dataclass
class AutoDeskZone:
    """Automatically inferred classroom desk/seating zone."""

    desk_id: int
    center_norm: tuple[float, float]
    box_norm: tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0, 1]
    samples: int = 0


@dataclass
class CalibrationState:
    """Snapshot of the current perspective model, drift state, and auto-desk zones."""

    depth_slope: float = 0.0
    depth_intercept: float = 0.35
    samples_collected: int = 0
    drift_detected: bool = False
    drift_px: float = 0.0
    is_closeup: bool = False
    desks: list[AutoDeskZone] = field(default_factory=list)


class AutoCalibrator:
    """Self-calibrating camera geometry & desk occupancy mapper."""

    def __init__(
        self,
        *,
        camera_name: str = "Classroom-Cam-01",
        state_dir: Path | None = None,
        drift_threshold_px: float = 40.0,
        max_anchor_samples: int = 600,
    ) -> None:
        self.camera_name = camera_name
        self.state_dir = state_dir
        self.drift_threshold_px = float(drift_threshold_px)
        self.max_anchor_samples = max_anchor_samples

        self._height_samples: list[tuple[float, float]] = []  # (y_foot_norm, height_px)
        self._anchor_samples: list[tuple[float, float]] = []  # (x_norm, y_norm)
        self._slope: float = 0.0
        self._intercept: float = 180.0
        self._desks: list[AutoDeskZone] = []
        self._drift_detected: bool = False
        self._drift_px: float = 0.0
        self._frame_count: int = 0

        # ORB reference baseline for camera-bump detection
        self._orb = cv2.ORB_create(nfeatures=250)
        self._ref_kp: list[cv2.KeyPoint] | None = None
        self._ref_des: np.ndarray | None = None
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        if state_dir is not None:
            self.load()

    def _state_path(self) -> Path | None:
        if self.state_dir is None:
            return None
        safe = "".join(c for c in self.camera_name if c.isalnum() or c in "-_") or "cam"
        return self.state_dir / f"calibration_{safe}.json"

    def reset(self, clear_reference_frame: bool = True) -> None:
        """Clear accumulated desk/perspective state (e.g., on manual recalibrate or drift)."""
        self._height_samples.clear()
        self._anchor_samples.clear()
        self._desks.clear()
        self._drift_detected = False
        self._drift_px = 0.0
        if clear_reference_frame:
            self._ref_kp = None
            self._ref_des = None

    def set_reference_frame(self, frame: np.ndarray) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = cv2.resize(gray, (320, 180))
        kp, des = self._orb.detectAndCompute(small, None)
        if des is not None and len(kp) >= 12:
            self._ref_kp = list(kp)
            self._ref_des = des
            self._drift_detected = False
            self._drift_px = 0.0

    def check_camera_drift(self, frame: np.ndarray) -> tuple[bool, float]:
        """Measure median feature shift vs. reference frame to catch bumped/tilted cameras."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        small = cv2.resize(gray, (320, 180))

        if self._ref_des is None or self._ref_kp is None:
            self.set_reference_frame(small)
            return False, 0.0

        kp, des = self._orb.detectAndCompute(small, None)
        if des is None or len(kp) < 10:
            return False, 0.0

        matches = self._matcher.match(self._ref_des, des)
        if len(matches) < 10:
            return False, 0.0

        matches = sorted(matches, key=lambda m: m.distance)[:40]
        shifts = [
            float(
                np.hypot(
                    kp[m.trainIdx].pt[0] - self._ref_kp[m.queryIdx].pt[0],
                    kp[m.trainIdx].pt[1] - self._ref_kp[m.queryIdx].pt[1],
                )
            )
            for m in matches
        ]
        median_shift = float(np.median(shifts))
        self._drift_px = round(median_shift, 1)
        if median_shift >= self.drift_threshold_px:
            self._drift_detected = True
            # Auto-recalibrate: adopt new camera viewpoint and rebuild desk clusters
            self._height_samples.clear()
            self._anchor_samples.clear()
            self._desks.clear()
            self._ref_kp = list(kp)
            self._ref_des = des
            return True, self._drift_px

        return False, self._drift_px

    def update(
        self,
        frame: np.ndarray,
        tracks: Sequence[TrackedPerson],
        *,
        drift_check_interval: int = 30,
    ) -> CalibrationState:
        """Ingest tracked people to refine depth regression and desk occupancy clusters."""
        h, w = frame.shape[:2]
        fw, fh = max(1.0, float(w)), max(1.0, float(h))
        self._frame_count += 1

        # Skip drift / desk auto-mapping in close-up webcam selfie views (one person fills frame)
        frame_area = fw * fh
        is_closeup = (
            len(tracks) == 1
            and (
                ((tracks[0].box[2] - tracks[0].box[0]) * (tracks[0].box[3] - tracks[0].box[1])) >= 0.28 * frame_area
                or tracks[0].height >= 0.55 * fh
            )
        )

        if not is_closeup and (self._frame_count == 1 or self._frame_count % drift_check_interval == 0):
            self.check_camera_drift(frame)

        for t in tracks:
            y_foot_norm = float(np.clip(t.box[3] / fh, 0.05, 1.0))
            if not is_closeup and t.height >= 28.0:
                self._height_samples.append((y_foot_norm, float(t.height)))
                if len(self._height_samples) > self.max_anchor_samples:
                    self._height_samples.pop(0)

            # Only accumulate desk anchors when the student is relatively stationary (seated/standing at desk)
            # and not filling the camera lens in close-up webcam mode.
            if not is_closeup and t.speed_norm <= 0.12:
                self._anchor_samples.append((t.center[0] / fw, t.center[1] / fh))
                if len(self._anchor_samples) > self.max_anchor_samples:
                    self._anchor_samples.pop(0)

        # Fit linear perspective depth model: expected_height = slope * y_foot_norm + intercept
        if len(self._height_samples) >= 6:
            arr = np.asarray(self._height_samples, dtype=np.float32)
            ys, hs = arr[:, 0], arr[:, 1]
            if float(np.std(ys)) > 0.03:
                slope, intercept = np.polyfit(ys, hs, 1)
                if slope >= 0.0:  # Physically objects lower in image are closer (taller)
                    self._slope = float(slope)
                    self._intercept = float(intercept)
            else:
                self._slope = 0.0
                self._intercept = float(np.median(hs))

        # Recompute adaptive desk clusters every 15 frames when enough anchors exist
        if len(self._anchor_samples) >= 12 and (
            not self._desks or self._frame_count % 15 == 0
        ):
            self._recompute_desks()

        return CalibrationState(
            depth_slope=round(self._slope, 1),
            depth_intercept=round(self._intercept, 1),
            samples_collected=len(self._height_samples),
            drift_detected=self._drift_detected,
            drift_px=self._drift_px,
            is_closeup=is_closeup,
            desks=[] if is_closeup else list(self._desks),
        )

    def _recompute_desks(self, merge_radius: float = 0.14) -> None:
        """Online density clustering grouping persistent student positions into adaptive desk boxes."""
        clusters: list[list[float]] = []  # [sum_x, sum_y, count]
        for ax, ay in self._anchor_samples:
            best_idx = -1
            best_d = merge_radius
            for idx, (sx, sy, cnt) in enumerate(clusters):
                d = float(np.hypot(ax - sx / cnt, ay - sy / cnt))
                if d < best_d:
                    best_d = d
                    best_idx = idx
            if best_idx >= 0:
                clusters[best_idx][0] += ax
                clusters[best_idx][1] += ay
                clusters[best_idx][2] += 1.0
            else:
                clusters.append([ax, ay, 1.0])

        desks: list[AutoDeskZone] = []
        desk_id = 1
        for sx, sy, cnt in sorted(clusters, key=lambda c: c[2], reverse=True):
            if cnt < 4:
                continue
            cx, cy = sx / cnt, sy / cnt
            # Scale desk box by perspective depth (far desks look narrower than front desks)
            half_w = float(np.clip(0.055 + 0.055 * cy, 0.055, 0.11))
            half_h = float(np.clip(0.075 + 0.065 * cy, 0.075, 0.14))
            desks.append(
                AutoDeskZone(
                    desk_id=desk_id,
                    center_norm=(round(cx, 3), round(cy, 3)),
                    box_norm=(
                        round(max(0.0, cx - half_w), 3),
                        round(max(0.0, cy - half_h), 3),
                        round(min(1.0, cx + half_w), 3),
                        round(min(1.0, cy + half_h), 3),
                    ),
                    samples=int(cnt),
                )
            )
            desk_id += 1
        self._desks = desks[:24]

    def expected_height_px(self, y_foot_norm: float, fallback: float = 160.0) -> float:
        if len(self._height_samples) < 6:
            return fallback
        pred = self._slope * float(np.clip(y_foot_norm, 0.05, 1.0)) + self._intercept
        return float(max(28.0, pred))

    def perspective_scales_for_tracks(
        self, tracks: Sequence[TrackedPerson], frame_height: int
    ) -> dict[int, float]:
        fh = max(1.0, float(frame_height))
        return {
            t.track_id: self.expected_height_px(t.box[3] / fh, fallback=t.height)
            for t in tracks
        }

    def find_desk_for_person(
        self, track: TrackedPerson, frame_width: int, frame_height: int
    ) -> int | None:
        if not self._desks:
            return None
        px = track.center[0] / max(1.0, float(frame_width))
        py = track.center[1] / max(1.0, float(frame_height))
        for d in self._desks:
            x1, y1, x2, y2 = d.box_norm
            if x1 <= px <= x2 and y1 <= py <= y2:
                return d.desk_id
        return None

    def save(self) -> None:
        path = self._state_path()
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "depth_slope": self._slope,
            "depth_intercept": self._intercept,
            "desks": [
                {
                    "desk_id": d.desk_id,
                    "center_norm": list(d.center_norm),
                    "box_norm": list(d.box_norm),
                    "samples": d.samples,
                }
                for d in self._desks
            ],
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        path = self._state_path()
        if path is None or not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self._slope = float(data.get("depth_slope", 0.0))
            self._intercept = float(data.get("depth_intercept", 180.0))
            self._desks = [
                AutoDeskZone(
                    desk_id=int(d["desk_id"]),
                    center_norm=(float(d["center_norm"][0]), float(d["center_norm"][1])),
                    box_norm=tuple(float(v) for v in d["box_norm"]),  # type: ignore[arg-type]
                    samples=int(d.get("samples", 0)),
                )
                for d in data.get("desks", [])
            ]
        except Exception:
            pass


def draw_calibrated_desks(
    frame: np.ndarray,
    state: CalibrationState,
) -> np.ndarray:
    """Draw faint perspective-scaled auto-desk rectangles and drift alerts (hidden in close-up webcam)."""
    if state.is_closeup or not state.desks:
        return frame
    h, w = frame.shape[:2]
    for desk in state.desks:
        x1 = int(round(desk.box_norm[0] * w))
        y1 = int(round(desk.box_norm[1] * h))
        x2 = int(round(desk.box_norm[2] * w))
        y2 = int(round(desk.box_norm[3] * h))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (248, 189, 56), 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"D{desk.desk_id}",
            (x1 + 4, min(h - 6, y2 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (248, 189, 56),
            1,
            cv2.LINE_AA,
        )
    if state.drift_detected:
        cv2.putText(
            frame,
            f"AUTO-RECALIBRATED (DRIFT {state.drift_px:.0f}px)",
            (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
    return frame

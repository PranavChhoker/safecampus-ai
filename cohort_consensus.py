"""Cohort-Relative Kinematic Consensus & Lag-Correlated Collusion Engine.

Novel, zero-schedule, zero-biometric surveillance primitive that treats the *live room itself*
as an unsupervised counterfactual baseline:

1. **Dynamic Classroom Regime Inference (Zero Timetable Required):**
   Computes robust Median / MAD (Median Absolute Deviation) behavioral norms across all visible
   students on [head_yaw, wrist_speed, body_speed, raised_arm] to classify the room into:
   - "empty" / "insufficient_cohort" (< 3 students)
   - "focused_exam" (low median yaw, low median motion, tight dispersion)
   - "class_transition" (high cohort-wide motion or synchronized head turn — e.g., bell rings,
     teacher pointing to whiteboard, packing up, fire drill)
   - "group_activity" (moderate/high motion & yaw spread across peers)

2. **Peer-Divergence Outlier Suppression & Boosting:**
   - When the room enters `class_transition` or `group_activity`, isolated exam/peeping false
     alarms are automatically dampened (preventing 20 alerts when a teacher calls attention!).
   - During `focused_exam`, a single student diverging sharply from the live peer median
     receives a calibrated Robust Z-score boost (`outlier_z >= 3.0`) sent straight to Gemini.

3. **Lag-Correlated Collusion Detection (Turn-Taking Pair Synchrony):**
   Detects *coordinated* cheating between two students even when neither crosses a static angle
   threshold alone — by computing normalized time-lagged cross-correlation across their recent
   head-yaw and wrist-activity series (and subtracting the cohort background correlation!).
   Catches alternating peek-and-signal loops (A glances at t, B responds at t+0.4s..1.6s).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from detectors import TrackedPerson


@dataclass
class CollusionPair:
    """Two students showing statistically elevated turn-taking synchrony vs. cohort."""

    person_a: int
    person_b: int
    correlation: float
    lag_seconds: float
    cohort_baseline_corr: float
    excess_synchrony: float
    pt_a: tuple[int, int]
    pt_b: tuple[int, int]


@dataclass
class CohortSnapshot:
    """Live unsupervised classroom consensus & anomaly attribution readout."""

    room_regime: str = "insufficient_cohort"
    cohort_size: int = 0
    median_yaw: float = 0.0
    median_body_speed: float = 0.0
    median_wrist_speed: float = 0.0
    suppression_factor: float = 1.0  # < 1.0 suppresses false alarms during transitions
    top_outlier_id: int | None = None
    top_outlier_z: float = 0.0
    outlier_scores: dict[int, float] = field(default_factory=dict)
    collusion_pairs: list[CollusionPair] = field(default_factory=list)
    summary: str = "Waiting for classroom cohort (>=3 students)."


def _robust_mad(values: np.ndarray, floor: float) -> float:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return max(floor, 1.4826 * mad)


def _max_lag_corr(
    a: np.ndarray, b: np.ndarray, max_lag_steps: int
) -> tuple[float, int]:
    """Compute peak positive Pearson cross-correlation across lags in [-max_lag, +max_lag]."""
    if a.size < 8 or b.size < 8:
        return 0.0, 0
    a_c = a - float(np.mean(a))
    b_c = b - float(np.mean(b))
    std_a = float(np.std(a_c))
    std_b = float(np.std(b_c))
    if std_a < 1e-4 or std_b < 1e-4:
        return 0.0, 0

    best_r = 0.0
    best_lag = 0
    n = min(a_c.size, b_c.size)
    for lag in range(-max_lag_steps, max_lag_steps + 1):
        if lag >= 0:
            x = a_c[: n - lag]
            y = b_c[lag:n]
        else:
            x = a_c[-lag:n]
            y = b_c[: n + lag]
        if x.size < 6:
            continue
        denom = float(np.linalg.norm(x) * np.linalg.norm(y))
        if denom < 1e-6:
            continue
        r = float(np.dot(x, y) / denom)
        if r > best_r:
            best_r = r
            best_lag = lag
    return best_r, best_lag


class CohortConsensusEngine:
    """Unsupervised counterfactual peer-baseline & coordinated collusion detector."""

    def __init__(
        self,
        *,
        history_len: int = 24,
        max_lag_steps: int = 5,
        min_cohort_size: int = 3,
        outlier_z_threshold: float = 3.2,
        collusion_corr_threshold: float = 0.72,
        collusion_excess_threshold: float = 0.35,
    ) -> None:
        self.history_len = max(10, int(history_len))
        self.max_lag_steps = max(1, int(max_lag_steps))
        self.min_cohort_size = max(3, int(min_cohort_size))
        self.outlier_z_threshold = float(outlier_z_threshold)
        self.collusion_corr_threshold = float(collusion_corr_threshold)
        self.collusion_excess_threshold = float(collusion_excess_threshold)

        # Per-track rolling time-series of (ts, composite_activity_signal)
        self._series: dict[int, deque[tuple[float, float]]] = {}
        self._last_seen: dict[int, float] = {}
        self._collusion_hits: dict[tuple[int, int], int] = {}

    def _estimate_dt(self, series_a: Sequence[tuple[float, float]], series_b: Sequence[tuple[float, float]]) -> float:
        dts = []
        for s in (series_a, series_b):
            if len(s) >= 2:
                dts.append(s[-1][0] - s[0][0])
                span = s[-1][0] - s[0][0]
                if span > 1e-4:
                    return span / max(1, len(s) - 1)
        return 0.2

    def update(
        self,
        tracks: Sequence[TrackedPerson],
        *,
        now: float,
    ) -> CohortSnapshot:
        """Update peer baseline & detect outliers and coordinated turn-taking pairs."""
        active_ids = {t.track_id for t in tracks}
        for tid in list(self._last_seen.keys()):
            if tid not in active_ids and (now - self._last_seen[tid]) > 2.0:
                self._series.pop(tid, None)
                self._last_seen.pop(tid, None)

        # Update per-track kinematic activity signal (combines head yaw + smoothed wrist speed)
        for t in tracks:
            sig = float(abs(t.head_yaw_ema) + 0.65 * t.wrist_speed_ema + 0.45 * t.speed_norm)
            buf = self._series.setdefault(t.track_id, deque(maxlen=self.history_len))
            buf.append((now, sig))
            self._last_seen[t.track_id] = now

        n = len(tracks)
        if n == 0:
            return CohortSnapshot(room_regime="empty", cohort_size=0, summary="Room empty.")
        if n < self.min_cohort_size:
            return CohortSnapshot(
                room_regime="insufficient_cohort",
                cohort_size=n,
                summary=f"Cohort too small ({n}<{self.min_cohort_size}) for peer consensus.",
            )

        yaws = np.array([abs(t.head_yaw_ema) for t in tracks], dtype=np.float32)
        ws = np.array([t.wrist_speed_ema for t in tracks], dtype=np.float32)
        bs = np.array([t.speed_norm for t in tracks], dtype=np.float32)
        raised = np.array([1.0 if t.raised_arm else 0.0 for t in tracks], dtype=np.float32)

        med_yaw = float(np.median(yaws))
        med_ws = float(np.median(ws))
        med_bs = float(np.median(bs))
        frac_raised = float(np.mean(raised))

        mad_yaw = _robust_mad(yaws, floor=0.07)
        mad_ws = _robust_mad(ws, floor=0.08)
        mad_bs = _robust_mad(bs, floor=0.05)

        # 1. Zero-schedule classroom regime inference
        if med_bs >= 0.14 or frac_raised >= 0.55:
            regime = "class_transition"
            suppression = 0.25  # strongly dampen exam/peeping false alarms during dismissal/drills
        elif med_yaw >= 0.30 and float(np.std(yaws)) <= 0.15:
            # Everyone turned together (e.g., watching teacher or whiteboard!)
            regime = "class_transition"
            suppression = 0.30
        elif med_ws >= 0.24 or med_yaw >= 0.25:
            regime = "group_activity"
            suppression = 0.55
        else:
            regime = "focused_exam"
            suppression = 1.0

        # 2. Robust MAD peer-divergence Z-score per student
        outlier_scores: dict[int, float] = {}
        top_id: int | None = None
        top_z = 0.0
        for t in tracks:
            z_yaw = max(0.0, (abs(t.head_yaw_ema) - med_yaw) / mad_yaw)
            z_ws = max(0.0, (t.wrist_speed_ema - med_ws) / mad_ws)
            z_bs = max(0.0, (t.speed_norm - med_bs) / mad_bs)
            # Combine dominant divergence channels
            z = float(np.sqrt(0.45 * z_yaw**2 + 0.35 * z_ws**2 + 0.20 * z_bs**2))
            outlier_scores[t.track_id] = round(z, 2)
            if z > top_z:
                top_z = z
                top_id = t.track_id

        # 3. Pairwise lag-correlated collusion detection minus room background correlation
        ready = [t for t in tracks if len(self._series.get(t.track_id, ())) >= 10]
        raw_pairs: list[tuple[TrackedPerson, TrackedPerson, float, int, float]] = []
        for i in range(len(ready)):
            ta = ready[i]
            sa = self._series[ta.track_id]
            arr_a = np.array([v for _, v in sa], dtype=np.float32)
            for j in range(i + 1, len(ready)):
                tb = ready[j]
                sb = self._series[tb.track_id]
                arr_b = np.array([v for _, v in sb], dtype=np.float32)
                min_len = min(arr_a.size, arr_b.size)
                r, lag = _max_lag_corr(arr_a[-min_len:], arr_b[-min_len:], self.max_lag_steps)
                dt = self._estimate_dt(sa, sb)
                raw_pairs.append((ta, tb, r, lag, lag * dt))

        all_corrs = np.array([p[2] for p in raw_pairs], dtype=np.float32) if raw_pairs else np.array([0.0], dtype=np.float32)
        baseline_corr = float(np.median(all_corrs))

        collusion_pairs: list[CollusionPair] = []
        seen_keys: set[tuple[int, int]] = set()
        for ta, tb, r, _lag, lag_sec in raw_pairs:
            excess = r - baseline_corr
            key = (min(ta.track_id, tb.track_id), max(ta.track_id, tb.track_id))
            seen_keys.add(key)
            if (
                regime == "focused_exam"
                and r >= self.collusion_corr_threshold
                and excess >= self.collusion_excess_threshold
            ):
                hits = self._collusion_hits.get(key, 0) + 1
                self._collusion_hits[key] = hits
                if hits >= 2:
                    collusion_pairs.append(
                        CollusionPair(
                            person_a=ta.track_id,
                            person_b=tb.track_id,
                            correlation=round(r, 2),
                            lag_seconds=round(lag_sec, 2),
                            cohort_baseline_corr=round(baseline_corr, 2),
                            excess_synchrony=round(excess, 2),
                            pt_a=(int(ta.center[0]), int(ta.center[1])),
                            pt_b=(int(tb.center[0]), int(tb.center[1])),
                        )
                    )
            else:
                self._collusion_hits.pop(key, None)

        self._collusion_hits = {k: v for k, v in self._collusion_hits.items() if k in seen_keys}
        collusion_pairs.sort(key=lambda c: c.excess_synchrony, reverse=True)

        if collusion_pairs:
            c0 = collusion_pairs[0]
            summary = (
                f"Cohort={regime} ({n} students) | COLLUSION LINK ID{c0.person_a}<->ID{c0.person_b} "
                f"(r={c0.correlation:.2f}, excess=+{c0.excess_synchrony:.2f}, lag={c0.lag_seconds:.2f}s)"
            )
        elif top_id is not None and top_z >= self.outlier_z_threshold and regime == "focused_exam":
            summary = (
                f"Cohort={regime} ({n} students) | Outlier ID{top_id} diverges {top_z:.1f}σ from peers"
            )
        else:
            summary = (
                f"Cohort={regime} ({n} students) | supp={suppression:.2f}x | max_z={top_z:.1f}σ"
            )

        return CohortSnapshot(
            room_regime=regime,
            cohort_size=n,
            median_yaw=round(med_yaw, 2),
            median_body_speed=round(med_bs, 2),
            median_wrist_speed=round(med_ws, 2),
            suppression_factor=suppression,
            top_outlier_id=top_id,
            top_outlier_z=round(top_z, 2),
            outlier_scores=outlier_scores,
            collusion_pairs=collusion_pairs[:4],
            summary=summary,
        )


def draw_cohort_overlays(frame: np.ndarray, snapshot: CohortSnapshot) -> np.ndarray:
    """Draw dashed-like cyan/magenta links for lag-correlated colluding student pairs."""
    for cp in snapshot.collusion_pairs:
        col = (255, 0, 220)
        cv2.line(frame, cp.pt_a, cp.pt_b, col, 3, cv2.LINE_AA)
        mx = (cp.pt_a[0] + cp.pt_b[0]) // 2
        my = (cp.pt_a[1] + cp.pt_b[1]) // 2
        cv2.putText(
            frame,
            f"SYNC r={cp.correlation:.2f} lag={cp.lag_seconds:.1f}s",
            (mx - 48, max(54, my - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            col,
            2,
            cv2.LINE_AA,
        )
    return frame

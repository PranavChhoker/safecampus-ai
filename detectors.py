"""Godfather Stage-1 Edge Analytics: multi-object tracking, directional strike/recoil physics,
note-passing detection, per-track exam cues, restricted zones, privacy blur, and CLAHE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

# COCO object class IDs
CLS_PERSON = 0
CLS_LAPTOP = 63
CLS_CELL_PHONE = 67
CLS_BOOK = 73
CLS_SCISSORS = 76

# COCO 17-keypoint indices
KP_NOSE = 0
KP_LEFT_EYE = 1
KP_RIGHT_EYE = 2
KP_LEFT_EAR = 3
KP_RIGHT_EAR = 4
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12

# Trigger priority ranks (higher preempts lower cooldowns)
PRIORITY_LOW = 1
PRIORITY_MEDIUM = 2
PRIORITY_HIGH = 3
PRIORITY_CRITICAL = 4


@dataclass
class DetectionConfig:
    """Thresholds and toggles for Stage-1 local analytics."""

    exam_mode: bool = True
    fight_mode: bool = True
    detect_phones: bool = True
    detect_books_laptops: bool = True
    detect_peeping_hiding: bool = True
    fight_motion_threshold: float = 6.0
    fight_sustain_seconds: float = 0.45
    fight_score_threshold: float = 0.54
    wrist_speed_threshold: float = 0.85  # normalized frame-widths / second
    note_pass_distance_ratio: float = 0.085  # wrist-to-wrist proximity / frame_width
    peeping_hold_seconds: float = 2.8
    looking_down_hold_seconds: float = 2.5
    sleeping_hold_seconds: float = 6.0
    exam_sweep_seconds: float = 60.0
    restricted_zone: tuple[float, float, float, float] | None = None
    zone_dwell_seconds: float = 1.5
    object_confirm_frames: int = 1


@dataclass
class Stage1Decision:
    """Structured Stage-1 verdict with priority, track IDs, ROI, and telemetry."""

    trigger_reason: str | None = None
    category_hint: str = "none"
    priority: int = 0
    score: float = 0.0
    roi_box: tuple[float, float, float, float] | None = None
    track_ids: list[int] = field(default_factory=list)
    wrist_speed: float = 0.0
    strike_score: float = 0.0
    fight_score: float = 0.0
    active_tracks: int = 0
    in_restricted_zone: bool = False


@dataclass
class TrackedPerson:
    """Persistent tracked person carrying kinematics and per-identity event timers."""

    track_id: int
    box: tuple[float, float, float, float]
    center: tuple[float, float]
    height: float
    velocity: tuple[float, float] = (0.0, 0.0)  # px / sec
    speed_norm: float = 0.0  # frame-widths / sec
    wrists: tuple[tuple[float, float] | None, tuple[float, float] | None] = (None, None)
    wrist_velocities: tuple[tuple[float, float], tuple[float, float]] = (
        (0.0, 0.0),
        (0.0, 0.0),
    )
    wrist_speed_norm: float = 0.0
    wrist_speed_ema: float = 0.0
    head_yaw_ema: float = 0.0
    height_drop_ratio: float = 0.0
    raised_arm: bool = False
    pose: np.ndarray | None = None
    last_seen: float = 0.0
    hits: int = 1
    peeping_since: float | None = None
    looking_down_since: float | None = None
    sleeping_since: float | None = None
    zone_since: float | None = None


def bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    area_a = max(1.0, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1.0, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter_area / (area_a + area_b - inter_area)


def union_boxes(
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float, float, float] | None:
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def extract_roi_crop(
    frame: np.ndarray,
    roi_box: tuple[float, float, float, float] | None,
    pad_ratio: float = 0.20,
) -> np.ndarray:
    """Crop a padded Region-of-Interest around the flagged action or object."""
    if roi_box is None:
        return frame.copy()

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi_box
    bw = max(12.0, x2 - x1)
    bh = max(12.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio

    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(w, int(round(x2 + px)))
    cy2 = min(h, int(round(y2 + py)))

    if cx2 - cx1 < 32 or cy2 - cy1 < 32:
        return frame.copy()
    return frame[cy1:cy2, cx1:cx2].copy()


def enhance_low_light(frame: np.ndarray) -> np.ndarray:
    """Adaptive CLAHE luminance enhancement for dim or backlit classrooms."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def apply_privacy_blur(
    frame: np.ndarray,
    pose_keypoints: list[np.ndarray],
    conf_min: float = 0.25,
) -> np.ndarray:
    """Gaussian-blur detected head/face regions using pose facial keypoints."""
    if not pose_keypoints:
        return frame

    out = frame.copy()
    h, w = out.shape[:2]
    for kp in pose_keypoints:
        if kp.shape[0] < 7:
            continue
        face_pts = [
            kp[i] for i in (KP_NOSE, KP_LEFT_EYE, KP_RIGHT_EYE, KP_LEFT_EAR, KP_RIGHT_EAR)
            if kp[i][2] >= conf_min
        ]
        if not face_pts:
            continue
        xs = [float(p[0]) for p in face_pts]
        ys = [float(p[1]) for p in face_pts]
        span = max(24.0, max(xs) - min(xs), max(ys) - min(ys))
        pad = span * 0.75
        x1 = max(0, int(min(xs) - pad))
        y1 = max(0, int(min(ys) - pad))
        x2 = min(w, int(max(xs) + pad))
        y2 = min(h, int(max(ys) + pad))
        if x2 - x1 >= 12 and y2 - y1 >= 12:
            roi = out[y1:y2, x1:x2]
            k = max(15, ((x2 - x1) // 2) | 1)
            out[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    return out


def compute_motion_score(prev_gray: np.ndarray | None, curr_gray: np.ndarray) -> float:
    """Measure average pixel intensity change between consecutive frames."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 0.0
    return float(np.mean(cv2.absdiff(prev_gray, curr_gray)))


def _extract_wrists(
    keypoints: np.ndarray, conf_min: float = 0.3
) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    if keypoints.shape[0] < 11:
        return None, None
    lw_raw, rw_raw = keypoints[KP_LEFT_WRIST], keypoints[KP_RIGHT_WRIST]
    lw = (float(lw_raw[0]), float(lw_raw[1])) if lw_raw[2] >= conf_min else None
    rw = (float(rw_raw[0]), float(rw_raw[1])) if rw_raw[2] >= conf_min else None
    return lw, rw


def _has_raised_arm(keypoints: np.ndarray, conf_min: float = 0.3) -> bool:
    if keypoints.shape[0] < 11:
        return False
    ls, rs = keypoints[KP_LEFT_SHOULDER], keypoints[KP_RIGHT_SHOULDER]
    lw, rw = keypoints[KP_LEFT_WRIST], keypoints[KP_RIGHT_WRIST]
    shoulders_y = [float(p[1]) for p in (ls, rs) if p[2] >= conf_min]
    if not shoulders_y:
        return False
    shoulder_y = sum(shoulders_y) / len(shoulders_y)
    shoulder_width = (
        abs(float(ls[0]) - float(rs[0]))
        if ls[2] >= conf_min and rs[2] >= conf_min
        else 60.0
    )
    margin = max(12.0, 0.2 * shoulder_width)
    return any(
        w[2] >= conf_min and float(w[1]) <= shoulder_y + margin for w in (lw, rw)
    )


def _compute_head_yaw_score(keypoints: np.ndarray, conf_min: float = 0.3) -> float:
    """Return normalized sideways head turn ratio (>= 0.35 indicates strong glance)."""
    if keypoints.shape[0] < 7:
        return 0.0
    nose = keypoints[KP_NOSE]
    le, re = keypoints[KP_LEFT_EAR], keypoints[KP_RIGHT_EAR]
    ls, rs = keypoints[KP_LEFT_SHOULDER], keypoints[KP_RIGHT_SHOULDER]
    if nose[2] < conf_min or ls[2] < conf_min or rs[2] < conf_min:
        return 0.0
    shoulder_width = abs(float(ls[0]) - float(rs[0]))
    if shoulder_width < 15.0:
        return 0.0
    shoulder_mid_x = (float(ls[0]) + float(rs[0])) * 0.5
    offset = abs(float(nose[0]) - shoulder_mid_x) / shoulder_width
    one_ear_hidden = (le[2] >= conf_min) != (re[2] >= conf_min)
    return offset + (0.16 if one_ear_hidden and offset >= 0.18 else 0.0)


def _is_looking_down_or_hiding(keypoints: np.ndarray, conf_min: float = 0.3) -> bool:
    if keypoints.shape[0] < 13:
        return False
    nose = keypoints[KP_NOSE]
    ls, rs = keypoints[KP_LEFT_SHOULDER], keypoints[KP_RIGHT_SHOULDER]
    lw, rw = keypoints[KP_LEFT_WRIST], keypoints[KP_RIGHT_WRIST]
    lh, rh = keypoints[KP_LEFT_HIP], keypoints[KP_RIGHT_HIP]
    if ls[2] < conf_min or rs[2] < conf_min:
        return False
    shoulder_mid_y = (float(ls[1]) + float(rs[1])) * 0.5
    shoulder_width = max(20.0, abs(float(ls[0]) - float(rs[0])))
    head_down = nose[2] >= conf_min and (
        float(nose[1]) >= shoulder_mid_y + 0.02 * shoulder_width
    )
    hips_y = [float(p[1]) for p in (lh, rh) if p[2] >= conf_min]
    hands_low = False
    if hips_y:
        hip_y = sum(hips_y) / len(hips_y)
        visible_wrists = [w for w in (lw, rw) if w[2] >= conf_min]
        # Require all visible wrists low (or one hidden + one low) to avoid flagging normal desk writing
        if visible_wrists:
            low_count = sum(1 for w in visible_wrists if float(w[1]) >= hip_y - 0.1 * shoulder_width)
            hands_low = low_count == len(visible_wrists)
    return head_down and hands_low


def _is_head_slumped_sleeping(
    keypoints: np.ndarray, wrist_speed_ema: float, conf_min: float = 0.3
) -> bool:
    """Detect student slumped with head on/below shoulder plane and calm wrists."""
    if keypoints.shape[0] < 7 or wrist_speed_ema > 0.12:
        return False
    nose = keypoints[KP_NOSE]
    ls, rs = keypoints[KP_LEFT_SHOULDER], keypoints[KP_RIGHT_SHOULDER]
    if nose[2] < conf_min or ls[2] < conf_min or rs[2] < conf_min:
        return False
    shoulder_mid_y = (float(ls[1]) + float(rs[1])) * 0.5
    shoulder_width = max(20.0, abs(float(ls[0]) - float(rs[0])))
    return float(nose[1]) >= shoulder_mid_y + 0.08 * shoulder_width


def _match_pose_to_boxes(
    person_boxes: list[tuple[float, float, float, float]],
    pose_keypoints: list[np.ndarray],
) -> list[np.ndarray | None]:
    matched: list[np.ndarray | None] = [None] * len(person_boxes)
    if not person_boxes or not pose_keypoints:
        return matched

    kp_centers: list[tuple[float, float] | None] = []
    for kp in pose_keypoints:
        valid = kp[kp[:, 2] >= 0.25] if kp.shape[0] > 0 else np.empty((0, 3))
        if len(valid) > 0:
            kp_centers.append((float(np.mean(valid[:, 0])), float(np.mean(valid[:, 1]))))
        else:
            kp_centers.append(None)

    used_kp: set[int] = set()
    for idx, box in enumerate(person_boxes):
        bx = (box[0] + box[2]) * 0.5
        by = (box[1] + box[3]) * 0.5
        best_j = -1
        best_dist = float("inf")
        for j, kc in enumerate(kp_centers):
            if j in used_kp or kc is None:
                continue
            d = float(np.hypot(bx - kc[0], by - kc[1]))
            if d < best_dist:
                best_dist = d
                best_j = j
        if best_j >= 0 and best_dist <= max(box[2] - box[0], box[3] - box[1]):
            matched[idx] = pose_keypoints[best_j]
            used_kp.add(best_j)
    return matched


def _nearest_person_to_box(
    obj_box: tuple[float, float, float, float],
    tracks: list[TrackedPerson],
) -> TrackedPerson | None:
    if not tracks:
        return None
    ox = (obj_box[0] + obj_box[2]) * 0.5
    oy = (obj_box[1] + obj_box[3]) * 0.5
    return min(
        tracks,
        key=lambda t: float(np.hypot(ox - t.center[0], oy - t.center[1])),
    )


def _directional_fight_metrics(
    a: TrackedPerson,
    b: TrackedPerson,
    frame_width: int,
    wrist_speed_thresh: float,
) -> tuple[float, float]:
    """Compute (strike_score, recoil_score) distinguishing punches/shoves from calm hugs."""
    dx = b.center[0] - a.center[0]
    dy = b.center[1] - a.center[1]
    norm = float(np.hypot(dx, dy))
    if norm < 1.0:
        return 0.0, 0.0
    ux_ab, uy_ab = dx / norm, dy / norm
    ux_ba, uy_ba = -ux_ab, -uy_ab
    fw = max(1.0, float(frame_width))

    # Wrist velocity aimed from attacker toward target person
    max_toward = 0.0
    for wvx, wvy in a.wrist_velocities:
        proj = ((wvx * ux_ab + wvy * uy_ab) / fw)
        max_toward = max(max_toward, proj)
    for wvx, wvy in b.wrist_velocities:
        proj = ((wvx * ux_ba + wvy * uy_ba) / fw)
        max_toward = max(max_toward, proj)

    strike_score = min(1.0, max(0.0, max_toward) / max(0.15, wrist_speed_thresh * 0.8))

    # Recoil: person moving away from the other person rapidly
    recoil_b = (b.velocity[0] * ux_ab + b.velocity[1] * uy_ab) / fw
    recoil_a = (a.velocity[0] * ux_ba + a.velocity[1] * uy_ba) / fw
    recoil_score = min(1.0, max(0.0, max(recoil_a, recoil_b)) / 0.35)
    return strike_score, recoil_score


def _wrist_exchange_distance(
    a: TrackedPerson, b: TrackedPerson
) -> float | None:
    """Return smallest wrist-to-wrist pixel distance between two people, if visible."""
    dists = []
    for wa in a.wrists:
        if wa is None:
            continue
        for wb in b.wrists:
            if wb is None:
                continue
            dists.append(float(np.hypot(wa[0] - wb[0], wa[1] - wb[1])))
    return min(dists) if dists else None


class PersonTracker:
    """Greedy IoU + velocity-predicted centroid tracker maintaining per-person state."""

    def __init__(self, max_age_seconds: float = 1.2) -> None:
        self._tracks: dict[int, TrackedPerson] = {}
        self._next_id = 1
        self._max_age = max_age_seconds

    @property
    def active_tracks(self) -> list[TrackedPerson]:
        return list(self._tracks.values())

    def update(
        self,
        person_boxes: list[tuple[float, float, float, float]],
        matched_poses: list[np.ndarray | None],
        frame_width: int,
        now: float,
    ) -> list[TrackedPerson]:
        frame_w = max(1.0, float(frame_width))
        stale = [
            tid for tid, t in self._tracks.items() if now - t.last_seen > self._max_age
        ]
        for tid in stale:
            del self._tracks[tid]

        # 2-Stage ByteTrack-inspired association:
        # Stage A: High-IoU match locks persistent IDs cleanly through crowded overlap/fights
        iou_candidates: list[tuple[float, int, int]] = []
        for d_idx, box in enumerate(person_boxes):
            for tid, track in self._tracks.items():
                iou = bbox_iou(box, track.box)
                if iou >= 0.22:
                    iou_candidates.append((iou, d_idx, tid))
        iou_candidates.sort(key=lambda item: item[0], reverse=True)
        matched_det: dict[int, int] = {}
        used_tids: set[int] = set()
        for _, d_idx, tid in iou_candidates:
            if d_idx in matched_det or tid in used_tids:
                continue
            matched_det[d_idx] = tid
            used_tids.add(tid)

        # Stage B: Velocity-predicted centroid recovery for briefly occluded / fast-moving tracks
        rec_candidates: list[tuple[float, int, int]] = []
        for d_idx, box in enumerate(person_boxes):
            if d_idx in matched_det:
                continue
            cx = (box[0] + box[2]) * 0.5
            cy = (box[1] + box[3]) * 0.5
            for tid, track in self._tracks.items():
                if tid in used_tids:
                    continue
                dt = max(0.0, min(0.6, now - track.last_seen))
                pred_x = track.center[0] + track.velocity[0] * dt * 0.65
                pred_y = track.center[1] + track.velocity[1] * dt * 0.65
                dist_norm = float(np.hypot(cx - pred_x, cy - pred_y)) / frame_w
                iou = bbox_iou(box, track.box)
                if iou < 0.04 and dist_norm > 0.24:
                    continue
                score = iou * 2.0 + max(0.0, 1.0 - dist_norm / 0.24)
                rec_candidates.append((score, d_idx, tid))
        rec_candidates.sort(key=lambda item: item[0], reverse=True)
        for _, d_idx, tid in rec_candidates:
            if d_idx in matched_det or tid in used_tids:
                continue
            matched_det[d_idx] = tid
            used_tids.add(tid)

        active: list[TrackedPerson] = []
        for d_idx, (box, pose) in enumerate(zip(person_boxes, matched_poses)):
            cx = (box[0] + box[2]) * 0.5
            cy = (box[1] + box[3]) * 0.5
            height = max(1.0, box[3] - box[1])
            wrists = _extract_wrists(pose) if pose is not None else (None, None)
            raised = pose is not None and _has_raised_arm(pose)
            yaw = _compute_head_yaw_score(pose) if pose is not None else 0.0

            if d_idx in matched_det:
                t = self._tracks[matched_det[d_idx]]
                dt = max(1e-3, now - t.last_seen)
                vx = (cx - t.center[0]) / dt
                vy = (cy - t.center[1]) / dt
                speed_norm = float(np.hypot(vx, vy)) / frame_w

                w_vels = []
                w_speeds = []
                for cur_w, prev_w in zip(wrists, t.wrists):
                    if cur_w is not None and prev_w is not None:
                        wvx = (cur_w[0] - prev_w[0]) / dt
                        wvy = (cur_w[1] - prev_w[1]) / dt
                        w_vels.append((wvx, wvy))
                        w_speeds.append(float(np.hypot(wvx, wvy)) / frame_w)
                    else:
                        w_vels.append((0.0, 0.0))
                w_speed = max(w_speeds) if w_speeds else 0.0
                height_drop = max(0.0, (t.height - height) / max(1.0, t.height))

                # EMA-smoothed bbox reduces jitter while staying responsive to fast lunges
                t.box = (
                    0.75 * box[0] + 0.25 * t.box[0],
                    0.75 * box[1] + 0.25 * t.box[1],
                    0.75 * box[2] + 0.25 * t.box[2],
                    0.75 * box[3] + 0.25 * t.box[3],
                )
                t.center = (cx, cy)
                t.height = height
                t.velocity = (0.5 * t.velocity[0] + 0.5 * vx, 0.5 * t.velocity[1] + 0.5 * vy)
                t.speed_norm = speed_norm
                t.wrists = wrists
                t.wrist_velocities = (w_vels[0], w_vels[1])
                t.wrist_speed_norm = w_speed
                t.wrist_speed_ema = 0.45 * w_speed + 0.55 * t.wrist_speed_ema
                t.head_yaw_ema = 0.45 * yaw + 0.55 * t.head_yaw_ema
                t.height_drop_ratio = height_drop
                t.raised_arm = raised
                t.pose = pose
                t.last_seen = now
                t.hits += 1
                active.append(t)
            else:
                tid = self._next_id
                self._next_id += 1
                created = TrackedPerson(
                    track_id=tid,
                    box=box,
                    center=(cx, cy),
                    height=height,
                    wrists=wrists,
                    head_yaw_ema=yaw,
                    raised_arm=raised,
                    pose=pose,
                    last_seen=now,
                )
                self._tracks[tid] = created
                active.append(created)

        return active


class Stage1Analyzer:
    """Priority-aware, per-track Stage-1 analytics engine."""

    def __init__(self, config: DetectionConfig | None = None) -> None:
        self.config = config or DetectionConfig()
        self.tracker = PersonTracker()
        self._pair_fight_since: dict[tuple[int, int], float] = {}
        self._pair_fight_last_peak: dict[tuple[int, int], float] = {}
        self._pair_note_since: dict[tuple[int, int], float] = {}
        self._obj_hits: dict[str, list[int]] = {}
        self._eval_tick: int = 0
        self._last_sweep_at: float = 0.0

    def _is_persistent_object(
        self, key: str, present: bool, *, min_hits: int, window: int
    ) -> bool:
        """Temporal persistence filter suppressing single-frame YOLO ghost detections."""
        hist = self._obj_hits.setdefault(key, [])
        hist.append(1 if present else 0)
        if len(hist) > window:
            del hist[:-window]
        return sum(hist) >= min_hits

    def reset_timers(self) -> None:
        self._pair_fight_since.clear()
        self._pair_fight_last_peak.clear()
        self._pair_note_since.clear()
        self._obj_hits.clear()
        for t in self.tracker.active_tracks:
            t.peeping_since = None
            t.looking_down_since = None
            t.sleeping_since = None
            t.zone_since = None

    def evaluate(
        self,
        *,
        object_boxes: list[tuple[int, tuple[float, float, float, float]]],
        pose_keypoints: list[np.ndarray],
        frame_width: int,
        frame_height: int = 480,
        motion_score: float,
        now: float,
        update_object_persistence: bool = True,
    ) -> Stage1Decision:
        person_boxes: list[tuple[float, float, float, float]] = []
        phone_boxes: list[tuple[float, float, float, float]] = []
        book_boxes: list[tuple[float, float, float, float]] = []
        laptop_boxes: list[tuple[float, float, float, float]] = []
        scissors_boxes: list[tuple[float, float, float, float]] = []

        for cls_id, box in object_boxes:
            if cls_id == CLS_PERSON:
                person_boxes.append(box)
            elif cls_id == CLS_CELL_PHONE:
                phone_boxes.append(box)
            elif cls_id == CLS_BOOK:
                book_boxes.append(box)
            elif cls_id == CLS_LAPTOP:
                laptop_boxes.append(box)
            elif cls_id == CLS_SCISSORS:
                scissors_boxes.append(box)

        matched_poses = _match_pose_to_boxes(person_boxes, pose_keypoints)
        tracks = self.tracker.update(person_boxes, matched_poses, frame_width, now)
        max_wrist_speed = max((t.wrist_speed_ema for t in tracks), default=0.0)
        active_count = len(tracks)

        # Clean stale pair timers
        active_ids = {t.track_id for t in tracks}
        self._pair_fight_since = {
            k: v for k, v in self._pair_fight_since.items()
            if k[0] in active_ids and k[1] in active_ids
        }
        self._pair_fight_last_peak = {
            k: v for k, v in self._pair_fight_last_peak.items()
            if k[0] in active_ids and k[1] in active_ids
        }
        self._pair_note_since = {
            k: v for k, v in self._pair_note_since.items()
            if k[0] in active_ids and k[1] in active_ids
        }

        # Update object temporal persistence counters only on fresh object-detector frames
        self._eval_tick += 1
        req_fast = max(1, int(self.config.object_confirm_frames))
        req_slow = req_fast + 1 if req_fast >= 2 else 1
        if update_object_persistence:
            scissors_ok = self._is_persistent_object("scissors", bool(scissors_boxes), min_hits=req_fast, window=req_fast + 2)
            phone_ok = self._is_persistent_object("phone", bool(phone_boxes), min_hits=req_fast, window=req_fast + 2)
            laptop_ok = self._is_persistent_object("laptop", bool(laptop_boxes), min_hits=req_slow, window=req_slow + 2)
            book_ok = self._is_persistent_object("book", bool(book_boxes), min_hits=req_slow, window=req_slow + 2)
        else:
            scissors_ok = sum(self._obj_hits.get("scissors", [])) >= req_fast
            phone_ok = sum(self._obj_hits.get("phone", [])) >= req_fast
            laptop_ok = sum(self._obj_hits.get("laptop", [])) >= req_slow
            book_ok = sum(self._obj_hits.get("book", [])) >= req_slow

        # 1. CRITICAL: Sharp objects / weapons (temporal persistence prevents ghost hits)
        if scissors_boxes and scissors_ok:
            roi = union_boxes(scissors_boxes)
            owner = _nearest_person_to_box(roi, tracks) if roi else None
            return Stage1Decision(
                trigger_reason="Potential sharp object/scissors detected",
                category_hint="weapon",
                priority=PRIORITY_CRITICAL,
                score=0.94,
                roi_box=union_boxes(scissors_boxes + ([owner.box] if owner else [])),
                track_ids=[owner.track_id] if owner else [],
                wrist_speed=max_wrist_speed,
                active_tracks=active_count,
            )

        # 2. Directional Fight Physics (per-pair sustain + strike + recoil!)
        best_fight_score = 0.0
        best_strike_score = 0.0
        best_pair_roi: tuple[float, float, float, float] | None = None
        best_pair_ids: list[int] = []
        fired_fight: Stage1Decision | None = None

        if self.config.fight_mode:
            for i in range(len(tracks)):
                for j in range(i + 1, len(tracks)):
                    ta, tb = tracks[i], tracks[j]
                    pair_key = (min(ta.track_id, tb.track_id), max(ta.track_id, tb.track_id))
                    iou = bbox_iou(ta.box, tb.box)
                    dist = float(np.hypot(ta.center[0] - tb.center[0], ta.center[1] - tb.center[1]))
                    if iou < 0.02 and dist >= frame_width * 0.28:
                        self._pair_fight_since.pop(pair_key, None)
                        continue

                    prox = min(1.0, max(iou * 4.0, 1.0 - dist / (frame_width * 0.30)))
                    mot = min(1.0, motion_score / max(1.0, self.config.fight_motion_threshold * 1.5))
                    strike, recoil = _directional_fight_metrics(
                        ta, tb, frame_width, self.config.wrist_speed_threshold
                    )
                    posture_bonus = 0.18 if (ta.raised_arm or tb.raised_arm) else 0.0
                    drop_bonus = 0.18 if max(ta.height_drop_ratio, tb.height_drop_ratio) >= 0.20 else 0.0
                    has_impact_evidence = (strike >= 0.22) or (recoil >= 0.25) or (drop_bonus > 0.0)

                    raw_pair_score = (
                        0.20 * prox
                        + 0.22 * mot
                        + 0.30 * strike
                        + 0.18 * recoil
                        + posture_bonus
                        + drop_bonus
                    )
                    # Without strike, recoil, or sudden height drop, cap score below trigger
                    # so friends walking fast past each other or waving do not trigger false fight alerts.
                    pair_score = min(1.0, raw_pair_score) if has_impact_evidence else min(0.46, raw_pair_score)
                    if pair_score > best_fight_score:
                        best_fight_score = pair_score
                        best_strike_score = strike
                        best_pair_roi = union_boxes([ta.box, tb.box])
                        best_pair_ids = [ta.track_id, tb.track_id]

                    if pair_score >= self.config.fight_score_threshold:
                        self._pair_fight_last_peak[pair_key] = now
                        since = self._pair_fight_since.get(pair_key)
                        if since is None:
                            self._pair_fight_since[pair_key] = now
                        elif now - since >= self.config.fight_sustain_seconds:
                            self._pair_fight_since.pop(pair_key, None)
                            self._pair_fight_last_peak.pop(pair_key, None)
                            fired_fight = Stage1Decision(
                                trigger_reason=(
                                    f"Sustained physical conflict cues on IDs {pair_key[0]}&{pair_key[1]} "
                                    f"(score={pair_score:.2f}, strike={strike:.2f}, recoil={recoil:.2f}, mot={motion_score:.1f})"
                                ),
                                category_hint="fight",
                                priority=PRIORITY_CRITICAL,
                                score=pair_score,
                                roi_box=union_boxes([ta.box, tb.box]),
                                track_ids=[ta.track_id, tb.track_id],
                                wrist_speed=max(ta.wrist_speed_ema, tb.wrist_speed_ema),
                                strike_score=strike,
                                fight_score=pair_score,
                                active_tracks=active_count,
                            )
                    else:
                        # 0.55s decay grace preserves sustain across brief punch pullback/impact pauses
                        last_peak = self._pair_fight_last_peak.get(pair_key)
                        if last_peak is None or (now - last_peak) > 0.55:
                            self._pair_fight_since.pop(pair_key, None)
                            self._pair_fight_last_peak.pop(pair_key, None)
        else:
            self._pair_fight_since.clear()
            self._pair_fight_last_peak.clear()

        if fired_fight is not None:
            return fired_fight

        # 3. HIGH: Banned exam/class items associated to nearest student
        if self.config.detect_phones and phone_boxes and phone_ok:
            roi = union_boxes(phone_boxes)
            owner = _nearest_person_to_box(roi, tracks) if roi else None
            return Stage1Decision(
                trigger_reason=(
                    f"Cell phone detected near person #{owner.track_id}"
                    if owner
                    else "Cell phone detected during class/exam"
                ),
                category_hint="cheating",
                priority=PRIORITY_HIGH,
                score=0.90,
                roi_box=union_boxes(phone_boxes + ([owner.box] if owner else [])),
                track_ids=[owner.track_id] if owner else [],
                wrist_speed=max_wrist_speed,
                strike_score=best_strike_score,
                fight_score=best_fight_score,
                active_tracks=active_count,
            )

        if self.config.exam_mode and self.config.detect_books_laptops and laptop_boxes and laptop_ok:
            roi = union_boxes(laptop_boxes)
            owner = _nearest_person_to_box(roi, tracks) if roi else None
            return Stage1Decision(
                trigger_reason="Possible electronic device (raw YOLO: laptop — verify visually vs. book/notebook/sheet)",
                category_hint="laptop_check",
                priority=PRIORITY_HIGH,
                score=0.70,
                roi_box=union_boxes(laptop_boxes + ([owner.box] if owner else [])),
                track_ids=[owner.track_id] if owner else [],
                wrist_speed=max_wrist_speed,
                fight_score=best_fight_score,
                active_tracks=active_count,
            )

        if self.config.exam_mode and self.config.detect_books_laptops and book_boxes and book_ok:
            roi = union_boxes(book_boxes)
            owner = _nearest_person_to_box(roi, tracks) if roi else None
            return Stage1Decision(
                trigger_reason="Book/paper notes detected during exam (verify vs. authorized answer sheet or cheat slip)",
                category_hint="book_check",
                priority=PRIORITY_MEDIUM,
                score=0.66,
                roi_box=union_boxes(book_boxes + ([owner.box] if owner else [])),
                track_ids=[owner.track_id] if owner else [],
                wrist_speed=max_wrist_speed,
                fight_score=best_fight_score,
                active_tracks=active_count,
            )

        # 4. HIGH: Hand-to-hand note passing detector (Exam Mode)
        if self.config.exam_mode and len(tracks) >= 2:
            thresh_px = frame_width * self.config.note_pass_distance_ratio
            for i in range(len(tracks)):
                for j in range(i + 1, len(tracks)):
                    ta, tb = tracks[i], tracks[j]
                    pair_key = (min(ta.track_id, tb.track_id), max(ta.track_id, tb.track_id))
                    wd = _wrist_exchange_distance(ta, tb)
                    if wd is not None and wd <= thresh_px:
                        since = self._pair_note_since.get(pair_key)
                        if since is None:
                            self._pair_note_since[pair_key] = now
                        elif now - since >= 0.35:
                            self._pair_note_since.pop(pair_key, None)
                            return Stage1Decision(
                                trigger_reason=(
                                    f"Possible note-passing / hand exchange between IDs "
                                    f"{pair_key[0]}&{pair_key[1]}"
                                ),
                                category_hint="cheating",
                                priority=PRIORITY_HIGH,
                                score=0.78,
                                roi_box=union_boxes([ta.box, tb.box]),
                                track_ids=[ta.track_id, tb.track_id],
                                wrist_speed=max_wrist_speed,
                                fight_score=best_fight_score,
                                active_tracks=active_count,
                            )
                    else:
                        self._pair_note_since.pop(pair_key, None)

        # 5. MEDIUM: Per-track restricted zone intrusion (Discipline)
        any_in_zone = False
        if self.config.restricted_zone is not None:
            zx1, zy1, zx2, zy2 = self.config.restricted_zone
            fw = max(1.0, float(frame_width))
            fh = max(1.0, float(frame_height))
            for t in tracks:
                foot_x = t.center[0] / fw
                foot_y = t.box[3] / fh
                if zx1 <= foot_x <= zx2 and zy1 <= foot_y <= zy2:
                    any_in_zone = True
                    if t.zone_since is None:
                        t.zone_since = now
                    elif now - t.zone_since >= self.config.zone_dwell_seconds:
                        t.zone_since = None
                        return Stage1Decision(
                            trigger_reason=f"Discipline: person #{t.track_id} entered restricted zone",
                            category_hint="discipline",
                            priority=PRIORITY_MEDIUM,
                            score=0.72,
                            roi_box=t.box,
                            track_ids=[t.track_id],
                            wrist_speed=max_wrist_speed,
                            fight_score=best_fight_score,
                            active_tracks=active_count,
                            in_restricted_zone=True,
                        )
                else:
                    t.zone_since = None

        # 6. MEDIUM: Per-track exam posture cues (peeping, hiding notes, sleeping)
        for t in tracks:
            if t.pose is None:
                continue

            if self.config.exam_mode and self.config.detect_peeping_hiding:
                if t.head_yaw_ema >= 0.35:
                    if t.peeping_since is None:
                        t.peeping_since = now
                    elif now - t.peeping_since >= self.config.peeping_hold_seconds:
                        t.peeping_since = None
                        return Stage1Decision(
                            trigger_reason=f"Suspicious exam activity: person #{t.track_id} sustained sideways peeping",
                            category_hint="suspicious_activity",
                            priority=PRIORITY_MEDIUM,
                            score=0.68,
                            roi_box=t.box,
                            track_ids=[t.track_id],
                            wrist_speed=t.wrist_speed_ema,
                            fight_score=best_fight_score,
                            active_tracks=active_count,
                            in_restricted_zone=any_in_zone,
                        )
                else:
                    t.peeping_since = None

                if _is_looking_down_or_hiding(t.pose):
                    if t.looking_down_since is None:
                        t.looking_down_since = now
                    elif now - t.looking_down_since >= self.config.looking_down_hold_seconds:
                        t.looking_down_since = None
                        return Stage1Decision(
                            trigger_reason=f"Suspicious exam activity: person #{t.track_id} hiding hands / downward glance",
                            category_hint="suspicious_activity",
                            priority=PRIORITY_MEDIUM,
                            score=0.66,
                            roi_box=t.box,
                            track_ids=[t.track_id],
                            wrist_speed=t.wrist_speed_ema,
                            fight_score=best_fight_score,
                            active_tracks=active_count,
                            in_restricted_zone=any_in_zone,
                        )
                else:
                    t.looking_down_since = None

            if _is_head_slumped_sleeping(t.pose, t.wrist_speed_ema):
                if t.sleeping_since is None:
                    t.sleeping_since = now
                elif now - t.sleeping_since >= self.config.sleeping_hold_seconds:
                    t.sleeping_since = None
                    return Stage1Decision(
                        trigger_reason=f"Discipline: person #{t.track_id} appears slumped/sleeping at desk",
                        category_hint="discipline",
                        priority=PRIORITY_LOW,
                        score=0.58,
                        roi_box=t.box,
                        track_ids=[t.track_id],
                        wrist_speed=t.wrist_speed_ema,
                        fight_score=best_fight_score,
                        active_tracks=active_count,
                        in_restricted_zone=any_in_zone,
                    )
            else:
                t.sleeping_since = None

        # 7. LOW: Periodic exam sweep for tiny handwritten cheat notes/chits
        if self.config.exam_mode and self.config.exam_sweep_seconds > 0 and tracks:
            if self._last_sweep_at == 0.0:
                self._last_sweep_at = now
            elif now - self._last_sweep_at >= self.config.exam_sweep_seconds:
                self._last_sweep_at = now
                return Stage1Decision(
                    trigger_reason=(
                        "Periodic exam sweep: inspect desks and hands for small "
                        "paper cheat notes, chits, or suspicious behavior"
                    ),
                    category_hint="exam_sweep",
                    priority=PRIORITY_LOW,
                    score=0.50,
                    roi_box=union_boxes([t.box for t in tracks]),
                    track_ids=[t.track_id for t in tracks],
                    wrist_speed=max_wrist_speed,
                    fight_score=best_fight_score,
                    active_tracks=active_count,
                    in_restricted_zone=any_in_zone,
                )

        return Stage1Decision(
            trigger_reason=None,
            category_hint="none",
            priority=0,
            score=best_fight_score,
            roi_box=best_pair_roi,
            track_ids=best_pair_ids,
            wrist_speed=max_wrist_speed,
            strike_score=best_strike_score,
            fight_score=best_fight_score,
            active_tracks=active_count,
            in_restricted_zone=any_in_zone,
        )


def extract_yolo_detections(
    obj_results: Any, pose_results: Any | None = None
) -> tuple[list[tuple[int, tuple[float, float, float, float]]], list[np.ndarray]]:
    """Extract normalized (cls_id, xyxy) boxes and (17, 3) pose keypoints from YOLO outputs."""
    object_boxes: list[tuple[int, tuple[float, float, float, float]]] = []
    if obj_results is not None and getattr(obj_results, "boxes", None) is not None:
        for box in obj_results.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            object_boxes.append((cls_id, (x1, y1, x2, y2)))

    pose_keypoints: list[np.ndarray] = []
    if pose_results is not None and getattr(pose_results, "keypoints", None) is not None:
        kp_data = pose_results.keypoints.data
        if kp_data is not None and len(kp_data) > 0:
            kp_np = kp_data.cpu().numpy() if hasattr(kp_data, "cpu") else np.asarray(kp_data)
            for person_kp in kp_np:
                pose_keypoints.append(person_kp)

    return object_boxes, pose_keypoints


def draw_tactical_overlays(
    frame: np.ndarray,
    *,
    tracks: list[TrackedPerson],
    restricted_zone: tuple[float, float, float, float] | None,
    decision: Stage1Decision,
    hud_text: str,
) -> np.ndarray:
    """Render track IDs, wrist velocity arrows, restricted zone, ROI highlight, and HUD bar."""
    out = frame
    h, w = out.shape[:2]

    # Top translucent HUD bar (sized cleanly so 640px frames never clip)
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, 30), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.76, out, 0.24, 0, out)
    hud_scale = 0.42 if w <= 720 else 0.50
    cv2.putText(out, hud_text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, hud_scale, (74, 222, 128), 1, cv2.LINE_AA)

    # Restricted zone
    if restricted_zone is not None:
        zx1 = int(round(restricted_zone[0] * w))
        zy1 = int(round(restricted_zone[1] * h))
        zx2 = int(round(restricted_zone[2] * w))
        zy2 = int(round(restricted_zone[3] * h))
        zcol = (0, 0, 255) if decision.in_restricted_zone else (0, 195, 255)
        cv2.rectangle(out, (zx1, zy1), (zx2, zy2), zcol, 2)
        cv2.putText(
            out,
            "RESTRICTED ZONE" + (" [INTRUSION]" if decision.in_restricted_zone else ""),
            (zx1 + 6, max(48, zy1 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            zcol,
            2,
            cv2.LINE_AA,
        )

    # Track ID badges placed neatly below top-left corner so they don't overlap YOLO's label
    for t in tracks:
        x1, y1, x2, y2 = int(t.box[0]), int(t.box[1]), int(t.box[2]), int(t.box[3])
        tag = f"ID:{t.track_id}"
        badge_y = min(h - 8, y2 - 8) if y1 < 54 else max(48, y1 + 18)
        badge_x = max(4, min(w - 58, x1 + 6))
        cv2.rectangle(out, (badge_x - 3, badge_y - 14), (badge_x + 48, badge_y + 4), (15, 23, 42), -1)
        cv2.putText(
            out, tag, (badge_x, badge_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1, cv2.LINE_AA
        )
        for w_pos, (wvx, wvy) in zip(t.wrists, t.wrist_velocities):
            if w_pos is None:
                continue
            spd = float(np.hypot(wvx, wvy)) / max(1.0, float(w))
            if spd >= 0.25:
                end_x = int(np.clip(w_pos[0] + wvx * 0.14, 0, w - 1))
                end_y = int(np.clip(w_pos[1] + wvy * 0.14, 0, h - 1))
                cv2.arrowedLine(
                    out, (int(w_pos[0]), int(w_pos[1])), (end_x, end_y), (0, 90, 255), 2, tipLength=0.35
                )

    # Active trigger banner & ROI box
    if decision.trigger_reason:
        if decision.roi_box is not None:
            rx1, ry1, rx2, ry2 = [int(round(v)) for v in decision.roi_box]
            bcol = (0, 0, 255) if decision.priority >= PRIORITY_HIGH else (0, 165, 255)
            cv2.rectangle(out, (rx1, ry1), (rx2, ry2), bcol, 2)
        cv2.rectangle(out, (0, 30), (w, 54), (127, 29, 29) if decision.priority >= PRIORITY_HIGH else (120, 53, 15), -1)
        banner_scale = 0.40 if w <= 720 else 0.47
        max_chars = 78 if w <= 720 else 108
        cv2.putText(
            out,
            f"P{decision.priority} ({decision.score:.2f}): {decision.trigger_reason[:max_chars]}",
            (8, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            banner_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return out

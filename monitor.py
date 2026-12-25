"""Godfather 4-Stage School CCTV Monitor:
CameraStream (Zero-Lag RTSP) -> Stage 1 (Track+Strike+Recoil+Zones) ->
Stage 2 (Multi-Frame+High-Res ROI Triage) -> Stage 3 (Adversarial 5s Video Audit) ->
Forensic Storage + Alerts.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from ultralytics import YOLO

from activity_log import append_activity
from audio_trigger import AudioVisualGate
from auto_calibrate import AutoCalibrator, draw_calibrated_desks
from calibration_profile import DEFAULT_PROFILE_PATH, load_profile, profile_mtime
from camera_stream import CameraStream
from clip_recorder import ClipArtifacts, PendingClipSession, RollingClipRecorder
from cohort_consensus import CohortConsensusEngine, draw_cohort_overlays
from database import (
    init_db,
    log_access_event,
    log_incident,
    mark_stage3_failed,
    update_stage3_audit,
)
from feedback_loop import record_feedback_sample
from hand_gestures import HandGestureDetector, HandGestureSnapshot, draw_hand_overlays
from safety_detectors import SafetyPrecursorDetector, draw_safety_overlay
from camera_watchdog import CameraWatchdog
from detectors import (
    CLS_BOOK,
    CLS_CELL_PHONE,
    CLS_LAPTOP,
    CLS_PERSON,
    CLS_SCISSORS,
    PRIORITY_CRITICAL,
    PRIORITY_HIGH,
    DetectionConfig,
    Stage1Analyzer,
    apply_privacy_blur,
    compute_motion_score,
    draw_tactical_overlays,
    enhance_low_light,
    extract_roi_crop,
    extract_yolo_detections,
)
from notifier import dispatch_alert_async
from st_gnn import MultiPersonSTGNN, draw_interaction_graph
from vlm_judge import audit_video_clip_stage3, judge_incident

BASE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = BASE_DIR / "runtime"
STOP_SIGNAL_PATH = RUNTIME_DIR / "stop.signal"
FORCE_TRIGGER_PATH = RUNTIME_DIR / "manual_audit.signal"
RECALIBRATE_SIGNAL_PATH = RUNTIME_DIR / "recalibrate.signal"
LIVE_FRAME_PATH = RUNTIME_DIR / "live_latest.jpg"
STATUS_PATH = RUNTIME_DIR / "monitor_status.json"


def _write_atomic_image(path: Path, frame: np.ndarray, quality: int = 80) -> None:
    tmp_path = path.with_suffix(".tmp.jpg")
    if cv2.imwrite(str(tmp_path), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        os.replace(tmp_path, path)


def _filter_yolo_boxes(
    results: Any,
    thresholds: dict[int, float],
) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Filter raw YOLO detections using tuned per-class confidence thresholds."""
    out: list[tuple[int, tuple[float, float, float, float]]] = []
    if results is None or getattr(results, "boxes", None) is None:
        return out
    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0]) if getattr(box, "conf", None) is not None else 1.0
        min_conf = thresholds.get(cls_id, 0.40)
        if conf >= min_conf:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            out.append((cls_id, (x1, y1, x2, y2)))
    return out


def _run_micro_zoom_scan(
    yolo_model: Any,
    frame: np.ndarray,
    track_box: tuple[float, float, float, float],
    thresholds: dict[int, float],
    *,
    existing_boxes: list[tuple[int, tuple[float, float, float, float]]],
    classes: list[int],
) -> list[tuple[int, tuple[float, float, float, float]]]:
    """SAHI-style zoomed tile scan around a student's hands/desk for tiny phones/scissors."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = track_box
    bw, bh = x2 - x1, y2 - y1
    # Focus lower 75% (torso, hands, desk surface) with small margin — skips empty walls
    if bw < 32 or bh < 48 or (bw * bh) >= 0.45 * (w * h):
        return []
    cx1 = max(0, int(x1 - bw * 0.12))
    cy1 = max(0, int(y1 + bh * 0.22))
    cx2 = min(w, int(x2 + bw * 0.12))
    cy2 = min(h, int(y2 + bh * 0.10))
    if cx2 - cx1 < 48 or cy2 - cy1 < 48:
        return []
    crop = frame[cy1:cy2, cx1:cx2]
    res = yolo_model(crop, classes=classes, conf=0.26, imgsz=320, verbose=False)[0]
    found: list[tuple[int, tuple[float, float, float, float]]] = []
    from detectors import bbox_iou

    for c_id, (bx1, by1, bx2, by2) in _filter_yolo_boxes(res, thresholds):
        mapped = (bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1)
        dup = any(ec == c_id and bbox_iou(eb, mapped) >= 0.35 for ec, eb in existing_boxes)
        if not dup:
            found.append((c_id, mapped))
    return found


def _detect_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _write_status(payload: dict[str, Any]) -> None:
    tmp_path = STATUS_PATH.with_suffix(".tmp.json")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, STATUS_PATH)


def _parse_video_source(raw: str) -> int | str:
    stripped = raw.strip()
    return int(stripped) if stripped.isdigit() else stripped


def parse_zone_string(raw: str | None) -> tuple[float, float, float, float] | None:
    if not raw or not raw.strip():
        return None
    parts = [float(p.strip()) for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("Restricted zone must have 4 comma-separated floats: x1,y1,x2,y2")
    x1, y1, x2, y2 = [max(0.0, min(1.0, v)) for v in parts]
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Restricted zone requires x2 > x1 and y2 > y1")
    return (x1, y1, x2, y2)


def run_monitor(
    source: str = "0",
    camera_name: str = "Classroom-Cam-01",
    yolo_model_path: str = "yolo26s.pt",
    pose_model_path: str = "yolo26n-pose.pt",
    vlm_provider: str = "gemini",
    vlm_model: str | None = None,
    cooldown_seconds: float = 10.0,
    clip_duration_seconds: float = 5.0,
    headless: bool = False,
    flip_horizontal: bool | None = None,
    exam_mode: bool = True,
    enable_pose: bool = True,
    exam_sweep_seconds: float = 60.0,
    fight_sustain_seconds: float = 0.45,
    restricted_zone: tuple[float, float, float, float] | None = None,
    stage2_thinking: str = "medium",
    stage3_audit: bool = True,
    stage3_thinking: str = "high",
    blur_faces: bool = False,
    low_light: bool = False,
    loop_video: bool = False,
    enable_stgnn: bool = True,
    enable_audio_gate: bool = False,
    enable_auto_calibrate: bool = True,
    eco_frame_skip: int = 1,
    enable_cohort: bool = True,
    encrypt_clips: bool = False,
    imgsz: int = 0,
    fast_cpu: bool = True,
    enable_hand_gestures: bool = True,
) -> None:
    load_dotenv(BASE_DIR / ".env")
    init_db()
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    STOP_SIGNAL_PATH.unlink(missing_ok=True)
    FORCE_TRIGGER_PATH.unlink(missing_ok=True)
    RECALIBRATE_SIGNAL_PATH.unlink(missing_ok=True)

    parsed_source = _parse_video_source(source)
    if flip_horizontal is None:
        env_flip = os.getenv("FLIP_HORIZONTAL", "auto").strip().lower()
        if env_flip in {"1", "true", "yes"}:
            should_flip = True
        elif env_flip in {"0", "false", "no"}:
            should_flip = False
        else:
            should_flip = isinstance(parsed_source, int)
    else:
        should_flip = flip_horizontal

    stream = CameraStream(parsed_source, loop_video=loop_video).open()
    half_clip = max(1.0, clip_duration_seconds / 2.0)

    recorder = RollingClipRecorder(
        fps=stream.source_fps,
        pre_seconds=half_clip,
        post_seconds=half_clip,
        encrypt_clips=encrypt_clips,
    )
    yolo_model = YOLO(yolo_model_path)
    pose_model = None
    if enable_pose:
        try:
            pose_model = YOLO(pose_model_path)
        except Exception as exc:
            print(f"[WARN] Pose model disabled ({pose_model_path}): {exc}")

    has_cuda = _detect_cuda_available()
    yolo_imgsz = int(imgsz) if imgsz > 0 else (640 if has_cuda else 480)
    pose_imgsz = min(yolo_imgsz, 416) if (not has_cuda and fast_cpu) else yolo_imgsz
    interleave_cpu = (not has_cuda) and fast_cpu

    # Load live-reloadable calibration profile (dashboard edits apply instantly without restart!)
    cal_profile = load_profile()
    cal_profile_mtime = profile_mtime()
    last_profile_check = 0.0
    effective_exam = bool(exam_mode and cal_profile.cheating_enabled)
    effective_fight = bool(cal_profile.fight_enabled)
    stgnn_fight_threshold = float(cal_profile.stgnn_fight_threshold)

    # Per-class thresholds tuned from real notebook/laptop A/B testing + calibration profile
    class_conf_thresholds = {
        CLS_PERSON: 0.42,
        CLS_CELL_PHONE: float(cal_profile.phone_conf),
        CLS_SCISSORS: 0.40,
        CLS_LAPTOP: float(cal_profile.laptop_conf),
        CLS_BOOK: float(cal_profile.book_conf),
    }

    target_classes = (
        [CLS_PERSON, CLS_CELL_PHONE, CLS_BOOK, CLS_LAPTOP, CLS_SCISSORS]
        if effective_exam
        else ([CLS_PERSON, CLS_CELL_PHONE, CLS_SCISSORS] if cal_profile.detect_phones else [CLS_PERSON, CLS_SCISSORS])
    )
    analyzer = Stage1Analyzer(
        DetectionConfig(
            exam_mode=effective_exam,
            fight_mode=effective_fight,
            detect_phones=bool(cal_profile.detect_phones),
            detect_books_laptops=bool(cal_profile.detect_books_laptops),
            detect_peeping_hiding=bool(cal_profile.detect_peeping_hiding),
            fight_motion_threshold=float(cal_profile.fight_motion_threshold),
            fight_sustain_seconds=float(cal_profile.fight_sustain_seconds),
            fight_score_threshold=float(cal_profile.fight_score_threshold),
            wrist_speed_threshold=float(cal_profile.wrist_speed_threshold),
            peeping_hold_seconds=float(cal_profile.peeping_hold_seconds),
            looking_down_hold_seconds=float(cal_profile.looking_down_hold_seconds),
            exam_sweep_seconds=float(cal_profile.exam_sweep_seconds),
            restricted_zone=restricted_zone,
            object_confirm_frames=2,
        )
    )
    trained_stgnn_path = BASE_DIR / "models" / "stgnn_trained.npz"
    stgnn = (
        MultiPersonSTGNN(
            temporal_window=10,
            weights_path=trained_stgnn_path if trained_stgnn_path.exists() else None,
        )
        if enable_stgnn
        else None
    )
    if stgnn is not None and stgnn.weights_loaded:
        print(f"[ST-GNN] Loaded trained weights from {trained_stgnn_path.name}")
    safety_detector = SafetyPrecursorDetector(enable_crowd_circle=bool(effective_fight and cal_profile.detect_crowd_circle))
    watchdog = CameraWatchdog(offline_seconds=15.0)
    audio_gate = AudioVisualGate(enabled=enable_audio_gate, wake_hold_seconds=6.0)
    if enable_audio_gate:
        mic_ok = audio_gate.start()
        print(f"[AUDIO] Edge audio anomaly gate: {'MIC ACTIVE' if mic_ok else 'NO MIC (motion wake-up active)'}")
    calibrator = AutoCalibrator(camera_name=camera_name, state_dir=RUNTIME_DIR) if enable_auto_calibrate else None
    cohort_engine = CohortConsensusEngine() if enable_cohort else None
    hand_detector = HandGestureDetector(hold_seconds=float(cal_profile.hand_gesture_hold_seconds), event_cooldown_seconds=4.0) if enable_hand_gestures else None
    if hand_detector is not None:
        print(f"[HAND] MediaPipe 21-pt finger gesture detector: {'ACTIVE' if hand_detector.available else 'MODEL MISSING'}", flush=True)
    last_hand_snap = HandGestureSnapshot()

    state_lock = threading.Lock()
    vlm_busy = False
    stage3_busy = False
    stage3_threads: list[threading.Thread] = []
    last_vlm_call = 0.0
    last_vlm_priority = 0
    prev_gray: np.ndarray | None = None
    last_preview_write = 0.0
    frame_counter = 0
    total_frames = 0
    fps_window_start = time.monotonic()
    measured_fps = 0.0
    last_yolo_results: Any = None
    last_pose_results: Any = None
    cached_non_person_boxes: list[tuple[int, tuple[float, float, float, float]]] = []
    cached_has_person = True
    fresh_yolo_count = 0
    zoom_cursor = 0
    last_event_text = "Monitoring active — Stage 1 tracking."
    append_activity(
        "monitor_start",
        f"Started on source={source} | {'CUDA' if has_cuda else 'CPU'} imgsz={yolo_imgsz}/{pose_imgsz} | "
        f"{'INTERLEAVED FAST' if interleave_cpu else 'FULL'} | Provider={vlm_provider}",
        level="info",
        camera=camera_name,
    )

    def handle_stage3_job(
        row_id: int,
        artifacts: ClipArtifacts,
        trigger_reason: str,
        stage1_score: float,
        stage2_report: Any,
    ) -> None:
        nonlocal stage3_busy, last_event_text
        try:
            print(f"[STAGE-3] Auditing 5s clip #{row_id} ({artifacts.duration_seconds:.1f}s @ {artifacts.actual_fps:.1f}fps)...")
            audit_res = audit_video_clip_stage3(
                clip_path=artifacts.clip_path,
                trigger_reason=trigger_reason,
                camera_name=camera_name,
                stage1_score=stage1_score,
                stage2_report=stage2_report,
                filmstrip_path=artifacts.filmstrip_path,
                provider=vlm_provider,
                model_name=vlm_model,
                thinking_level=stage3_thinking,
            )
            r3 = audit_res.report
            update_stage3_audit(
                row_id,
                incident_detected=r3.incident_detected,
                incident_type=r3.incident_type,
                severity=r3.severity,
                confidence=r3.confidence,
                confidence_score=r3.confidence_score,
                visual_evidence=r3.visual_evidence,
                false_alarm_check=r3.false_alarm_check,
                recommended_action=r3.recommended_action,
                summary=r3.summary,
                benign_hypothesis=r3.benign_hypothesis,
                violation_hypothesis=r3.violation_hypothesis,
                incident_timestamp_sec=r3.incident_timestamp_sec,
                risk_scores=r3.risk_scores.model_dump(),
                provider_used=audit_res.provider_used,
                latency_ms=audit_res.latency_ms,
            )
            verdict_label = (
                f"CONFIRMED {r3.incident_type.upper()} ({r3.confidence_score:.0%})"
                if r3.incident_detected
                else "OVERTURNED FALSE ALARM"
            )
            last_event_text = f"[Stage-3 {verdict_label}] {r3.summary}"
            print(f"[STAGE-3 #{row_id}] {last_event_text}", flush=True)
            append_activity(
                "stage3_confirmed" if r3.incident_detected else "stage3_overturned",
                f"#{row_id} {verdict_label} ({audit_res.provider_used}, {audit_res.latency_ms}ms): {r3.summary}",
                level="alert" if r3.incident_detected else "info",
                camera=camera_name,
            )

            if r3.incident_detected:
                dispatch_alert_async(
                    {
                        "id": row_id,
                        "camera_name": camera_name,
                        "incident_type": r3.incident_type,
                        "severity": r3.severity,
                        "confidence_score": r3.confidence_score,
                        "stage3_status": "confirmed",
                        "trigger_reason": trigger_reason,
                        "summary": r3.summary,
                        "benign_hypothesis": r3.benign_hypothesis,
                        "violation_hypothesis": r3.violation_hypothesis,
                        "recommended_action": r3.recommended_action,
                        "evidence_hash": artifacts.evidence_hash,
                        "thumbnail_path": artifacts.thumbnail_path,
                        "roi_path": artifacts.roi_path,
                        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
        except Exception as exc:
            last_event_text = f"Stage-3 Audit Error for #{row_id}: {exc}"
            print(f"[ERROR] {last_event_text}", flush=True)
            append_activity("stage3_error", last_event_text, level="error", camera=camera_name)
            mark_stage3_failed(row_id, str(exc))
        finally:
            with state_lock:
                stage3_busy = False

    def handle_stage2_job(
        sample_frames: list[np.ndarray],
        roi_frame: np.ndarray | None,
        trigger_reason: str,
        stage1_score: float,
        stage1_category: str,
        priority: int,
        track_ids: list[int],
        session: PendingClipSession,
        stgnn_summary: str,
        audio_anomaly: str,
        desk_label: str,
        cohort_summary: str,
        room_regime: str,
        stgnn_feat: list[float],
    ) -> None:
        nonlocal vlm_busy, stage3_busy, last_event_text
        enriched_reason = trigger_reason
        if stgnn_summary:
            enriched_reason += f" | {stgnn_summary}"
        if audio_anomaly and audio_anomaly != "none":
            enriched_reason += f" | Audio={audio_anomaly}"
        if desk_label:
            enriched_reason += f" | Desk={desk_label}"
        if cohort_summary:
            enriched_reason += f" | {cohort_summary}"
        try:
            res = judge_incident(
                frames=sample_frames,
                trigger_reason=enriched_reason,
                camera_name=camera_name,
                roi_frame=roi_frame,
                stage1_score=stage1_score,
                stage1_category=stage1_category,
                provider=vlm_provider,
                model_name=vlm_model,
                thinking_level=stage2_thinking,
            )
            report = res.report
            will_audit = stage3_audit and res.escalate_to_stage3

            if report.incident_detected or will_audit:
                tag = (
                    f"[STAGE-2 {report.incident_type.upper()} | {report.severity.upper()} | {report.confidence_score:.0%}]"
                    if report.incident_detected
                    else f"[STAGE-1 OVERRIDE -> STAGE-3: {res.escalation_reason}]"
                )
                last_event_text = f"{tag} {report.summary}"
                print(f"\n[ALERT] {last_event_text}", flush=True)
                append_activity(
                    "stage2_detected",
                    f"{tag} ({res.provider_used}, {res.latency_ms}ms): {report.summary}",
                    level="alert",
                    camera=camera_name,
                )

                def on_clip_saved(artifacts: ClipArtifacts) -> None:
                    nonlocal stage3_busy
                    inc_type = (
                        report.incident_type
                        if report.incident_detected
                        else "suspicious_activity"
                    )
                    row_id = log_incident(
                        camera_name=camera_name,
                        incident_type=inc_type,
                        confidence=report.confidence,
                        trigger_reason=trigger_reason,
                        summary=report.summary,
                        clip_path=artifacts.clip_path,
                        thumbnail_path=artifacts.thumbnail_path,
                        roi_path=artifacts.roi_path,
                        filmstrip_path=artifacts.filmstrip_path,
                        evidence_hash=artifacts.evidence_hash,
                        priority=priority,
                        track_ids=track_ids,
                        severity=report.severity,
                        confidence_score=report.confidence_score,
                        stage1_score=stage1_score,
                        visual_evidence=report.visual_evidence,
                        false_alarm_check=report.false_alarm_check,
                        recommended_action=report.recommended_action,
                        stage2_verdict="detected" if report.incident_detected else "override_audit",
                        stage2_type=report.incident_type,
                        stage3_status="queued" if will_audit else "not_needed",
                        stage3_reason=res.escalation_reason if will_audit else "",
                        benign_hypothesis=report.benign_hypothesis,
                        violation_hypothesis=report.violation_hypothesis,
                        incident_timestamp_sec=report.incident_timestamp_sec,
                        risk_scores=report.risk_scores.model_dump(),
                        provider_used=res.provider_used,
                        latency_ms=res.latency_ms,
                        stgnn_summary=stgnn_summary,
                        audio_anomaly=audio_anomaly,
                        desk_id=desk_label,
                        cohort_summary=cohort_summary,
                        room_regime=room_regime,
                    )
                    print(
                        f"[SAVED #{row_id}] {artifacts.clip_path} "
                        f"({artifacts.duration_seconds:.1f}s, SHA256={artifacts.evidence_hash[:12]}...)",
                        flush=True,
                    )
                    append_activity(
                        "clip_saved",
                        f"Saved Incident #{row_id} ({inc_type.upper()}, {artifacts.duration_seconds:.1f}s clip)",
                        level="info",
                        camera=camera_name,
                    )
                    try:
                        record_feedback_sample(
                            row_id,
                            feature_vec=stgnn_feat,
                            predicted_label=inc_type,
                            camera_name=camera_name,
                        )
                    except Exception:
                        pass

                    if not will_audit and report.incident_detected:
                        dispatch_alert_async(
                            {
                                "id": row_id,
                                "camera_name": camera_name,
                                "incident_type": inc_type,
                                "severity": report.severity,
                                "confidence_score": report.confidence_score,
                                "stage3_status": "not_needed",
                                "trigger_reason": trigger_reason,
                                "summary": report.summary,
                                "benign_hypothesis": report.benign_hypothesis,
                                "violation_hypothesis": report.violation_hypothesis,
                                "recommended_action": report.recommended_action,
                                "evidence_hash": artifacts.evidence_hash,
                                "thumbnail_path": artifacts.thumbnail_path,
                                "roi_path": artifacts.roi_path,
                                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            }
                        )

                    if will_audit:
                        with state_lock:
                            stage3_busy = True
                        t3 = threading.Thread(
                            target=handle_stage3_job,
                            args=(row_id, artifacts, trigger_reason, stage1_score, report),
                            daemon=True,
                        )
                        stage3_threads.append(t3)
                        t3.start()

                recorder.complete_vlm_for_session(
                    session=session,
                    should_save=True,
                    incident_type=report.incident_type if report.incident_detected else "audit",
                    on_saved=on_clip_saved,
                )
            else:
                doc_tag = f" [item={report.document_type}]" if getattr(report, "document_type", "none") != "none" else ""
                last_event_text = f"False alarm cleared{doc_tag} ({res.provider_used}, {res.latency_ms}ms): {report.summary}"
                print(f"[CLEARED] {last_event_text}", flush=True)
                append_activity(
                    "stage2_cleared",
                    last_event_text,
                    level="cleared",
                    camera=camera_name,
                )
                recorder.complete_vlm_for_session(session=session, should_save=False)

        except Exception as exc:
            last_event_text = f"Stage-2 VLM Error: {exc}"
            print(f"[ERROR] {last_event_text}", flush=True)
            append_activity("stage2_error", last_event_text, level="error", camera=camera_name)
            recorder.complete_vlm_for_session(session=session, should_save=False)
        finally:
            with state_lock:
                vlm_busy = False

    print(f"SafeCampus AI Godfather monitor started on source={source} ({camera_name}).")
    if not headless:
        print("Keys: 'q' quit | 't' force manual check.")

    try:
        while True:
            if STOP_SIGNAL_PATH.exists():
                print("Stop signal received. Shutting down monitor...")
                break

            # Hot-reload live calibration profile every ~1.5s without restarting camera
            now_wall = time.monotonic()
            if now_wall - last_profile_check >= 1.5:
                last_profile_check = now_wall
                cur_mt = profile_mtime()
                if cur_mt != cal_profile_mtime and cur_mt > 0.0:
                    cal_profile_mtime = cur_mt
                    cal_profile = load_profile()
                    effective_exam = bool(cal_profile.cheating_enabled)
                    effective_fight = bool(cal_profile.fight_enabled)
                    stgnn_fight_threshold = float(cal_profile.stgnn_fight_threshold)
                    analyzer.config.exam_mode = effective_exam
                    analyzer.config.fight_mode = effective_fight
                    analyzer.config.detect_phones = bool(cal_profile.detect_phones)
                    analyzer.config.detect_books_laptops = bool(cal_profile.detect_books_laptops)
                    analyzer.config.detect_peeping_hiding = bool(cal_profile.detect_peeping_hiding)
                    analyzer.config.fight_motion_threshold = float(cal_profile.fight_motion_threshold)
                    analyzer.config.fight_sustain_seconds = float(cal_profile.fight_sustain_seconds)
                    analyzer.config.fight_score_threshold = float(cal_profile.fight_score_threshold)
                    analyzer.config.wrist_speed_threshold = float(cal_profile.wrist_speed_threshold)
                    analyzer.config.peeping_hold_seconds = float(cal_profile.peeping_hold_seconds)
                    analyzer.config.looking_down_hold_seconds = float(cal_profile.looking_down_hold_seconds)
                    analyzer.config.exam_sweep_seconds = float(cal_profile.exam_sweep_seconds)
                    safety_detector.enable_crowd_circle = bool(effective_fight and cal_profile.detect_crowd_circle)
                    if hand_detector is not None:
                        hand_detector.hold_seconds = float(cal_profile.hand_gesture_hold_seconds)
                    class_conf_thresholds[CLS_CELL_PHONE] = float(cal_profile.phone_conf)
                    class_conf_thresholds[CLS_BOOK] = float(cal_profile.book_conf)
                    class_conf_thresholds[CLS_LAPTOP] = float(cal_profile.laptop_conf)
                    target_classes = (
                        [CLS_PERSON, CLS_CELL_PHONE, CLS_BOOK, CLS_LAPTOP, CLS_SCISSORS]
                        if effective_exam
                        else ([CLS_PERSON, CLS_CELL_PHONE, CLS_SCISSORS] if cal_profile.detect_phones else [CLS_PERSON, CLS_SCISSORS])
                    )
                    append_activity(
                        "calibration_updated",
                        f"Live calibration applied | Cheating={'ON' if effective_exam else 'OFF'} ({cal_profile.cheating_preset}) "
                        f"| Fight={'ON' if effective_fight else 'OFF'} ({cal_profile.fight_preset})",
                        level="info",
                        camera=camera_name,
                    )

            ret, frame, frame_ts = stream.read(timeout=2.0)
            if not ret or frame is None:
                if stream.is_live:
                    off_alert = watchdog.check_offline(frame_ts)
                    if off_alert is not None:
                        last_event_text = f"[WATCHDOG] {off_alert.reason}"
                        print(f"[WATCHDOG] {last_event_text}")
                        log_access_event(
                            actor_user="system", actor_role="watchdog",
                            action="camera_tamper", target_id=camera_name, details=off_alert.reason,
                        )
                        dispatch_alert_async({
                            "camera_name": camera_name, "incident_type": "camera_offline",
                            "severity": "critical", "confidence_score": 1.0,
                            "stage3_status": "watchdog", "summary": off_alert.reason,
                            "recommended_action": "Inspect camera power, network, or lens immediately.",
                        })
                    continue
                print("End of video stream.")
                break

            tamper_alert = watchdog.inspect_frame(frame, now=frame_ts)
            if tamper_alert is not None:
                last_event_text = f"[WATCHDOG] {tamper_alert.reason}"
                print(f"[WATCHDOG] {last_event_text}")
                log_access_event(
                    actor_user="system", actor_role="watchdog",
                    action="camera_tamper", target_id=camera_name, details=tamper_alert.reason,
                )
                dispatch_alert_async({
                    "camera_name": camera_name, "incident_type": tamper_alert.kind,
                    "severity": "critical", "confidence_score": 1.0,
                    "stage3_status": "watchdog", "summary": tamper_alert.reason,
                    "recommended_action": "Check camera lens obstruction or tamper immediately.",
                })

            if should_flip:
                frame = cv2.flip(frame, 1)
            if low_light:
                frame = enhance_low_light(frame)

            small_gray = cv2.cvtColor(cv2.resize(frame, (320, 180)), cv2.COLOR_BGR2GRAY)
            motion_score = compute_motion_score(prev_gray, small_gray)
            prev_gray = small_gray
            total_frames += 1

            if RECALIBRATE_SIGNAL_PATH.exists():
                RECALIBRATE_SIGNAL_PATH.unlink(missing_ok=True)
                if calibrator is not None:
                    calibrator.reset(clear_reference_frame=True)
                    calibrator.set_reference_frame(frame)
                    print("[CALIB] Manual recalibration triggered; desk zones cleared.")

            # Audio/Motion-gated wake-up: eco frame skipping when idle
            awake, audio_snap = audio_gate.is_awake(
                motion_score=motion_score,
                has_urgent_visual=False,
                now=frame_ts,
            )
            if (enable_audio_gate and eco_frame_skip > 1 and not awake and (total_frames % eco_frame_skip != 1)):
                recorder.push_frame(frame, ts=frame_ts)
                continue

            # Run Stage-1 YOLO & Pose on crisp unblurred frame.
            # On CPU fast mode, interleave YOLO (odd frames) and Pose (even frames) to ~2-3x FPS!
            run_yolo_now = (not interleave_cpu) or (pose_model is None) or (not cached_has_person) or (total_frames % 2 == 1)
            run_pose_now = (pose_model is not None) and cached_has_person and (
                (not interleave_cpu and total_frames % 2 == 1) or (interleave_cpu and total_frames % 2 == 0)
            )

            if run_yolo_now:
                fresh_yolo_count += 1
                last_yolo_results = yolo_model(
                    frame, classes=target_classes, conf=0.26, imgsz=yolo_imgsz, verbose=False
                )[0]
                filtered = _filter_yolo_boxes(last_yolo_results, class_conf_thresholds)
                # Rotating SAHI-style micro-object zoom scan in Exam Mode catches tiny held phones/scissors
                if effective_exam and cal_profile.detect_phones and (fresh_yolo_count % 4 == 0) and analyzer.tracker.active_tracks:
                    t_list = analyzer.tracker.active_tracks
                    target_tr = t_list[zoom_cursor % len(t_list)]
                    zoom_cursor += 1
                    micro_hits = _run_micro_zoom_scan(
                        yolo_model,
                        frame,
                        target_tr.box,
                        class_conf_thresholds,
                        existing_boxes=filtered,
                        classes=[CLS_CELL_PHONE, CLS_SCISSORS],
                    )
                    filtered.extend(micro_hits)
                cached_non_person_boxes = [(c, b) for c, b in filtered if c != CLS_PERSON]
                cached_has_person = any(c == CLS_PERSON for c, _ in filtered)
                if not cached_has_person:
                    last_pose_results = None
                object_boxes = filtered
            else:
                # Re-use person boxes directly from pose model on interleaved frames
                object_boxes = list(cached_non_person_boxes)

            if run_pose_now:
                last_pose_results = pose_model(
                    frame, conf=0.35, imgsz=pose_imgsz, verbose=False
                )[0]
                if not run_yolo_now and getattr(last_pose_results, "boxes", None) is not None:
                    pose_person_boxes = _filter_yolo_boxes(last_pose_results, {CLS_PERSON: 0.40})
                    object_boxes.extend((c, b) for c, b in pose_person_boxes if c == CLS_PERSON)
                    cached_has_person = any(c == CLS_PERSON for c, _ in pose_person_boxes)

            _, pose_keypoints = extract_yolo_detections(None, last_pose_results)
            if not run_yolo_now and not run_pose_now and last_yolo_results is not None:
                object_boxes = _filter_yolo_boxes(last_yolo_results, class_conf_thresholds)
            decision = analyzer.evaluate(
                object_boxes=object_boxes,
                pose_keypoints=pose_keypoints,
                frame_width=frame.shape[1],
                frame_height=frame.shape[0],
                motion_score=motion_score,
                now=frame_ts,
                update_object_persistence=run_yolo_now,
            )

            # High-impact safety precursors: Crowd-Circle occlusion & Medical Fall >5s
            safety_event = safety_detector.evaluate(
                analyzer.tracker.active_tracks,
                frame_width=frame.shape[1],
                frame_height=frame.shape[0],
                now=frame_ts,
            )
            if safety_event is not None and (
                decision.trigger_reason is None or decision.priority < PRIORITY_CRITICAL
            ):
                decision.trigger_reason = safety_event.reason
                decision.category_hint = (
                    "medical_distress" if safety_event.kind == "medical_distress" else "fight"
                )
                decision.priority = PRIORITY_CRITICAL
                decision.score = safety_event.score
                decision.track_ids = safety_event.track_ids
                decision.roi_box = safety_event.roi_box

            # Self-calibrating perspective depth & auto-desk geometry
            cal_state = None
            persp_scales = None
            desk_label = ""
            if calibrator is not None:
                cal_state = calibrator.update(frame, analyzer.tracker.active_tracks)
                persp_scales = calibrator.perspective_scales_for_tracks(
                    analyzer.tracker.active_tracks, frame.shape[0]
                )
                if decision.track_ids:
                    for tr in analyzer.tracker.active_tracks:
                        if tr.track_id == decision.track_ids[0]:
                            did = calibrator.find_desk_for_person(tr, frame.shape[1], frame.shape[0])
                            if did is not None:
                                desk_label = f"D{did}"
                            break

            # Multi-person ST-GNN skeleton interaction graph inference
            stgnn_out = None
            if stgnn is not None:
                stgnn_out = stgnn.update(
                    analyzer.tracker.active_tracks,
                    frame_width=frame.shape[1],
                    frame_height=frame.shape[0],
                    now=frame_ts,
                    perspective_scales=persp_scales,
                )
                # Elevate fight/note-pass trigger if ST-GNN strongly spikes
                if effective_fight and decision.trigger_reason is None and stgnn_out.fight_score >= stgnn_fight_threshold:
                    decision.trigger_reason = f"ST-GNN high fight probability ({stgnn_out.fight_score:.0%})"
                    decision.category_hint = "fight"
                    decision.priority = PRIORITY_CRITICAL
                    decision.score = stgnn_out.fight_score
                elif effective_exam and decision.trigger_reason is None and stgnn_out.note_pass_score >= 0.72:
                    decision.trigger_reason = f"ST-GNN note-passing graph spike ({stgnn_out.note_pass_score:.0%})"
                    decision.category_hint = "cheating"
                    decision.priority = PRIORITY_HIGH
                    decision.score = stgnn_out.note_pass_score

            # Novel Counterfactual Cohort-Relative Consensus & Lag-Correlated Collusion
            cohort_snap = None
            if cohort_engine is not None:
                cohort_snap = cohort_engine.update(analyzer.tracker.active_tracks, now=frame_ts)
                # Suppress isolated exam/peeping false alarms during room-wide transitions
                if (
                    decision.trigger_reason is not None
                    and decision.category_hint in {"suspicious_activity", "exam_sweep"}
                    and cohort_snap.suppression_factor <= 0.35
                ):
                    decision.trigger_reason = None
                    decision.priority = 0
                # Trigger new coordinated exam collusion alert if lag-correlated pair emerges
                elif (
                    effective_exam
                    and decision.trigger_reason is None
                    and cohort_snap.collusion_pairs
                ):
                    cp = cohort_snap.collusion_pairs[0]
                    decision.trigger_reason = (
                        f"Coordinated exam collusion: turn-taking synchrony ID{cp.person_a}&ID{cp.person_b} "
                        f"(r={cp.correlation:.2f}, excess=+{cp.excess_synchrony:.2f}, lag={cp.lag_seconds:.2f}s)"
                    )
                    decision.category_hint = "cheating"
                    decision.priority = PRIORITY_HIGH
                    decision.score = min(0.95, 0.55 + 0.45 * cp.excess_synchrony)
                    decision.track_ids = [cp.person_a, cp.person_b]
                    pair_boxes = [
                        tr.box for tr in analyzer.tracker.active_tracks
                        if tr.track_id in (cp.person_a, cp.person_b)
                    ]
                    if pair_boxes:
                        decision.roi_box = (
                            min(b[0] for b in pair_boxes),
                            min(b[1] for b in pair_boxes),
                            max(b[2] for b in pair_boxes),
                            max(b[3] for b in pair_boxes),
                        )

            # MediaPipe 21-point finger-gesture cheating signal detector (every 3rd frame for low CPU hit)
            if hand_detector is not None and hand_detector.available and effective_exam and cal_profile.detect_hand_gestures and cached_has_person:
                if total_frames % 3 == 0:
                    last_hand_snap = hand_detector.detect(frame, now=frame_ts)
                if (
                    last_hand_snap.event is not None
                    and decision.trigger_reason is None
                ):
                    he = last_hand_snap.event
                    decision.trigger_reason = he.reason
                    decision.category_hint = "gesture_check"
                    decision.priority = PRIORITY_HIGH
                    decision.score = he.score
                    decision.roi_box = he.roi_box
                    # Clear one-shot event so cached frames don't re-fire
                    last_hand_snap = HandGestureSnapshot(
                        hands=last_hand_snap.hands,
                        active_label=last_hand_snap.active_label,
                        active_hold_seconds=last_hand_snap.active_hold_seconds,
                        event=None,
                    )
            else:
                last_hand_snap = HandGestureSnapshot()

            # Privacy blur applied AFTER Stage-1/ST-GNN/Cohort/Hand detection, BEFORE buffering / cloud / display
            export_frame = (
                apply_privacy_blur(frame, pose_keypoints) if blur_faces else frame
            )
            recorder.push_frame(export_frame, ts=frame_ts)

            annotated_frame = (
                last_yolo_results.plot(img=export_frame.copy())
                if (last_yolo_results is not None and run_yolo_now)
                else export_frame.copy()
            )
            if last_pose_results is not None:
                annotated_frame = last_pose_results.plot(img=annotated_frame, boxes=(not run_yolo_now))
            if cal_state is not None:
                annotated_frame = draw_calibrated_desks(annotated_frame, cal_state)
            if stgnn_out is not None:
                annotated_frame = draw_interaction_graph(annotated_frame, stgnn_out)
            if cohort_snap is not None:
                annotated_frame = draw_cohort_overlays(annotated_frame, cohort_snap)
            annotated_frame = draw_safety_overlay(annotated_frame, safety_event)
            if hand_detector is not None and last_hand_snap.hands:
                annotated_frame = draw_hand_overlays(annotated_frame, last_hand_snap)

            gnn_tag = f"{stgnn_out.top_label[:4]}:{int(stgnn_out.top_confidence*100)}%" if stgnn_out else "off"
            hand_tag = last_hand_snap.active_label[:6] if last_hand_snap.active_label != "none" else "ok"
            hud_text = (
                f"{camera_name[:12]} | {measured_fps:.1f}fps | T:{decision.active_tracks} | "
                f"G:{gnn_tag} | H:{hand_tag}"
                + (" | BLUR" if blur_faces else "")
            )
            annotated_frame = draw_tactical_overlays(
                annotated_frame,
                tracks=analyzer.tracker.active_tracks,
                restricted_zone=restricted_zone,
                decision=decision,
                hud_text=hud_text,
            )

            manual_force = False
            if FORCE_TRIGGER_PATH.exists():
                FORCE_TRIGGER_PATH.unlink(missing_ok=True)
                manual_force = True
                if not decision.trigger_reason:
                    decision.trigger_reason = "Manual operator forced audit"
                    decision.priority = PRIORITY_HIGH
                    decision.score = 0.85

            if not headless:
                cv2.imshow("SafeCampus AI • Godfather Command Center", annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("t"):
                    manual_force = True
                    if not decision.trigger_reason:
                        decision.trigger_reason = "Manual operator test check"
                        decision.priority = PRIORITY_HIGH
                        decision.score = 0.85

            # Priority-preemptive cooldown logic (manual force bypasses cooldown unless busy)
            trigger_reason = decision.trigger_reason
            with state_lock:
                elapsed_since_last = frame_ts - last_vlm_call
                is_urgent = decision.priority >= PRIORITY_HIGH
                effective_cooldown = (
                    min(cooldown_seconds, 3.0)
                    if (is_urgent and last_vlm_priority < decision.priority)
                    else cooldown_seconds
                )
                can_trigger = (
                    trigger_reason is not None
                    and not vlm_busy
                    and (manual_force or elapsed_since_last >= effective_cooldown)
                )
                if can_trigger:
                    vlm_busy = True
                    last_vlm_call = frame_ts
                    last_vlm_priority = decision.priority

            if can_trigger and trigger_reason is not None:
                roi_crop = extract_roi_crop(export_frame, decision.roi_box)
                session = recorder.start_session(
                    annotated_frame, roi_frame=roi_crop, trigger_ts=frame_ts
                )
                pre_timed = session.pre_timed_frames
                sample_frames: list[np.ndarray] = []
                if len(pre_timed) >= 6:
                    idxs = np.linspace(0, len(pre_timed) - 1, num=3, dtype=int)
                    sample_frames.extend(pre_timed[int(idx)][1] for idx in idxs)
                elif len(pre_timed) >= 2:
                    sample_frames.append(pre_timed[0][1])
                sample_frames.append(export_frame.copy())

                last_event_text = f"Analyzing with {vlm_provider}... ({trigger_reason[:60]})"
                print(f"[STAGE-1 P{decision.priority} ({decision.score:.2f})] -> Stage-2: {trigger_reason}", flush=True)
                append_activity(
                    "stage1_trigger",
                    f"P{decision.priority} ({decision.score:.2f}): {trigger_reason}",
                    level="trigger",
                    camera=camera_name,
                )
                threading.Thread(
                    target=handle_stage2_job,
                    args=(
                        sample_frames,
                        roi_crop,
                        trigger_reason,
                        decision.score,
                        decision.category_hint,
                        decision.priority,
                        decision.track_ids,
                        session,
                        stgnn_out.graph_summary if stgnn_out else "",
                        audio_snap.anomaly_type,
                        desk_label,
                        cohort_snap.summary if cohort_snap else "",
                        cohort_snap.room_regime if cohort_snap else "",
                        stgnn_out.feature_vec if stgnn_out else [0.0] * 6,
                    ),
                    daemon=True,
                ).start()

            frame_counter += 1
            elapsed = frame_ts - fps_window_start
            if elapsed >= 1.0:
                measured_fps = frame_counter / elapsed
                frame_counter = 0
                fps_window_start = frame_ts

            if frame_ts - last_preview_write >= 0.2:
                last_preview_write = frame_ts
                _write_atomic_image(LIVE_FRAME_PATH, annotated_frame)
                _write_status(
                    {
                        "running": True,
                        "camera_name": camera_name,
                        "source": str(source),
                        "provider": vlm_provider,
                        "fps": round(measured_fps, 1),
                        "motion_score": round(motion_score, 1),
                        "wrist_speed": round(decision.wrist_speed, 2),
                        "strike_score": round(decision.strike_score, 2),
                        "fight_score": round(decision.fight_score, 2),
                        "active_tracks": decision.active_tracks,
                        "dropped_frames": stream.dropped_frames,
                        "reconnects": stream.reconnect_count,
                        "power_mode": "ACTIVE" if awake else "ECO",
                        "stgnn_label": stgnn_out.top_label if stgnn_out else "off",
                        "stgnn_fight": stgnn_out.fight_score if stgnn_out else 0.0,
                        "stgnn_note": stgnn_out.note_pass_score if stgnn_out else 0.0,
                        "stgnn_edges": stgnn_out.inter_edge_count if stgnn_out else 0,
                        "stgnn_summary": stgnn_out.graph_summary if stgnn_out else "off",
                        "audio_available": audio_snap.available,
                        "audio_db": audio_snap.rms_db,
                        "audio_anomaly": audio_snap.anomaly_type,
                        "hand_gesture": last_hand_snap.active_label,
                        "cheating_enabled": effective_exam,
                        "fight_enabled": effective_fight,
                        "desk_count": len(cal_state.desks) if cal_state else 0,
                        "drift_detected": cal_state.drift_detected if cal_state else False,
                        "drift_px": cal_state.drift_px if cal_state else 0.0,
                        "room_regime": cohort_snap.room_regime if cohort_snap else "off",
                        "cohort_max_z": cohort_snap.top_outlier_z if cohort_snap else 0.0,
                        "collusion_pairs": len(cohort_snap.collusion_pairs) if cohort_snap else 0,
                        "cohort_summary": cohort_snap.summary if cohort_snap else "off",
                        "vlm_busy": vlm_busy,
                        "stage3_busy": stage3_busy,
                        "last_event": last_event_text,
                        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
    finally:
        if calibrator is not None:
            calibrator.save()
        if hand_detector is not None:
            hand_detector.close()
        audio_gate.stop()
        recorder.flush_pending(timeout=8.0)
        for t3 in [t for t in stage3_threads if t.is_alive()]:
            t3.join(timeout=10.0)
        stream.release()
        if not headless:
            cv2.destroyAllWindows()
        append_activity("monitor_stop", "Monitor stopped.", level="info", camera=camera_name)
        _write_status(
            {
                "running": False,
                "camera_name": camera_name,
                "source": str(source),
                "provider": vlm_provider,
                "fps": 0.0,
                "motion_score": 0.0,
                "wrist_speed": 0.0,
                "strike_score": 0.0,
                "fight_score": 0.0,
                "active_tracks": 0,
                "dropped_frames": stream.dropped_frames,
                "reconnects": stream.reconnect_count,
                "vlm_busy": False,
                "stage3_busy": False,
                "last_event": "Monitor stopped.",
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )


def parse_args() -> argparse.Namespace:
    load_dotenv(BASE_DIR / ".env")
    parser = argparse.ArgumentParser(description="SafeCampus AI Godfather Monitor")
    parser.add_argument("--source", default=os.getenv("VIDEO_SOURCE", "0"))
    parser.add_argument("--camera-name", default=os.getenv("CAMERA_NAME", "Classroom-Cam-01"))
    parser.add_argument("--yolo-model", default=os.getenv("YOLO_MODEL", "yolo26s.pt"))
    parser.add_argument("--pose-model", default=os.getenv("POSE_MODEL", "yolo26n-pose.pt"))
    parser.add_argument("--provider", default=os.getenv("VLM_PROVIDER", "gemini"))
    parser.add_argument("--model", default=None)
    parser.add_argument("--cooldown", type=float, default=float(os.getenv("COOLDOWN_SECONDS", "10")))
    parser.add_argument("--clip-seconds", type=float, default=float(os.getenv("CLIP_DURATION_SECONDS", "5")))
    parser.add_argument("--exam-sweep-seconds", type=float, default=float(os.getenv("EXAM_SWEEP_SECONDS", "60")))
    parser.add_argument("--fight-sustain", type=float, default=float(os.getenv("FIGHT_SUSTAIN_SECONDS", "0.45")))
    parser.add_argument("--restricted-zone", default=os.getenv("RESTRICTED_ZONE", ""))
    parser.add_argument("--stage2-thinking", default=os.getenv("STAGE2_THINKING_LEVEL", "medium"))
    parser.add_argument("--stage3-thinking", default=os.getenv("STAGE3_THINKING_LEVEL", "high"))
    parser.add_argument("--stage3-audit", dest="stage3_audit", action="store_true")
    parser.add_argument("--no-stage3-audit", dest="stage3_audit", action="store_false")
    parser.set_defaults(stage3_audit=os.getenv("STAGE3_DEEP_AUDIT", "true").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--exam-mode", dest="exam_mode", action="store_true")
    parser.add_argument("--no-exam-mode", dest="exam_mode", action="store_false")
    parser.set_defaults(exam_mode=os.getenv("EXAM_MODE", "true").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--pose", dest="enable_pose", action="store_true")
    parser.add_argument("--no-pose", dest="enable_pose", action="store_false")
    parser.set_defaults(enable_pose=os.getenv("ENABLE_POSE", "true").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--flip", dest="flip", action="store_true")
    parser.add_argument("--no-flip", dest="flip", action="store_false")
    parser.set_defaults(flip=None)
    parser.add_argument("--blur-faces", action="store_true", default=os.getenv("PRIVACY_BLUR_FACES", "false").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--low-light", action="store_true", default=os.getenv("ENHANCE_LOW_LIGHT", "false").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--loop-video", action="store_true")
    parser.add_argument("--stgnn", dest="enable_stgnn", action="store_true")
    parser.add_argument("--no-stgnn", dest="enable_stgnn", action="store_false")
    parser.set_defaults(enable_stgnn=os.getenv("ENABLE_STGNN", "true").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--audio-gate", dest="enable_audio_gate", action="store_true")
    parser.add_argument("--no-audio-gate", dest="enable_audio_gate", action="store_false")
    parser.set_defaults(enable_audio_gate=os.getenv("ENABLE_AUDIO_GATE", "false").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--auto-calibrate", dest="enable_auto_calibrate", action="store_true")
    parser.add_argument("--no-auto-calibrate", dest="enable_auto_calibrate", action="store_false")
    parser.set_defaults(enable_auto_calibrate=os.getenv("ENABLE_AUTO_CALIBRATE", "true").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--eco-skip", type=int, default=int(os.getenv("ECO_FRAME_SKIP", "2")))
    parser.add_argument("--cohort", dest="enable_cohort", action="store_true")
    parser.add_argument("--no-cohort", dest="enable_cohort", action="store_false")
    parser.set_defaults(enable_cohort=os.getenv("ENABLE_COHORT", "true").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--encrypt-clips", dest="encrypt_clips", action="store_true")
    parser.add_argument("--no-encrypt-clips", dest="encrypt_clips", action="store_false")
    parser.set_defaults(encrypt_clips=os.getenv("ENCRYPT_CLIPS", "false").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--imgsz", type=int, default=int(os.getenv("YOLO_IMGSZ", "0")))
    parser.add_argument("--fast-cpu", dest="fast_cpu", action="store_true")
    parser.add_argument("--no-fast-cpu", dest="fast_cpu", action="store_false")
    parser.set_defaults(fast_cpu=os.getenv("FAST_CPU_MODE", "true").strip().lower() in {"1", "true", "yes"})
    parser.add_argument("--hand-gestures", dest="enable_hand_gestures", action="store_true")
    parser.add_argument("--no-hand-gestures", dest="enable_hand_gestures", action="store_false")
    parser.set_defaults(enable_hand_gestures=os.getenv("ENABLE_HAND_GESTURES", "true").strip().lower() in {"1", "true", "yes"})
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_monitor(
        source=args.source,
        camera_name=args.camera_name,
        yolo_model_path=args.yolo_model,
        pose_model_path=args.pose_model,
        vlm_provider=args.provider,
        vlm_model=args.model,
        cooldown_seconds=args.cooldown,
        clip_duration_seconds=args.clip_seconds,
        headless=args.headless,
        flip_horizontal=args.flip,
        exam_mode=args.exam_mode,
        enable_pose=args.enable_pose,
        exam_sweep_seconds=args.exam_sweep_seconds,
        fight_sustain_seconds=args.fight_sustain,
        restricted_zone=parse_zone_string(args.restricted_zone),
        stage2_thinking=args.stage2_thinking,
        stage3_audit=args.stage3_audit,
        stage3_thinking=args.stage3_thinking,
        blur_faces=args.blur_faces,
        low_light=args.low_light,
        loop_video=args.loop_video,
        enable_stgnn=args.enable_stgnn,
        enable_audio_gate=args.enable_audio_gate,
        enable_auto_calibrate=args.enable_auto_calibrate,
        eco_frame_skip=args.eco_skip,
        enable_cohort=args.enable_cohort,
        encrypt_clips=args.encrypt_clips,
        imgsz=args.imgsz,
        fast_cpu=args.fast_cpu,
        enable_hand_gestures=args.enable_hand_gestures,
    )

"""Comprehensive unit tests for SafeCampus AI Godfather 4-stage pipeline."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

import clip_recorder
import database
import notifier
import report_export
from detectors import (
    CLS_BOOK,
    CLS_CELL_PHONE,
    CLS_PERSON,
    CLS_SCISSORS,
    PRIORITY_CRITICAL,
    PRIORITY_HIGH,
    DetectionConfig,
    Stage1Analyzer,
    apply_privacy_blur,
    enhance_low_light,
    extract_roi_crop,
)
from vlm_judge import (
    IncidentReport,
    RiskScores,
    _normalize_thinking_level,
    _supports_media_resolution,
    evaluate_stage3_escalation,
)


class TestGodfatherStage1(unittest.TestCase):
    def test_calm_close_friends_do_not_trigger_fight(self) -> None:
        analyzer = Stage1Analyzer(
            DetectionConfig(exam_mode=False, fight_sustain_seconds=0.4)
        )
        kp_calm = np.zeros((17, 3))
        kp_calm[5] = [100, 120, 0.9]
        kp_calm[6] = [150, 120, 0.9]
        kp_calm[9] = [105, 190, 0.9]
        kp_calm[10] = [145, 190, 0.9]
        boxes = [(CLS_PERSON, (60, 60, 190, 340)), (CLS_PERSON, (155, 60, 285, 340))]
        for t in (1.0, 1.3, 1.6, 1.9, 2.2):
            res = analyzer.evaluate(
                object_boxes=boxes,
                pose_keypoints=[kp_calm, kp_calm],
                frame_width=640,
                frame_height=480,
                motion_score=1.4,
                now=t,
            )
            self.assertIsNone(res.trigger_reason)

    def test_directional_strike_and_recoil_trigger_fight(self) -> None:
        analyzer = Stage1Analyzer(
            DetectionConfig(exam_mode=False, fight_sustain_seconds=0.25)
        )
        kp_a1 = np.zeros((17, 3))
        kp_a1[5], kp_a1[6], kp_a1[9] = [100, 120, 0.9], [150, 120, 0.9], [115, 95, 0.9]
        kp_a2 = kp_a1.copy()
        kp_a2[9] = [235, 85, 0.9]  # rapid punch vector aimed right toward person B

        kp_b = np.zeros((17, 3))
        kp_b[5], kp_b[6], kp_b[9] = [210, 120, 0.9], [260, 120, 0.9], [220, 160, 0.9]

        boxes1 = [(CLS_PERSON, (60, 60, 190, 340)), (CLS_PERSON, (165, 60, 295, 340))]
        boxes2 = [(CLS_PERSON, (65, 60, 195, 340)), (CLS_PERSON, (210, 60, 340, 340))]  # recoil right

        first = analyzer.evaluate(
            object_boxes=boxes1,
            pose_keypoints=[kp_a1, kp_b],
            frame_width=640,
            frame_height=480,
            motion_score=14.0,
            now=1.0,
        )
        self.assertIsNone(first.trigger_reason)

        second = analyzer.evaluate(
            object_boxes=boxes2,
            pose_keypoints=[kp_a2, kp_b],
            frame_width=640,
            frame_height=480,
            motion_score=14.0,
            now=1.2,
        )
        # Continued struggle/recoil at t=1.5
        kp_a3 = kp_a1.copy()
        kp_a3[9] = [130, 90, 0.9]  # pulls back for second swing
        boxes3 = [(CLS_PERSON, (70, 60, 200, 340)), (CLS_PERSON, (220, 60, 350, 340))]
        kp_a4 = kp_a1.copy()
        kp_a4[9] = [245, 82, 0.9]  # second strike vector
        if second.trigger_reason is None:
            _ = analyzer.evaluate(
                object_boxes=boxes3,
                pose_keypoints=[kp_a3, kp_b],
                frame_width=640,
                frame_height=480,
                motion_score=14.0,
                now=1.35,
            )
            third = analyzer.evaluate(
                object_boxes=boxes3,
                pose_keypoints=[kp_a4, kp_b],
                frame_width=640,
                frame_height=480,
                motion_score=14.0,
                now=1.55,
            )
            self.assertIsNotNone(third.trigger_reason)
            self.assertEqual(third.priority, PRIORITY_CRITICAL)
            self.assertEqual(len(third.track_ids), 2)
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            roi = extract_roi_crop(frame, third.roi_box)
            self.assertGreater(roi.shape[0], 0)
        else:
            self.assertEqual(second.priority, PRIORITY_CRITICAL)

    def test_note_passing_phone_book_scissors_and_privacy_blur(self) -> None:
        analyzer = Stage1Analyzer(
            DetectionConfig(exam_mode=True, note_pass_distance_ratio=0.10)
        )
        kp1 = np.zeros((17, 3))
        kp1[0], kp1[5], kp1[6], kp1[10] = [100, 80, 0.9], [80, 120, 0.9], [130, 120, 0.9], [190, 175, 0.9]
        kp2 = np.zeros((17, 3))
        kp2[0], kp2[5], kp2[6], kp2[9] = [260, 80, 0.9], [230, 120, 0.9], [280, 120, 0.9], [200, 178, 0.9]
        pair_boxes = [(CLS_PERSON, (50, 50, 180, 340)), (CLS_PERSON, (200, 50, 330, 340))]
        self.assertIsNone(
            analyzer.evaluate(
                object_boxes=pair_boxes, pose_keypoints=[kp1, kp2], frame_width=640, frame_height=480, motion_score=0.5, now=1.0
            ).trigger_reason
        )
        passed = analyzer.evaluate(
            object_boxes=pair_boxes, pose_keypoints=[kp1, kp2], frame_width=640, frame_height=480, motion_score=0.5, now=1.45
        )
        self.assertIn("note-passing", (passed.trigger_reason or "").lower())
        self.assertEqual(passed.priority, PRIORITY_HIGH)

        phone = analyzer.evaluate(
            object_boxes=[(CLS_PERSON, (10, 10, 100, 200)), (CLS_CELL_PHONE, (20, 20, 50, 60))],
            pose_keypoints=[], frame_width=640, frame_height=480, motion_score=0.0, now=2.0,
        )
        self.assertIn("Cell phone", phone.trigger_reason or "")
        book = analyzer.evaluate(
            object_boxes=[(CLS_PERSON, (10, 10, 100, 200)), (CLS_BOOK, (20, 20, 60, 70))],
            pose_keypoints=[], frame_width=640, frame_height=480, motion_score=0.0, now=2.1,
        )
        self.assertIn("Book/paper notes", book.trigger_reason or "")
        sc = analyzer.evaluate(
            object_boxes=[(CLS_PERSON, (10, 10, 100, 200)), (CLS_SCISSORS, (20, 20, 50, 50))],
            pose_keypoints=[], frame_width=640, frame_height=480, motion_score=0.0, now=2.2,
        )
        self.assertEqual(sc.priority, PRIORITY_CRITICAL)

        img = np.full((240, 320, 3), 120, dtype=np.uint8)
        enh = enhance_low_light(img)
        self.assertEqual(enh.shape, img.shape)
        blurred = apply_privacy_blur(img, [kp1])
        self.assertEqual(blurred.shape, img.shape)


class TestClipDBReportAndVLM(unittest.TestCase):
    def test_timestamped_clip_filmstrip_and_sha256(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        rec = clip_recorder.RollingClipRecorder(
            clips_dir=tmp, fps=10.0, pre_seconds=0.5, post_seconds=0.5
        )
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        roi = np.ones((60, 80, 3), dtype=np.uint8) * 180
        for i in range(6):
            rec.push_frame(frame, ts=10.0 + i * 0.1)
        sess = rec.start_session(frame, roi_frame=roi, trigger_ts=10.5)
        captured: list[clip_recorder.ClipArtifacts] = []
        rec.complete_vlm_for_session(sess, True, "fight", lambda art: captured.append(art))
        for i in range(6):
            rec.push_frame(frame, ts=10.6 + i * 0.1)
        rec.flush_pending()

        self.assertEqual(len(captured), 1)
        art = captured[0]
        self.assertTrue(Path(art.clip_path).exists())
        self.assertTrue(Path(art.thumbnail_path).exists())
        self.assertIsNotNone(art.roi_path)
        self.assertIsNotNone(art.filmstrip_path)
        self.assertEqual(len(art.evidence_hash), 64)

    def test_legacy_migration_analytics_retention_and_html_report(self) -> None:
        tmp = Path(tempfile.mkdtemp()) / "legacy.db"
        conn = sqlite3.connect(str(tmp))
        conn.execute(
            """
            CREATE TABLE incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                camera_name TEXT NOT NULL,
                incident_type TEXT NOT NULL,
                confidence TEXT NOT NULL,
                trigger_reason TEXT NOT NULL,
                summary TEXT NOT NULL,
                clip_path TEXT,
                thumbnail_path TEXT,
                review_status TEXT NOT NULL DEFAULT 'pending'
            );
            """
        )
        conn.execute(
            "INSERT INTO incidents (created_at, camera_name, incident_type, confidence, trigger_reason, summary) "
            "VALUES ('2020-01-01 09:00:00', 'OldCam', 'fight', 'high', 'old', 'old incident');"
        )
        conn.commit()
        conn.close()

        database.init_db(tmp)
        rid = database.log_incident(
            camera_name="Cam-A",
            incident_type="cheating",
            confidence="medium",
            trigger_reason="Note passing",
            summary="Suspected note pass",
            severity="high",
            confidence_score=0.72,
            stage1_score=0.78,
            priority=3,
            track_ids=[1, 2],
            benign_hypothesis="Borrowing a pen",
            violation_hypothesis="Passing folded paper",
            risk_scores={"fight": 0.0, "cheating": 0.72, "suspicious_activity": 0.65, "discipline": 0.1},
            stage2_verdict="detected",
            stage3_status="queued",
            latency_ms=700,
            db_path=tmp,
        )
        database.update_stage3_audit(
            rid,
            incident_detected=False,
            incident_type="none",
            severity="low",
            confidence="high",
            confidence_score=0.94,
            visual_evidence=["Clearly a pen hand-off"],
            false_alarm_check="Pen visible across frames",
            recommended_action="No action",
            summary="Cleared by Stage-3 adversarial audit",
            benign_hypothesis="Borrowing a pen",
            violation_hypothesis="Unverified chit",
            latency_ms=950,
            provider_used="gemini-video:gemini-4-hydrogen",
            db_path=tmp,
        )
        stats = database.get_stats(tmp)
        self.assertEqual(stats["stage3_overturned"], 1)
        an = database.get_analytics(tmp)
        self.assertGreater(an["avg_latency_ms"], 0)

        inc = database.get_incidents(camera_name="Cam-A", db_path=tmp)[0]
        html_bytes = report_export.generate_incident_html_report(inc)
        self.assertIn(b"SafeCampus AI", html_bytes)
        self.assertIn(b"Borrowing a pen", html_bytes)

        removed = database.prune_older_than(30, db_path=tmp)
        self.assertEqual(removed, 1)

    def test_escalation_and_notifier(self) -> None:
        r_fight = IncidentReport(
            incident_detected=True,
            incident_type="fight",
            severity="high",
            confidence_score=0.91,
            confidence="high",
            risk_scores=RiskScores(fight=0.91),
            benign_hypothesis="Rough play",
            violation_hypothesis="Repeated shoving",
            visual_evidence=["Aggressive lunge"],
            false_alarm_check="Clear hostility",
            recommended_action="Intervene",
            summary="Fight detected.",
        )
        esc, reason = evaluate_stage3_escalation(0.85, r_fight)
        self.assertTrue(esc)
        self.assertIn("Fight", reason)
        self.assertTrue(_supports_media_resolution("gemini-4-hydrogen"))
        self.assertEqual(_normalize_thinking_level("gemini-4-hydrogen", "xhigh"), "xhigh")
        self.assertTrue(notifier.should_notify("critical", min_severity="high"))
        self.assertFalse(notifier.should_notify("low", min_severity="high"))


class TestFrontierModules(unittest.TestCase):
    def test_stgnn_graph_forward_note_pass_and_weights_io(self) -> None:
        from detectors import TrackedPerson
        from st_gnn import MultiPersonSTGNN

        gnn = MultiPersonSTGNN(temporal_window=6)
        kp1 = np.zeros((17, 3), dtype=np.float32)
        kp1[0], kp1[5], kp1[6], kp1[9], kp1[10] = (
            [100, 80, 0.9], [80, 120, 0.9], [130, 120, 0.9], [90, 180, 0.9], [190, 175, 0.9]
        )
        kp2 = np.zeros((17, 3), dtype=np.float32)
        kp2[0], kp2[5], kp2[6], kp2[9], kp2[10] = (
            [260, 80, 0.9], [230, 120, 0.9], [280, 120, 0.9], [202, 178, 0.9], [270, 180, 0.9]
        )
        t1 = TrackedPerson(track_id=1, box=(50, 50, 180, 340), center=(115, 195), height=290, pose=kp1)
        t2 = TrackedPerson(track_id=2, box=(200, 50, 330, 340), center=(265, 195), height=290, pose=kp2)

        for i in range(4):
            out = gnn.update([t1, t2], frame_width=640, frame_height=480, now=1.0 + i * 0.1)
        self.assertEqual(out.node_count, 34)
        self.assertGreater(out.inter_edge_count, 0)
        self.assertTrue(any(e.kind == "note_pass" for e in out.top_edges))
        self.assertAlmostEqual(
            out.fight_score + out.note_pass_score + out.peeping_score + out.normal_score,
            1.0,
            places=2,
        )

        wfile = Path(tempfile.mkdtemp()) / "stgnn_w.npz"
        gnn.save_weights(wfile)
        gnn2 = MultiPersonSTGNN(weights_path=wfile)
        self.assertTrue(gnn2.weights_loaded)

    def test_audio_visual_anomaly_classification_and_wakeup(self) -> None:
        from audio_trigger import AudioVisualGate

        sr = 16000
        t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
        gate = AudioVisualGate(enabled=True, sample_rate=sr, wake_hold_seconds=4.0)

        silence = np.zeros_like(t)
        s0 = gate.ingest_audio_chunk(silence, now=1.0)
        self.assertEqual(s0.anomaly_type, "none")
        self.assertFalse(s0.awake)

        # Low-frequency desk thud (150 Hz loud tone)
        thud = 0.45 * np.sin(2 * np.pi * 150.0 * t)
        s1 = gate.ingest_audio_chunk(thud, now=2.0)
        self.assertEqual(s1.anomaly_type, "desk_thud")
        self.assertTrue(s1.awake)

        # High-frequency loud shout (1100 Hz)
        shout = 0.50 * np.sin(2 * np.pi * 1100.0 * t)
        s2 = gate.ingest_audio_chunk(shout, now=3.0)
        self.assertEqual(s2.anomaly_type, "shout")
        self.assertTrue(s2.awake)

        # Soft high-frequency noise (whispered chatter)
        rng = np.random.default_rng(42)
        whisper = 0.03 * rng.standard_normal(t.size).astype(np.float32)
        s3 = gate.ingest_audio_chunk(whisper, now=10.0)
        self.assertEqual(s3.anomaly_type, "whisper_chatter")
        awake, _ = gate.is_awake(motion_score=0.2, now=11.0)
        self.assertTrue(awake)

    def test_auto_calibrator_perspective_desks_and_drift(self) -> None:
        from auto_calibrate import AutoCalibrator
        from detectors import TrackedPerson

        cal_dir = Path(tempfile.mkdtemp())
        cal = AutoCalibrator(camera_name="TestCam", state_dir=cal_dir, drift_threshold_px=15.0)

        # Textured synthetic classroom background for ORB keypoints
        rng = np.random.default_rng(7)
        bg = rng.integers(0, 255, (360, 640, 3), dtype=np.uint8)
        bg = cv2.GaussianBlur(bg, (3, 3), 0) if "cv2" in globals() else bg

        # Back-row student (shorter) + front-row student (taller)
        t_back = TrackedPerson(track_id=1, box=(120, 80, 190, 190), center=(155, 135), height=110.0)
        t_front = TrackedPerson(track_id=2, box=(360, 130, 480, 330), center=(420, 230), height=200.0)

        for _ in range(8):
            state = cal.update(bg, [t_back, t_front], drift_check_interval=100)

        self.assertGreater(state.depth_slope, 0.0)
        self.assertGreaterEqual(len(state.desks), 2)
        self.assertIsNotNone(cal.find_desk_for_person(t_back, 640, 360))
        self.assertLess(
            cal.expected_height_px(190 / 360),
            cal.expected_height_px(330 / 360),
        )
        cal.save()

        cal_loaded = AutoCalibrator(camera_name="TestCam", state_dir=cal_dir)
        self.assertEqual(len(cal_loaded._desks), len(state.desks))

    def test_cohort_consensus_regime_outlier_and_lag_collusion(self) -> None:
        from cohort_consensus import CohortConsensusEngine
        from detectors import TrackedPerson

        engine = CohortConsensusEngine(
            history_len=20,
            max_lag_steps=4,
            min_cohort_size=3,
            outlier_z_threshold=3.0,
            collusion_corr_threshold=0.70,
            collusion_excess_threshold=0.30,
        )

        # 1. Room-wide synchronized head turn -> class_transition (suppresses false alarms!)
        turned = [
            TrackedPerson(
                track_id=i, box=(i * 100, 100, i * 100 + 80, 300),
                center=(i * 100 + 40, 200), height=200.0, head_yaw_ema=0.45,
            )
            for i in range(1, 6)
        ]
        snap_turn = engine.update(turned, now=1.0)
        self.assertEqual(snap_turn.room_regime, "class_transition")
        self.assertLessEqual(snap_turn.suppression_factor, 0.35)

        # 2. Focused exam with 1 strong outlier (ID 5) among 4 calm peers
        exam_engine = CohortConsensusEngine(history_len=20, min_cohort_size=3)
        calm_plus_one = [
            TrackedPerson(
                track_id=i, box=(i * 100, 100, i * 100 + 80, 300),
                center=(i * 100 + 40, 200), height=200.0,
                head_yaw_ema=0.55 if i == 5 else 0.04,
                wrist_speed_ema=0.50 if i == 5 else 0.05,
                speed_norm=0.02,
            )
            for i in range(1, 6)
        ]
        snap_out = exam_engine.update(calm_plus_one, now=2.0)
        self.assertEqual(snap_out.room_regime, "focused_exam")
        self.assertEqual(snap_out.top_outlier_id, 5)
        self.assertGreaterEqual(snap_out.top_outlier_z, 3.0)

        # 3. Coordinated turn-taking collusion between ID 1 and ID 2 (lag = 2 frames)
        col_engine = CohortConsensusEngine(
            history_len=20,
            max_lag_steps=4,
            min_cohort_size=3,
            collusion_corr_threshold=0.70,
            collusion_excess_threshold=0.30,
        )
        wave = [0.02, 0.03, 0.22, 0.30, 0.24, 0.04, 0.02, 0.03, 0.23, 0.31, 0.22, 0.03, 0.02, 0.02, 0.25, 0.29]
        last_snap = None
        for step in range(len(wave)):
            sig_a = wave[step]
            sig_b = wave[max(0, step - 2)]
            peers = [
                TrackedPerson(
                    track_id=1, box=(50, 100, 130, 300), center=(90, 200), height=200.0,
                    head_yaw_ema=sig_a, wrist_speed_ema=0.05, speed_norm=0.01,
                ),
                TrackedPerson(
                    track_id=2, box=(160, 100, 240, 300), center=(200, 200), height=200.0,
                    head_yaw_ema=sig_b, wrist_speed_ema=0.05, speed_norm=0.01,
                ),
                TrackedPerson(
                    track_id=3, box=(280, 100, 360, 300), center=(320, 200), height=200.0,
                    head_yaw_ema=0.04 + 0.01 * (step % 2), wrist_speed_ema=0.05, speed_norm=0.01,
                ),
                TrackedPerson(
                    track_id=4, box=(390, 100, 470, 300), center=(430, 200), height=200.0,
                    head_yaw_ema=0.05, wrist_speed_ema=0.05, speed_norm=0.01,
                ),
                TrackedPerson(
                    track_id=5, box=(500, 100, 580, 300), center=(540, 200), height=200.0,
                    head_yaw_ema=0.03 + 0.005 * ((step + 1) % 3), wrist_speed_ema=0.05, speed_norm=0.01,
                ),
            ]
            last_snap = col_engine.update(peers, now=1.0 + step * 0.25)

        assert last_snap is not None
        self.assertGreaterEqual(len(last_snap.collusion_pairs), 1)
        pair_ids = {last_snap.collusion_pairs[0].person_a, last_snap.collusion_pairs[0].person_b}
        self.assertEqual(pair_ids, {1, 2})
        self.assertIn("COLLUSION LINK", last_snap.summary)


class TestProductionAndResearchUpgrades(unittest.TestCase):
    def test_security_rbac_encryption_and_tamper_evident_audit(self) -> None:
        import security

        ok_a, role_a, _, _ = security.authenticate_user("admin", "admin123")
        ok_t, role_t, _, _ = security.authenticate_user("teacher", "teacher123")
        ok_bad, _, _, _ = security.authenticate_user("admin", "wrong")
        self.assertTrue(ok_a and role_a == "admin")
        self.assertTrue(ok_t and role_t == "teacher")
        self.assertFalse(ok_bad)
        self.assertTrue(security.has_permission("admin", "delete_clip"))
        self.assertFalse(security.has_permission("teacher", "delete_clip"))

        # Fernet authenticated clip encryption round-trip
        tmp_dir = Path(tempfile.mkdtemp())
        key_p = tmp_dir / "test.key"
        mp4 = tmp_dir / "sample.mp4"
        mp4.write_bytes(b"FAKE_MP4_PAYLOAD_123456")
        enc = security.encrypt_clip_file(mp4, key_path=key_p)
        self.assertFalse(mp4.exists())
        self.assertTrue(security.is_encrypted_clip(str(enc)))
        self.assertNotEqual(enc.read_bytes(), b"FAKE_MP4_PAYLOAD_123456")
        self.assertEqual(security.read_clip_bytes(str(enc), key_path=key_p), b"FAKE_MP4_PAYLOAD_123456")

        # Tamper-evident SHA-256 access audit chain
        db_p = tmp_dir / "audit.db"
        database.log_access_event(actor_user="teacher", actor_role="teacher", action="confirm", target_id="1", db_path=db_p)
        database.log_access_event(actor_user="admin", actor_role="admin", action="download_clip", target_id="1", db_path=db_p)
        intact, count, _ = database.verify_audit_chain(db_p)
        self.assertTrue(intact)
        self.assertEqual(count, 2)

        # Simulate tampering with DB row -> chain check MUST fail
        conn = sqlite3.connect(str(db_p))
        conn.execute("UPDATE access_audit SET details = 'TAMPERED' WHERE id = 1;")
        conn.commit()
        conn.close()
        intact2, _, msg = database.verify_audit_chain(db_p)
        self.assertFalse(intact2)
        self.assertIn("Tampered", msg)

    def test_crowd_circle_medical_fall_and_camera_watchdog(self) -> None:
        from detectors import TrackedPerson
        from safety_detectors import SafetyPrecursorDetector
        from camera_watchdog import CameraWatchdog

        sd = SafetyPrecursorDetector(crowd_min_people=4, crowd_hold_seconds=0.5, fall_hold_seconds=5.0)

        # 4 students encircling center (320, 240)
        ring = [
            TrackedPerson(track_id=1, box=(240, 110, 290, 220), center=(265, 165), height=110.0),
            TrackedPerson(track_id=2, box=(360, 110, 410, 220), center=(385, 165), height=110.0),
            TrackedPerson(track_id=3, box=(360, 250, 410, 360), center=(385, 305), height=110.0),
            TrackedPerson(track_id=4, box=(240, 250, 290, 360), center=(265, 305), height=110.0),
        ]
        self.assertIsNone(sd.evaluate(ring, frame_width=640, now=1.0))
        evt = sd.evaluate(ring, frame_width=640, now=1.7)
        self.assertIsNotNone(evt)
        self.assertEqual(evt.kind, "crowd_circle")

        # Single collapsed motionless person for >5s
        sd2 = SafetyPrecursorDetector(fall_hold_seconds=5.0)
        fallen = [TrackedPerson(track_id=9, box=(200, 320, 380, 410), center=(290, 365), height=90.0, speed_norm=0.01)]
        self.assertIsNone(sd2.evaluate(fallen, frame_width=640, now=10.0))
        med = sd2.evaluate(fallen, frame_width=640, now=15.5)
        self.assertIsNotNone(med)
        self.assertEqual(med.kind, "medical_distress")

        # Watchdog blackout + offline check
        wd = CameraWatchdog(offline_seconds=15.0, tamper_hold_seconds=1.5)
        black = np.zeros((120, 160, 3), dtype=np.uint8)
        self.assertIsNone(wd.inspect_frame(black, now=1.0))
        alert = wd.inspect_frame(black, now=3.0)
        self.assertIsNotNone(alert)
        self.assertEqual(alert.kind, "blackout")
        wd2 = CameraWatchdog(offline_seconds=15.0)
        self.assertIsNone(wd2.check_offline(now=10.0))
        off = wd2.check_offline(now=26.0)
        self.assertIsNotNone(off)
        self.assertEqual(off.kind, "offline")

    def test_active_learning_trainer_and_benchmark_pipeline(self) -> None:
        import benchmark
        import feedback_loop
        import train_stgnn

        tmp = Path(tempfile.mkdtemp())
        fb_dir = tmp / "fb"
        x, y = train_stgnn.generate_synthetic_dataset(samples_per_class=10, seed=1)
        for i in range(x.shape[0]):
            feedback_loop.record_feedback_sample(i + 1, feature_vec=x[i], predicted_label="fight", feedback_dir=fb_dir)
            action = "dismissed" if y[i] == 3 else "confirmed"
            feedback_loop.label_feedback_sample(
                i + 1, review_action=action, incident_type=feedback_loop.IDX_TO_CLASS[y[i]], feedback_dir=fb_dir
            )

        stats = feedback_loop.get_feedback_stats(fb_dir)
        self.assertEqual(stats["labeled_samples"], 40)
        self.assertEqual(stats["hard_negatives"], 10)

        w_out = tmp / "stgnn_trained.npz"
        tr_res = train_stgnn.retrain_from_feedback(feedback_dir=fb_dir, output_path=w_out, min_samples=8)
        self.assertTrue(w_out.exists())
        self.assertGreaterEqual(tr_res["val_accuracy"], 0.7)

        b_rep = benchmark.run_benchmark(x, y, trained_weights_path=w_out, out_dir=tmp / "bench", synthetic_label=True)
        self.assertIn("trained_stgnn", b_rep)
        self.assertTrue((tmp / "bench" / "benchmark_charts.png").exists())

    def test_debounce_activity_env_email_and_circuit_breaker(self) -> None:
        from unittest.mock import MagicMock, patch
        import activity_log
        import vlm_judge
        from auto_calibrate import AutoCalibrator
        from detectors import TrackedPerson

        # 1. Temporal object persistence ignores 1-frame ghosts & cached non-fresh frames
        deb = Stage1Analyzer(DetectionConfig(exam_mode=True, object_confirm_frames=2))
        ph_boxes = [(CLS_PERSON, (10, 10, 100, 200)), (CLS_CELL_PHONE, (20, 20, 50, 60))]
        self.assertIsNone(
            deb.evaluate(
                object_boxes=ph_boxes, pose_keypoints=[], frame_width=640, frame_height=480,
                motion_score=0.0, now=1.0, update_object_persistence=True,
            ).trigger_reason
        )
        # Cached pose frame must NOT count as a second hit
        self.assertIsNone(
            deb.evaluate(
                object_boxes=ph_boxes, pose_keypoints=[], frame_width=640, frame_height=480,
                motion_score=0.0, now=1.05, update_object_persistence=False,
            ).trigger_reason
        )
        # Second fresh YOLO detection confirms the phone
        hit = deb.evaluate(
            object_boxes=ph_boxes, pose_keypoints=[], frame_width=640, frame_height=480,
            motion_score=0.0, now=1.1, update_object_persistence=True,
        )
        self.assertIn("Cell phone", hit.trigger_reason or "")

        # 2. Activity log ring buffer + safe .env updater preserving existing secrets
        tmp = Path(tempfile.mkdtemp())
        log_p = tmp / "activity.jsonl"
        activity_log.append_activity("stage2_cleared", "Benign hug", level="cleared", log_path=log_p)
        activity_log.append_activity("stage2_detected", "Phone found", level="alert", log_path=log_p)
        acts = activity_log.read_activity(limit=5, log_path=log_p)
        self.assertEqual(acts[0]["event"], "stage2_detected")
        self.assertEqual(acts[1]["event"], "stage2_cleared")

        env_p = tmp / ".env"
        env_p.write_text("# comment\nGEMINI_API_KEY=KEEP_ME\nALERT_EMAIL_TO=\n", encoding="utf-8")
        activity_log.update_env_vars({"ALERT_EMAIL_TO": "test@school.edu"}, env_path=env_p)
        saved_env = env_p.read_text(encoding="utf-8")
        self.assertIn("GEMINI_API_KEY=KEEP_ME", saved_env)
        self.assertIn("ALERT_EMAIL_TO=test@school.edu", saved_env)

        # 3. SMTP email alert builder + attachment (mocked SMTP server)
        snap = tmp / "snap.jpg"
        snap.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
        fake_smtp = MagicMock()
        with patch("notifier.smtplib.SMTP") as mock_smtp_cls:
            mock_smtp_cls.return_value.__enter__.return_value = fake_smtp
            ok, msg = notifier.send_email_alert(
                {
                    "id": 7, "camera_name": "Cam-1", "incident_type": "cheating",
                    "severity": "high", "confidence_score": 0.92, "stage3_status": "confirmed",
                    "summary": "Phone detected under desk", "thumbnail_path": str(snap),
                },
                to_emails="principal@school.edu",
                smtp_host="smtp.gmail.com",
                smtp_port=587,
                smtp_user="sender@gmail.com",
                smtp_password="app-password-1234",
                use_tls=True,
            )
        self.assertTrue(ok, msg)
        fake_smtp.starttls.assert_called_once()
        fake_smtp.login.assert_called_once_with("sender@gmail.com", "app-password-1234")
        sent_msg = fake_smtp.send_message.call_args[0][0]
        self.assertIn("principal@school.edu", sent_msg["To"])
        self.assertIn("CHEATING", sent_msg["Subject"])

        # 4. AutoCalibrator ignores close-up webcam selfie frame
        cal = AutoCalibrator(camera_name="SelfieCam", state_dir=tmp)
        big_person = TrackedPerson(track_id=1, box=(10, 40, 500, 470), center=(255, 255), height=430.0)
        bg = np.full((480, 640, 3), 180, dtype=np.uint8)
        for _ in range(15):
            st_cal = cal.update(bg, [big_person])
        self.assertEqual(len(st_cal.desks), 0)

        # 5. VLM circuit breaker demotes failing 503 model to end of cascade
        vlm_judge._MODEL_COOLDOWN_UNTIL.clear()
        vlm_judge._mark_model_unhealthy("gemini-4-hydrogen", RuntimeError("503 high demand"))
        cands = vlm_judge._candidate_gemini_models("gemini-4-hydrogen")
        self.assertNotEqual(cands[0], "gemini-4-hydrogen")
        self.assertEqual(cands[-1], "gemini-4-hydrogen")
        vlm_judge._MODEL_COOLDOWN_UNTIL.clear()

    def test_hard_timeout_bytetrack_ema_and_gif_replay(self) -> None:
        import time as _t
        import vlm_judge
        from detectors import PersonTracker
        from st_gnn import MultiPersonSTGNN

        # 1. Hard wall-clock timeout aborts stalled VLM calls instead of hanging 59s
        t0 = _t.perf_counter()
        with self.assertRaises(TimeoutError):
            vlm_judge._call_with_hard_timeout(lambda: _t.sleep(5.0), timeout_seconds=2.0)
        self.assertLess(_t.perf_counter() - t0, 3.2)

        # 2. ByteTrack-style 2-stage tracker retains ID & increments hits across overlap
        tr = PersonTracker()
        t_list = tr.update([(50, 50, 150, 300)], [None], frame_width=640, now=1.0)
        tid0 = t_list[0].track_id
        t_list2 = tr.update([(65, 52, 165, 302)], [None], frame_width=640, now=1.2)
        self.assertEqual(t_list2[0].track_id, tid0)
        self.assertEqual(t_list2[0].hits, 2)

        # 3. ST-GNN joint velocity EMA initializes and cleans cache cleanly
        gnn = MultiPersonSTGNN(temporal_window=5)
        kp = np.zeros((17, 3), dtype=np.float32)
        kp[0] = [100, 80, 0.9]; kp[5] = [80, 120, 0.9]; kp[6] = [120, 120, 0.9]; kp[9] = [90, 170, 0.9]
        p = tr.update([(60, 50, 160, 300)], [kp], frame_width=640, now=1.4)[0]
        gnn.update([p], frame_width=640, frame_height=480, now=1.4)
        kp2 = kp.copy(); kp2[9] = [130, 170, 0.9]
        p.pose = kp2
        out = gnn.update([p], frame_width=640, frame_height=480, now=1.6)
        self.assertEqual(out.node_count, 17)
        self.assertTrue(len(gnn._joint_vel_ema) > 0)

        # 4. Universal GIF replay generates valid GIF bytes from an MP4 clip (no ffmpeg needed)
        tmp = Path(tempfile.mkdtemp())
        rec = clip_recorder.RollingClipRecorder(clips_dir=tmp, fps=10.0, pre_seconds=0.3, post_seconds=0.3)
        fr = np.full((120, 160, 3), 90, dtype=np.uint8)
        for i in range(4):
            rec.push_frame(fr, ts=1.0 + i * 0.1)
        sess = rec.start_session(fr, trigger_ts=1.3)
        saved: list[clip_recorder.ClipArtifacts] = []
        rec.complete_vlm_for_session(sess, True, "test", lambda a: saved.append(a))
        for i in range(4):
            rec.push_frame(fr, ts=1.4 + i * 0.1)
        rec.flush_pending()
        raw = Path(saved[0].clip_path).read_bytes()
        gif = clip_recorder.build_replay_gif_bytes(raw)
        self.assertIsNotNone(gif)
        self.assertTrue(gif[:6] in (b"GIF89a", b"GIF87a"))

        # 5. Stage-1 static laptop/book labels must NOT override clean Gemini clearance
        clean_notebook = IncidentReport(
            incident_detected=False,
            incident_type="none",
            document_type="notebook_or_book",
            severity="low",
            confidence_score=0.92,
            confidence="high",
            risk_scores=RiskScores(cheating=0.05),
            benign_hypothesis="Spiral paper notebook held by student",
            violation_hypothesis="YOLO guessed laptop",
            visual_evidence=["Flexible white pages and spiral wire rings"],
            false_alarm_check="Clearly a paper notebook, not a laptop.",
            recommended_action="No action needed.",
            summary="Physical notebook mislabeled as laptop by Stage-1.",
        )
        esc_nb, _ = evaluate_stage3_escalation(0.82, clean_notebook, stage1_category="laptop_check")
        self.assertFalse(esc_nb)
        # Critical fight kinematics MUST still override borderline benign verdict
        esc_ft, _ = evaluate_stage3_escalation(0.85, clean_notebook.model_copy(update={"confidence_score": 0.75}), stage1_category="fight")
        self.assertTrue(esc_ft)

    def test_hand_gesture_cheating_signals_and_debounce(self) -> None:
        from hand_gestures import (
            HandGestureDetector,
            HandObservation,
            classify_hand_landmarks,
        )

        def _make_hand(
            *, thumb: bool = False, idx: bool = False, mid: bool = False,
            rng: bool = False, pnk: bool = False, sideways_idx: bool = False, ok_pinch: bool = False,
        ) -> list[tuple[float, float]]:
            pts = [(0.50, 0.80)] * 21  # wrist
            # MCP bases
            pts[1], pts[2] = (0.44, 0.74), (0.40, 0.66)
            pts[5], pts[9], pts[13], pts[17] = (0.43, 0.56), (0.50, 0.54), (0.56, 0.56), (0.61, 0.59)
            # Thumb
            if thumb:
                pts[3], pts[4] = (0.31, 0.60), (0.24, 0.52)
            elif ok_pinch:
                pts[3], pts[4] = (0.39, 0.52), (0.41, 0.45)
            else:
                pts[3], pts[4] = (0.45, 0.64), (0.47, 0.60)
            # Index
            if ok_pinch:
                pts[6], pts[7], pts[8] = (0.40, 0.48), (0.41, 0.45), (0.42, 0.45)
            elif sideways_idx:
                pts[6], pts[7], pts[8] = (0.56, 0.56), (0.66, 0.56), (0.76, 0.56)
            elif idx:
                pts[6], pts[7], pts[8] = (0.43, 0.44), (0.43, 0.36), (0.43, 0.28)
            else:
                pts[6], pts[7], pts[8] = (0.43, 0.52), (0.44, 0.58), (0.45, 0.61)
            # Middle, Ring, Pinky
            for base_x, (m, p, t_ext) in ((0.50, (10, 12, mid)), (0.56, (14, 16, rng)), (0.61, (18, 20, pnk))):
                if t_ext:
                    pts[m], pts[m + 1], pts[p] = (base_x, 0.42), (base_x, 0.34), (base_x, 0.26)
                else:
                    pts[m], pts[m + 1], pts[p] = (base_x, 0.53), (base_x, 0.59), (base_x, 0.62)
            return pts

        self.assertEqual(classify_hand_landmarks(_make_hand())[0], "none")
        self.assertEqual(classify_hand_landmarks(_make_hand(idx=True))[0], "1_finger")
        self.assertEqual(classify_hand_landmarks(_make_hand(idx=True, mid=True))[0], "2_fingers")
        self.assertEqual(classify_hand_landmarks(_make_hand(idx=True, mid=True, rng=True))[0], "3_fingers")
        self.assertEqual(classify_hand_landmarks(_make_hand(idx=True, mid=True, rng=True, pnk=True))[0], "4_fingers")
        self.assertEqual(classify_hand_landmarks(_make_hand(thumb=True, idx=True, mid=True, rng=True, pnk=True))[0], "open_palm")
        self.assertEqual(classify_hand_landmarks(_make_hand(ok_pinch=True, mid=True, rng=True, pnk=True))[0], "ok_sign")
        self.assertEqual(classify_hand_landmarks(_make_hand(sideways_idx=True))[0], "sideways_point")
        self.assertEqual(classify_hand_landmarks(_make_hand(thumb=True))[0], "thumbs_signal")

        det = HandGestureDetector(hold_seconds=0.85, event_cooldown_seconds=4.0)
        try:
            self.assertTrue(det.available)
            obs = [HandObservation(landmarks_px=[(100, 100)] * 21, roi_box=(50, 50, 150, 150), gesture="2_fingers", extended_count=2)]
            self.assertIsNone(det.update_from_observations(obs, now=1.0).event)
            self.assertIsNone(det.update_from_observations(obs, now=1.5).event)
            ev = det.update_from_observations(obs, now=2.0).event
            self.assertIsNotNone(ev)
            self.assertIn("2 fingers", ev.reason)
            # Cooldown suppresses immediate repeat spam
            self.assertIsNone(det.update_from_observations(obs, now=3.0).event)
        finally:
            det.close()

    def test_live_cheating_and_fighting_calibration_profile(self) -> None:
        import calibration_profile as cp
        from safety_detectors import SafetyPrecursorDetector
        from detectors import TrackedPerson

        tmp = Path(tempfile.mkdtemp()) / "cal.json"
        prof = cp.CalibrationProfile(cheating_enabled=False, fight_enabled=False, **cp.FIGHT_PRESETS["strict"])
        cp.save_profile(prof, path=tmp)
        loaded = cp.load_profile(path=tmp)
        self.assertFalse(loaded.cheating_enabled)
        self.assertFalse(loaded.fight_enabled)
        self.assertAlmostEqual(loaded.fight_score_threshold, 0.42)

        # Fight OFF completely suppresses directional punch + recoil
        az_no_fight = Stage1Analyzer(DetectionConfig(exam_mode=False, fight_mode=False, detect_phones=False, fight_sustain_seconds=0.2))
        kp_a1 = np.zeros((17, 3)); kp_a1[5], kp_a1[6], kp_a1[9] = [100, 120, 0.9], [150, 120, 0.9], [115, 95, 0.9]
        kp_a2 = kp_a1.copy(); kp_a2[9] = [245, 85, 0.9]
        kp_b = np.zeros((17, 3)); kp_b[5], kp_b[6] = [210, 120, 0.9], [260, 120, 0.9]
        b1 = [(CLS_PERSON, (60, 60, 190, 340)), (CLS_PERSON, (165, 60, 295, 340))]
        b2 = [(CLS_PERSON, (65, 60, 195, 340)), (CLS_PERSON, (220, 60, 350, 340))]
        for t, bx, kpa in ((1.0, b1, kp_a1), (1.2, b2, kp_a2), (1.5, b2, kp_a2)):
            res = az_no_fight.evaluate(object_boxes=bx, pose_keypoints=[kpa, kp_b], frame_width=640, frame_height=480, motion_score=16.0, now=t)
            self.assertIsNone(res.trigger_reason)

        # Cheating + Phones OFF ignores cell phone/book
        res_ph = az_no_fight.evaluate(
            object_boxes=[(CLS_PERSON, (10, 10, 120, 220)), (CLS_CELL_PHONE, (20, 20, 50, 60)), (CLS_BOOK, (20, 20, 60, 70))],
            pose_keypoints=[], frame_width=640, frame_height=480, motion_score=0.0, now=2.0,
        )
        self.assertIsNone(res_ph.trigger_reason)

        # Crowd-circle OFF ignores ring but still catches medical fall
        sd = SafetyPrecursorDetector(enable_crowd_circle=False, crowd_min_people=4, crowd_hold_seconds=0.5, fall_hold_seconds=5.0)
        ring = [
            TrackedPerson(track_id=1, box=(240, 110, 290, 220), center=(265, 165), height=110.0),
            TrackedPerson(track_id=2, box=(360, 110, 410, 220), center=(385, 165), height=110.0),
            TrackedPerson(track_id=3, box=(360, 250, 410, 360), center=(385, 305), height=110.0),
            TrackedPerson(track_id=4, box=(240, 250, 290, 360), center=(265, 305), height=110.0),
        ]
        sd.evaluate(ring, frame_width=640, frame_height=480, now=1.0)
        self.assertIsNone(sd.evaluate(ring, frame_width=640, frame_height=480, now=2.0))
        fallen = [TrackedPerson(track_id=9, box=(200, 320, 380, 410), center=(290, 365), height=90.0, speed_norm=0.01)]
        sd.evaluate(fallen, frame_width=640, frame_height=480, now=10.0)
        self.assertEqual(sd.evaluate(fallen, frame_width=640, frame_height=480, now=15.5).kind, "medical_distress")


if __name__ == "__main__":
    unittest.main()

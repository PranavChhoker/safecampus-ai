"""SafeCampus AI — Godfather Command Center (4-Tab Forensic Operations Console)."""

from __future__ import annotations

import csv
import ctypes
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from activity_log import clear_activity, read_activity, update_env_vars
from calibration_profile import (
    CHEATING_PRESETS,
    FIGHT_PRESETS,
    CalibrationProfile,
    load_profile,
    save_profile,
)
from clip_recorder import build_replay_gif_bytes
from database import (
    delete_incident,
    get_access_audit,
    get_analytics,
    get_cameras,
    get_db_path,
    get_incidents,
    get_stats,
    init_db,
    log_access_event,
    log_incident,
    prune_older_than,
    update_review_status,
    update_stage3_audit,
    verify_audit_chain,
)
from feedback_loop import get_feedback_stats, label_feedback_sample
from notifier import dispatch_alert_sync, is_email_configured, send_email_alert
from report_export import generate_incident_html_report
from security import authenticate_user, has_permission, is_encrypted_clip, read_clip_bytes
from train_stgnn import retrain_from_feedback
from vlm_judge import audit_video_clip_stage3

BASE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = BASE_DIR / "runtime"
CLIPS_DIR = BASE_DIR / "saved_clips"
TEST_VIDEOS_DIR = BASE_DIR / "test_videos"
CAMERAS_CONFIG_PATH = BASE_DIR / "cameras.example.json"
PID_FILE = RUNTIME_DIR / "monitor.pid"
STOP_SIGNAL = RUNTIME_DIR / "stop.signal"
FORCE_SIGNAL = RUNTIME_DIR / "manual_audit.signal"
RECALIBRATE_SIGNAL = RUNTIME_DIR / "recalibrate.signal"
LIVE_FRAME_PATH = RUNTIME_DIR / "live_latest.jpg"
STATUS_PATH = RUNTIME_DIR / "monitor_status.json"
MONITOR_LOG_PATH = RUNTIME_DIR / "monitor.log"

load_dotenv(BASE_DIR / ".env")
init_db()
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
TEST_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="SafeCampus AI • Godfather Command Center",
    page_icon="🛡️",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp { background: linear-gradient(180deg, #0b1120 0%, #0f172a 100%); }
      .hero-box {
        background: linear-gradient(135deg, rgba(15,23,42,0.95), rgba(30,41,59,0.88));
        border: 1px solid rgba(56,189,248,0.28);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 14px;
      }
      .hero-title { font-size: 28px; font-weight: 800; color: #f8fafc; margin: 0; }
      .hero-sub { font-size: 13px; color: #94a3b8; margin-top: 4px; }
      .pill {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 11px; font-weight: 700; letter-spacing: 0.04em; margin-right: 6px;
      }
      .pill-critical { background: #7f1d1d; color: #fecaca; border: 1px solid #ef4444; }
      .pill-high { background: #7c2d12; color: #fed7aa; border: 1px solid #f97316; }
      .pill-medium { background: #78350f; color: #fde68a; border: 1px solid #f59e0b; }
      .pill-low { background: #0c4a6e; color: #bae6fd; border: 1px solid #38bdf8; }
      .pill-live { background: #064e3b; color: #a7f3d0; border: 1px solid #10b981; }
      .hyp-card {
        background: rgba(15,23,42,0.85); border: 1px solid #334155;
        border-radius: 10px; padding: 12px 14px; margin-bottom: 8px;
      }
      .act-row {
        background: rgba(15,23,42,0.72); border-left: 3px solid #38bdf8;
        border-radius: 6px; padding: 6px 10px; margin-bottom: 5px;
        font-size: 12px; color: #e2e8f0; line-height: 1.35;
      }
      .act-alert { border-left-color: #ef4444; background: rgba(127,29,29,0.28); }
      .act-cleared { border-left-color: #10b981; background: rgba(6,78,59,0.22); }
      .act-trigger { border-left-color: #f59e0b; background: rgba(120,53,15,0.24); }
      .act-error { border-left-color: #f43f5e; background: rgba(136,19,55,0.32); }
      .act-warning { border-left-color: #fb923c; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            # Fast Win32 check (~0.02 ms) instead of spawning tasklist.exe (~200 ms)
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        os.kill(pid, 0)
        return True
    except Exception:
        return False


def _get_monitor_pid() -> int | None:
    if not PID_FILE.exists():
        return None
    try:
        pid = int(PID_FILE.read_text(encoding="utf-8").strip())
        if _is_pid_running(pid):
            return pid
        PID_FILE.unlink(missing_ok=True)
        return None
    except Exception:
        return None


def _start_monitor(**kw: Any) -> int:
    STOP_SIGNAL.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        str(BASE_DIR / "monitor.py"),
        "--source", kw["source"],
        "--camera-name", kw["camera_name"],
        "--provider", kw["provider"],
        "--cooldown", str(kw["cooldown"]),
        "--clip-seconds", str(kw["clip_seconds"]),
        "--exam-sweep-seconds", str(kw["exam_sweep_seconds"]),
        "--fight-sustain", str(kw["fight_sustain"]),
        "--stage2-thinking", kw["stage2_thinking"],
        "--stage3-thinking", kw["stage3_thinking"],
        "--headless",
        "--flip" if kw["flip_horizontal"] else "--no-flip",
        "--exam-mode" if kw["exam_mode"] else "--no-exam-mode",
        "--pose" if kw["enable_pose"] else "--no-pose",
        "--stage3-audit" if kw["stage3_audit"] else "--no-stage3-audit",
        "--stgnn" if kw.get("enable_stgnn", True) else "--no-stgnn",
        "--audio-gate" if kw.get("enable_audio_gate", False) else "--no-audio-gate",
        "--auto-calibrate" if kw.get("enable_auto_calibrate", True) else "--no-auto-calibrate",
        "--cohort" if kw.get("enable_cohort", True) else "--no-cohort",
        "--encrypt-clips" if kw.get("encrypt_clips", False) else "--no-encrypt-clips",
        "--eco-skip", str(kw.get("eco_skip", 2)),
        "--yolo-model", str(kw.get("yolo_model", "yolo26s.pt")),
        "--imgsz", str(kw.get("imgsz", 0)),
        "--fast-cpu" if kw.get("fast_cpu", True) else "--no-fast-cpu",
        "--hand-gestures" if kw.get("enable_hand_gestures", True) else "--no-hand-gestures",
    ]
    if kw.get("restricted_zone"):
        cmd.extend(["--restricted-zone", kw["restricted_zone"]])
    if kw.get("model_name", "").strip():
        cmd.extend(["--model", kw["model_name"].strip()])
    if kw.get("blur_faces"):
        cmd.append("--blur-faces")
    if kw.get("low_light"):
        cmd.append("--low-light")
    if kw.get("loop_video"):
        cmd.append("--loop-video")

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    log_fh = MONITOR_LOG_PATH.open("w", encoding="utf-8", errors="replace")
    child_env = os.environ.copy()
    child_env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        cmd,
        cwd=str(BASE_DIR),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=child_env,
    )
    log_fh.close()
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    return proc.pid


def _read_monitor_log_tail(max_lines: int = 35) -> str:
    if not MONITOR_LOG_PATH.exists():
        return ""
    try:
        lines = MONITOR_LOG_PATH.read_text(encoding="utf-8", errors="ignore").splitlines()
        return "\n".join(lines[-max_lines:])
    except Exception:
        return ""


def _stop_monitor() -> None:
    STOP_SIGNAL.write_text("stop", encoding="utf-8")
    pid = _get_monitor_pid()
    if pid:
        time.sleep(0.8)
        if _is_pid_running(pid):
            try:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/F", "/PID", str(pid)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    os.kill(pid, 15)
            except Exception:
                pass
    PID_FILE.unlink(missing_ok=True)


def _read_status() -> dict[str, Any]:
    if not STATUS_PATH.exists():
        return {}
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _incidents_to_csv(rows: list[dict[str, Any]]) -> bytes:
    buf = io.StringIO()
    fields = [
        "id", "created_at", "camera_name", "incident_type", "severity",
        "confidence", "confidence_score", "stage1_score", "priority",
        "stage2_verdict", "stage3_status", "stage3_reason", "review_status",
        "provider_used", "latency_ms", "incident_timestamp_sec",
        "trigger_reason", "summary", "benign_hypothesis", "violation_hypothesis",
        "false_alarm_check", "recommended_action", "reviewer_notes",
        "evidence_hash", "clip_path",
    ]
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue().encode("utf-8")


@st.cache_data(show_spinner=False, max_entries=16)
def _cached_replay_gif(raw_mp4: bytes) -> bytes | None:
    return build_replay_gif_bytes(raw_mp4)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 2)


# --- Role-Based Access Control (DPDP-Ready Login Gate) ---
rbac_enabled = os.getenv("ENABLE_RBAC", "true").strip().lower() in {"1", "true", "yes"}
if not rbac_enabled:
    st.session_state.setdefault("auth_user", "admin")
    st.session_state.setdefault("auth_role", "admin")
    st.session_state.setdefault("auth_display", "Admin (RBAC Disabled)")
    st.session_state.setdefault("auth_demo_creds", False)

if rbac_enabled and "auth_role" not in st.session_state:
    st.title("🔐 SafeCampus AI — Authorized Staff Login")
    st.caption("Role-Based Access Control protects student CCTV records (Teacher vs. Principal/Admin).")
    with st.form("login_form"):
        u = st.text_input("Username", placeholder="teacher or admin")
        p = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In", width="stretch")
    if submitted:
        ok, role, display, using_demo = authenticate_user(u, p)
        if ok and role:
            st.session_state["auth_user"] = u.strip().lower()
            st.session_state["auth_role"] = role
            st.session_state["auth_display"] = display
            st.session_state["auth_demo_creds"] = using_demo
            log_access_event(actor_user=u.strip().lower(), actor_role=role, action="login", details="Dashboard sign-in")
            st.rerun()
        else:
            st.error("Invalid username or password.")
    if not (os.getenv("ADMIN_PASSWORD") and os.getenv("TEACHER_PASSWORD")):
        st.info("Demo defaults active (set `ADMIN_PASSWORD` / `TEACHER_PASSWORD` in `.env` for production): `admin / admin123` or `teacher / teacher123`.")
    st.stop()

current_user = str(st.session_state.get("auth_user", "admin"))
current_role = str(st.session_state.get("auth_role", "admin"))
current_display = str(st.session_state.get("auth_display", "Admin"))

# --- Sidebar Controls ---
with st.sidebar:
    st.markdown(f"👤 **{current_display}** (`{current_role.upper()}`)")
    if rbac_enabled and st.button("Sign Out", width="stretch"):
        log_access_event(actor_user=current_user, actor_role=current_role, action="logout", details="Signed out")
        for k in ("auth_user", "auth_role", "auth_display", "auth_demo_creds"):
            st.session_state.pop(k, None)
        st.rerun()
    st.header("⚙️ Mission Control")
    running_pid = _get_monitor_pid()

    source_mode = st.radio(
        "Video Source",
        options=["Webcam (0)", "Test Video (.mp4)", "RTSP Camera Stream"],
    )
    selected_source = "0"
    loop_video = False
    if source_mode == "Test Video (.mp4)":
        uploaded = st.file_uploader("Upload test clip (.mp4)", type=["mp4", "avi", "mov"])
        if uploaded is not None:
            dest = TEST_VIDEOS_DIR / uploaded.name
            dest.write_bytes(uploaded.read())
            st.success(f"Saved test_videos/{uploaded.name}")
        videos = sorted(
            [p for p in TEST_VIDEOS_DIR.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov"}]
        )
        if videos:
            chosen = st.selectbox("Choose clip", videos, format_func=lambda p: p.name)
            selected_source = str(chosen)
            loop_video = st.checkbox("Loop video continuously", value=True)
        else:
            st.info("Upload a video above or add files to test_videos/.")
    elif source_mode == "RTSP Camera Stream":
        selected_source = st.text_input(
            "RTSP URL", value="rtsp://admin:password@192.168.1.50:554/stream1"
        )

    camera_name = st.text_input("Camera Label", value=os.getenv("CAMERA_NAME", "Classroom-Cam-01"))
    c_opt1, c_opt2 = st.columns(2)
    with c_opt1:
        flip_horizontal = st.checkbox("Mirror L/R", value=(source_mode == "Webcam (0)"))
    with c_opt2:
        low_light = st.checkbox("CLAHE Light", value=False)
    blur_faces = st.checkbox("Privacy Blur Faces (Exports & Cloud)", value=False)
    encrypt_clips = st.checkbox("Encrypt Saved Clips (Fernet AES)", value=os.getenv("ENCRYPT_CLIPS", "false").strip().lower() in {"1", "true", "yes"})

    with st.expander("Stage 1 • Quick Mode Switches & Zones", expanded=True):
        prof_sb = load_profile()
        qc1, qc2 = st.columns(2)
        with qc1:
            sb_cheat_on = st.toggle("🎓 Cheating", value=prof_sb.cheating_enabled, key="sb_cheat_toggle")
        with qc2:
            sb_fight_on = st.toggle("🥊 Fighting", value=prof_sb.fight_enabled, key="sb_fight_toggle")
        if sb_cheat_on != prof_sb.cheating_enabled or sb_fight_on != prof_sb.fight_enabled:
            prof_sb.cheating_enabled = sb_cheat_on
            prof_sb.fight_enabled = sb_fight_on
            save_profile(prof_sb)
            st.toast(f"Saved live: Cheating={'ON' if sb_cheat_on else 'OFF'} | Fighting={'ON' if sb_fight_on else 'OFF'}")
        st.caption("Tune full sensitivity presets & sliders in **Analytics & Calibration** tab (applies live!).")
        exam_mode = sb_cheat_on
        enable_hand_gestures = st.checkbox("✋ Finger-Gesture Signals (1-4, OK, Point)", value=prof_sb.detect_hand_gestures, disabled=not exam_mode)
        enable_pose = st.checkbox("Pose Kinematics (Strike/Recoil)", value=True)
        fight_sustain = float(prof_sb.fight_sustain_seconds)
        exam_sweep_seconds = int(prof_sb.exam_sweep_seconds)
        enable_zone = st.checkbox("Virtual Restricted Zone", value=False)
        restricted_zone_str = ""
        if enable_zone:
            zx1, zx2 = st.slider("Zone X1–X2", 0.0, 1.0, (0.65, 0.98), 0.02)
            zy1, zy2 = st.slider("Zone Y1–Y2", 0.0, 1.0, (0.35, 0.98), 0.02)
            restricted_zone_str = f"{zx1:.2f},{zy1:.2f},{zx2:.2f},{zy2:.2f}"

    with st.expander("2026 Frontier • ST-GNN, Cohort, Audio & Auto-Desk", expanded=True):
        enable_stgnn = st.checkbox("Multi-Person ST-GNN Graph Engine", value=True)
        enable_cohort = st.checkbox("Cohort Consensus & Collusion Detector", value=True)
        enable_auto_calibrate = st.checkbox("Self-Calibrating Perspective & Desks", value=True)
        enable_audio_gate = st.checkbox("Audio-Visual Wake-Up Gate (Mic)", value=False)
        eco_skip = st.slider("Eco Standby Frame Skip", 1, 5, 2, disabled=not enable_audio_gate)
        if st.button("🧭 Recalibrate Camera Desks", width="stretch", disabled=running_pid is None):
            RECALIBRATE_SIGNAL.write_text("recal", encoding="utf-8")
            st.toast("Camera recalibration triggered!")

    with st.expander("⚡ Speed & Accuracy Tuning", expanded=False):
        yolo_choice = st.selectbox(
            "Object Detector",
            options=["yolo26s.pt (Accurate — Recommended)", "yolo26n.pt (Fastest CPU)"],
            index=0,
        )
        selected_yolo_model = yolo_choice.split()[0]
        fast_cpu = st.checkbox("CPU Fast Mode (Interleaved YOLO/Pose, ~2-3x FPS)", value=True)
        imgsz_label = st.selectbox(
            "Detection Resolution",
            options=["480 (Balanced — Recommended)", "416 (Fastest CPU)", "640 (Max Detail / GPU)"],
            index=0,
        )
        selected_imgsz = int(imgsz_label.split()[0])

    with st.expander("Stage 2 & 3 • Gemini Reasoning Engine", expanded=True):
        provider = st.selectbox(
            "Provider",
            options=["gemini", "ollama"],
            index=0 if os.getenv("VLM_PROVIDER", "gemini") == "gemini" else 1,
        )
        if provider == "gemini":
            gemini_presets = [
                "gemini-3.1-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.6-flash",
                "gemini-4-hydrogen",
                "Custom...",
            ]
            env_m = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
            preset_idx = gemini_presets.index(env_m) if env_m in gemini_presets else len(gemini_presets) - 1
            chosen_preset = st.selectbox("Gemini Model (Fast → Heavy)", gemini_presets, index=preset_idx)
            model_name = (
                st.text_input("Custom Model", value=env_m)
                if chosen_preset == "Custom..."
                else chosen_preset
            )
        else:
            model_name = st.text_input("Model Name", value=os.getenv("OLLAMA_MODEL", "llama3.2-vision"))
        stage2_thinking = st.selectbox(
            "Stage-2 Thinking", ["low", "medium", "high", "xhigh"], index=0, disabled=(provider != "gemini")
        )
        stage3_audit = st.checkbox("Auto Stage-3 Adversarial 5s Audit", value=True)
        stage3_thinking = st.selectbox(
            "Stage-3 Thinking", ["low", "medium", "high", "xhigh"], index=1, disabled=(provider != "gemini" or not stage3_audit)
        )
        cooldown = st.slider("Base Cooldown (s)", 3, 30, 8)
        clip_seconds = st.slider("Evidence Clip Length (s)", 3, 10, 5)

    if provider == "gemini":
        if os.getenv("GEMINI_API_KEY"):
            st.success("GEMINI_API_KEY configured")
        else:
            st.warning("GEMINI_API_KEY missing in .env")
    if is_email_configured():
        st.success(f"📧 Email alerts: {os.getenv('ALERT_EMAIL_TO', '')}")
    else:
        st.info("📧 Email alerts off — configure in **System & Multi-Cam** tab.")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("▶ Start", width="stretch", disabled=running_pid is not None):
            pid = _start_monitor(
                source=selected_source,
                camera_name=camera_name,
                provider=provider,
                model_name=model_name,
                cooldown=float(cooldown),
                clip_seconds=float(clip_seconds),
                flip_horizontal=flip_horizontal,
                exam_mode=exam_mode,
                enable_pose=enable_pose,
                exam_sweep_seconds=float(exam_sweep_seconds),
                fight_sustain=float(fight_sustain),
                restricted_zone=restricted_zone_str,
                stage2_thinking=stage2_thinking,
                stage3_audit=stage3_audit,
                stage3_thinking=stage3_thinking,
                blur_faces=blur_faces,
                low_light=low_light,
                loop_video=loop_video,
                enable_stgnn=enable_stgnn,
                enable_audio_gate=enable_audio_gate,
                enable_auto_calibrate=enable_auto_calibrate,
                enable_cohort=enable_cohort,
                encrypt_clips=encrypt_clips,
                eco_skip=int(eco_skip),
                yolo_model=selected_yolo_model,
                imgsz=selected_imgsz,
                fast_cpu=fast_cpu,
                enable_hand_gestures=enable_hand_gestures,
            )
            st.success(f"Started (PID {pid})")
            st.rerun()
    with col_s2:
        if st.button("⏹ Stop", width="stretch", disabled=running_pid is None):
            _stop_monitor()
            st.info("Stopped.")
            st.rerun()

    if st.button("⚡ Force Instant Gemini Check", width="stretch", disabled=running_pid is None):
        FORCE_SIGNAL.write_text("audit", encoding="utf-8")
        st.toast("Instant audit triggered!")

    auto_refresh = st.checkbox("Smooth live refresh (1.2s)", value=running_pid is not None)
    if st.button("🧪 Insert Sample Alert", width="stretch"):
        log_incident(
            camera_name=camera_name,
            incident_type="cheating",
            confidence="high",
            severity="high",
            confidence_score=0.93,
            stage1_score=0.90,
            priority=3,
            track_ids=[1],
            trigger_reason="Cell phone detected near person #1",
            summary="Demo alert: student concealed smartphone under desk during exam.",
            benign_hypothesis="Could be a calculator or pencil case held below desk.",
            violation_hypothesis="Illuminated rectangular screen with student gazing downward repeatedly.",
            visual_evidence=[
                "Smartphone screen illuminated beneath desk edge",
                "Student looking downward at lap while left hand shields screen",
            ],
            false_alarm_check="Screen aspect ratio and glowing light rule out calculator or stationery.",
            recommended_action="Proctor should inspect desk calmly without interrupting adjacent students.",
            stage2_verdict="detected",
            stage3_status="confirmed",
            stage3_reason="HIGH severity mandatory video audit",
            incident_timestamp_sec=2.4,
            risk_scores={"fight": 0.02, "cheating": 0.93, "suspicious_activity": 0.85, "discipline": 0.15},
            provider_used="demo",
            latency_ms=810,
        )
        st.rerun()

# --- Hero Header & KPI Strip ---
running_badge = '<span class="pill pill-live">● SYSTEM LIVE</span>' if running_pid else '<span class="pill pill-low">○ STANDBY</span>'
st.markdown(
    f"""
    <div class="hero-box">
      <div class="hero-title">🛡️ SafeCampus AI — Godfather Command Center {running_badge}</div>
      <div class="hero-sub">
        Audio/Motion Wake-Up → Self-Calibrating Perspective &amp; Auto-Desks → Multi-Person ST-GNN Graph →
        Stage 2 High-Res ROI VLM → Stage 3 Adversarial 5s Video Audit → SHA-256 Chain of Custody
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

stats = get_stats()
k1, k2, k3, k4, k5, k6, k7, k8, k9 = st.columns(9)
k1.metric("Total", stats["total"])
k2.metric("Fights", stats["fight"])
k3.metric("Cheating", stats["cheating"])
k4.metric("Suspicious", stats["suspicious_activity"])
k5.metric("Discipline", stats["discipline"])
k6.metric("Pending", stats["pending"])
k7.metric("Stage-3 Audited", stats["stage3_audited"])
k8.metric("S3 Overturned", stats["stage3_overturned"])
k9.metric("Human Precision", f"{stats['precision_pct']}%" if stats["precision_pct"] is not None else "—")

# --- 4-Tab Operations Console ---
tab_live, tab_queue, tab_analytics, tab_system = st.tabs(
    ["📹 Live Operations", "🚨 Forensic Queue", "📊 Analytics & Calibration", "🖥️ System & Multi-Cam"]
)

with tab_live:
    @st.fragment(run_every=1.2 if (auto_refresh and running_pid) else None)
    def _render_live_panel() -> None:
        live_pid = _get_monitor_pid()
        status = _read_status()
        t1, t2, t3, t4, t5, t6, t7 = st.columns(7)
        t1.metric("FPS / Power", f"{status.get('fps', 0)} • {status.get('power_mode', 'IDLE')}")
        t2.metric("Tracks / Desks", f"{status.get('active_tracks', 0)} / {status.get('desk_count', 0)}")
        t3.metric("ST-GNN", f"{status.get('stgnn_label', 'off')} ({status.get('stgnn_edges', 0)}e)")
        t4.metric("GNN Fight/Note", f"{status.get('stgnn_fight', 0):.2f} / {status.get('stgnn_note', 0):.2f}")
        t5.metric("Hand Signal", f"{status.get('hand_gesture', 'none')}")
        t6.metric("Regime / Z / Sync", f"{status.get('room_regime', 'off')} ({status.get('cohort_max_z', 0):.1f}σ | {status.get('collusion_pairs', 0)}p)")
        t7.metric("Drops / Reconn", f"{status.get('dropped_frames', 0)} / {status.get('reconnects', 0)}")

        if live_pid:
            pstate = (
                "🔬 Stage-3 Adversarial 5s Video Audit active..."
                if status.get("stage3_busy")
                else ("🧠 Stage-2 Gemini Triage running..." if status.get("vlm_busy") else "🟢 Stage-1 Edge tracking live")
            )
            st.success(f"{status.get('camera_name', camera_name)} — {pstate}")
        else:
            st.info("Monitor is on standby. Configure options in the sidebar and click **Start**.")

        col_feed, col_ticker = st.columns([1.35, 0.95], gap="large")
        with col_feed:
            frame_bytes: bytes | None = None
            if LIVE_FRAME_PATH.exists():
                try:
                    frame_bytes = LIVE_FRAME_PATH.read_bytes()
                except Exception:
                    frame_bytes = None
            if frame_bytes:
                st.image(frame_bytes, width="stretch")
                if status.get("last_event"):
                    st.caption(f"Last update ({status.get('updated_at', '')}): {status['last_event']}")
            else:
                st.markdown("No live frame yet. Start the monitor to view annotated tracking & physics vectors.")
        with col_ticker:
            st.subheader("🚨 Saved Incidents")
            latest = get_incidents(limit=6)
            if not latest:
                st.caption("No confirmed incidents saved yet. Check Live AI Activity below to see cleared false alarms & triggers.")
            for row in latest:
                is_cleared = (row["incident_type"] == "none" or row["stage3_status"] == "cleared_false_alarm")
                sev = str(row["severity"]).lower()
                pill_cls = "pill-live" if is_cleared else f"pill-{sev if sev in {'critical','high','medium','low'} else 'low'}"
                pill_txt = "CLEARED" if is_cleared else sev.upper()
                title_txt = "FALSE ALARM CLEARED" if is_cleared else row["incident_type"].upper()
                st.markdown(
                    f'<div class="hyp-card">'
                    f'<span class="pill {pill_cls}">{pill_txt}</span> '
                    f'<strong>#{row["id"]} {title_txt}</strong> '
                    f'({row["confidence_score"]:.0%})<br/>'
                    f'<span style="color:#94a3b8;font-size:12px">{row["created_at"]} • {row["camera_name"]} • S3:{row["stage3_status"]}</span><br/>'
                    f'<span style="font-size:13px">{row["summary"]}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            act_hdr, act_btn = st.columns([3, 1])
            with act_hdr:
                st.subheader("📡 Live AI Activity & Triage Log")
            with act_btn:
                if st.button("Clear", key="clear_act_btn", width="stretch"):
                    clear_activity()
            activity = read_activity(limit=14)
            if not activity:
                st.caption("No triage events yet — start monitoring or click **Force Instant Gemini Check**.")
            else:
                for entry in activity:
                    lvl = str(entry.get("level", "info"))
                    cls = f"act-row act-{lvl}" if lvl in {"alert", "cleared", "trigger", "error", "warning"} else "act-row"
                    ev_tag = str(entry.get("event", "")).upper()
                    ts = entry.get("ts", "")
                    msg = str(entry.get("message", "")).replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(
                        f'<div class="{cls}"><strong>{ts} • {ev_tag}</strong> — {msg}</div>',
                        unsafe_allow_html=True,
                    )

        log_tail = _read_monitor_log_tail(30)
        if log_tail:
            has_err = any(k in log_tail for k in ("Traceback", "[ERROR]", "RuntimeError", "Exception"))
            with st.expander("🖥️ Monitor Console Log (runtime/monitor.log)", expanded=has_err and not live_pid):
                st.code(log_tail, language="text")

    _render_live_panel()

with tab_queue:
    fc1, fc2, fc3, fc4, fc5 = st.columns([1.1, 1, 1, 1, 1.3])
    with fc1:
        type_filter = st.selectbox("Category", ["all", "fight", "cheating", "suspicious_activity", "medical_distress", "discipline", "none"])
    with fc2:
        sev_filter = st.selectbox("Severity", ["all", "critical", "high", "medium", "low"])
    with fc3:
        status_filter = st.selectbox("Status", ["all", "pending", "confirmed", "dismissed"])
    with fc4:
        cam_filter = st.selectbox("Camera", ["all"] + get_cameras())
    with fc5:
        search_q = st.text_input("Search text", placeholder="phone, punch, hug...")

    incidents = get_incidents(
        incident_type=type_filter,
        severity=sev_filter,
        review_status=status_filter,
        camera_name=cam_filter,
        search_query=search_q,
        limit=150,
    )

    if not incidents:
        st.info("No incidents match your filters.")
    else:
        options = {
            r["id"]: f"#{r['id']} | {r['incident_type'].upper()} [{r['severity'].upper()} {r['confidence_score']:.0%}] • {r['created_at']} ({r['review_status']})"
            for r in incidents
        }
        selected_id = st.selectbox("Select Incident Dossier", list(options.keys()), format_func=lambda i: options[i])
        sel = next(r for r in incidents if r["id"] == selected_id)

        d1, d2, d3, d4 = st.columns(4)
        d1.markdown(f"**Camera:** `{sel['camera_name']}`")
        d2.markdown(f"**Severity:** `{sel['severity'].upper()}` (P{sel['priority']})")
        d3.markdown(f"**Stage-3:** `{sel['stage3_status']}`")
        d4.markdown(f"**Peak Time:** `{sel['incident_timestamp_sec']:.1f}s`")

        st.progress(
            min(1.0, max(0.0, float(sel["confidence_score"]))),
            text=f"Confidence: {sel['confidence_score']:.0%} | Stage-1: {sel['stage1_score']:.2f} | Provider: {sel['provider_used'] or 'n/a'} | Latency: {sel['latency_ms']} ms",
        )
        st.markdown(f"**Executive Summary:** {sel['summary']}")
        st.markdown(f"**Stage-1 Trigger:** `{sel['trigger_reason']}` | **Track IDs:** `{sel['track_ids']}`")
        if sel.get("stgnn_summary") or sel.get("cohort_summary") or sel.get("audio_anomaly", "none") != "none" or sel.get("desk_id"):
            st.caption(
                f"ST-GNN: `{sel.get('stgnn_summary') or 'n/a'}` | "
                f"Cohort: `{sel.get('cohort_summary') or 'n/a'}` | "
                f"Audio: `{sel.get('audio_anomaly') or 'none'}` | "
                f"Desk: `{sel.get('desk_id') or 'n/a'}`"
            )
        if sel["evidence_hash"]:
            st.caption(f"SHA-256 Chain of Custody: `{sel['evidence_hash']}`")

        h_col1, h_col2 = st.columns(2)
        with h_col1:
            st.markdown(
                f'<div class="hyp-card"><strong>🕊️ Benign Hypothesis (Steelman)</strong><br/>{sel["benign_hypothesis"] or "—"}</div>',
                unsafe_allow_html=True,
            )
        with h_col2:
            st.markdown(
                f'<div class="hyp-card"><strong>⚠️ Violation Hypothesis</strong><br/>{sel["violation_hypothesis"] or "—"}</div>',
                unsafe_allow_html=True,
            )

        if sel["visual_evidence"]:
            with st.expander("🔍 Visual Evidence & Adjudication", expanded=True):
                for ev in sel["visual_evidence"]:
                    st.markdown(f"- {ev}")
                if sel["false_alarm_check"]:
                    st.caption(f"**Adjudication:** {sel['false_alarm_check']}")
                if sel["recommended_action"]:
                    st.info(f"**Recommended Action:** {sel['recommended_action']}")

        mt_clip, mt_strip, mt_roi, mt_snap = st.tabs(
            ["🎬 5s Video Clip", "🎞️ 3x2 Filmstrip", "🔎 High-Res ROI", "🖼️ Trigger Frame"]
        )
        with mt_clip:
            cp = sel.get("clip_path")
            if cp and Path(cp).exists():
                cf = Path(cp)
                try:
                    raw_mp4 = read_clip_bytes(cp)
                    enc_tag = "🔒 Encrypted (Fernet)" if is_encrypted_clip(cp) else "Plain MP4"
                    st.caption(f"Storage mode: `{enc_tag}`")
                    st.video(raw_mp4, format="video/mp4")
                    with st.expander("🎞️ Animated Replay (Fallback if browser cannot decode MP4)", expanded=False):
                        gif_bytes = _cached_replay_gif(raw_mp4)
                        if gif_bytes:
                            st.image(gif_bytes, caption="Universal animated replay from the 5s clip", width="stretch")
                        else:
                            st.caption("Could not build animated preview.")
                    if has_permission(current_role, "download_clip"):
                        if st.download_button(
                            "⬇️ Download Decrypted 5s Clip (.mp4)",
                            raw_mp4,
                            file_name=cf.name.removesuffix(".enc"),
                            mime="video/mp4",
                            width="stretch",
                        ):
                            log_access_event(
                                actor_user=current_user, actor_role=current_role,
                                action="download_clip", target_id=str(selected_id), details=cf.name,
                            )
                    else:
                        st.caption("Admin/Principal role required to download raw clips.")
                except Exception as exc:
                    st.error(f"Could not decrypt/read clip: {exc}")
            else:
                st.caption("No video clip attached.")
        with mt_strip:
            fp = sel.get("filmstrip_path")
            if fp and Path(fp).exists():
                st.image(fp, caption="Timestamped 3x2 contact sheet across the 5s window", width="stretch")
            else:
                st.caption("No contact sheet attached.")
        with mt_roi:
            rp = sel.get("roi_path")
            if rp and Path(rp).exists():
                st.image(rp, caption="Zoomed Region-of-Interest analyzed at High Resolution", width="stretch")
            else:
                st.caption("No ROI crop attached.")
        with mt_snap:
            tp = sel.get("thumbnail_path")
            if tp and Path(tp).exists():
                st.image(tp, width="stretch")
            else:
                st.caption("No trigger snapshot attached.")

        act1, act2 = st.columns(2)
        with act1:
            if sel.get("clip_path") and Path(sel["clip_path"]).exists():
                if st.button("🔬 Re-Audit with Gemini Stage 3", width="stretch", key=f"reaudit_{selected_id}"):
                    with st.spinner("Running Adversarial Stage-3 5s Video Audit..."):
                        try:
                            audit_res = audit_video_clip_stage3(
                                clip_path=sel["clip_path"],
                                trigger_reason=sel["trigger_reason"],
                                camera_name=sel["camera_name"],
                                stage1_score=float(sel["stage1_score"]),
                                filmstrip_path=sel.get("filmstrip_path"),
                                provider=provider,
                                model_name=model_name,
                                thinking_level=stage3_thinking,
                            )
                            r3 = audit_res.report
                            update_stage3_audit(
                                selected_id,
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
                            st.success(f"Stage-3 Audit Complete ({audit_res.provider_used})")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Stage-3 audit failed: {exc}")
        with act2:
            if has_permission(current_role, "export_report"):
                if st.download_button(
                    "📄 Download Forensic HTML Report",
                    data=generate_incident_html_report(sel),
                    file_name=f"safecampus_report_{selected_id}.html",
                    mime="text/html",
                    width="stretch",
                ):
                    log_access_event(
                        actor_user=current_user, actor_role=current_role,
                        action="export_report", target_id=str(selected_id), details="HTML report exported",
                    )
            else:
                st.caption("Admin/Principal role required to export reports.")

        em_col1, em_col2 = st.columns([2.2, 1])
        with em_col1:
            manual_email_to = st.text_input(
                "Email this incident to (comma-separated)",
                value=os.getenv("ALERT_EMAIL_TO", ""),
                placeholder="principal@school.edu",
                key=f"email_to_{selected_id}",
            )
        with em_col2:
            st.write("")
            if st.button("📧 Email Report", width="stretch", key=f"email_btn_{selected_id}"):
                with st.spinner("Sending email..."):
                    ok, msg = send_email_alert(sel, to_emails=manual_email_to)
                if ok:
                    log_access_event(
                        actor_user=current_user, actor_role=current_role,
                        action="email_incident", target_id=str(selected_id), details=msg,
                    )
                    st.success(f"Email {msg}")
                else:
                    st.error(msg)

        notes = st.text_input("Reviewer Notes", value=sel.get("reviewer_notes", ""), key=f"notes_{selected_id}")
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("✅ Confirm", width="stretch"):
                update_review_status(selected_id, "confirmed", reviewer_notes=notes)
                label_feedback_sample(selected_id, review_action="confirmed", incident_type=sel["incident_type"])
                log_access_event(actor_user=current_user, actor_role=current_role, action="confirm", target_id=str(selected_id), details=notes)
                st.rerun()
        with b2:
            if st.button("❎ Dismiss", width="stretch"):
                update_review_status(selected_id, "dismissed", reviewer_notes=notes)
                label_feedback_sample(selected_id, review_action="dismissed", incident_type=sel["incident_type"])
                log_access_event(actor_user=current_user, actor_role=current_role, action="dismiss", target_id=str(selected_id), details=notes)
                st.rerun()
        with b3:
            if st.button("🗑️ Delete (+Files)", width="stretch", disabled=not has_permission(current_role, "delete_clip")):
                delete_incident(selected_id, delete_files=True)
                log_access_event(actor_user=current_user, actor_role=current_role, action="delete_incident", target_id=str(selected_id), details="Deleted record and media files")
                st.rerun()

        st.divider()
        st.download_button(
            "📥 Export Filtered Telemetry (.csv)",
            data=_incidents_to_csv(incidents),
            file_name="safecampus_telemetry.csv",
            mime="text/csv",
            width="stretch",
        )
        st.dataframe(
            [
                {
                    "ID": r["id"], "Time": r["created_at"], "Cam": r["camera_name"],
                    "Type": r["incident_type"], "Severity": r["severity"],
                    "Conf": f"{r['confidence_score']:.0%}", "S3": r["stage3_status"],
                    "Status": r["review_status"], "Summary": r["summary"],
                }
                for r in incidents
            ],
            width="stretch",
            hide_index=True,
        )

with tab_analytics:
    st.subheader("🎛️ Live Detection Calibration (Cheating Prevention & Fight Detection)")
    st.caption("Changes save to `runtime/calibration_profile.json` and hot-reload inside the running monitor in ~1.5s — **no restart needed**.")
    cur_prof = load_profile()
    cal_left, cal_right = st.columns(2, gap="large")

    with cal_left:
        with st.container(border=True):
            st.markdown("### 🎓 Cheating Prevention Calibration")
            ch_on = st.toggle("Enable Cheating Prevention", value=cur_prof.cheating_enabled, key="cal_ch_on")
            ch_preset = st.selectbox(
                "Cheating Sensitivity Preset",
                options=["strict", "balanced", "relaxed", "custom"],
                index=["strict", "balanced", "relaxed", "custom"].index(cur_prof.cheating_preset)
                if cur_prof.cheating_preset in ("strict", "balanced", "relaxed", "custom")
                else 1,
                disabled=not ch_on,
                key="cal_ch_preset",
            )
            if st.button("Apply Cheating Preset", key="btn_ch_preset", disabled=not ch_on or ch_preset == "custom", width="stretch"):
                for k, v in CHEATING_PRESETS[ch_preset].items():
                    setattr(cur_prof, k, v)
                cur_prof.cheating_enabled = ch_on
                cur_prof.cheating_preset = ch_preset
                save_profile(cur_prof)
                st.success(f"Applied '{ch_preset}' cheating calibration live!")
                st.rerun()

            ch_ph = st.checkbox("Detect Cell Phones", value=cur_prof.detect_phones, disabled=not ch_on, key="cal_ch_ph")
            ch_bl = st.checkbox("Detect Books / Laptops", value=cur_prof.detect_books_laptops, disabled=not ch_on, key="cal_ch_bl")
            ch_hg = st.checkbox("Detect Finger Gestures (1-4, OK, Point)", value=cur_prof.detect_hand_gestures, disabled=not ch_on, key="cal_ch_hg")
            ch_pp = st.checkbox("Detect Peeping & Hiding Hands", value=cur_prof.detect_peeping_hiding, disabled=not ch_on, key="cal_ch_pp")
            ch_peep_s = st.slider("Peeping Hold (s — lower = stricter)", 1.0, 5.0, float(cur_prof.peeping_hold_seconds), 0.1, disabled=not ch_on or not ch_pp)
            ch_hide_s = st.slider("Hiding-Hands Hold (s)", 1.0, 5.0, float(cur_prof.looking_down_hold_seconds), 0.1, disabled=not ch_on or not ch_pp)
            ch_hand_s = st.slider("Finger-Gesture Hold (s)", 0.35, 2.5, float(cur_prof.hand_gesture_hold_seconds), 0.05, disabled=not ch_on or not ch_hg)
            ch_ph_c = st.slider("Phone Confidence", 0.20, 0.75, float(cur_prof.phone_conf), 0.02, disabled=not ch_on or not ch_ph)
            ch_bk_c = st.slider("Book Confidence", 0.30, 0.85, float(cur_prof.book_conf), 0.02, disabled=not ch_on or not ch_bl)
            ch_lp_c = st.slider("Laptop Confidence", 0.35, 0.85, float(cur_prof.laptop_conf), 0.02, disabled=not ch_on or not ch_bl)
            ch_sw = st.slider("Periodic Cheat-Note Sweep (s, 0=off)", 0, 180, int(cur_prof.exam_sweep_seconds), 5, disabled=not ch_on)

    with cal_right:
        with st.container(border=True):
            st.markdown("### 🥊 Fight Detection Calibration")
            ft_on = st.toggle("Enable Fight Detection", value=cur_prof.fight_enabled, key="cal_ft_on")
            ft_preset = st.selectbox(
                "Fight Sensitivity Preset",
                options=["strict", "balanced", "relaxed", "custom"],
                index=["strict", "balanced", "relaxed", "custom"].index(cur_prof.fight_preset)
                if cur_prof.fight_preset in ("strict", "balanced", "relaxed", "custom")
                else 1,
                disabled=not ft_on,
                key="cal_ft_preset",
            )
            if st.button("Apply Fight Preset", key="btn_ft_preset", disabled=not ft_on or ft_preset == "custom", width="stretch"):
                for k, v in FIGHT_PRESETS[ft_preset].items():
                    setattr(cur_prof, k, v)
                cur_prof.fight_enabled = ft_on
                cur_prof.fight_preset = ft_preset
                save_profile(cur_prof)
                st.success(f"Applied '{ft_preset}' fight calibration live!")
                st.rerun()

            ft_cc = st.checkbox("Crowd-Circle Pre-Fight Occlusion Detector", value=cur_prof.detect_crowd_circle, disabled=not ft_on, key="cal_ft_cc")
            ft_sc = st.slider("Fight Score Threshold (lower = catches more)", 0.35, 0.80, float(cur_prof.fight_score_threshold), 0.02, disabled=not ft_on)
            ft_su = st.slider("Fight Sustain Filter (s — shorter = faster)", 0.15, 1.50, float(cur_prof.fight_sustain_seconds), 0.05, disabled=not ft_on)
            ft_mt = st.slider("Motion Threshold", 2.0, 15.0, float(cur_prof.fight_motion_threshold), 0.5, disabled=not ft_on)
            ft_ws = st.slider("Wrist Strike Speed Threshold", 0.40, 1.50, float(cur_prof.wrist_speed_threshold), 0.05, disabled=not ft_on)
            ft_gn = st.slider("ST-GNN Fight Trigger Threshold", 0.45, 0.92, float(cur_prof.stgnn_fight_threshold), 0.02, disabled=not ft_on)

    if st.button("💾 Save & Apply Live Calibration", width="stretch", type="primary"):
        updated = CalibrationProfile(
            cheating_enabled=ch_on,
            cheating_preset=ch_preset,
            detect_phones=ch_ph,
            detect_books_laptops=ch_bl,
            detect_hand_gestures=ch_hg,
            detect_peeping_hiding=ch_pp,
            peeping_hold_seconds=float(ch_peep_s),
            looking_down_hold_seconds=float(ch_hide_s),
            hand_gesture_hold_seconds=float(ch_hand_s),
            phone_conf=float(ch_ph_c),
            book_conf=float(ch_bk_c),
            laptop_conf=float(ch_lp_c),
            exam_sweep_seconds=float(ch_sw),
            fight_enabled=ft_on,
            fight_preset=ft_preset,
            detect_crowd_circle=ft_cc,
            fight_score_threshold=float(ft_sc),
            fight_sustain_seconds=float(ft_su),
            fight_motion_threshold=float(ft_mt),
            wrist_speed_threshold=float(ft_ws),
            stgnn_fight_threshold=float(ft_gn),
        )
        save_profile(updated)
        log_access_event(
            actor_user=current_user, actor_role=current_role,
            action="update_calibration",
            details=f"cheating={'ON' if ch_on else 'OFF'}({ch_preset}), fight={'ON' if ft_on else 'OFF'}({ft_preset})",
        )
        st.success("Calibration saved & applied live! Running monitor picks it up within ~1.5s.")

    st.divider()
    an = get_analytics()
    a_k1, a_k2, a_k3, a_k4 = st.columns(4)
    a_k1.metric("Avg VLM Latency", f"{an['avg_latency_ms']} ms")
    a_k2.metric("P95 VLM Latency", f"{an['p95_latency_ms']} ms")
    a_k3.metric("Stage-3 Confirmed", an["stage3_confirmed"])
    a_k4.metric("Stage-3 Cleared False Alarms", an["stage3_cleared"])

    ch1, ch2 = st.columns(2)
    with ch1:
        st.subheader("Incidents by Category")
        if an["by_type"]:
            st.bar_chart(pd.DataFrame({"Count": an["by_type"]}))
        else:
            st.caption("No data yet.")
    with ch2:
        st.subheader("Incidents by Severity")
        if an["by_severity"]:
            st.bar_chart(pd.DataFrame({"Count": an["by_severity"]}))
        else:
            st.caption("No data yet.")

    st.subheader("Hourly Activity Profile")
    if an["by_hour"]:
        st.line_chart(pd.DataFrame({"Incidents": an["by_hour"]}))
    else:
        st.caption("No hourly incident history yet.")

    st.divider()
    st.subheader("🧠 Active Learning Feedback Loop & ST-GNN Benchmarks")
    fb = get_feedback_stats()
    fb1, fb2, fb3, fb4 = st.columns(4)
    fb1.metric("Feedback Samples", fb["total_samples"])
    fb2.metric("Teacher-Labeled", fb["labeled_samples"])
    fb3.metric("Hard Negatives (Dismissed)", fb["hard_negatives"])
    fb4.metric("Unlabeled", fb["unlabeled_samples"])
    if st.button(
        "🔄 Retrain ST-GNN from Teacher Feedback",
        width="stretch",
        disabled=not has_permission(current_role, "retrain"),
    ):
        try:
            res_tr = retrain_from_feedback()
            log_access_event(
                actor_user=current_user, actor_role=current_role,
                action="retrain_stgnn", details=str(res_tr),
            )
            st.success(f"ST-GNN retrained! Val Accuracy: {res_tr['val_accuracy']:.1%}")
        except Exception as exc:
            st.warning(str(exc))
    chart_file = BASE_DIR / "benchmarks" / "benchmark_charts.png"
    if chart_file.exists():
        st.image(str(chart_file), caption="Latest ST-GNN Benchmark Results", width="stretch")
    else:
        st.caption("Extract real clips with `python extract_pose_dataset.py --data-dir <dir>` then train via `train_stgnn.py`.")

    ver_file = BASE_DIR / "benchmarks" / "system_verification.json"
    if ver_file.exists():
        st.divider()
        st.subheader("✅ Multi-Tier Verification Scorecard")
        try:
            ver = json.loads(ver_file.read_text(encoding="utf-8"))
            t1_v = ver.get("tier1_logic_suite", {})
            t2_v = ver.get("tier2_real_pixel_check", {})
            t3_v = ver.get("tier3_real_video_eval", {})
            vc1, vc2, vc3, vc4 = st.columns(4)
            vc1.metric("Tier 1 Logic Suite", f"{t1_v.get('passed', 0)}/{t1_v.get('total_scenarios', 0)}")
            vc2.metric("Tier 1 F1 / FAR", f"{t1_v.get('f1', 0):.3f} / {t1_v.get('false_alarm_rate', 0):.3f}")
            vc3.metric("Tier 2 Real Frame", "PASS" if t2_v.get("passed_negative_control") else "CHECK")
            vc4.metric("Tier 3 Real Videos", f"{t3_v.get('videos_found', 0)} clips")
            st.caption(ver.get("honesty_statement", ""))
        except Exception:
            pass

with tab_system:
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.subheader("Environment Diagnostics")
        pkgs = ["cv2", "ultralytics", "google.genai", "pydantic", "PIL", "streamlit", "dotenv", "requests", "pandas"]
        pkg_rows = [
            {"Package": p, "Installed": importlib.util.find_spec(p) is not None}
            for p in pkgs
        ]
        st.dataframe(pkg_rows, width="stretch", hide_index=True)

        db_file = get_db_path()
        db_mb = round(db_file.stat().st_size / (1024 * 1024), 2) if db_file.exists() else 0.0
        st.metric("Saved Clips Storage", f"{_dir_size_mb(CLIPS_DIR)} MB")
        st.metric("SQLite Database Size", f"{db_mb} MB")

        prune_days = st.number_input("Prune incidents & clips older than (days)", min_value=1, max_value=365, value=30)
        if st.button("🧹 Run Retention Cleanup", width="stretch", disabled=not has_permission(current_role, "prune")):
            removed = prune_older_than(int(prune_days))
            log_access_event(actor_user=current_user, actor_role=current_role, action="prune", details=f"Removed {removed} records older than {prune_days}d")
            st.success(f"Removed {removed} old incident record(s) and their media files.")

    with s_col2:
        st.subheader("📧 Email Alert Settings (SMTP)")
        st.caption("For **Gmail**: turn on 2-Step Verification and generate a 16-char **App Password** (do NOT use your normal password).")
        with st.form("email_settings_form"):
            ef_to = st.text_input(
                "Recipient Email(s)",
                value=os.getenv("ALERT_EMAIL_TO", ""),
                placeholder="principal@school.edu, security@school.edu",
            )
            ef_user = st.text_input(
                "Sender Email (SMTP Username)",
                value=os.getenv("SMTP_USER", ""),
                placeholder="your_sender@gmail.com",
            )
            ef_pass = st.text_input(
                "SMTP / Gmail App Password",
                value=os.getenv("SMTP_PASSWORD", ""),
                type="password",
                placeholder="16-char app password",
            )
            ec1, ec2, ec3 = st.columns([2, 1, 1.2])
            with ec1:
                ef_host = st.text_input("SMTP Host", value=os.getenv("SMTP_HOST", "smtp.gmail.com"))
            with ec2:
                ef_port = st.number_input("Port", min_value=1, max_value=65535, value=int(os.getenv("SMTP_PORT", "587") or 587))
            with ec3:
                sev_opts = ["low", "medium", "high", "critical"]
                cur_sev = os.getenv("ALERT_MIN_SEVERITY", "high").strip().lower()
                ef_min_sev = st.selectbox("Min Severity", sev_opts, index=sev_opts.index(cur_sev) if cur_sev in sev_opts else 2)
            ef_tls = st.checkbox("Use STARTTLS (port 587)", value=os.getenv("SMTP_USE_TLS", "true").strip().lower() in {"1", "true", "yes"})
            ec_save, ec_test = st.columns(2)
            with ec_save:
                save_email_btn = st.form_submit_button("💾 Save Email Settings", width="stretch", disabled=not has_permission(current_role, "configure"))
            with ec_test:
                test_email_btn = st.form_submit_button("📨 Send Test Email", width="stretch")

        if save_email_btn:
            update_env_vars({
                "ALERT_EMAIL_TO": ef_to.strip(),
                "SMTP_USER": ef_user.strip(),
                "SMTP_PASSWORD": ef_pass.strip(),
                "SMTP_FROM": ef_user.strip(),
                "SMTP_HOST": ef_host.strip(),
                "SMTP_PORT": str(int(ef_port)),
                "SMTP_USE_TLS": "true" if ef_tls else "false",
                "SMTP_USE_SSL": "true" if int(ef_port) == 465 else "false",
                "ALERT_MIN_SEVERITY": ef_min_sev,
            })
            log_access_event(
                actor_user=current_user, actor_role=current_role,
                action="configure_email", target_id=ef_to.strip(), details=f"Updated SMTP ({ef_host}:{ef_port})",
            )
            st.success("Email settings saved to .env! Live monitors pick this up automatically.")

        if test_email_btn:
            with st.spinner("Sending test email..."):
                ok, em_msg = send_email_alert(
                    {
                        "id": 0,
                        "camera_name": camera_name,
                        "incident_type": "test",
                        "severity": "high",
                        "confidence_score": 1.0,
                        "stage3_status": "test",
                        "trigger_reason": "Manual test from SafeCampus AI Dashboard",
                        "summary": "Your SafeCampus AI email alerts are configured and working!",
                        "recommended_action": "No action needed — email delivery succeeded.",
                    },
                    to_emails=ef_to.strip(),
                    smtp_host=ef_host.strip(),
                    smtp_port=int(ef_port),
                    smtp_user=ef_user.strip(),
                    smtp_password=ef_pass.strip(),
                    smtp_from=ef_user.strip(),
                    use_tls=ef_tls,
                    use_ssl=(int(ef_port) == 465),
                )
            if ok:
                st.success(f"Test email {em_msg}")
            else:
                st.error(em_msg)

        st.subheader("Other Alert Channels")
        st.caption("Configure ALERT_WEBHOOK_URL, DISCORD_WEBHOOK_URL, TELEGRAM_BOT_TOKEN/CHAT_ID, or ALERT_SOUND in .env")
        if st.button("📣 Send Test Notification (All Channels)", width="stretch"):
            res = dispatch_alert_sync(
                {
                    "id": 0,
                    "camera_name": camera_name,
                    "incident_type": "test",
                    "severity": "high",
                    "confidence_score": 1.0,
                    "stage3_status": "test",
                    "summary": "SafeCampus AI test alert notification.",
                    "recommended_action": "No action needed — alert test succeeded.",
                }
            )
            st.json(res or {"status": "No email/webhook/bot configured yet"})

        st.subheader("Multi-Camera Config (cameras.example.json)")
        if CAMERAS_CONFIG_PATH.exists():
            st.code(CAMERAS_CONFIG_PATH.read_text(encoding="utf-8"), language="json")
            st.caption("Launch all cameras together with: `python multi_monitor.py --config cameras.example.json`")

    st.divider()
    st.subheader("🔐 Tamper-Proof Access Audit Trail (DPDP Compliance)")
    if has_permission(current_role, "view_audit"):
        intact, total_rows, msg = verify_audit_chain()
        if intact:
            st.success(f"Audit SHA-256 chain VERIFIED ({total_rows} entries) — {msg}")
        else:
            st.error(f"AUDIT CHAIN ALERT: {msg}")
        audit_rows = get_access_audit(limit=50)
        if audit_rows:
            st.dataframe(audit_rows, width="stretch", hide_index=True)
        else:
            st.caption("No audit events recorded yet.")
    else:
        st.info("Principal / Admin role required to view the access audit log.")

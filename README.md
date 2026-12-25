# SafeCampus AI — School CCTV Safety & Exam-Integrity Platform

A hybrid **edge + Vision-Language Model (VLM)** CCTV monitoring platform for schools and exam halls. Fast local models watch every frame in real time, and Gemini (or local Ollama) verifies flagged events with adversarial dual-hypothesis reasoning before alerting staff with a clip, snapshot, and SHA-256 hash.

> **Human-in-the-loop by design:** SafeCampus AI flags suspicious events for teacher/admin review and never punishes students automatically.

---

## Features

- **Cheating Prevention (with live ON/OFF & calibration presets):**
  - Cell phones, laptops, books, sharp objects (`yolo26s.pt` default — higher notebook vs. laptop accuracy; `yolo26n.pt` optional for faster CPU).
  - Rotating SAHI-style zoomed hand/desk scan for small phones & scissors in Exam Mode.
  - **21-point MediaPipe finger-gesture signals** (`1–4` fingers for MCQ cues, `OK` sign, sideways point, thumbs up/down) with hold debounce.
  - Per-track sideways peeping, under-desk hiding hands, hand-to-hand note passing, and lag-correlated exam collusion detection.
  - Explicit Stage-2/Stage-3 **exam document rubric** distinguishing `authorized_exam_sheet`, `notebook_or_book`, `possible_cheat_slip`, and `electronic_device`.
- **Fight & Safety Detection (with independent live ON/OFF & calibration presets):**
  - Velocity-predicted 2-stage `PersonTracker`, directional strike & recoil kinematics, impact-pause grace, and ST-GNN multi-person skeleton graph scoring.
  - Crowd-circle pre-fight occlusion detector & medical fall/collapse alert (`>=5s` motionless).
  - Camera blackout/blur/freeze/offline watchdog (`camera_watchdog.py`).
- **Live Calibration & Command Center (`app.py`):**
  - 4-tab dark Streamlit dashboard (**Live Operations**, **Forensic Queue**, **Analytics & Calibration**, **System & Multi-Cam**).
  - Instant live-reload toggles & `strict` / `balanced` / `relaxed` presets for **Cheating Prevention** and **Fight Detection** (applies in ~1.5 s without restarting the camera).
  - Real-time **Live AI Activity & Triage Log** + console log viewer (`runtime/monitor.log`).
  - Universal browser GIF replay fallback for saved MP4 clips (works even without OpenH264/ffmpeg).
- **Alerts, Privacy & Security:**
  - **SMTP Email alerts** (HTML + plain text + attached snapshot; Gmail App Password ready), Webhook, Discord, Telegram, and optional sound.
  - Role-Based Access Control (`admin` / `teacher`), PBKDF2 password hashing, optional Fernet AES encrypted clip storage, privacy face blur, and SHA-256 tamper-evident audit log.

---

## Quick Start (3 Minutes)

### Prerequisites
- Python **3.10+** (tested on Python 3.10)
- A **Gemini API key** from Google AI Studio *(free tier works)* — or a local **Ollama** server with a vision model (`llama3.2-vision`).

### Windows (PowerShell)
```powershell
git clone https://github.com/PranavChhoker/safecampus-ai.git
cd school-cctv-ai
.\setup.ps1
# Edit .env and add your GEMINI_API_KEY
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux
```bash
git clone https://github.com/PranavChhoker/safecampus-ai.git
cd school-cctv-ai
chmod +x setup.sh && ./setup.sh
# Edit .env and add your GEMINI_API_KEY
./.venv/bin/python -m streamlit run app.py
```

Then open **http://localhost:8501** and sign in with demo defaults:
- **Admin:** `admin` / `admin123` *(required to save SMTP settings, export reports, delete clips, or view audit logs)*
- **Teacher:** `teacher` / `teacher123`

> **Production security:** Set strong `ADMIN_PASSWORD` and `TEACHER_PASSWORD` values in `.env` before deploying on a school network. **Never commit `.env`, `incidents.db`, `runtime/`, or `saved_clips/`.**

---

## Configuring Email Alerts (Optional)

Sign in as **admin** → **System & Multi-Cam** → **Email Alert Settings (SMTP)** (or edit `.env`):
- For **Gmail**, turn on **2-Step Verification** and create a 16-character **App Password** (do not use your regular account password).
- Fill in `ALERT_EMAIL_TO` (comma-separated recipients), `SMTP_USER`, and `SMTP_PASSWORD`, then click **Save Email Settings** → **Send Test Email**.

---

## Manual Setup (Without Scripts)

```bash
python -m venv .venv
# Activate .venv (Windows: .\.venv\Scripts\Activate.ps1 | macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
cp .env.example .env
# Optional (required for finger-gesture cheating detection):
# Download hand_landmarker.task into models/ from Google MediaPipe storage
python -m streamlit run app.py
```

`yolo26s.pt`, `yolo26n.pt`, and `yolo26n-pose.pt` are downloaded automatically by Ultralytics on first run.

---

## Useful Commands

| Task | Command |
| :--- | :--- |
| Run unit tests (17 tests) | `python -m unittest discover -s tests -v` |
| Run multi-tier verification suite | `python evaluate_accuracy.py --video-dir test_videos` |
| Run multi-camera supervisor | `python multi_monitor.py --config cameras.example.json` |
| Extract real pose features from labeled videos | `python extract_pose_dataset.py --data-dir <dir> --out data/real_stgnn.npz` |
| Train ST-GNN from real data / feedback | `python train_stgnn.py --dataset data/real_stgnn.npz` |
| Benchmark ST-GNN weights | `python benchmark.py --dataset data/real_stgnn.npz` |
| Export YOLO to ONNX / OpenVINO | `python export_edge.py --weights yolo26s.pt --format onnx` |

---

## Project Layout

| File | Responsibility |
| :--- | :--- |
| `app.py` | 4-tab Streamlit Command Center (live feed, queue, calibration, SMTP settings, audit trail) |
| `monitor.py` | Main real-time loop (interleaved CPU fast mode, micro-zoom scan, hot-reload calibration) |
| `detectors.py` | ByteTrack-inspired `PersonTracker`, fight strike/recoil physics, note-passing, peeping, zones |
| `hand_gestures.py` | MediaPipe 21-point hand & finger-gesture cheating signal detector |
| `vlm_judge.py` | Stage-2 ROI triage & Stage-3 adversarial 5s video audit with failover & hard timeouts |
| `st_gnn.py` | Pure-NumPy multi-person spatio-temporal skeleton graph neural network |
| `cohort_consensus.py` | Unsupervised peer-baseline regime inference & lag-correlated collusion detector |
| `auto_calibrate.py` | Perspective depth regression, ORB camera drift check & auto-desk mapping |
| `audio_trigger.py` | Acoustic anomaly gate (`desk_thud`, `shout`, `whisper_chatter`) |
| `safety_detectors.py` | Crowd-circle pre-fight occlusion & motionless medical fall detector |
| `camera_watchdog.py` | Blackout, blur/tamper, frozen frame, and camera-offline alerts |
| `calibration_profile.py` | Live-reloadable ON/OFF switches & presets for Cheating & Fighting |
| `camera_stream.py` | Threaded low-latency webcam/RTSP reader with auto-reconnect |
| `clip_recorder.py` | Timestamp-driven rolling ring buffer, MP4/ROI/filmstrip/SHA-256 & GIF replay |
| `notifier.py` | Async SMTP email (with snapshot), Webhook, Discord, Telegram & sound alerts |
| `database.py` | Auto-migrating SQLite store + SHA-256 hash-chained access audit log |
| `security.py` | RBAC, PBKDF2 auth & Fernet AES encrypted clip storage |
| `activity_log.py` | Thread-safe live triage event log & safe `.env` updater |
| `report_export.py` | Printable standalone HTML forensic incident report |
| `evaluate_accuracy.py` | 3-tier verification suite (scripted logic, real-pixel check, labeled real video eval) |

---

## Accuracy Note

No computer-vision surveillance system can guarantee 100% accuracy on unseen real-world CCTV. Default ST-GNN weights are physics-initialized priors until you train on real labeled videos (`extract_pose_dataset.py` + `train_stgnn.py`) or teacher **Confirm / Dismiss** feedback. Always measure real-world **Precision / Recall / F1 / False-Alarm Rate** using labeled clips placed in `test_videos/`.

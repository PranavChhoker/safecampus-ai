# AI-Powered School CCTV Monitoring & Anomaly Detection System

## Part 1: School Project Report

### 1. Title & Abstract
**Project Title:** SafeCampus AI — A 4-Stage Cascaded Computer Vision & Multimodal Gemini Surveillance Architecture for School Safety and Exam Integrity

**Abstract:**  
Traditional school CCTV systems rely on passive recording, while naive motion detectors generate excessive false positives (confusing friendly hugs or stretching with fights or cheating). Conversely, streaming 24/7 video directly to cloud Large Language Models is slow, expensive, and privacy-invasive. SafeCampus AI solves this with a **4-Stage Cascaded Architecture**:
1. **Stage 1 (Edge CV & Kinematics):** Local Ultralytics YOLO + Pose estimation (`yolo26n.pt` + `yolo26n-pose.pt`) tracks subjects across frames, computing wrist velocity, centroid speed, head-yaw/downward gaze timers, sustain-filtered conflict scoring, virtual restricted zones, and tight Region-of-Interest (ROI) crops.
2. **Stage 2 (Multimodal ROI Triage):** When Stage 1 triggers, up to 4 chronological frames (`medium` resolution) plus the zoomed ROI crop (`high` resolution) are evaluated by Gemini (`gemini-4-hydrogen` with configurable `thinking_level`, or local Ollama) to output strict forensic JSON (`severity`, `confidence_score`, `visual_evidence`, `false_alarm_check`, `recommended_action`).
3. **Stage 3 (Gemini Deep Video Audit):** For borderline (`confidence_score < 0.80`), high/critical, fight, or high Stage-1 override cases, Gemini inspects the complete continuous **5-second `.mp4` clip** via the Files API at `high`/`xhigh` thinking to confirm or overturn false positives.
4. **Stage 4 (Forensic Database & Command Center):** An auto-migrating SQLite (WAL) database and Streamlit Command Center surface live edge physics telemetry, 5-second video + ROI zoom replay, on-demand Stage-3 re-auditing, human **Confirm/Dismiss** precision tracking, and CSV export.

---

### 2. Problem Statement & Objectives
- **Problem:** Manual CCTV monitoring across multiple classrooms is impossible in real time, and simple object/motion rules cannot distinguish friendly meetups from fights or normal writing from hidden cheat notes.
- **Objectives:**
  1. Detect **fights** (with wrist-velocity + sustain filtering to prevent friend-meetup false alarms), **exam cheating** (phones, books/notes, laptops, small paper chits, sideways peeping), **suspicious exam activity**, and **discipline violations** (restricted zones, sharp objects).
  2. Maximize accuracy via **per-content-item ROI resolution** and **Stage-3 full-video Gemini auditing**.
  3. Preserve student privacy by avoiding facial recognition and supporting local Ollama inference.

---

### 3. System Architecture (4-Stage Cascaded Pipeline)

```text
[Webcam / MP4 / RTSP CCTV] ──► [Rolling 2.5s Pre-Trigger Ring Buffer]
           │
           ▼
[Stage 1: Edge YOLO + Pose + PersonTracker]
  • Banned items (phone, book/notes, laptop, scissors)
  • Fight physics: pair proximity + motion + wrist speed + sustain window
  • Exam cues: head-yaw peeping, under-desk hiding, periodic desk sweep
  • Virtual restricted zone dwell check + ROI Zoom Cropper
           │
           ▼
[Stage 2: Multimodal Triage (Gemini / Ollama)]
  • 4 chronological frames + High-Res ROI crop
  • Outputs forensic JSON (severity, evidence, false_alarm_check)
           │
     ┌─────┴─────────────────────────────┐
     ▼ (Clear Benign)                    ▼ (Detected OR High Stage-1 Override)
[Discard Buffer]          [Save 5s .mp4 + ROI + Log to SQLite]
                                         │ (Borderline / Fight / High Severity)
                                         ▼
                          [Stage 3: Gemini 5s Video Deep Audit]
                            • Uploads full 5s clip -> high/xhigh thinking
                            • Confirms incident OR overturns false alarm
                                         │
                                         ▼
                          [Stage 4: Streamlit Forensic Command Center]
```

---

### 4. Technology Stack
| Layer | Tool / Library | Role |
| :--- | :--- | :--- |
| Programming Language | Python 3.10+ | Core backend & concurrency |
| Stage 1 Edge CV | OpenCV + Ultralytics YOLO (`yolo26n.pt`, `yolo26n-pose.pt`) | Object detection, 17-keypoint pose kinematics, ROI extraction |
| Stage 2 & 3 Reasoning | Google GenAI (`gemini-4-hydrogen`) / Ollama | Multi-frame ROI triage + full-video deep audit (`thinking_level`) |
| Schema & Telemetry | Pydantic v2 + SQLite (WAL mode) | Strict JSON contracts, auto-migrating forensic storage |
| Dashboard UI | Streamlit | Real-time physics HUD, 5s clip + ROI zoom replay, human precision analytics |

---

### 5. Ethical & Privacy Safeguards
1. **No Facial Recognition:** Tracks anonymous frame-local bounding boxes and pose skeletons only.
2. **Human-in-the-Loop:** Staff verify alerts via **Confirm / Dismiss** and inspect `visual_evidence` + `false_alarm_check` before any disciplinary step.
3. **Minimal Retention & Local Fallback:** Unconfirmed buffers are discarded in RAM; `VLM_PROVIDER=ollama` enables 100% on-premise processing.

---

## Part 2: 10-Slide Presentation Outline

1. **Slide 1 — Title Slide:** *SafeCampus AI* — 4-Stage Cascaded Vision & Gemini Surveillance System.
2. **Slide 2 — The Problem:** Passive CCTV delays response, while naive motion alerts overwhelm staff.
3. **Slide 3 — Differentiating Friends vs. Fights:** Why bounding boxes alone fail on hugs/high-fives and how wrist velocity + sustain windows + multi-frame VLM reasoning solve it.
4. **Slide 4 — 4-Stage Cascaded Architecture:** Edge Filter -> ROI Multimodal Triage -> Full-Video Deep Audit -> Human Command Center.
5. **Slide 5 — Stage 1 Edge Physics:** YOLO objects + Pose wrist kinematics + head-yaw peeping + restricted-zone dwell.
6. **Slide 6 — Stage 2 High-Res ROI Triage:** Sending 4 chronological frames plus a zoomed high-res crop around hands/desks to spot tiny paper cheat notes.
7. **Slide 7 — Stage 3 Gemini Deep Video Audit:** Uploading ambiguous/high-severity 5-second clips for second-pass verification with `high`/`xhigh` thinking.
8. **Slide 8 — Automatic 5-Second Evidence Buffer:** Pre/post rolling ring buffer writing `.mp4`, trigger frame, and ROI crop asynchronously.
9. **Slide 9 — Forensic Command Center Demo:** Live telemetry HUD, evidence bullets, on-demand Stage-3 audit button, and human precision metrics.
10. **Slide 10 — Ethics, Privacy & Future Scope:** Zero facial recognition, multi-camera scaling, and edge GPU deployment.

"""Godfather Stage-2 (ROI Multi-Frame Triage) and Stage-3 (Adversarial 5s Video Audit) VLM Engine."""

from __future__ import annotations

import base64
import concurrent.futures
import io
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import cv2
import numpy as np
import requests
from PIL import Image
from pydantic import BaseModel, Field

from activity_log import append_activity
from clip_recorder import build_contact_sheet


class RiskScores(BaseModel):
    """Per-category calibrated probabilities emitted alongside the verdict."""

    fight: float = Field(default=0.0, ge=0.0, le=1.0)
    cheating: float = Field(default=0.0, ge=0.0, le=1.0)
    suspicious_activity: float = Field(default=0.0, ge=0.0, le=1.0)
    discipline: float = Field(default=0.0, ge=0.0, le=1.0)


class IncidentReport(BaseModel):
    """Structured forensic JSON verdict returned by Stage 2 / Stage 3 VLM."""

    incident_detected: bool = Field(
        description=(
            "True only when clear visual evidence confirms a fight, cheating "
            "(phone, cheat notes, note-passing, peeping), suspicious activity, or discipline issue."
        )
    )
    incident_type: Literal[
        "fight", "cheating", "suspicious_activity", "discipline", "medical_distress", "none"
    ] = Field(description="Primary category, or 'none' if benign.")
    document_type: Literal[
        "none",
        "authorized_exam_sheet",
        "notebook_or_book",
        "possible_cheat_slip",
        "electronic_device",
        "unknown",
    ] = Field(
        default="none",
        description="Exact visible item classification during exams (distinguishes sheets, books, chits, and electronics).",
    )
    severity: Literal["low", "medium", "high", "critical"] = Field(
        description="Urgency tier: low, medium, high, or critical."
    )
    confidence_score: float = Field(
        ge=0.0, le=1.0, description="Calibrated verdict confidence in [0.0, 1.0]."
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description="Categorical confidence matching confidence_score."
    )
    incident_timestamp_sec: float = Field(
        default=2.5,
        ge=0.0,
        le=30.0,
        description="Approximate second inside the 5s window when the key event peaks.",
    )
    risk_scores: RiskScores = Field(
        default_factory=RiskScores,
        description="Estimated probability [0,1] for each threat category.",
    )
    benign_hypothesis: str = Field(
        default="",
        description="Strongest plausible innocent explanation (e.g., hug, high-five, writing notes).",
    )
    violation_hypothesis: str = Field(
        default="",
        description="Strongest evidence supporting a genuine safety or exam violation.",
    )
    visual_evidence: list[str] = Field(
        default_factory=list,
        description="2 to 4 concrete, directly observable facts from the frames/video.",
    )
    false_alarm_check: str = Field(
        description="Final adjudication explaining why benign_hypothesis or violation_hypothesis wins."
    )
    recommended_action: str = Field(
        description="Specific immediate action recommended for school staff."
    )
    summary: str = Field(
        description="One concise executive sentence summarizing the event."
    )


@dataclass
class VLMResult:
    """Parsed report bundled with runtime telemetry and escalation metadata."""

    report: IncidentReport
    latency_ms: int
    escalate_to_stage3: bool
    escalation_reason: str
    provider_used: str


STAGE2_PROMPT = (
    "You are a senior school safety & exam-integrity analyst running Stage-2 Triage. "
    "You receive chronological scene snapshots PLUS (when present) a high-resolution zoomed ROI crop.\n\n"
    "IMPORTANT: Raw Stage-1 YOLO labels (like 'laptop' or 'book') are frequently wrong on notebooks, "
    "folders, or answer sheets. ALWAYS trust what you actually see in the pixels, NOT the Stage-1 label.\n\n"
    "EXAM DOCUMENT & DEVICE DISCRIMINATION RUBRIC (set `document_type`):\n"
    "- `authorized_exam_sheet`: Large standard A4/Letter single sheet or stapled ruled answer booklet lying flat in plain view while writing normally.\n"
    "- `possible_cheat_slip`: Small folded/torn paper chit, sticky note, palm-sized strip, wrapper, handwriting on skin/sleeve/ruler/calculator cover, "
    "OR ANY paper tucked beneath the desk/lap/sleeve/answer sheet and repeatedly peeked at/concealed.\n"
    "- `notebook_or_book`: Thick bound spine, spiral wire rings, textbook cover, or stacked flexible paper pages. "
    "Do NOT call a spiral notebook or paper page a laptop! Only treat as cheating if clearly unauthorized during an active closed-book exam.\n"
    "- `electronic_device`: Rigid rectangular screen with bezel, hinge/keyboard keys (laptop), backlit/glossy screen, or camera bump (phone/tablet).\n"
    "- If paper text is unreadable due to distance/blur AND there is no concealment or suspicious behavior, classify as `unknown` or `authorized_exam_sheet` (NOT cheating).\n\n"
    "MANDATORY ADVERSARIAL PROTOCOL:\n"
    "1) Write `benign_hypothesis`: steelman the innocent explanation (friendly hug, handshake, waving, "
    "borrowing a pen, checking a wristwatch, stretching, glancing briefly away, reading a normal paper/notebook, "
    "or calmly sitting at a webcam).\n"
    "2) Write `violation_hypothesis`: cite any physical aggression (punch/kick/shove/grab/recoil), "
    "concealed cheat slips/chits/handwriting on palms, confirmed electronic devices (phone/laptop/smartwatch), "
    "exam finger-signaling gestures (deliberately holding up 1/2/3/4 fingers for MCQ answers, V/peace sign, OK ring, "
    "thumbs up/down confirmation, pointing toward a neighbor's sheet, or cupped-hand signal), "
    "note passing, sustained sneaky sideways peeping at a neighbor's paper, under-desk hiding, weapon/scissors, "
    "or medical distress (collapsed/fainting/motionless).\n"
    "3) Compare both hypotheses using concrete `visual_evidence` and calibrated `risk_scores`.\n"
    "4) Adjudicate in `false_alarm_check` and output final `incident_detected`, `incident_type`, `document_type`, "
    "`severity`, and `confidence_score`. If clearly benign (e.g., normal notebook when YOLO guessed laptop), set `incident_detected=false` and `confidence_score >= 0.85`."
)

STAGE3_AUDIT_PROMPT = (
    "You are the Stage-3 Adversarial Forensic Video Auditor. Inspect EVERY second of the "
    "continuous 5-second clip (or 3x2 timestamped filmstrip if fallback was used).\n"
    "Track hand trajectories, wrist recoil, posture collapse/fainting, and paper/device objects across time. "
    "Distinguish carefully between `authorized_exam_sheet` (A4 flat sheet/answer booklet in plain view), "
    "`possible_cheat_slip` (tiny folded chit, palm/sleeve notes, or hidden under desk/sheet), "
    "`notebook_or_book` (bound/spiral pages), and `electronic_device` (rigid bezel/hinge/screen/keyboard). "
    "Explicitly steelman `benign_hypothesis` FIRST, then test `violation_hypothesis`. "
    "Do NOT hesitate to OVERTURN a Stage-2 false alarm (e.g., friends hugging/waving, normal notebook, casual glance), "
    "and DO catch rapid strikes, brief note-passing, tiny hidden cheat slips, or medical collapse (`medical_distress`)."
)


def _frame_to_jpeg_bytes(
    frame: np.ndarray, max_width: int = 1024, quality: int = 88
) -> bytes:
    height, width = frame.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        frame = cv2.resize(frame, (max_width, int(height * scale)))
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _supports_media_resolution(model_name: str) -> bool:
    lower = model_name.lower()
    return lower.startswith("gemini-4") or lower.startswith("gemini-3")


def _normalize_thinking_level(model_name: str, level: str) -> str:
    lvl = level.strip().lower()
    lower_model = model_name.lower()
    if lvl == "xhigh" and not (
        "gemini-4-hydrogen" in lower_model or "gemini-4-neon" in lower_model
    ):
        return "high"
    if lvl not in {"minimal", "low", "medium", "high", "xhigh"}:
        return "medium"
    if lvl == "minimal" and lower_model.startswith("gemini-4"):
        return "low"
    return lvl


DEFAULT_FALLBACK_MODELS = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
)

# Thread-safe Gemini client cache & temporary circuit-breaker for overloaded/404 models
_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENTS: dict[str, Any] = {}
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}


def _get_gemini_client(api_key: str) -> Any:
    from google import genai
    from google.genai import types

    with _CLIENT_LOCK:
        client = _CACHED_CLIENTS.get(api_key)
        if client is None:
            # Disable hidden SDK multi-retries so per-model failover happens fast & deterministically
            http_opts = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
            client = genai.Client(api_key=api_key, http_options=http_opts)
            _CACHED_CLIENTS[api_key] = client
        return client


def _call_with_hard_timeout(fn: Callable[[], Any], timeout_seconds: float) -> Any:
    """Enforce a hard wall-clock deadline even if an underlying HTTP call stalls."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try:
        return future.result(timeout=max(2.0, float(timeout_seconds)))
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        raise TimeoutError(f"VLM call exceeded hard wall-clock timeout ({timeout_seconds:.0f}s)") from exc
    finally:
        # Non-blocking shutdown prevents hanging when a stalled HTTP socket ignores cancellation
        pool.shutdown(wait=False, cancel_futures=True)


def _mark_model_unhealthy(model: str, exc: Exception) -> None:
    msg = str(exc).lower()
    if "404" in msg or "not found" in msg or "no longer available" in msg:
        cool = 3600.0
    elif "503" in msg or "high demand" in msg or "overloaded" in msg or "timeout" in msg:
        cool = 180.0
    else:
        cool = 60.0
    with _CLIENT_LOCK:
        _MODEL_COOLDOWN_UNTIL[model] = time.monotonic() + cool


def _candidate_gemini_models(primary_model: str) -> list[str]:
    """Return ordered, deduplicated Gemini models, pushing temporarily unhealthy models to the end."""
    env_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "").strip()
    extras = (
        [m.strip() for m in env_fallbacks.split(",") if m.strip()]
        if env_fallbacks
        else list(DEFAULT_FALLBACK_MODELS)
    )
    ordered: list[str] = []
    for m in [primary_model, *extras]:
        if m and m not in ordered:
            ordered.append(m)
    now = time.monotonic()
    with _CLIENT_LOCK:
        healthy = [m for m in ordered if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) <= now]
        cooling = [m for m in ordered if _MODEL_COOLDOWN_UNTIL.get(m, 0.0) > now]
    return healthy + cooling


def _retry_with_backoff(
    fn: Callable[[], Any], max_retries: int = 1, base_delay: float = 0.8
) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            transient = any(
                tok in msg for tok in ("429", "503", "500", "timeout", "temporarily", "rate")
            )
            if not transient or attempt >= max_retries:
                raise
            time.sleep(base_delay * (2 ** attempt))
    raise last_exc or RuntimeError("Unexpected retry failure")


def _is_failover_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "503",
            "429",
            "404",
            "500",
            "timeout",
            "service_unavailable",
            "high demand",
            "rate",
            "not found",
            "overloaded",
        )
    )


def evaluate_stage3_escalation(
    stage1_score: float, report: IncidentReport, stage1_category: str = ""
) -> tuple[bool, str]:
    """Return (should_escalate, human_readable_reason)."""
    if report.incident_detected and report.incident_type in {"fight", "medical_distress"}:
        label = report.incident_type.replace("_", " ").capitalize()
        return True, f"{label} alert requires full 5s motion verification"
    if report.incident_detected and report.severity in {"high", "critical"}:
        return True, f"{report.severity.upper()} severity mandatory video audit"
    if report.incident_detected and report.confidence_score < 0.82:
        return True, f"Borderline confidence ({report.confidence_score:.0%} < 82%)"
    if (
        not report.incident_detected
        and (
            report.risk_scores.fight >= 0.40
            or report.risk_scores.cheating >= 0.45
        )
    ):
        return True, "Elevated residual risk score despite benign verdict"
    # Only override a clean Stage-2 clearance for critical safety kinematics (fight/weapon/fall),
    # NOT static YOLO object labels like laptop/book which VLMs classify far more accurately.
    critical_cats = {"fight", "weapon", "medical_distress", "crowd_circle"}
    if (
        not report.incident_detected
        and stage1_score >= 0.72
        and (stage1_category in critical_cats or not stage1_category)
        and report.confidence_score < 0.88
    ):
        return True, f"High Stage-1 kinematic override (score={stage1_score:.2f})"
    return False, "High-confidence Stage-2 consensus"


def should_escalate_to_stage3(stage1_score: float, report: IncidentReport) -> bool:
    return evaluate_stage3_escalation(stage1_score, report)[0]


def _build_stage2_prompt(
    trigger_reason: str,
    camera_name: str,
    frame_count: int,
    has_roi: bool,
    stage1_score: float,
) -> str:
    return (
        f"{STAGE2_PROMPT}\n\n"
        f"Camera: {camera_name}\n"
        f"Stage-1 Trigger: {trigger_reason} (Stage-1 score={stage1_score:.2f})\n"
        f"Inputs: {frame_count} chronological scene frame(s)"
        + (" + 1 zoomed high-res ROI crop (final image)." if has_roi else ".")
    )


def analyze_stage2_gemini(
    frames: Sequence[np.ndarray],
    trigger_reason: str,
    camera_name: str = "Classroom-Cam-01",
    roi_frame: np.ndarray | None = None,
    stage1_score: float = 0.5,
    stage1_category: str = "",
    model_name: str | None = None,
    thinking_level: str = "medium",
) -> VLMResult:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to your .env file.")

    t0 = time.perf_counter()
    client = _get_gemini_client(api_key)
    primary_model = model_name or os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    candidates = _candidate_gemini_models(primary_model)
    stage2_timeout = float(os.getenv("GEMINI_STAGE2_TIMEOUT", "16.0"))

    prompt = _build_stage2_prompt(
        trigger_reason=trigger_reason,
        camera_name=camera_name,
        frame_count=len(frames),
        has_roi=roi_frame is not None,
        stage1_score=stage1_score,
    )

    frame_b64 = [
        base64.b64encode(_frame_to_jpeg_bytes(frame, max_width=896)).decode("utf-8")
        for frame in frames
    ]
    roi_b64 = (
        base64.b64encode(_frame_to_jpeg_bytes(roi_frame, max_width=1024, quality=92)).decode("utf-8")
        if roi_frame is not None
        else None
    )

    last_exc: Exception | None = None
    for model in candidates:
        use_res = _supports_media_resolution(model)
        eff_thinking = _normalize_thinking_level(model, thinking_level)
        content_items: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        n_frames = len(frame_b64)
        for idx, b64 in enumerate(frame_b64):
            label = (
                f"Scene Frame {idx + 1}/{n_frames} (TRIGGER moment — latest):"
                if idx == n_frames - 1
                else (f"Scene Frame {idx + 1}/{n_frames} (oldest):" if idx == 0 else f"Scene Frame {idx + 1}/{n_frames}:")
            )
            content_items.append({"type": "text", "text": label})
            item: dict[str, Any] = {"type": "image", "data": b64, "mime_type": "image/jpeg"}
            if use_res:
                item["resolution"] = "medium"
            content_items.append(item)
        if roi_b64 is not None:
            content_items.append({"type": "text", "text": "Zoomed HIGH-RES ROI Crop (inspect hands, phone, paper chits, contact closely):"})
            roi_item: dict[str, Any] = {"type": "image", "data": roi_b64, "mime_type": "image/jpeg"}
            if use_res:
                roi_item["resolution"] = "high"
            content_items.append(roi_item)

        try:
            def _call(m: str = model, ci: list[dict[str, Any]] = content_items, tl: str = eff_thinking) -> Any:
                return client.interactions.create(
                    model=m,
                    input=ci,
                    generation_config={"thinking_level": tl},
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": IncidentReport.model_json_schema(),
                    },
                    timeout=stage2_timeout,
                )

            interaction = _call_with_hard_timeout(_call, timeout_seconds=stage2_timeout + 1.5)
            report = IncidentReport.model_validate_json(interaction.output_text)
            escalate, reason = evaluate_stage3_escalation(stage1_score, report, stage1_category=stage1_category)
            return VLMResult(
                report=report,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                escalate_to_stage3=escalate,
                escalation_reason=reason,
                provider_used=f"gemini:{model}",
            )
        except Exception as exc:
            last_exc = exc
            if not _is_failover_error(exc):
                raise
            _mark_model_unhealthy(model, exc)
            append_activity(
                "vlm_failover",
                f"Stage-2 failover from {model}: {str(exc)[:110]}",
                level="warning",
                camera=camera_name,
            )
            continue

    raise last_exc or RuntimeError("All candidate Gemini models failed.")


def analyze_stage2_ollama(
    frames: Sequence[np.ndarray],
    trigger_reason: str,
    camera_name: str = "Classroom-Cam-01",
    roi_frame: np.ndarray | None = None,
    stage1_score: float = 0.5,
    stage1_category: str = "",
    model_name: str | None = None,
) -> VLMResult:
    t0 = time.perf_counter()
    base_url = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    model = model_name or os.getenv("OLLAMA_MODEL", "llama3.2-vision")
    prompt = _build_stage2_prompt(
        trigger_reason=trigger_reason,
        camera_name=camera_name,
        frame_count=len(frames),
        has_roi=roi_frame is not None,
        stage1_score=stage1_score,
    )

    all_imgs = list(frames) + ([roi_frame] if roi_frame is not None else [])
    encoded_images = [
        base64.b64encode(_frame_to_jpeg_bytes(frame)).decode("utf-8")
        for frame in all_imgs
    ]
    payload = {
        "model": model,
        "stream": False,
        "format": IncidentReport.model_json_schema(),
        "messages": [{"role": "user", "content": prompt, "images": encoded_images}],
    }
    resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=60)
    resp.raise_for_status()
    report = IncidentReport.model_validate_json(resp.json()["message"]["content"])
    escalate, reason = evaluate_stage3_escalation(stage1_score, report)
    return VLMResult(
        report=report,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        escalate_to_stage3=escalate,
        escalation_reason=reason,
        provider_used=f"ollama:{model}",
    )


def judge_incident(
    frames: Sequence[np.ndarray],
    trigger_reason: str,
    camera_name: str = "Classroom-Cam-01",
    roi_frame: np.ndarray | None = None,
    stage1_score: float = 0.5,
    stage1_category: str = "",
    provider: str | None = None,
    model_name: str | None = None,
    thinking_level: str = "medium",
) -> VLMResult:
    """Evaluate Stage-2 triage with optional automatic Gemini -> Ollama fallback."""
    if not frames:
        raise ValueError("At least one frame is required for VLM analysis.")

    active_provider = (provider or os.getenv("VLM_PROVIDER", "gemini")).strip().lower()
    fallback_ollama = (
        os.getenv("VLM_FALLBACK_OLLAMA", "false").strip().lower() in {"1", "true", "yes"}
    )

    if active_provider == "ollama":
        return analyze_stage2_ollama(
            frames=frames,
            trigger_reason=trigger_reason,
            camera_name=camera_name,
            roi_frame=roi_frame,
            stage1_score=stage1_score,
            stage1_category=stage1_category,
            model_name=model_name,
        )
    if active_provider == "gemini":
        try:
            return analyze_stage2_gemini(
                frames=frames,
                trigger_reason=trigger_reason,
                camera_name=camera_name,
                roi_frame=roi_frame,
                stage1_score=stage1_score,
                stage1_category=stage1_category,
                model_name=model_name,
                thinking_level=thinking_level,
            )
        except Exception:
            if fallback_ollama:
                return analyze_stage2_ollama(
                    frames=frames,
                    trigger_reason=f"[FALLBACK] {trigger_reason}",
                    camera_name=camera_name,
                    roi_frame=roi_frame,
                    stage1_score=stage1_score,
                    stage1_category=stage1_category,
                )
            raise
    raise ValueError(f"Unsupported VLM_PROVIDER: {active_provider}")


def _sample_timed_clip_frames(
    clip_path: Path, count: int = 6
) -> list[tuple[float, np.ndarray]]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return []
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out: list[tuple[float, np.ndarray]] = []
    try:
        if total <= 0:
            idx = 0
            while len(out) < count:
                ret, f = cap.read()
                if not ret:
                    break
                out.append((idx / max(1.0, fps), f))
                idx += 1
            return out

        indices = np.linspace(0, max(0, total - 1), num=min(count, total), dtype=int)
        for i in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ret, f = cap.read()
            if ret:
                out.append((int(i) / max(1.0, fps), f))
    finally:
        cap.release()
    return out


def audit_video_clip_stage3(
    clip_path: str | Path,
    trigger_reason: str,
    camera_name: str = "Classroom-Cam-01",
    stage1_score: float = 0.5,
    stage2_report: IncidentReport | None = None,
    filmstrip_path: str | Path | None = None,
    provider: str | None = None,
    model_name: str | None = None,
    thinking_level: str = "high",
) -> VLMResult:
    """Stage-3 Adversarial Video Audit over the full 5s MP4 (with filmstrip fallback)."""
    clip = Path(clip_path)
    if not clip.exists():
        raise FileNotFoundError(f"Clip not found for Stage-3 audit: {clip}")

    temp_plain_clip: Path | None = None
    if clip.suffix.lower() == ".enc":
        import tempfile
        from security import read_clip_bytes

        raw_mp4 = read_clip_bytes(str(clip))
        tf = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        try:
            tf.write(raw_mp4)
        finally:
            tf.close()
        temp_plain_clip = Path(tf.name)
        clip = temp_plain_clip

    try:
        return _run_stage3_audit_on_mp4(
            clip=clip,
            trigger_reason=trigger_reason,
            camera_name=camera_name,
            stage1_score=stage1_score,
            stage2_report=stage2_report,
            filmstrip_path=filmstrip_path,
            provider=provider,
            model_name=model_name,
            thinking_level=thinking_level,
        )
    finally:
        if temp_plain_clip is not None:
            temp_plain_clip.unlink(missing_ok=True)


def _run_stage3_audit_on_mp4(
    *,
    clip: Path,
    trigger_reason: str,
    camera_name: str,
    stage1_score: float,
    stage2_report: IncidentReport | None,
    filmstrip_path: str | Path | None,
    provider: str | None,
    model_name: str | None,
    thinking_level: str,
) -> VLMResult:

    prior_context = (
        f"Stage-2 verdict: detected={stage2_report.incident_detected}, "
        f"type={stage2_report.incident_type}, severity={stage2_report.severity}, "
        f"confidence={stage2_report.confidence_score:.2f}, summary='{stage2_report.summary}'."
        if stage2_report is not None
        else "Stage-2 verdict: manual operator deep-audit request."
    )
    prompt = (
        f"{STAGE3_AUDIT_PROMPT}\n\n"
        f"Camera: {camera_name}\n"
        f"Stage-1 Trigger: {trigger_reason} (score={stage1_score:.2f})\n"
        f"{prior_context}"
    )

    active_provider = (provider or os.getenv("VLM_PROVIDER", "gemini")).strip().lower()
    if active_provider == "ollama":
        timed = _sample_timed_clip_frames(clip, count=6)
        sheet = build_contact_sheet(timed, cols=3, rows=2)
        frames = [sheet] if sheet is not None else [f for _, f in timed]
        if not frames:
            raise RuntimeError(f"Could not read frames from {clip}")
        return analyze_stage2_ollama(
            frames=frames,
            trigger_reason=f"[STAGE-3 AUDIT] {trigger_reason}",
            camera_name=camera_name,
            stage1_score=stage1_score,
            model_name=model_name,
        )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set for Stage-3 Gemini video audit.")

    t0 = time.perf_counter()
    client = _get_gemini_client(api_key)
    primary_model = model_name or os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    candidates = _candidate_gemini_models(primary_model)
    stage3_timeout = float(os.getenv("GEMINI_STAGE3_TIMEOUT", "35.0"))

    try:
        myfile = client.files.upload(file=str(clip))
        try:
            deadline = time.time() + 60.0
            while not myfile.state or myfile.state.name != "ACTIVE":
                if myfile.state and myfile.state.name == "FAILED":
                    raise RuntimeError("Gemini Files API failed to process 5s video clip.")
                if time.time() > deadline:
                    raise TimeoutError("Timed out waiting for Gemini video processing.")
                time.sleep(2.0)
                myfile = client.files.get(name=myfile.name)

            last_exc: Exception | None = None
            for model in candidates:
                eff_thinking = _normalize_thinking_level(model, thinking_level)
                use_res = _supports_media_resolution(model)
                video_item: dict[str, Any] = {
                    "type": "video",
                    "uri": myfile.uri,
                    "mime_type": myfile.mime_type or "video/mp4",
                }
                if use_res:
                    video_item["resolution"] = "high"
                try:
                    def _call(m: str = model, vi: dict[str, Any] = video_item, tl: str = eff_thinking) -> Any:
                        return client.interactions.create(
                            model=m,
                            input=[vi, {"type": "text", "text": prompt}],
                            generation_config={"thinking_level": tl},
                            response_format={
                                "type": "text",
                                "mime_type": "application/json",
                                "schema": IncidentReport.model_json_schema(),
                            },
                            timeout=stage3_timeout,
                        )

                    interaction = _call_with_hard_timeout(_call, timeout_seconds=stage3_timeout + 2.0)
                    report = IncidentReport.model_validate_json(interaction.output_text)
                    return VLMResult(
                        report=report,
                        latency_ms=int((time.perf_counter() - t0) * 1000),
                        escalate_to_stage3=False,
                        escalation_reason="Stage-3 video audit complete",
                        provider_used=f"gemini-video:{model}",
                    )
                except Exception as exc:
                    last_exc = exc
                    if not _is_failover_error(exc):
                        raise
                    _mark_model_unhealthy(model, exc)
                    append_activity(
                        "vlm_failover",
                        f"Stage-3 video failover from {model}: {str(exc)[:110]}",
                        level="warning",
                        camera=camera_name,
                    )
                    continue
            raise last_exc or RuntimeError("All candidate Gemini video models failed.")
        finally:
            try:
                client.files.delete(name=myfile.name)
            except Exception:
                pass
    except Exception:
        # Filmstrip fallback: send 3x2 timestamped contact sheet inline at high resolution
        sheet = None
        if filmstrip_path and Path(filmstrip_path).exists():
            sheet = cv2.imread(str(filmstrip_path))
        if sheet is None:
            sheet = build_contact_sheet(_sample_timed_clip_frames(clip, count=6), cols=3, rows=2)
        if sheet is None:
            raise
        b64_sheet = base64.b64encode(_frame_to_jpeg_bytes(sheet, max_width=1280, quality=92)).decode("utf-8")
        last_exc = None
        for model in candidates:
            eff_thinking = _normalize_thinking_level(model, thinking_level)
            use_res = _supports_media_resolution(model)
            img_item: dict[str, Any] = {
                "type": "image",
                "data": b64_sheet,
                "mime_type": "image/jpeg",
            }
            if use_res:
                img_item["resolution"] = "high"
            try:
                def _call_fs(m: str = model, ii: dict[str, Any] = img_item, tl: str = eff_thinking) -> Any:
                    return client.interactions.create(
                        model=m,
                        input=[ii, {"type": "text", "text": f"[FILMSTRIP FALLBACK]\n{prompt}"}],
                        generation_config={"thinking_level": tl},
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": IncidentReport.model_json_schema(),
                        },
                        timeout=stage3_timeout,
                    )

                interaction = _call_with_hard_timeout(_call_fs, timeout_seconds=stage3_timeout + 2.0)
                report = IncidentReport.model_validate_json(interaction.output_text)
                return VLMResult(
                    report=report,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    escalate_to_stage3=False,
                    escalation_reason="Stage-3 filmstrip fallback complete",
                    provider_used=f"gemini-filmstrip:{model}",
                )
            except Exception as exc:
                last_exc = exc
                if not _is_failover_error(exc):
                    raise
                _mark_model_unhealthy(model, exc)
                continue
        raise last_exc or RuntimeError("All candidate Gemini filmstrip models failed.")

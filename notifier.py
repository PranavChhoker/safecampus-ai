"""Non-blocking alert dispatcher supporting SMTP Email (with snapshot), Webhook, Discord, Telegram, and sound."""

from __future__ import annotations

import html
import os
import smtplib
import ssl
import threading
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import requests

from activity_log import append_activity

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


def should_notify(severity: str, min_severity: str | None = None) -> bool:
    """Return True when incident severity meets or exceeds the notification threshold."""
    threshold = (min_severity or os.getenv("ALERT_MIN_SEVERITY", "high")).strip().lower()
    return SEVERITY_RANK.get(severity.lower(), 1) >= SEVERITY_RANK.get(threshold, 3)


def _parse_recipients(raw: str) -> list[str]:
    return [addr.strip() for addr in raw.replace(";", ",").split(",") if addr.strip() and "@" in addr]


def _load_email_env_overrides() -> None:
    """Reload SMTP_*/ALERT_* keys from .env so dashboard email edits apply to running monitors."""
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return
    try:
        for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            if k.startswith(("SMTP_", "ALERT_")):
                os.environ[k] = v.strip()
    except Exception:
        pass


def is_email_configured() -> bool:
    _load_email_env_overrides()
    return bool(
        _parse_recipients(os.getenv("ALERT_EMAIL_TO", ""))
        and os.getenv("SMTP_USER", "").strip()
        and os.getenv("SMTP_PASSWORD", "").strip()
    )


def _format_message(payload: dict[str, Any]) -> str:
    return (
        f"[SafeCampus AI • {payload.get('severity', 'medium').upper()}] "
        f"{payload.get('incident_type', 'incident').upper()} on {payload.get('camera_name', 'Cam')} "
        f"({float(payload.get('confidence_score', 0.0)):.0%} conf | "
        f"Stage-3: {payload.get('stage3_status', 'n/a')})\n"
        f"Summary: {payload.get('summary', '')}\n"
        f"Action: {payload.get('recommended_action', 'Review incident clip immediately.')}"
    )


def _build_email_html(payload: dict[str, Any]) -> str:
    esc = html.escape
    sev = str(payload.get("severity", "medium")).lower()
    badge_colors = {
        "critical": "#dc2626",
        "high": "#ea580c",
        "medium": "#d97706",
        "low": "#0284c7",
    }
    bcol = badge_colors.get(sev, "#334155")
    benign = esc(str(payload.get("benign_hypothesis") or "—"))
    violation = esc(str(payload.get("violation_hypothesis") or "—"))
    ev_hash = esc(str(payload.get("evidence_hash") or "n/a"))
    trigger = esc(str(payload.get("trigger_reason") or "n/a"))
    created_at = esc(str(payload.get("created_at") or "Live"))

    return f"""<!doctype html>
<html><body style="font-family:Segoe UI,Roboto,Arial,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px;margin:0;">
  <div style="max-width:620px;margin:auto;background:#1e293b;border:1px solid #334155;border-radius:12px;overflow:hidden;">
    <div style="background:{bcol};padding:14px 20px;color:#ffffff;font-weight:700;font-size:16px;">
      SafeCampus AI Alert • {esc(sev.upper())} • {esc(str(payload.get('incident_type', 'incident')).upper())}
    </div>
    <div style="padding:20px;">
      <p style="margin:0 0 12px;font-size:15px;line-height:1.5;"><strong>{esc(str(payload.get('summary', '')))}</strong></p>
      <table style="width:100%;border-collapse:collapse;font-size:13px;margin-bottom:14px;">
        <tr><td style="padding:6px 0;color:#94a3b8;">Camera</td><td style="padding:6px 0;"><strong>{esc(str(payload.get('camera_name', 'Cam')))}</strong></td></tr>
        <tr><td style="padding:6px 0;color:#94a3b8;">Time</td><td style="padding:6px 0;">{created_at}</td></tr>
        <tr><td style="padding:6px 0;color:#94a3b8;">Confidence</td><td style="padding:6px 0;">{float(payload.get('confidence_score', 0.0)):.0%}</td></tr>
        <tr><td style="padding:6px 0;color:#94a3b8;">Stage-3 Audit</td><td style="padding:6px 0;">{esc(str(payload.get('stage3_status', 'n/a')))}</td></tr>
        <tr><td style="padding:6px 0;color:#94a3b8;">Stage-1 Trigger</td><td style="padding:6px 0;">{trigger}</td></tr>
        <tr><td style="padding:6px 0;color:#94a3b8;">Evidence SHA-256</td><td style="padding:6px 0;font-family:monospace;font-size:11px;word-break:break-all;">{ev_hash}</td></tr>
      </table>
      <div style="background:#0f172a;border:1px solid #334155;border-radius:8px;padding:12px;margin-bottom:12px;font-size:13px;">
        <div><strong style="color:#38bdf8;">Recommended Action:</strong> {esc(str(payload.get('recommended_action', 'Review incident clip immediately.')))}</div>
      </div>
      <div style="font-size:12px;color:#cbd5e1;line-height:1.5;">
        <div><strong>Benign Hypothesis:</strong> {benign}</div>
        <div><strong>Violation Hypothesis:</strong> {violation}</div>
      </div>
    </div>
  </div>
</body></html>"""


def send_email_alert(
    payload: dict[str, Any],
    *,
    to_emails: str | list[str] | None = None,
    smtp_host: str | None = None,
    smtp_port: int | None = None,
    smtp_user: str | None = None,
    smtp_password: str | None = None,
    smtp_from: str | None = None,
    use_tls: bool | None = None,
    use_ssl: bool | None = None,
) -> tuple[bool, str]:
    """Send an HTML incident email (with optional attached snapshot image) via SMTP."""
    raw_to = (
        ",".join(to_emails)
        if isinstance(to_emails, list)
        else (to_emails if to_emails is not None else os.getenv("ALERT_EMAIL_TO", ""))
    )
    recipients = _parse_recipients(raw_to)
    if not recipients:
        return False, "No valid recipient email configured (set ALERT_EMAIL_TO)."

    host = (smtp_host or os.getenv("SMTP_HOST", "smtp.gmail.com")).strip()
    port = int(smtp_port or os.getenv("SMTP_PORT", "587") or 587)
    user = (smtp_user if smtp_user is not None else os.getenv("SMTP_USER", "")).strip()
    password = smtp_password if smtp_password is not None else os.getenv("SMTP_PASSWORD", "")
    sender = (smtp_from or os.getenv("SMTP_FROM", "") or user).strip()

    if not user or not password:
        return False, "SMTP_USER / SMTP_PASSWORD not set (for Gmail, use a 16-char App Password)."

    eff_ssl = (
        use_ssl
        if use_ssl is not None
        else os.getenv("SMTP_USE_SSL", "false").strip().lower() in {"1", "true", "yes"}
    ) or (port == 465)
    eff_tls = (
        use_tls
        if use_tls is not None
        else os.getenv("SMTP_USE_TLS", "true").strip().lower() in {"1", "true", "yes"}
    ) and not eff_ssl

    sev = str(payload.get("severity", "medium")).upper()
    inc = str(payload.get("incident_type", "incident")).upper()
    cam = str(payload.get("camera_name", "Cam"))

    msg = EmailMessage()
    msg["Subject"] = f"[SafeCampus AI • {sev}] {inc} — {cam}"
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.set_content(_format_message(payload))
    msg.add_alternative(_build_email_html(payload), subtype="html")

    # Attach trigger snapshot / ROI crop if available on disk
    for img_key in ("thumbnail_path", "roi_path"):
        p_str = payload.get(img_key)
        if not p_str:
            continue
        img_path = Path(str(p_str))
        if img_path.exists() and img_path.is_file() and img_path.stat().st_size <= 5 * 1024 * 1024:
            suffix = img_path.suffix.lower().lstrip(".")
            subtype = "png" if suffix == "png" else "jpeg"
            msg.add_attachment(
                img_path.read_bytes(),
                maintype="image",
                subtype=subtype,
                filename=img_path.name,
            )

    try:
        ctx = ssl.create_default_context()
        if eff_ssl:
            with smtplib.SMTP_SSL(host, port, timeout=15, context=ctx) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=15) as server:
                server.ehlo()
                if eff_tls:
                    server.starttls(context=ctx)
                    server.ehlo()
                server.login(user, password)
                server.send_message(msg)
        return True, f"sent to {', '.join(recipients)}"
    except smtplib.SMTPAuthenticationError as exc:
        return (
            False,
            f"SMTP login failed ({exc.smtp_code}). For Gmail, enable 2-Step Verification and use a 16-char App Password.",
        )
    except Exception as exc:
        return False, f"SMTP error: {exc}"


def _play_alert_beep(severity: str) -> None:
    if os.getenv("ALERT_SOUND", "false").strip().lower() not in {"1", "true", "yes"}:
        return
    try:
        import winsound

        freq = 1200 if severity.lower() == "critical" else 880
        dur = 450 if severity.lower() == "critical" else 250
        winsound.Beep(freq, dur)
    except Exception:
        pass


def dispatch_alert_sync(payload: dict[str, Any]) -> dict[str, str]:
    """Send alert synchronously across configured channels and return per-channel status."""
    _load_email_env_overrides()
    results: dict[str, str] = {}
    text = _format_message(payload)
    severity = str(payload.get("severity", "medium"))
    cam = str(payload.get("camera_name", ""))

    if is_email_configured():
        ok, email_msg = send_email_alert(payload)
        results["email"] = f"ok ({email_msg})" if ok else f"error: {email_msg}"
        append_activity(
            "email_sent" if ok else "email_error",
            f"Email alert: {email_msg}",
            level="info" if ok else "error",
            camera=cam,
        )

    webhook_url = os.getenv("ALERT_WEBHOOK_URL", "").strip()
    if webhook_url:
        try:
            r = requests.post(webhook_url, json=payload, timeout=8)
            r.raise_for_status()
            results["webhook"] = "ok"
        except Exception as exc:
            results["webhook"] = f"error: {exc}"

    discord_url = os.getenv("DISCORD_WEBHOOK_URL", "").strip()
    if discord_url:
        try:
            r = requests.post(discord_url, json={"content": text}, timeout=8)
            r.raise_for_status()
            results["discord"] = "ok"
        except Exception as exc:
            results["discord"] = f"error: {exc}"

    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        try:
            tg_url = f"https://api.telegram.org/bot{tg_token}/sendMessage"
            r = requests.post(
                tg_url,
                json={"chat_id": tg_chat, "text": text},
                timeout=8,
            )
            r.raise_for_status()
            results["telegram"] = "ok"
        except Exception as exc:
            results["telegram"] = f"error: {exc}"

    _play_alert_beep(severity)
    return results


def dispatch_alert_async(
    payload: dict[str, Any], min_severity: str | None = None
) -> bool:
    """Trigger non-blocking notifications if severity passes the configured threshold."""
    severity = str(payload.get("severity", "medium"))
    if not should_notify(severity, min_severity=min_severity):
        return False

    has_channel = is_email_configured() or any(
        os.getenv(k, "").strip()
        for k in ("ALERT_WEBHOOK_URL", "DISCORD_WEBHOOK_URL", "TELEGRAM_BOT_TOKEN")
    ) or os.getenv("ALERT_SOUND", "false").strip().lower() in {"1", "true", "yes"}
    if not has_channel:
        return False

    threading.Thread(
        target=dispatch_alert_sync,
        args=(dict(payload),),
        daemon=True,
    ).start()
    return True

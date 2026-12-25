"""Standalone printable HTML forensic incident report generator."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any


def _img_to_data_uri(path_str: str | None) -> str | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        return None
    raw = p.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


def generate_incident_html_report(incident: dict[str, Any]) -> bytes:
    """Build a self-contained HTML report suitable for school administration review."""
    esc = html.escape
    evidence_items = incident.get("visual_evidence") or []
    evidence_html = "".join(f"<li>{esc(str(e))}</li>" for e in evidence_items) or (
        "<li>No itemized visual evidence recorded.</li>"
    )

    thumb_uri = _img_to_data_uri(incident.get("thumbnail_path"))
    roi_uri = _img_to_data_uri(incident.get("roi_path"))
    film_uri = _img_to_data_uri(incident.get("filmstrip_path"))

    images_blocks = []
    if thumb_uri:
        images_blocks.append(
            f'<div class="card"><h3>Trigger Frame</h3><img src="{thumb_uri}" alt="Trigger"/></div>'
        )
    if roi_uri:
        images_blocks.append(
            f'<div class="card"><h3>High-Res ROI Zoom</h3><img src="{roi_uri}" alt="ROI"/></div>'
        )
    if film_uri:
        images_blocks.append(
            f'<div class="card wide"><h3>5-Second Temporal Filmstrip</h3><img src="{film_uri}" alt="Filmstrip"/></div>'
        )
    media_html = "\n".join(images_blocks) or "<p>No visual artifacts attached.</p>"

    benign_h = esc(str(incident.get("benign_hypothesis") or "N/A"))
    viol_h = esc(str(incident.get("violation_hypothesis") or "N/A"))
    ev_hash = esc(str(incident.get("evidence_hash") or "Not computed"))
    notes = esc(str(incident.get("reviewer_notes") or "—"))

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>SafeCampus AI Forensic Report #{esc(str(incident.get('id', '')))}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 32px; }}
  .wrap {{ max-width: 980px; margin: auto; background: #1e293b; border: 1px solid #334155; border-radius: 14px; padding: 28px 34px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; color: #f8fafc; }}
  .sub {{ color: #94a3b8; margin-bottom: 22px; font-size: 13px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 22px; }}
  .kpi {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 12px; }}
  .kpi .lbl {{ color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 16px; font-weight: 700; margin-top: 4px; color: #38bdf8; }}
  .sec {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
  .sec h2 {{ margin: 0 0 10px; font-size: 15px; color: #f1f5f9; }}
  .two {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .media {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  .card {{ background: #0f172a; border: 1px solid #334155; border-radius: 10px; padding: 10px; }}
  .card.wide {{ grid-column: span 2; }}
  .card h3 {{ margin: 0 0 8px; font-size: 13px; color: #cbd5e1; }}
  img {{ width: 100%; border-radius: 6px; display: block; }}
  code {{ background: #1e293b; padding: 2px 6px; border-radius: 4px; font-size: 12px; word-break: break-all; }}
  @media print {{ body {{ background: white; color: black; }} .wrap, .sec, .kpi, .card {{ background: white; border-color: #cbd5e1; color: black; }} .kpi .val {{ color: #0369a1; }} }}
</style>
</head>
<body>
  <div class="wrap">
    <h1>SafeCampus AI — Forensic Incident Report #{esc(str(incident.get('id', '')))}</h1>
    <div class="sub">Generated for human-in-the-loop review • Camera: {esc(str(incident.get('camera_name', '')))} • Timestamp: {esc(str(incident.get('created_at', '')))}</div>

    <div class="grid">
      <div class="kpi"><div class="lbl">Category</div><div class="val">{esc(str(incident.get('incident_type', '')).upper())}</div></div>
      <div class="kpi"><div class="lbl">Severity</div><div class="val">{esc(str(incident.get('severity', '')).upper())}</div></div>
      <div class="kpi"><div class="lbl">Confidence</div><div class="val">{float(incident.get('confidence_score', 0.0)):.0%}</div></div>
      <div class="kpi"><div class="lbl">Review Status</div><div class="val">{esc(str(incident.get('review_status', '')).upper())}</div></div>
    </div>

    <div class="sec">
      <h2>Executive Summary</h2>
      <p>{esc(str(incident.get('summary', '')))}</p>
      <p><strong>Stage-1 Trigger:</strong> <code>{esc(str(incident.get('trigger_reason', '')))}</code> (Score: {float(incident.get('stage1_score', 0.0)):.2f})</p>
      <p><strong>ST-GNN Graph Attribution:</strong> <code>{esc(str(incident.get('stgnn_summary') or 'n/a'))}</code> | <strong>Audio Anomaly:</strong> <code>{esc(str(incident.get('audio_anomaly') or 'none'))}</code> | <strong>Desk ID:</strong> <code>{esc(str(incident.get('desk_id') or 'n/a'))}</code></p>
      <p><strong>Cohort Consensus Baseline:</strong> <code>{esc(str(incident.get('cohort_summary') or 'n/a'))}</code> (Regime: <code>{esc(str(incident.get('room_regime') or 'n/a'))}</code>)</p>
      <p><strong>Stage-3 Audit Status:</strong> <code>{esc(str(incident.get('stage3_status', '')))}</code> — {esc(str(incident.get('stage3_reason', '') or 'n/a'))}</p>
      <p><strong>Recommended Action:</strong> {esc(str(incident.get('recommended_action', '')))}</p>
    </div>

    <div class="two">
      <div class="sec">
        <h2>Observed Visual Evidence</h2>
        <ul>{evidence_html}</ul>
      </div>
      <div class="sec">
        <h2>Adversarial Dual-Hypothesis Check</h2>
        <p><strong>Benign Hypothesis:</strong> {benign_h}</p>
        <p><strong>Violation Hypothesis:</strong> {viol_h}</p>
        <p><strong>False-Alarm Check:</strong> {esc(str(incident.get('false_alarm_check', '')))}</p>
      </div>
    </div>

    <div class="sec">
      <h2>Visual Evidence Artifacts</h2>
      <div class="media">{media_html}</div>
    </div>

    <div class="sec">
      <h2>Chain of Custody &amp; Human Review</h2>
      <p><strong>Evidence Clip Path:</strong> <code>{esc(str(incident.get('clip_path') or 'None'))}</code></p>
      <p><strong>SHA-256 Clip Digest:</strong> <code>{ev_hash}</code></p>
      <p><strong>Reviewer Notes:</strong> {notes}</p>
    </div>
  </div>
</body>
</html>
"""
    return doc.encode("utf-8")

"""Forensic SQLite storage with auto-migration, chain-of-custody hashes, analytics, and retention."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

from clip_recorder import delete_clip_artifacts

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "incidents.db"

_EXTRA_COLUMNS: dict[str, str] = {
    "severity": "TEXT NOT NULL DEFAULT 'medium'",
    "confidence_score": "REAL NOT NULL DEFAULT 0.75",
    "stage1_score": "REAL NOT NULL DEFAULT 0.50",
    "visual_evidence_json": "TEXT NOT NULL DEFAULT '[]'",
    "false_alarm_check": "TEXT NOT NULL DEFAULT ''",
    "recommended_action": "TEXT NOT NULL DEFAULT ''",
    "roi_path": "TEXT",
    "filmstrip_path": "TEXT",
    "evidence_hash": "TEXT NOT NULL DEFAULT ''",
    "priority": "INTEGER NOT NULL DEFAULT 2",
    "track_ids_json": "TEXT NOT NULL DEFAULT '[]'",
    "stage2_verdict": "TEXT NOT NULL DEFAULT ''",
    "stage2_type": "TEXT NOT NULL DEFAULT ''",
    "stage3_status": "TEXT NOT NULL DEFAULT 'not_needed'",
    "stage3_reason": "TEXT NOT NULL DEFAULT ''",
    "stage3_summary": "TEXT NOT NULL DEFAULT ''",
    "benign_hypothesis": "TEXT NOT NULL DEFAULT ''",
    "violation_hypothesis": "TEXT NOT NULL DEFAULT ''",
    "incident_timestamp_sec": "REAL NOT NULL DEFAULT 2.5",
    "risk_scores_json": "TEXT NOT NULL DEFAULT '{}'",
    "provider_used": "TEXT NOT NULL DEFAULT ''",
    "reviewer_notes": "TEXT NOT NULL DEFAULT ''",
    "latency_ms": "INTEGER NOT NULL DEFAULT 0",
    "stgnn_summary": "TEXT NOT NULL DEFAULT ''",
    "audio_anomaly": "TEXT NOT NULL DEFAULT 'none'",
    "desk_id": "TEXT NOT NULL DEFAULT ''",
    "cohort_summary": "TEXT NOT NULL DEFAULT ''",
    "room_regime": "TEXT NOT NULL DEFAULT ''",
}

_SELECT_COLS = (
    "id, created_at, camera_name, incident_type, confidence, trigger_reason, summary, "
    "clip_path, thumbnail_path, roi_path, filmstrip_path, evidence_hash, priority, "
    "track_ids_json, severity, confidence_score, stage1_score, visual_evidence_json, "
    "false_alarm_check, recommended_action, stage2_verdict, stage2_type, stage3_status, "
    "stage3_reason, stage3_summary, benign_hypothesis, violation_hypothesis, "
    "incident_timestamp_sec, risk_scores_json, provider_used, reviewer_notes, latency_ms, "
    "stgnn_summary, audio_anomaly, desk_id, cohort_summary, room_regime, review_status"
)


def get_db_path() -> Path:
    env_path = os.getenv("INCIDENTS_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or get_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), timeout=15.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create and safely auto-migrate the incidents table."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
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
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(incidents);").fetchall()
        }
        for col_name, col_def in _EXTRA_COLUMNS.items():
            if col_name not in existing_cols:
                conn.execute(
                    f"ALTER TABLE incidents ADD COLUMN {col_name} {col_def};"
                )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS access_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                actor_user TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                action TEXT NOT NULL,
                target_id TEXT NOT NULL DEFAULT '',
                details TEXT NOT NULL DEFAULT '',
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            );
            """
        )


def log_incident(
    *,
    camera_name: str,
    incident_type: str,
    confidence: str,
    trigger_reason: str,
    summary: str,
    clip_path: str | None = None,
    thumbnail_path: str | None = None,
    roi_path: str | None = None,
    filmstrip_path: str | None = None,
    evidence_hash: str = "",
    priority: int = 2,
    track_ids: list[int] | None = None,
    severity: str = "medium",
    confidence_score: float = 0.75,
    stage1_score: float = 0.50,
    visual_evidence: list[str] | None = None,
    false_alarm_check: str = "",
    recommended_action: str = "",
    stage2_verdict: str = "detected",
    stage2_type: str | None = None,
    stage3_status: str = "not_needed",
    stage3_reason: str = "",
    stage3_summary: str = "",
    benign_hypothesis: str = "",
    violation_hypothesis: str = "",
    incident_timestamp_sec: float = 2.5,
    risk_scores: dict[str, float] | None = None,
    provider_used: str = "",
    latency_ms: int = 0,
    stgnn_summary: str = "",
    audio_anomaly: str = "none",
    desk_id: str = "",
    cohort_summary: str = "",
    room_regime: str = "",
    created_at: str | None = None,
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    timestamp = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO incidents (
                created_at, camera_name, incident_type, confidence, trigger_reason, summary,
                clip_path, thumbnail_path, roi_path, filmstrip_path, evidence_hash, priority,
                track_ids_json, severity, confidence_score, stage1_score, visual_evidence_json,
                false_alarm_check, recommended_action, stage2_verdict, stage2_type,
                stage3_status, stage3_reason, stage3_summary, benign_hypothesis,
                violation_hypothesis, incident_timestamp_sec, risk_scores_json,
                provider_used, latency_ms, stgnn_summary, audio_anomaly, desk_id,
                cohort_summary, room_regime, review_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending');
            """,
            (
                timestamp,
                camera_name,
                incident_type,
                confidence,
                trigger_reason,
                summary,
                clip_path,
                thumbnail_path,
                roi_path,
                filmstrip_path,
                evidence_hash,
                int(priority),
                json.dumps(track_ids or []),
                severity,
                float(confidence_score),
                float(stage1_score),
                json.dumps(visual_evidence or []),
                false_alarm_check,
                recommended_action,
                stage2_verdict,
                stage2_type if stage2_type is not None else incident_type,
                stage3_status,
                stage3_reason,
                stage3_summary,
                benign_hypothesis,
                violation_hypothesis,
                float(incident_timestamp_sec),
                json.dumps(risk_scores or {}),
                provider_used,
                int(latency_ms),
                stgnn_summary,
                audio_anomaly,
                desk_id,
                cohort_summary,
                room_regime,
            ),
        )
        return int(cursor.lastrowid)


def _deserialize_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    for json_col, target, default in (
        ("visual_evidence_json", "visual_evidence", []),
        ("track_ids_json", "track_ids", []),
        ("risk_scores_json", "risk_scores", {}),
    ):
        try:
            item[target] = json.loads(item.get(json_col) or json.dumps(default))
        except Exception:
            item[target] = default
    return item


def get_incidents(
    *,
    incident_type: str | None = None,
    review_status: str | None = None,
    severity: str | None = None,
    camera_name: str | None = None,
    search_query: str | None = None,
    limit: int = 100,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    clauses: list[str] = []
    params: list[Any] = []

    if incident_type and incident_type != "all":
        clauses.append("incident_type = ?")
        params.append(incident_type)
    if review_status and review_status != "all":
        clauses.append("review_status = ?")
        params.append(review_status)
    if severity and severity != "all":
        clauses.append("severity = ?")
        params.append(severity)
    if camera_name and camera_name != "all":
        clauses.append("camera_name = ?")
        params.append(camera_name)
    if search_query and search_query.strip():
        like = f"%{search_query.strip()}%"
        clauses.append(
            "(summary LIKE ? OR trigger_reason LIKE ? OR false_alarm_check LIKE ? OR reviewer_notes LIKE ?)"
        )
        params.extend([like, like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT {_SELECT_COLS} FROM incidents {where_sql} ORDER BY id DESC LIMIT ?;"
    params.append(limit)

    with get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_deserialize_row(row) for row in rows]


def get_cameras(db_path: Path | None = None) -> list[str]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT DISTINCT camera_name FROM incidents ORDER BY camera_name ASC;"
        ).fetchall()
    return [row["camera_name"] for row in rows]


def update_stage3_audit(
    incident_id: int,
    *,
    incident_detected: bool,
    incident_type: str,
    severity: str,
    confidence: str,
    confidence_score: float,
    visual_evidence: list[str],
    false_alarm_check: str,
    recommended_action: str,
    summary: str,
    latency_ms: int,
    benign_hypothesis: str = "",
    violation_hypothesis: str = "",
    incident_timestamp_sec: float = 2.5,
    risk_scores: dict[str, float] | None = None,
    provider_used: str = "",
    db_path: Path | None = None,
) -> bool:
    init_db(db_path)
    stage3_status = "confirmed" if incident_detected else "cleared_false_alarm"
    new_review_status = "pending" if incident_detected else "dismissed"
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE incidents
            SET incident_type = ?,
                severity = ?,
                confidence = ?,
                confidence_score = ?,
                visual_evidence_json = ?,
                false_alarm_check = ?,
                recommended_action = ?,
                stage3_status = ?,
                stage3_summary = ?,
                summary = ?,
                benign_hypothesis = ?,
                violation_hypothesis = ?,
                incident_timestamp_sec = ?,
                risk_scores_json = ?,
                provider_used = CASE WHEN ? != '' THEN ? ELSE provider_used END,
                latency_ms = latency_ms + ?,
                review_status = ?
            WHERE id = ?;
            """,
            (
                incident_type if incident_detected else "none",
                severity,
                confidence,
                float(confidence_score),
                json.dumps(visual_evidence),
                false_alarm_check,
                recommended_action,
                stage3_status,
                summary,
                summary,
                benign_hypothesis,
                violation_hypothesis,
                float(incident_timestamp_sec),
                json.dumps(risk_scores or {}),
                provider_used,
                provider_used,
                int(latency_ms),
                new_review_status,
                incident_id,
            ),
        )
        return cursor.rowcount > 0


def mark_stage3_failed(
    incident_id: int, error_message: str, db_path: Path | None = None
) -> bool:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE incidents SET stage3_status = 'failed', stage3_summary = ? WHERE id = ?;",
            (error_message[:400], incident_id),
        )
        return cursor.rowcount > 0


def update_review_status(
    incident_id: int,
    review_status: str,
    reviewer_notes: str | None = None,
    db_path: Path | None = None,
) -> bool:
    if review_status not in {"pending", "confirmed", "dismissed"}:
        raise ValueError(f"Invalid review_status: {review_status}")
    init_db(db_path)
    with get_connection(db_path) as conn:
        if reviewer_notes is not None:
            cursor = conn.execute(
                "UPDATE incidents SET review_status = ?, reviewer_notes = ? WHERE id = ?;",
                (review_status, reviewer_notes.strip(), incident_id),
            )
        else:
            cursor = conn.execute(
                "UPDATE incidents SET review_status = ? WHERE id = ?;",
                (review_status, incident_id),
            )
        return cursor.rowcount > 0


def delete_incident(
    incident_id: int, delete_files: bool = False, db_path: Path | None = None
) -> bool:
    init_db(db_path)
    with get_connection(db_path) as conn:
        if delete_files:
            row = conn.execute(
                "SELECT clip_path, thumbnail_path, roi_path, filmstrip_path FROM incidents WHERE id = ?;",
                (incident_id,),
            ).fetchone()
            if row:
                delete_clip_artifacts(
                    row["clip_path"],
                    row["thumbnail_path"],
                    row["roi_path"],
                    row["filmstrip_path"],
                )
        cursor = conn.execute("DELETE FROM incidents WHERE id = ?;", (incident_id,))
        return cursor.rowcount > 0


def prune_older_than(days: int, db_path: Path | None = None) -> int:
    """Delete incidents older than `days` along with their saved media files."""
    init_db(db_path)
    cutoff = (datetime.now() - timedelta(days=max(1, days))).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, clip_path, thumbnail_path, roi_path, filmstrip_path FROM incidents WHERE created_at < ?;",
            (cutoff,),
        ).fetchall()
        for row in rows:
            delete_clip_artifacts(
                row["clip_path"],
                row["thumbnail_path"],
                row["roi_path"],
                row["filmstrip_path"],
            )
        cursor = conn.execute("DELETE FROM incidents WHERE created_at < ?;", (cutoff,))
        return int(cursor.rowcount)


def get_stats(db_path: Path | None = None) -> dict[str, Any]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM incidents;").fetchone()[0]
        fights = conn.execute("SELECT COUNT(*) FROM incidents WHERE incident_type = 'fight';").fetchone()[0]
        cheating = conn.execute("SELECT COUNT(*) FROM incidents WHERE incident_type = 'cheating';").fetchone()[0]
        suspicious = conn.execute("SELECT COUNT(*) FROM incidents WHERE incident_type = 'suspicious_activity';").fetchone()[0]
        discipline = conn.execute("SELECT COUNT(*) FROM incidents WHERE incident_type = 'discipline';").fetchone()[0]
        pending = conn.execute("SELECT COUNT(*) FROM incidents WHERE review_status = 'pending';").fetchone()[0]
        confirmed = conn.execute("SELECT COUNT(*) FROM incidents WHERE review_status = 'confirmed';").fetchone()[0]
        dismissed = conn.execute("SELECT COUNT(*) FROM incidents WHERE review_status = 'dismissed';").fetchone()[0]
        stage3_audited = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE stage3_status IN ('confirmed', 'cleared_false_alarm');"
        ).fetchone()[0]
        stage3_overturned = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE stage3_status = 'cleared_false_alarm' AND stage2_verdict = 'detected';"
        ).fetchone()[0]

    reviewed = int(confirmed) + int(dismissed)
    precision_pct = round((int(confirmed) / reviewed) * 100.0, 1) if reviewed > 0 else None
    return {
        "total": int(total),
        "fight": int(fights),
        "cheating": int(cheating),
        "suspicious_activity": int(suspicious),
        "discipline": int(discipline),
        "pending": int(pending),
        "confirmed": int(confirmed),
        "dismissed": int(dismissed),
        "stage3_audited": int(stage3_audited),
        "stage3_overturned": int(stage3_overturned),
        "precision_pct": precision_pct,
    }


def get_analytics(db_path: Path | None = None) -> dict[str, Any]:
    """Compute dashboard distributions and Stage-2/3 latency/accuracy analytics."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        by_type = {
            r["incident_type"]: int(r["cnt"])
            for r in conn.execute(
                "SELECT incident_type, COUNT(*) AS cnt FROM incidents GROUP BY incident_type;"
            ).fetchall()
        }
        by_severity = {
            r["severity"]: int(r["cnt"])
            for r in conn.execute(
                "SELECT severity, COUNT(*) AS cnt FROM incidents GROUP BY severity;"
            ).fetchall()
        }
        by_hour = {
            r["hr"]: int(r["cnt"])
            for r in conn.execute(
                "SELECT SUBSTR(created_at, 12, 2) AS hr, COUNT(*) AS cnt FROM incidents GROUP BY hr ORDER BY hr;"
            ).fetchall()
        }
        latencies = [
            int(r["latency_ms"])
            for r in conn.execute(
                "SELECT latency_ms FROM incidents WHERE latency_ms > 0;"
            ).fetchall()
        ]
        stage3_confirmed = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE stage3_status = 'confirmed';"
        ).fetchone()[0]
        stage3_cleared = conn.execute(
            "SELECT COUNT(*) FROM incidents WHERE stage3_status = 'cleared_false_alarm';"
        ).fetchone()[0]

    avg_latency = round(sum(latencies) / len(latencies)) if latencies else 0
    lat_sorted = sorted(latencies)
    p95_latency = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0
    return {
        "by_type": by_type,
        "by_severity": by_severity,
        "by_hour": by_hour,
        "avg_latency_ms": avg_latency,
        "p95_latency_ms": p95_latency,
        "stage3_confirmed": int(stage3_confirmed),
        "stage3_cleared": int(stage3_cleared),
    }


def log_access_event(
    *,
    actor_user: str,
    actor_role: str,
    action: str,
    target_id: str = "",
    details: str = "",
    db_path: Path | None = None,
) -> str:
    """Append a tamper-evident SHA-256 hash-chained entry to the DPDP access audit log."""
    from security import compute_audit_entry_hash

    init_db(db_path)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        last = conn.execute(
            "SELECT entry_hash FROM access_audit ORDER BY id DESC LIMIT 1;"
        ).fetchone()
        prev_hash = last["entry_hash"] if last else "GENESIS"
        payload = {
            "created_at": ts,
            "actor_user": actor_user,
            "actor_role": actor_role,
            "action": action,
            "target_id": str(target_id),
            "details": details[:300],
        }
        entry_hash = compute_audit_entry_hash(prev_hash, payload)
        conn.execute(
            """
            INSERT INTO access_audit (
                created_at, actor_user, actor_role, action, target_id, details, prev_hash, entry_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                payload["created_at"],
                payload["actor_user"],
                payload["actor_role"],
                payload["action"],
                payload["target_id"],
                payload["details"],
                prev_hash,
                entry_hash,
            ),
        )
        return entry_hash


def get_access_audit(limit: int = 100, db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, created_at, actor_user, actor_role, action, target_id, details, prev_hash, entry_hash "
            "FROM access_audit ORDER BY id DESC LIMIT ?;",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def verify_audit_chain(db_path: Path | None = None) -> tuple[bool, int, str]:
    """Walk the entire access_audit table and verify every SHA-256 chain link."""
    from security import compute_audit_entry_hash

    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, created_at, actor_user, actor_role, action, target_id, details, prev_hash, entry_hash "
            "FROM access_audit ORDER BY id ASC;"
        ).fetchall()

    expected_prev = "GENESIS"
    for row in rows:
        if row["prev_hash"] != expected_prev:
            return False, len(rows), f"Chain break at audit ID #{row['id']} (prev_hash mismatch)"
        payload = {
            "created_at": row["created_at"],
            "actor_user": row["actor_user"],
            "actor_role": row["actor_role"],
            "action": row["action"],
            "target_id": row["target_id"],
            "details": row["details"],
        }
        recomputed = compute_audit_entry_hash(expected_prev, payload)
        if row["entry_hash"] != recomputed:
            return False, len(rows), f"Tampered record detected at audit ID #{row['id']}"
        expected_prev = row["entry_hash"]

    return True, len(rows), "Chain intact"

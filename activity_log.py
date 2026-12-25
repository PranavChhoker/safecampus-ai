"""Thread-safe JSONL activity ring buffer & safe .env updater for SafeCampus AI."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
RUNTIME_DIR = BASE_DIR / "runtime"
ACTIVITY_LOG_PATH = RUNTIME_DIR / "activity_log.jsonl"
ENV_PATH = BASE_DIR / ".env"

_LOG_LOCK = threading.Lock()
_MAX_ENTRIES = 80


def append_activity(
    event: str,
    message: str,
    *,
    level: str = "info",
    camera: str = "",
    details: dict[str, Any] | None = None,
    log_path: Path | None = None,
) -> None:
    """Append a structured real-time event (trigger, cleared, alert, email, error)."""
    target = log_path or ACTIVITY_LOG_PATH
    entry = {
        "ts": datetime.now().strftime("%H:%M:%S"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "level": level,
        "event": event,
        "camera": camera,
        "message": str(message)[:500],
        "details": details or {},
    }
    try:
        with _LOG_LOCK:
            target.parent.mkdir(parents=True, exist_ok=True)
            lines: list[str] = []
            if target.exists():
                lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
            lines.append(json.dumps(entry, ensure_ascii=False))
            if len(lines) > _MAX_ENTRIES:
                lines = lines[-_MAX_ENTRIES:]
            tmp = target.with_suffix(".tmp.jsonl")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(tmp, target)
    except Exception:
        pass


def read_activity(limit: int = 25, log_path: Path | None = None) -> list[dict[str, Any]]:
    """Return newest-first activity events for live dashboard visibility."""
    target = log_path or ACTIVITY_LOG_PATH
    if not target.exists():
        return []
    try:
        lines = target.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for raw in reversed(lines):
        if not raw.strip():
            continue
        try:
            out.append(json.loads(raw))
        except Exception:
            continue
        if len(out) >= limit:
            break
    return out


def clear_activity(log_path: Path | None = None) -> None:
    target = log_path or ACTIVITY_LOG_PATH
    try:
        with _LOG_LOCK:
            target.unlink(missing_ok=True)
    except Exception:
        pass


def update_env_vars(updates: dict[str, str], env_path: Path | None = None) -> None:
    """Safely update or append keys in .env without disturbing unrelated secrets/comments."""
    target = env_path or ENV_PATH
    lines: list[str] = []
    if target.exists():
        lines = target.read_text(encoding="utf-8").splitlines()

    remaining = dict(updates)
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in remaining:
            val = str(remaining.pop(key)).replace("\r", "").replace("\n", "")
            new_lines.append(f"{key}={val}")
        else:
            new_lines.append(line)

    if remaining:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        new_lines.append("# Email & Dashboard Settings")
        for key, val in remaining.items():
            clean_val = str(val).replace("\r", "").replace("\n", "")
            new_lines.append(f"{key}={clean_val}")

    tmp = target.with_suffix(".env.tmp")
    tmp.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    os.replace(tmp, target)

    # Apply immediately in current process
    for key, val in updates.items():
        os.environ[key] = str(val).replace("\r", "").replace("\n", "")

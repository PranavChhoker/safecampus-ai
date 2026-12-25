"""Live-reloadable Detection Calibration Profile for Cheating Prevention & Fight Detection.

Persists ON/OFF switches, presets (strict / balanced / relaxed), and fine-grained sensitivity
thresholds in `runtime/calibration_profile.json`. Both the Streamlit dashboard and the running
`monitor.py` loop share this file so calibration changes apply live without restarting the camera.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PROFILE_PATH = BASE_DIR / "runtime" / "calibration_profile.json"


@dataclass
class CalibrationProfile:
    """Independent ON/OFF and sensitivity settings for Cheating Prevention & Fight Detection."""

    # --- Cheating Prevention ---
    cheating_enabled: bool = True
    cheating_preset: str = "balanced"
    detect_phones: bool = True
    detect_books_laptops: bool = True
    detect_hand_gestures: bool = True
    detect_peeping_hiding: bool = True
    peeping_hold_seconds: float = 2.8
    looking_down_hold_seconds: float = 2.5
    hand_gesture_hold_seconds: float = 0.85
    phone_conf: float = 0.34
    book_conf: float = 0.52
    laptop_conf: float = 0.60
    exam_sweep_seconds: float = 60.0

    # --- Fight Detection ---
    fight_enabled: bool = True
    fight_preset: str = "balanced"
    detect_crowd_circle: bool = True
    fight_score_threshold: float = 0.54
    fight_sustain_seconds: float = 0.45
    fight_motion_threshold: float = 6.0
    wrist_speed_threshold: float = 0.85
    stgnn_fight_threshold: float = 0.72

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationProfile":
        valid = set(cls.__dataclass_fields__.keys())
        clean = {k: v for k, v in data.items() if k in valid}
        return cls(**clean)


CHEATING_PRESETS: dict[str, dict[str, Any]] = {
    "strict": {
        "peeping_hold_seconds": 1.6,
        "looking_down_hold_seconds": 1.5,
        "hand_gesture_hold_seconds": 0.55,
        "phone_conf": 0.28,
        "book_conf": 0.45,
        "laptop_conf": 0.52,
        "exam_sweep_seconds": 30.0,
    },
    "balanced": {
        "peeping_hold_seconds": 2.8,
        "looking_down_hold_seconds": 2.5,
        "hand_gesture_hold_seconds": 0.85,
        "phone_conf": 0.34,
        "book_conf": 0.52,
        "laptop_conf": 0.60,
        "exam_sweep_seconds": 60.0,
    },
    "relaxed": {
        "peeping_hold_seconds": 4.2,
        "looking_down_hold_seconds": 3.8,
        "hand_gesture_hold_seconds": 1.30,
        "phone_conf": 0.42,
        "book_conf": 0.62,
        "laptop_conf": 0.70,
        "exam_sweep_seconds": 120.0,
    },
}

FIGHT_PRESETS: dict[str, dict[str, Any]] = {
    "strict": {
        "fight_score_threshold": 0.42,
        "fight_sustain_seconds": 0.25,
        "fight_motion_threshold": 4.0,
        "wrist_speed_threshold": 0.62,
        "stgnn_fight_threshold": 0.60,
    },
    "balanced": {
        "fight_score_threshold": 0.54,
        "fight_sustain_seconds": 0.45,
        "fight_motion_threshold": 6.0,
        "wrist_speed_threshold": 0.85,
        "stgnn_fight_threshold": 0.72,
    },
    "relaxed": {
        "fight_score_threshold": 0.68,
        "fight_sustain_seconds": 0.75,
        "fight_motion_threshold": 9.0,
        "wrist_speed_threshold": 1.10,
        "stgnn_fight_threshold": 0.84,
    },
}


def load_profile(path: Path | None = None) -> CalibrationProfile:
    target = path or DEFAULT_PROFILE_PATH
    if not target.exists():
        return CalibrationProfile()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return CalibrationProfile.from_dict(raw)
    except Exception:
        return CalibrationProfile()


def save_profile(profile: CalibrationProfile, path: Path | None = None) -> Path:
    target = path or DEFAULT_PROFILE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")
    os.replace(tmp, target)
    return target


def profile_mtime(path: Path | None = None) -> float:
    target = path or DEFAULT_PROFILE_PATH
    try:
        return target.stat().st_mtime if target.exists() else 0.0
    except Exception:
        return 0.0

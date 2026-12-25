"""Active Learning Feedback Loop: saves anonymized skeleton/kinematic features (no faces/video)
for every alert and updates ground-truth labels on teacher Confirm/Dismiss for ST-GNN retraining.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FEEDBACK_DIR = BASE_DIR / "feedback_dataset"

# Canonical 4-class ST-GNN label mapping
CLASS_TO_IDX: dict[str, int] = {
    "fight": 0,
    "cheating": 1,
    "note_pass": 1,
    "suspicious_activity": 2,
    "peeping": 2,
    "normal": 3,
    "none": 3,
    "discipline": 3,
    "medical_distress": 0,
}
IDX_TO_CLASS: tuple[str, ...] = ("fight", "note_pass", "peeping", "normal")


def _index_path(feedback_dir: Path) -> Path:
    return feedback_dir / "index.json"


def _load_index(feedback_dir: Path) -> dict[str, dict[str, Any]]:
    p = _index_path(feedback_dir)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_index(feedback_dir: Path, data: dict[str, dict[str, Any]]) -> None:
    feedback_dir.mkdir(parents=True, exist_ok=True)
    _index_path(feedback_dir).write_text(json.dumps(data, indent=2), encoding="utf-8")


def record_feedback_sample(
    incident_id: int,
    *,
    feature_vec: np.ndarray | list[float],
    predicted_label: str,
    camera_name: str = "",
    skeleton_tensor: np.ndarray | None = None,
    feedback_dir: Path | None = None,
) -> Path:
    """Persist anonymized ST-GNN feature vector (+ optional skeleton coords) for active learning."""
    fdir = feedback_dir or DEFAULT_FEEDBACK_DIR
    fdir.mkdir(parents=True, exist_ok=True)

    feat = np.asarray(feature_vec, dtype=np.float32).reshape(-1)
    if feat.size != 6:
        padded = np.zeros((6,), dtype=np.float32)
        padded[: min(6, feat.size)] = feat[:6]
        feat = padded

    sample_path = fdir / f"sample_{incident_id}.npz"
    if skeleton_tensor is not None:
        np.savez_compressed(
            str(sample_path),
            feature_vec=feat,
            skeleton=np.asarray(skeleton_tensor, dtype=np.float32),
        )
    else:
        np.savez_compressed(str(sample_path), feature_vec=feat)

    idx = _load_index(fdir)
    idx[str(incident_id)] = {
        "incident_id": int(incident_id),
        "file": sample_path.name,
        "camera_name": camera_name,
        "predicted_label": predicted_label,
        "human_label": None,
        "status": "unlabeled",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    _save_index(fdir, idx)
    return sample_path


def label_feedback_sample(
    incident_id: int,
    *,
    review_action: str,
    incident_type: str,
    feedback_dir: Path | None = None,
) -> bool:
    """Update a sample's ground-truth label when a teacher clicks Confirm or Dismiss."""
    fdir = feedback_dir or DEFAULT_FEEDBACK_DIR
    idx = _load_index(fdir)
    key = str(incident_id)
    if key not in idx:
        return False

    if review_action == "confirmed":
        raw_label = incident_type.lower()
        class_idx = CLASS_TO_IDX.get(raw_label, 3)
        idx[key]["human_label"] = IDX_TO_CLASS[class_idx]
        idx[key]["class_idx"] = int(class_idx)
        idx[key]["status"] = "confirmed"
    elif review_action == "dismissed":
        # Hard-negative mining: dismissed false alarm becomes a 'normal' example
        idx[key]["human_label"] = "normal"
        idx[key]["class_idx"] = 3
        idx[key]["status"] = "dismissed_hard_negative"
    else:
        return False

    idx[key]["labeled_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _save_index(fdir, idx)
    return True


def load_labeled_dataset(
    feedback_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return (X [M, 6], y [M], incident_ids) of all teacher-labeled feedback samples."""
    fdir = feedback_dir or DEFAULT_FEEDBACK_DIR
    idx = _load_index(fdir)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    ids: list[int] = []
    for entry in idx.values():
        if entry.get("class_idx") is None:
            continue
        p = fdir / entry["file"]
        if not p.exists():
            continue
        data = np.load(str(p))
        xs.append(data["feature_vec"].astype(np.float32))
        ys.append(int(entry["class_idx"]))
        ids.append(int(entry["incident_id"]))
    if not xs:
        return np.zeros((0, 6), dtype=np.float32), np.zeros((0,), dtype=np.int64), []
    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64), ids


def get_feedback_stats(feedback_dir: Path | None = None) -> dict[str, Any]:
    """Summarize feedback dataset readiness for active-learning ST-GNN retraining."""
    fdir = feedback_dir or DEFAULT_FEEDBACK_DIR
    idx = _load_index(fdir)
    counts = {lbl: 0 for lbl in IDX_TO_CLASS}
    unlabeled = 0
    hard_neg = 0
    for entry in idx.values():
        lbl = entry.get("human_label")
        if lbl in counts:
            counts[lbl] += 1
        else:
            unlabeled += 1
        if entry.get("status") == "dismissed_hard_negative":
            hard_neg += 1
    labeled_total = sum(counts.values())
    return {
        "total_samples": len(idx),
        "labeled_samples": labeled_total,
        "unlabeled_samples": unlabeled,
        "hard_negatives": hard_neg,
        "per_class": counts,
    }

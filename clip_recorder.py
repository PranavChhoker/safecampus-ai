"""Timestamp-driven 5-second rolling ring buffer producing MP4, ROI, 3x2 filmstrip, and SHA-256 digest."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CLIPS_DIR = BASE_DIR / "saved_clips"
_CACHED_FOURCC: str | None = None
_CODEC_LOCK = threading.Lock()


def _has_openh264_dll() -> bool:
    import os
    import shutil

    if os.name != "nt":
        return True
    if Path("openh264-1.8.0-win64.dll").exists():
        return True
    return shutil.which("openh264-1.8.0-win64.dll") is not None


def _open_video_writer(
    output_stem: Path, fps: float, frame_size: tuple[int, int]
) -> tuple[cv2.VideoWriter, Path]:
    """Open an MP4 VideoWriter, caching the first working codec (avc1 when DLL present -> mp4v)."""
    global _CACHED_FOURCC
    out_path = output_stem.with_suffix(".mp4")

    with _CODEC_LOCK:
        if _CACHED_FOURCC:
            candidates = [_CACHED_FOURCC]
        elif _has_openh264_dll():
            candidates = ["avc1", "mp4v"]
        else:
            candidates = ["mp4v"]
        for fourcc_str in candidates:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, frame_size)
            if writer.isOpened():
                _CACHED_FOURCC = fourcc_str
                return writer, out_path
            writer.release()

    raise RuntimeError("Could not initialize OpenCV VideoWriter with avc1 or mp4v.")


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 chain-of-custody digest for an evidence file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_contact_sheet(
    timed_frames: list[tuple[float, np.ndarray]],
    cols: int = 3,
    rows: int = 2,
    tile_width: int = 420,
) -> np.ndarray | None:
    """Build a timestamped 3x2 contact sheet across the clip for visual auditing."""
    if not timed_frames:
        return None
    n_tiles = cols * rows
    idxs = np.linspace(0, len(timed_frames) - 1, num=min(n_tiles, len(timed_frames)), dtype=int)
    t0 = timed_frames[0][0]

    tiles: list[np.ndarray] = []
    target_h = 0
    for idx in idxs:
        ts, frame = timed_frames[int(idx)]
        h, w = frame.shape[:2]
        if target_h == 0:
            target_h = max(120, int(round(tile_width * (h / max(1, w)))))
        tile = cv2.resize(frame, (tile_width, target_h))
        cv2.rectangle(tile, (0, 0), (112, 26), (15, 23, 42), -1)
        cv2.putText(
            tile,
            f"t={ts - t0:.2f}s",
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (56, 189, 248),
            2,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    while len(tiles) < n_tiles:
        tiles.append(np.zeros((target_h, tile_width, 3), dtype=np.uint8))

    grid_rows = [
        np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)
    ]
    return np.vstack(grid_rows)


def build_replay_gif_bytes(
    mp4_bytes: bytes, max_frames: int = 18, max_width: int = 440, duration_ms: int = 220
) -> bytes | None:
    """Build a universally playable animated GIF preview from raw MP4 bytes (no ffmpeg/H264 DLL needed)."""
    import io
    import tempfile
    from PIL import Image

    tf = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = Path(tf.name)
    try:
        tf.write(mp4_bytes)
        tf.close()
        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            return None
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        pil_frames: list[Image.Image] = []
        if total > 0:
            idxs = np.linspace(0, max(0, total - 1), num=min(max_frames, total), dtype=int)
            for idx in idxs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, f = cap.read()
                if not ok:
                    continue
                h, w = f.shape[:2]
                if w > max_width:
                    f = cv2.resize(f, (max_width, int(round(h * (max_width / w)))))
                pil_frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
        else:
            step = 0
            while len(pil_frames) < max_frames:
                ok, f = cap.read()
                if not ok:
                    break
                if step % 3 == 0:
                    h, w = f.shape[:2]
                    if w > max_width:
                        f = cv2.resize(f, (max_width, int(round(h * (max_width / w)))))
                    pil_frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)))
                step += 1
        cap.release()
        if not pil_frames:
            return None
        buf = io.BytesIO()
        pil_frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
            optimize=True,
        )
        return buf.getvalue()
    finally:
        tmp_path.unlink(missing_ok=True)


def delete_clip_artifacts(
    *paths: str | None,
) -> None:
    """Safely remove saved clip/thumbnail/ROI/filmstrip files from disk."""
    for p in paths:
        if not p:
            continue
        try:
            Path(p).unlink(missing_ok=True)
        except Exception:
            pass


@dataclass
class ClipArtifacts:
    """All forensic media files written for a single saved incident window."""

    clip_path: str
    thumbnail_path: str
    roi_path: str | None
    filmstrip_path: str | None
    evidence_hash: str
    actual_fps: float
    duration_seconds: float


@dataclass
class PendingClipSession:
    """Collects post-trigger frames by real elapsed time and waits for Stage-2 verdict."""

    clip_id: str
    pre_timed_frames: list[tuple[float, np.ndarray]]
    trigger_ts: float
    post_seconds: float
    fallback_fps: float
    trigger_frame: np.ndarray
    roi_frame: np.ndarray | None = None
    post_timed_frames: list[tuple[float, np.ndarray]] = field(default_factory=list)
    vlm_ready: threading.Event = field(default_factory=threading.Event)
    should_save: bool = False
    incident_type: str = "incident"
    on_saved: Callable[[ClipArtifacts], None] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _finalized: bool = False

    def add_post_frame(self, ts: float, frame: np.ndarray, *, copy: bool = True) -> bool:
        with self._lock:
            if ts - self.trigger_ts <= self.post_seconds:
                self.post_timed_frames.append((ts, frame.copy() if copy else frame))
                return False
            return True

    def set_vlm_decision(
        self,
        should_save: bool,
        incident_type: str = "incident",
        on_saved: Callable[[ClipArtifacts], None] | None = None,
    ) -> None:
        with self._lock:
            self.should_save = should_save
            self.incident_type = incident_type
            self.on_saved = on_saved
        self.vlm_ready.set()

    def is_ready_to_finalize(self, now_ts: float | None = None) -> bool:
        with self._lock:
            elapsed = (
                (now_ts - self.trigger_ts)
                if now_ts is not None
                else (
                    (self.post_timed_frames[-1][0] - self.trigger_ts)
                    if self.post_timed_frames
                    else 0.0
                )
            )
            return (
                not self._finalized
                and elapsed >= self.post_seconds - 1e-6
                and self.vlm_ready.is_set()
            )

    def mark_finalized(self) -> bool:
        with self._lock:
            if self._finalized:
                return False
            self._finalized = True
            return True


class RollingClipRecorder:
    """Timestamp-accurate rolling ring buffer producing real-time 5-second forensic clips."""

    def __init__(
        self,
        clips_dir: Path | None = None,
        fps: float = 20.0,
        pre_seconds: float = 2.5,
        post_seconds: float = 2.5,
        max_buffer_frames: int = 240,
        encrypt_clips: bool = False,
    ) -> None:
        self.clips_dir = clips_dir or DEFAULT_CLIPS_DIR
        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.fps = max(5.0, float(fps))
        self.pre_seconds = max(0.2, float(pre_seconds))
        self.post_seconds = max(0.2, float(post_seconds))
        self.encrypt_clips = bool(encrypt_clips)

        self._ring_buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=max_buffer_frames)
        self._sessions: list[PendingClipSession] = []
        self._write_threads: list[threading.Thread] = []
        self._lock = threading.Lock()

    def push_frame(self, frame: np.ndarray, ts: float | None = None) -> None:
        """Push a frame with monotonic timestamp into the buffer and active sessions."""
        stamp = ts if ts is not None else time.monotonic()
        frame_copy = frame.copy()
        ready_sessions: list[PendingClipSession] = []

        with self._lock:
            self._ring_buffer.append((stamp, frame_copy))
            cutoff = stamp - self.pre_seconds
            while len(self._ring_buffer) > 1 and self._ring_buffer[0][0] < cutoff:
                self._ring_buffer.popleft()

            for session in self._sessions:
                session.add_post_frame(stamp, frame_copy, copy=False)
                if session.is_ready_to_finalize(now_ts=stamp):
                    ready_sessions.append(session)

        for session in ready_sessions:
            self._dispatch_finalize(session)

    def start_session(
        self,
        trigger_frame: np.ndarray,
        roi_frame: np.ndarray | None = None,
        trigger_ts: float | None = None,
    ) -> PendingClipSession:
        """Snapshot the pre-trigger window and begin collecting post-trigger frames."""
        stamp = trigger_ts if trigger_ts is not None else time.monotonic()
        clip_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        with self._lock:
            pre_snapshot = list(self._ring_buffer)
            session = PendingClipSession(
                clip_id=clip_id,
                pre_timed_frames=pre_snapshot,
                trigger_ts=stamp,
                post_seconds=self.post_seconds,
                fallback_fps=self.fps,
                trigger_frame=trigger_frame.copy(),
                roi_frame=roi_frame.copy() if roi_frame is not None else None,
            )
            self._sessions.append(session)
        return session

    def complete_vlm_for_session(
        self,
        session: PendingClipSession,
        should_save: bool,
        incident_type: str = "incident",
        on_saved: Callable[[ClipArtifacts], None] | None = None,
    ) -> None:
        session.set_vlm_decision(
            should_save=should_save,
            incident_type=incident_type,
            on_saved=on_saved,
        )
        if session.is_ready_to_finalize():
            self._dispatch_finalize(session)

    def flush_pending(self, timeout: float = 8.0) -> None:
        with self._lock:
            remaining = list(self._sessions)
        for session in remaining:
            if session.vlm_ready.is_set() and session.mark_finalized():
                self._write_or_discard(session)

        with self._lock:
            threads = [t for t in self._write_threads if t.is_alive()]
        for thread in threads:
            thread.join(timeout=timeout)

    def _dispatch_finalize(self, session: PendingClipSession) -> None:
        if not session.mark_finalized():
            return
        thread = threading.Thread(
            target=self._write_or_discard,
            args=(session,),
            daemon=True,
        )
        with self._lock:
            self._write_threads = [t for t in self._write_threads if t.is_alive()]
            self._write_threads.append(thread)
        thread.start()

    def _write_or_discard(self, session: PendingClipSession) -> None:
        try:
            if not session.should_save:
                return

            all_timed = session.pre_timed_frames + session.post_timed_frames
            if not all_timed:
                return

            span = max(0.0, all_timed[-1][0] - all_timed[0][0])
            if len(all_timed) >= 2 and span >= 0.2:
                actual_fps = float(np.clip(len(all_timed) / span, 2.0, 60.0))
                duration_s = span
            else:
                actual_fps = session.fallback_fps
                duration_s = len(all_timed) / max(1.0, actual_fps)

            height, width = all_timed[0][1].shape[:2]
            safe_type = "".join(
                c for c in session.incident_type if c.isalnum() or c == "_"
            ) or "incident"
            stem = self.clips_dir / f"{safe_type}_{session.clip_id}"

            writer, clip_path = _open_video_writer(stem, actual_fps, (width, height))
            try:
                for _, frame in all_timed:
                    if frame.shape[1] != width or frame.shape[0] != height:
                        frame = cv2.resize(frame, (width, height))
                    writer.write(frame)
            finally:
                writer.release()

            thumb_path = stem.with_suffix(".jpg")
            cv2.imwrite(str(thumb_path), session.trigger_frame)

            roi_path_str: str | None = None
            if session.roi_frame is not None:
                roi_path = stem.with_name(f"{stem.name}_roi").with_suffix(".jpg")
                if cv2.imwrite(str(roi_path), session.roi_frame):
                    roi_path_str = str(roi_path)

            filmstrip_path_str: str | None = None
            sheet = build_contact_sheet(all_timed, cols=3, rows=2)
            if sheet is not None:
                film_path = stem.with_name(f"{stem.name}_filmstrip").with_suffix(".jpg")
                if cv2.imwrite(str(film_path), sheet):
                    filmstrip_path_str = str(film_path)

            evidence_hash = compute_sha256(clip_path)
            if self.encrypt_clips:
                from security import encrypt_clip_file

                clip_path = encrypt_clip_file(clip_path)

            if session.on_saved:
                session.on_saved(
                    ClipArtifacts(
                        clip_path=str(clip_path),
                        thumbnail_path=str(thumb_path),
                        roi_path=roi_path_str,
                        filmstrip_path=filmstrip_path_str,
                        evidence_hash=evidence_hash,
                        actual_fps=round(actual_fps, 2),
                        duration_seconds=round(duration_s, 2),
                    )
                )
        finally:
            with self._lock:
                if session in self._sessions:
                    self._sessions.remove(session)

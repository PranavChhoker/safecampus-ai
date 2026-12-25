"""Threaded camera ingestion with zero-lag latest-frame buffering and RTSP auto-reconnect."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


class CameraStream:
    """Dedicated background reader that always serves the freshest frame."""

    def __init__(
        self,
        source: int | str,
        *,
        loop_video: bool = False,
        max_reconnect_delay: float = 8.0,
    ) -> None:
        self.source = source
        self.is_live = isinstance(source, int) or (
            isinstance(source, str)
            and source.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))
        )
        self.is_file = isinstance(source, str) and not self.is_live and Path(source).exists()
        self.loop_video = loop_video
        self.max_reconnect_delay = max_reconnect_delay

        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._frame_ready = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._latest_seq: int = 0
        self._last_read_seq: int = 0
        self._eof = False
        self._stopped = False
        self._reconnects = 0
        self._dropped_frames = 0
        self._source_fps = 20.0
        self._thread: threading.Thread | None = None

    @property
    def source_fps(self) -> float:
        return self._source_fps

    @property
    def reconnect_count(self) -> int:
        return self._reconnects

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def open(self) -> "CameraStream":
        """Open the capture device/stream and start the background reader thread."""
        self._cap = self._open_capture()
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        self._source_fps = fps if 5.0 <= fps <= 60.0 else 20.0

        self._stopped = False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return self

    def _open_capture(self) -> cv2.VideoCapture:
        # On Windows, DirectShow opens webcams much faster with lower driver latency than MSMF
        if os.name == "nt" and isinstance(self.source, int):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
            if cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                return cap
            cap.release()
        cap = cv2.VideoCapture(self.source)
        # Keep internal driver buffer minimal for lowest live RTSP/webcam latency
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _reader_loop(self) -> None:
        backoff = 0.5
        file_interval = 1.0 / max(5.0, self._source_fps)
        next_file_ts = time.monotonic()

        while not self._stopped:
            if self._cap is None or not self._cap.isOpened():
                if not self.is_live:
                    self._eof = True
                    self._frame_ready.set()
                    break
                time.sleep(backoff)
                backoff = min(self.max_reconnect_delay, backoff * 1.8)
                self._reconnects += 1
                try:
                    if self._cap is not None:
                        self._cap.release()
                    self._cap = self._open_capture()
                except Exception:
                    continue
                continue

            ret, frame = self._cap.read()
            if not ret or frame is None:
                if self.is_file and self.loop_video:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                if self.is_live:
                    try:
                        self._cap.release()
                    except Exception:
                        pass
                    self._cap = None
                    continue
                self._eof = True
                self._frame_ready.set()
                break

            backoff = 0.5
            now = time.monotonic()

            if self.is_file:
                sleep_for = next_file_ts - now
                if sleep_for > 0:
                    time.sleep(min(sleep_for, 0.2))
                    now = time.monotonic()
                next_file_ts = now + file_interval

            with self._lock:
                if self._latest_seq > self._last_read_seq and self.is_live:
                    self._dropped_frames += 1
                self._latest_frame = frame
                self._latest_ts = now
                self._latest_seq += 1
            self._frame_ready.set()

    def read(self, timeout: float = 2.0) -> Tuple[bool, np.ndarray | None, float]:
        """Return (ok, frame_copy, monotonic_timestamp) for the newest unseen frame."""
        deadline = time.monotonic() + timeout
        while not self._stopped:
            with self._lock:
                if self._latest_seq > self._last_read_seq and self._latest_frame is not None:
                    self._last_read_seq = self._latest_seq
                    return True, self._latest_frame.copy(), self._latest_ts
                if self._eof:
                    return False, None, time.monotonic()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False, None, time.monotonic()
            self._frame_ready.wait(timeout=min(remaining, 0.1))
            self._frame_ready.clear()
        return False, None, time.monotonic()

    def release(self) -> None:
        """Stop the reader thread and release the underlying VideoCapture."""
        self._stopped = True
        self._frame_ready.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

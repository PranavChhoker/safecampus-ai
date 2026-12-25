"""Multi-camera supervisor orchestrating one monitor.py worker per entry in cameras.json."""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent


def load_camera_configs(config_path: Path) -> list[dict[str, Any]]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("cameras config must be a non-empty JSON array of camera objects.")
    return data


def _build_cmd(cam: dict[str, Any]) -> list[str]:
    cmd = [
        sys.executable,
        str(BASE_DIR / "monitor.py"),
        "--source",
        str(cam["source"]),
        "--camera-name",
        str(cam["name"]),
        "--headless",
    ]
    if cam.get("exam_mode", True):
        cmd.append("--exam-mode")
    else:
        cmd.append("--no-exam-mode")
    if cam.get("pose", True):
        cmd.append("--pose")
    else:
        cmd.append("--no-pose")
    if cam.get("flip") is True:
        cmd.append("--flip")
    elif cam.get("flip") is False:
        cmd.append("--no-flip")
    if cam.get("restricted_zone"):
        cmd.extend(["--restricted-zone", str(cam["restricted_zone"])])
    if cam.get("blur_faces"):
        cmd.append("--blur-faces")
    if cam.get("low_light"):
        cmd.append("--low-light")
    if cam.get("provider"):
        cmd.extend(["--provider", str(cam["provider"])])
    if cam.get("model"):
        cmd.extend(["--model", str(cam["model"])])
    return cmd


def supervise(config_path: Path) -> None:
    cameras = load_camera_configs(config_path)
    procs: dict[str, subprocess.Popen[Any]] = {}
    stopping = False

    def _stop_handler(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, _stop_handler)
    signal.signal(signal.SIGTERM, _stop_handler)

    try:
        for cam in cameras:
            name = str(cam["name"])
            procs[name] = subprocess.Popen(_build_cmd(cam), cwd=str(BASE_DIR))
            print(f"[MultiCam] Started {name} (PID {procs[name].pid})")

        while not stopping:
            time.sleep(3.0)
            for cam in cameras:
                name = str(cam["name"])
                proc = procs[name]
                if proc.poll() is not None and not stopping:
                    print(f"[MultiCam] {name} exited ({proc.returncode}); restarting...")
                    procs[name] = subprocess.Popen(_build_cmd(cam), cwd=str(BASE_DIR))
    finally:
        print("[MultiCam] Shutting down all camera workers...")
        for name, proc in procs.items():
            if proc.poll() is None:
                proc.terminate()
        time.sleep(1.5)
        for name, proc in procs.items():
            if proc.poll() is None:
                proc.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SafeCampus AI Multi-Camera Supervisor")
    parser.add_argument("--config", default="cameras.example.json")
    args = parser.parse_args()
    supervise(Path(args.config))

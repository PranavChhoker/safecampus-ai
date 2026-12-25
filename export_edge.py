"""Edge Optimization utility: exports YOLO models to ONNX or OpenVINO for faster CPU inference."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def export_model(model_path: str, fmt: str = "onnx", imgsz: int = 640) -> dict[str, Any]:
    """Export an Ultralytics `.pt` model to `onnx` or `openvino`."""
    from ultralytics import YOLO

    src = Path(model_path)
    if not src.exists():
        raise FileNotFoundError(f"Model weights not found: {src}")

    model = YOLO(str(src))
    exported = model.export(format=fmt, imgsz=imgsz, dynamic=False, simplify=True)
    out_path = Path(str(exported))
    size_mb = (
        round(out_path.stat().st_size / (1024 * 1024), 2)
        if out_path.is_file()
        else round(
            sum(f.stat().st_size for f in out_path.rglob("*") if f.is_file()) / (1024 * 1024), 2
        )
        if out_path.exists()
        else 0.0
    )
    return {
        "source": str(src),
        "format": fmt,
        "exported_path": str(out_path),
        "size_mb": size_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO weights to ONNX / OpenVINO")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--format", choices=["onnx", "openvino"], default="onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    print(export_model(args.model, fmt=args.format, imgsz=args.imgsz))


if __name__ == "__main__":
    main()

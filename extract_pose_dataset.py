"""Real-Video Dataset Feature Extractor for SafeCampus AI ST-GNN.

Converts a labeled directory of real CCTV clips (e.g., RWF-2000, Hockey Fight, or your school's
own recorded clips) into a compact `.npz` archive (`X [N, 6]`, `y [N]`) ready for:
  python train_stgnn.py --dataset data/real_stgnn.npz
  python benchmark.py --dataset data/real_stgnn.npz

Expected folder layout:
  data_dir/
    fight/      *.mp4 / *.avi / *.mov
    note_pass/  *.mp4 / *.avi / *.mov
    peeping/    *.mp4 / *.avi / *.mov
    normal/     *.mp4 / *.avi / *.mov
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from detectors import CLS_PERSON, DetectionConfig, Stage1Analyzer, extract_yolo_detections
from st_gnn import MultiPersonSTGNN

CLASS_TO_IDX = {"fight": 0, "note_pass": 1, "peeping": 2, "normal": 3}


def extract_dataset(
    data_dir: Path,
    out_path: Path,
    *,
    pose_model_path: str = "yolo26n-pose.pt",
    frame_stride: int = 3,
    max_frames_per_video: int = 180,
) -> dict[str, int]:
    import cv2
    from ultralytics import YOLO

    pose_model = YOLO(pose_model_path)
    xs: list[list[float]] = []
    ys: list[int] = []
    counts: dict[str, int] = {k: 0 for k in CLASS_TO_IDX}

    for cls_name, cls_idx in CLASS_TO_IDX.items():
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            continue
        videos = sorted(p for p in cls_dir.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov"})
        for vp in videos:
            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
            az = Stage1Analyzer(DetectionConfig(exam_mode=True))
            gnn = MultiPersonSTGNN(temporal_window=10)
            f_idx = 0
            while cap.isOpened() and f_idx < max_frames_per_video:
                ok, frame = cap.read()
                if not ok:
                    break
                if f_idx % frame_stride == 0:
                    pr = pose_model(frame, conf=0.35, imgsz=416, verbose=False)[0]
                    boxes, kps = extract_yolo_detections(None, pr)
                    # Extract person boxes directly from pose model
                    if getattr(pr, "boxes", None) is not None:
                        for b in pr.boxes:
                            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                            boxes.append((CLS_PERSON, (x1, y1, x2, y2)))
                    az.evaluate(
                        object_boxes=boxes,
                        pose_keypoints=kps,
                        frame_width=frame.shape[1],
                        frame_height=frame.shape[0],
                        motion_score=0.0,
                        now=f_idx / max(1.0, fps),
                    )
                    gout = gnn.update(
                        az.tracker.active_tracks,
                        frame_width=frame.shape[1],
                        frame_height=frame.shape[0],
                        now=f_idx / max(1.0, fps),
                    )
                    if gout.window_fill >= 5 and gout.node_count > 0:
                        xs.append(gout.feature_vec)
                        ys.append(cls_idx)
                        counts[cls_name] += 1
                f_idx += 1
            cap.release()

    if not xs:
        raise RuntimeError(f"No usable pose sequences extracted from {data_dir}.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        X=np.asarray(xs, dtype=np.float32),
        y=np.asarray(ys, dtype=np.int64),
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract real ST-GNN pose features from labeled videos")
    parser.add_argument("--data-dir", required=True, help="Folder containing fight/, note_pass/, peeping/, normal/")
    parser.add_argument("--out", default="data/real_stgnn.npz")
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    counts = extract_dataset(Path(args.data_dir), Path(args.out), frame_stride=args.stride)
    print(f"Saved {args.out} — samples per class: {counts}")


if __name__ == "__main__":
    main()

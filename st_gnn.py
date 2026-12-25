"""Multi-Person Spatio-Temporal Graph Neural Network (ST-GNN) for crowded classroom/corridor interaction analysis.

Unlike flat single-person LSTMs, this models ALL visible students as a unified 3D-like dynamic graph:
  - Nodes: 17 COCO keypoints per tracked person -> [x_rel, y_rel, conf, vx, vy] (5 features)
  - Intra-person edges: anatomical COCO bone topology
  - Inter-person edges: dynamic student-to-student proximity links between wrists, elbows,
    shoulders, and noses across nearby tracked people

Runs a real normalized Graph Convolution + Temporal Convolution forward pass in pure NumPy
(zero heavy PyTorch dependency required for edge deployment). Default weights are explicitly
structured physics-prior weights (not dataset-trained) and can be replaced with trained `.npz`
weights via `load_weights(...)`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from detectors import TrackedPerson

# Standard COCO-17 anatomical skeleton bones (0..16)
COCO_BONES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),          # head
    (5, 6),                                   # shoulders
    (5, 7), (7, 9),                           # left arm
    (6, 8), (8, 10),                          # right arm
    (5, 11), (6, 12), (11, 12),               # torso
    (11, 13), (13, 15),                       # left leg
    (12, 14), (14, 16),                       # right leg
)

KP_NAMES: tuple[str, ...] = (
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
)

# High-value keypoints for inter-student interactions (hands/wrists, elbows, head, shoulders)
INTERACTION_JOINTS: tuple[int, ...] = (0, 5, 6, 7, 8, 9, 10)
WRIST_JOINTS: tuple[int, ...] = (9, 10)


@dataclass
class InteractionEdge:
    """An active student-to-student skeleton edge with attention weight."""

    person_a: int
    joint_a: str
    person_b: int
    joint_b: str
    pt_a: tuple[int, int]
    pt_b: tuple[int, int]
    distance_norm: float
    attention: float
    kind: str  # "strike", "note_pass", "gaze", or "proximity"


@dataclass
class STGNNOutput:
    """Output of a single multi-person ST-GNN temporal window forward pass."""

    fight_score: float = 0.0
    note_pass_score: float = 0.0
    peeping_score: float = 0.0
    normal_score: float = 1.0
    top_label: str = "normal"
    top_confidence: float = 1.0
    node_count: int = 0
    inter_edge_count: int = 0
    window_fill: int = 0
    top_edges: list[InteractionEdge] = field(default_factory=list)
    graph_summary: str = "No active multi-person interactions."
    feature_vec: list[float] = field(default_factory=lambda: [0.0] * 6)


def _normalize_adjacency(adj: np.ndarray) -> np.ndarray:
    """Symmetric normalized graph adjacency: D^(-1/2) (A + I) D^(-1/2)."""
    n = adj.shape[0]
    if n == 0:
        return adj
    a_hat = adj + np.eye(n, dtype=np.float32)
    deg = np.sum(a_hat, axis=1)
    deg_inv_sqrt = np.where(deg > 1e-6, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
    return (deg_inv_sqrt[:, None] * a_hat) * deg_inv_sqrt[None, :]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp), 1e-6)


class MultiPersonSTGNN:
    """Spatio-Temporal Graph Neural Network operating over a sliding window of multi-person skeletons."""

    def __init__(
        self,
        *,
        temporal_window: int = 10,
        interaction_radius_ratio: float = 0.24,
        weights_path: str | Path | None = None,
    ) -> None:
        self.temporal_window = max(3, int(temporal_window))
        self.interaction_radius_ratio = float(interaction_radius_ratio)
        self._frame_history: deque[tuple[float, list[tuple[int, np.ndarray, np.ndarray]]]] = deque(
            maxlen=self.temporal_window
        )
        # Compact temporal buffer of pooled graph embeddings for true 1D temporal convolution
        self._graph_embed_history: deque[np.ndarray] = deque(maxlen=self.temporal_window)
        self._prev_joint_xy: dict[tuple[int, int], tuple[float, float, float]] = {}
        self._joint_vel_ema: dict[tuple[int, int], tuple[float, float]] = {}

        # Structural physics-prior ST-GNN weights (in_dim=5 -> hidden=8 -> pooled=6 -> 4 classes)
        # Explicitly documented as heuristic-initialized priors (trainable via .npz replacement).
        self.w_gcn1 = np.array(
            [
                [0.4, -0.1, 0.2, 0.0, 0.3, 0.1, -0.2, 0.2],   # x_rel
                [0.1, 0.5, -0.1, 0.2, 0.0, -0.3, 0.3, 0.1],   # y_rel
                [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2],     # conf
                [0.8, 0.1, 0.7, -0.2, 0.5, 0.2, 0.1, -0.1],   # vx_norm
                [0.2, 0.9, 0.6, 0.4, -0.1, 0.3, 0.5, 0.1],    # vy_norm
            ],
            dtype=np.float32,
        )
        self.w_gcn2 = np.eye(8, dtype=np.float32) * 0.65
        self.w_temporal = np.linspace(0.35, 1.0, self.temporal_window, dtype=np.float32)
        self.w_temporal /= np.sum(self.w_temporal)

        # Readout over [max_strike_att, max_note_att, max_gaze_att, gcn_energy, wrist_kin_energy, edge_density]
        self.w_cls = np.array(
            [
                [4.2, -0.3, -0.2, -1.8],  # strike edge attention
                [-0.3, 4.0, 0.3, -1.5],   # note-pass wrist edge attention
                [-0.2, 0.4, 3.6, -1.2],   # gaze/peeping edge attention
                [0.9, 0.3, 0.2, -0.4],    # spatial GCN hidden energy
                [2.2, 0.2, -0.1, -1.1],   # temporal wrist kinetic energy
                [0.5, 0.5, 0.2, -0.3],    # inter-person edge density
            ],
            dtype=np.float32,
        )
        self.b_cls = np.array([-2.2, -2.1, -1.9, 1.6], dtype=np.float32)
        self.weights_loaded = False

        if weights_path:
            self.load_weights(weights_path)

    def load_weights(self, path: str | Path) -> None:
        """Load trained ST-GNN weights from a NumPy `.npz` archive."""
        data = np.load(str(path))
        self.w_gcn1 = data["w_gcn1"].astype(np.float32)
        self.w_gcn2 = data["w_gcn2"].astype(np.float32)
        self.w_cls = data["w_cls"].astype(np.float32)
        self.b_cls = data["b_cls"].astype(np.float32)
        self.weights_loaded = True

    def save_weights(self, path: str | Path) -> None:
        """Export current ST-GNN weights to `.npz` for reproducible experiments/training."""
        np.savez(
            str(path),
            w_gcn1=self.w_gcn1,
            w_gcn2=self.w_gcn2,
            w_cls=self.w_cls,
            b_cls=self.b_cls,
        )

    def update(
        self,
        tracks: Sequence[TrackedPerson],
        *,
        frame_width: int,
        frame_height: int,
        now: float,
        perspective_scales: dict[int, float] | None = None,
    ) -> STGNNOutput:
        """Build the unified multi-person graph for this frame and run ST-GNN inference."""
        pose_tracks = [t for t in tracks if t.pose is not None and t.pose.shape[0] >= 17]
        if not pose_tracks:
            return STGNNOutput(window_fill=len(self._graph_embed_history))

        fw = max(1.0, float(frame_width))
        fh = max(1.0, float(frame_height))
        n_people = len(pose_tracks)
        total_nodes = n_people * 17

        # 1. Node feature matrix X in R^(N*17 x 5): [x_rel, y_rel, conf, vx_norm, vy_norm]
        x_feat = np.zeros((total_nodes, 5), dtype=np.float32)
        joint_px = np.zeros((total_nodes, 2), dtype=np.float32)
        joint_conf = np.zeros((total_nodes,), dtype=np.float32)
        joint_vel = np.zeros((total_nodes, 2), dtype=np.float32)
        node_owner: list[tuple[int, int]] = []
        active_keys: set[tuple[int, int]] = set()

        for p_idx, t in enumerate(pose_tracks):
            scale_h = max(
                24.0,
                (perspective_scales or {}).get(t.track_id, t.height),
            )
            cx, cy = t.center
            kp = t.pose
            for j in range(17):
                nid = p_idx * 17 + j
                jx, jy, jc = float(kp[j, 0]), float(kp[j, 1]), float(kp[j, 2])
                key = (t.track_id, j)
                active_keys.add(key)

                vx_n, vy_n = 0.0, 0.0
                if jc >= 0.25 and key in self._prev_joint_xy:
                    px, py, pts = self._prev_joint_xy[key]
                    dt = now - pts
                    if dt >= 0.015:
                        raw_vx = float(np.clip(((jx - px) / scale_h) / dt, -6.0, 6.0))
                        raw_vy = float(np.clip(((jy - py) / scale_h) / dt, -6.0, 6.0))
                        prev_vx, prev_vy = self._joint_vel_ema.get(key, (raw_vx, raw_vy))
                        # EMA smoothing eliminates noisy 1-frame pose jitter spikes
                        vx_n = 0.50 * prev_vx + 0.50 * raw_vx
                        vy_n = 0.50 * prev_vy + 0.50 * raw_vy
                        self._joint_vel_ema[key] = (vx_n, vy_n)
                    else:
                        vx_n, vy_n = self._joint_vel_ema.get(key, (0.0, 0.0))
                if jc >= 0.25:
                    self._prev_joint_xy[key] = (jx, jy, now)

                x_rel = (jx - cx) / scale_h
                y_rel = (jy - cy) / scale_h
                x_feat[nid] = [x_rel, y_rel, jc, np.clip(vx_n, -6.0, 6.0), np.clip(vy_n, -6.0, 6.0)]
                joint_px[nid] = [jx, jy]
                joint_conf[nid] = jc
                joint_vel[nid] = [vx_n, vy_n]
                node_owner.append((t.track_id, j))

        # Expire stale joint caches
        self._prev_joint_xy = {
            k: v for k, v in self._prev_joint_xy.items() if k in active_keys or (now - v[2]) < 1.2
        }
        self._joint_vel_ema = {
            k: v for k, v in self._joint_vel_ema.items() if k in self._prev_joint_xy
        }

        # 2. Build unified adjacency matrix A (intra-person bones + inter-person dynamic edges)
        adj = np.zeros((total_nodes, total_nodes), dtype=np.float32)
        for p_idx in range(n_people):
            base = p_idx * 17
            for u, v in COCO_BONES:
                nu, nv = base + u, base + v
                if joint_conf[nu] >= 0.2 and joint_conf[nv] >= 0.2:
                    adj[nu, nv] = 1.0
                    adj[nv, nu] = 1.0

        inter_edges: list[InteractionEdge] = []
        radius_px = fw * self.interaction_radius_ratio
        max_strike_att = 0.0
        max_note_att = 0.0
        max_gaze_att = 0.0

        # Inter-person student-to-student graph edges
        for pa in range(n_people):
            ta = pose_tracks[pa]
            scale_a = max(24.0, (perspective_scales or {}).get(ta.track_id, ta.height))
            for pb in range(pa + 1, n_people):
                tb = pose_tracks[pb]
                center_dist = float(np.hypot(ta.center[0] - tb.center[0], ta.center[1] - tb.center[1]))
                if center_dist > fw * 0.45:
                    continue

                for ja in INTERACTION_JOINTS:
                    na = pa * 17 + ja
                    if joint_conf[na] < 0.25:
                        continue
                    for jb in INTERACTION_JOINTS:
                        nb = pb * 17 + jb
                        if joint_conf[nb] < 0.25:
                            continue

                        dx = float(joint_px[nb, 0] - joint_px[na, 0])
                        dy = float(joint_px[nb, 1] - joint_px[na, 1])
                        dist = float(np.hypot(dx, dy))
                        if dist > radius_px:
                            continue

                        dist_norm = dist / max(1.0, scale_a)
                        prox_w = float(np.exp(-1.8 * dist_norm))
                        adj[na, nb] = prox_w
                        adj[nb, na] = prox_w

                        # Edge-type attention scoring
                        v_a_spd = float(np.hypot(joint_vel[na, 0], joint_vel[na, 1]))
                        v_b_spd = float(np.hypot(joint_vel[nb, 0], joint_vel[nb, 1]))
                        ux, uy = dx / max(1.0, dist), dy / max(1.0, dist)
                        approach = max(
                            float(joint_vel[na, 0] * ux + joint_vel[na, 1] * uy),
                            float(-(joint_vel[nb, 0] * ux + joint_vel[nb, 1] * uy)),
                        )

                        kind = "proximity"
                        att = prox_w * 0.35

                        if (ja in WRIST_JOINTS or jb in WRIST_JOINTS) and approach >= 1.25 and max(v_a_spd, v_b_spd) >= 1.8:
                            kind = "strike"
                            att = min(1.0, 0.45 * prox_w + 0.35 * min(1.0, approach / 3.0))
                            max_strike_att = max(max_strike_att, att)
                        elif ja in WRIST_JOINTS and jb in WRIST_JOINTS and dist <= fw * 0.095:
                            kind = "note_pass"
                            att = min(1.0, 0.55 + 0.45 * (1.0 - dist / max(1.0, fw * 0.095)))
                            max_note_att = max(max_note_att, att)
                        elif ja == 0 and jb in (0, 5, 6) and abs(ta.head_yaw_ema) >= 0.35:
                            kind = "gaze"
                            att = min(1.0, 0.45 + 0.4 * min(1.0, ta.head_yaw_ema))
                            max_gaze_att = max(max_gaze_att, att)

                        if att >= 0.30:
                            inter_edges.append(
                                InteractionEdge(
                                    person_a=ta.track_id,
                                    joint_a=KP_NAMES[ja],
                                    person_b=tb.track_id,
                                    joint_b=KP_NAMES[jb],
                                    pt_a=(int(joint_px[na, 0]), int(joint_px[na, 1])),
                                    pt_b=(int(joint_px[nb, 0]), int(joint_px[nb, 1])),
                                    distance_norm=round(dist_norm, 2),
                                    attention=round(att, 2),
                                    kind=kind,
                                )
                            )

        # Also check single-student sideways gaze even when neighbor is slightly outside radius
        for t in pose_tracks:
            if t.head_yaw_ema >= 0.38:
                max_gaze_att = max(max_gaze_att, min(1.0, 0.5 + 0.45 * (t.head_yaw_ema - 0.38)))

        # 3. Two-layer normalized Graph Convolution: H = ReLU(A_norm @ ReLU(A_norm @ X @ W1) @ W2)
        a_norm = _normalize_adjacency(adj)
        h1 = np.maximum(0.0, a_norm @ (x_feat @ self.w_gcn1))
        h2 = np.maximum(0.0, a_norm @ (h1 @ self.w_gcn2))
        gcn_energy = float(np.mean(h2)) if h2.size else 0.0

        wrist_indices = [p * 17 + j for p in range(n_people) for j in WRIST_JOINTS]
        wrist_kin = float(
            np.mean(np.hypot(joint_vel[wrist_indices, 0], joint_vel[wrist_indices, 1]))
        ) if wrist_indices else 0.0
        wrist_kin_norm = min(1.0, wrist_kin / 3.0)
        edge_density = min(1.0, len(inter_edges) / max(1.0, float(n_people * 4)))

        frame_vec = np.array(
            [max_strike_att, max_note_att, max_gaze_att, gcn_energy, wrist_kin_norm, edge_density],
            dtype=np.float32,
        )
        self._graph_embed_history.append(frame_vec)

        # 4. Temporal 1D convolution weighting recent frames higher
        hist_arr = np.stack(list(self._graph_embed_history), axis=0)
        t_len = hist_arr.shape[0]
        t_weights = self.w_temporal[-t_len:]
        t_weights = t_weights / np.sum(t_weights)
        temporal_vec = np.sum(hist_arr * t_weights[:, None], axis=0)

        logits = temporal_vec @ self.w_cls + self.b_cls
        probs = _softmax(logits)
        labels = ("fight", "note_pass", "peeping", "normal")
        top_idx = int(np.argmax(probs))

        inter_edges.sort(key=lambda e: e.attention, reverse=True)
        top_edges = inter_edges[:6]
        if top_edges:
            e0 = top_edges[0]
            summary = (
                f"ST-GNN ({labels[top_idx]} {probs[top_idx]:.0%}): "
                f"strongest edge ID{e0.person_a}.{e0.joint_a} <-> "
                f"ID{e0.person_b}.{e0.joint_b} [{e0.kind}, att={e0.attention:.2f}]"
            )
        else:
            summary = f"ST-GNN ({labels[top_idx]} {probs[top_idx]:.0%}): {n_people} skeleton node-groups tracked."

        return STGNNOutput(
            fight_score=round(float(probs[0]), 3),
            note_pass_score=round(float(probs[1]), 3),
            peeping_score=round(float(probs[2]), 3),
            normal_score=round(float(probs[3]), 3),
            top_label=labels[top_idx],
            top_confidence=round(float(probs[top_idx]), 3),
            node_count=total_nodes,
            inter_edge_count=len(inter_edges),
            window_fill=t_len,
            top_edges=top_edges,
            graph_summary=summary,
            feature_vec=[round(float(v), 5) for v in temporal_vec.tolist()],
        )


def draw_interaction_graph(frame: np.ndarray, stgnn_out: STGNNOutput) -> np.ndarray:
    """Render glowing student-to-student skeleton interaction edges onto the live feed."""
    if not stgnn_out.top_edges:
        return frame
    color_map = {
        "strike": (0, 0, 255),
        "note_pass": (0, 165, 255),
        "gaze": (255, 200, 0),
        "proximity": (180, 180, 180),
    }
    for edge in stgnn_out.top_edges:
        col = color_map.get(edge.kind, (200, 200, 200))
        thick = 3 if edge.attention >= 0.65 else 2
        cv2.line(frame, edge.pt_a, edge.pt_b, col, thick, cv2.LINE_AA)
        cv2.circle(frame, edge.pt_a, 4, col, -1)
        cv2.circle(frame, edge.pt_b, 4, col, -1)
        mx = (edge.pt_a[0] + edge.pt_b[0]) // 2
        my = (edge.pt_a[1] + edge.pt_b[1]) // 2
        if edge.kind != "proximity":
            cv2.putText(
                frame,
                f"{edge.kind}:{edge.attention:.2f}",
                (mx + 4, my - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                col,
                1,
                cv2.LINE_AA,
            )
    return frame

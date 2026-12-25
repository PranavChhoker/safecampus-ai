"""Real ST-GNN Active-Learning & Dataset Trainer (Adam + Class-Weighted Cross-Entropy + L2).

Supports three data sources:
  1) Teacher feedback loop (`feedback_dataset/` — confirmed alerts + dismissed hard negatives).
  2) External labeled `.npz` dataset (`X` shape [N, 6], `y` shape [N] in 0..3) extracted from
     public skeleton benchmarks such as RWF-2000 or NTU RGB+D.
  3) `--generate-synthetic`: clearly labeled synthetic smoke-test dataset for verifying the
     training pipeline end-to-end (NEVER cite synthetic numbers as real accuracy benchmarks).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from feedback_loop import DEFAULT_FEEDBACK_DIR, IDX_TO_CLASS, load_labeled_dataset
from st_gnn import MultiPersonSTGNN

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS_OUT = BASE_DIR / "models" / "stgnn_trained.npz"


def generate_synthetic_dataset(
    samples_per_class: int = 80, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic 6D ST-GNN feature vectors strictly for pipeline smoke testing."""
    rng = np.random.default_rng(seed)
    # Features: [strike_att, note_att, gaze_att, gcn_energy, wrist_kin, edge_density]
    centers = {
        0: np.array([0.80, 0.10, 0.12, 0.72, 0.78, 0.65], dtype=np.float32),  # fight
        1: np.array([0.10, 0.82, 0.35, 0.42, 0.25, 0.55], dtype=np.float32),  # note_pass
        2: np.array([0.08, 0.22, 0.78, 0.35, 0.15, 0.35], dtype=np.float32),  # peeping
        3: np.array([0.08, 0.08, 0.10, 0.22, 0.12, 0.25], dtype=np.float32),  # normal
    }
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for cls_idx, mu in centers.items():
        noise = rng.normal(0.0, 0.14, size=(samples_per_class, 6)).astype(np.float32)
        block = np.clip(mu[None, :] + noise, 0.0, 1.0)
        xs.append(block)
        ys.extend([cls_idx] * samples_per_class)
    return np.vstack(xs), np.asarray(ys, dtype=np.int64)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp, axis=1, keepdims=True), 1e-8)


def train_stgnn_head(
    x: np.ndarray,
    y: np.ndarray,
    *,
    output_path: Path = DEFAULT_WEIGHTS_OUT,
    epochs: int = 180,
    lr: float = 0.05,
    l2: float = 1e-3,
    val_ratio: float = 0.2,
    seed: int = 42,
    init_weights_path: Path | None = None,
) -> dict[str, Any]:
    """Train ST-GNN readout weights (`w_cls`, `b_cls`) with Adam + class-balanced CE loss."""
    if x.shape[0] < 8:
        raise ValueError(
            f"Need at least 8 labeled samples to train ST-GNN (found {x.shape[0]})."
        )

    rng = np.random.default_rng(seed)
    perm = rng.permutation(x.shape[0])
    x, y = x[perm].astype(np.float32), y[perm].astype(np.int64)

    n_val = max(2, int(round(x.shape[0] * val_ratio)))
    x_val, y_val = x[:n_val], y[:n_val]
    x_tr, y_tr = x[n_val:], y[n_val:]

    # Warm-start from existing priors or previously trained weights
    base_gnn = MultiPersonSTGNN(weights_path=init_weights_path)
    w = base_gnn.w_cls.copy().astype(np.float32)
    b = base_gnn.b_cls.copy().astype(np.float32)

    # Inverse-frequency class weights for imbalanced school feedback
    counts = np.bincount(y_tr, minlength=4).astype(np.float32)
    cls_w = np.where(counts > 0, np.sum(counts) / (4.0 * np.maximum(counts, 1.0)), 1.0).astype(np.float32)
    sample_w = cls_w[y_tr]

    # Adam moments
    mw, vw = np.zeros_like(w), np.zeros_like(w)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n_tr = float(x_tr.shape[0])

    one_hot = np.zeros((y_tr.shape[0], 4), dtype=np.float32)
    one_hot[np.arange(y_tr.shape[0]), y_tr] = 1.0

    final_loss = 0.0
    for step in range(1, epochs + 1):
        probs = _softmax(x_tr @ w + b)
        ce = -np.log(np.clip(probs[np.arange(y_tr.shape[0]), y_tr], 1e-7, 1.0))
        final_loss = float(np.mean(sample_w * ce) + 0.5 * l2 * np.sum(w * w))

        diff = (probs - one_hot) * (sample_w[:, None] / n_tr)
        gw = x_tr.T @ diff + l2 * w
        gb = np.sum(diff, axis=0)

        mw = beta1 * mw + (1.0 - beta1) * gw
        vw = beta2 * vw + (1.0 - beta2) * (gw * gw)
        mb = beta1 * mb + (1.0 - beta1) * gb
        vb = beta2 * vb + (1.0 - beta2) * (gb * gb)

        mw_hat = mw / (1.0 - beta1 ** step)
        vw_hat = vw / (1.0 - beta2 ** step)
        mb_hat = mb / (1.0 - beta1 ** step)
        vb_hat = vb / (1.0 - beta2 ** step)

        w -= lr * mw_hat / (np.sqrt(vw_hat) + eps)
        b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

    val_probs = _softmax(x_val @ w + b)
    val_preds = np.argmax(val_probs, axis=1)
    val_acc = float(np.mean(val_preds == y_val))

    base_gnn.w_cls = w
    base_gnn.b_cls = b
    output_path.parent.mkdir(parents=True, exist_ok=True)
    base_gnn.save_weights(output_path)

    return {
        "weights_path": str(output_path),
        "train_samples": int(x_tr.shape[0]),
        "val_samples": int(x_val.shape[0]),
        "final_loss": round(final_loss, 4),
        "val_accuracy": round(val_acc, 4),
        "classes": list(IDX_TO_CLASS),
    }


def retrain_from_feedback(
    feedback_dir: Path = DEFAULT_FEEDBACK_DIR,
    output_path: Path = DEFAULT_WEIGHTS_OUT,
    min_samples: int = 8,
) -> dict[str, Any]:
    """Retrain ST-GNN directly from teacher Confirm/Dismiss feedback."""
    x, y, _ = load_labeled_dataset(feedback_dir)
    if x.shape[0] < min_samples:
        raise ValueError(
            f"Need at least {min_samples} teacher-labeled feedback samples (found {x.shape[0]}). "
            "Confirm/Dismiss more alerts first."
        )
    return train_stgnn_head(
        x, y, output_path=output_path, epochs=180, init_weights_path=output_path if output_path.exists() else None
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SafeCampus AI ST-GNN weights")
    parser.add_argument("--feedback", action="store_true", help="Train from feedback_dataset/")
    parser.add_argument("--dataset", default=None, help="Path to external .npz with X [N,6], y [N]")
    parser.add_argument("--generate-synthetic", action="store_true", help="Smoke-test on synthetic data (NOT real benchmark)")
    parser.add_argument("--out", default=str(DEFAULT_WEIGHTS_OUT))
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()

    out_path = Path(args.out)
    if args.feedback:
        metrics = retrain_from_feedback(output_path=out_path)
    elif args.dataset:
        data = np.load(args.dataset)
        metrics = train_stgnn_head(data["X"], data["y"], output_path=out_path, epochs=args.epochs)
    elif args.generate_synthetic:
        x, y = generate_synthetic_dataset()
        metrics = train_stgnn_head(x, y, output_path=out_path, epochs=args.epochs)
        metrics["note"] = "SYNTHETIC SMOKE TEST ONLY — replace with RWF-2000 / NTU RGB+D / school feedback."
    else:
        parser.error("Specify --feedback, --dataset <file.npz>, or --generate-synthetic")

    print(metrics)


if __name__ == "__main__":
    main()

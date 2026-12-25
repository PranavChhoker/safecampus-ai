"""Benchmark Suite for SafeCampus AI ST-GNN:
Computes Precision, Recall, F1-Score, False-Alarm Rate (FAR), Confusion Matrix, and Latency (ms/frame),
comparing baseline heuristic priors against trained `.npz` weights and generating PNG charts.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from feedback_loop import IDX_TO_CLASS
from st_gnn import MultiPersonSTGNN
from train_stgnn import generate_synthetic_dataset

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = BASE_DIR / "benchmarks"


def _predict_batch(gnn: MultiPersonSTGNN, x: np.ndarray) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    logits = x @ gnn.w_cls + gnn.b_cls
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.maximum(np.sum(exp, axis=1, keepdims=True), 1e-8)
    preds = np.argmax(probs, axis=1)
    ms_per_sample = ((time.perf_counter() - t0) * 1000.0) / max(1, x.shape[0])
    return preds, round(ms_per_sample, 4)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    cm = np.zeros((4, 4), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        cm[int(yt), int(yp)] += 1

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    precs: list[float] = []
    recs: list[float] = []
    for i, name in enumerate(IDX_TO_CLASS):
        tp = float(cm[i, i])
        fp = float(np.sum(cm[:, i]) - tp)
        fn = float(np.sum(cm[i, :]) - tp)
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[name] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
        precs.append(p)
        recs.append(r)
        f1s.append(f1)

    # False-Alarm Rate: fraction of truly 'normal' (class 3) flagged as any anomaly (0,1,2)
    normal_total = float(np.sum(cm[3, :]))
    normal_fp = float(np.sum(cm[3, :3]))
    far = (normal_fp / normal_total) if normal_total > 0 else 0.0
    acc = float(np.mean(y_true == y_pred))

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(np.mean(precs)), 4),
        "macro_recall": round(float(np.mean(recs)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "false_alarm_rate": round(far, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _save_charts(
    baseline: dict[str, Any],
    trained: dict[str, Any] | None,
    out_path: Path,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor="#0f172a")
    labels = ["Precision", "Recall", "Macro F1", "False Alarm Rate"]
    base_vals = [
        baseline["macro_precision"],
        baseline["macro_recall"],
        baseline["macro_f1"],
        baseline["false_alarm_rate"],
    ]

    ax0 = axes[0]
    ax0.set_facecolor("#1e293b")
    x = np.arange(len(labels))
    w = 0.36
    ax0.bar(x - w / 2 if trained else x, base_vals, w, label="Heuristic Prior", color="#38bdf8")
    if trained:
        tr_vals = [
            trained["macro_precision"],
            trained["macro_recall"],
            trained["macro_f1"],
            trained["false_alarm_rate"],
        ]
        ax0.bar(x + w / 2, tr_vals, w, label="Trained ST-GNN", color="#10b981")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, color="#e2e8f0", fontsize=9)
    ax0.set_ylim(0, 1.05)
    ax0.tick_params(colors="#cbd5e1")
    ax0.set_title("ST-GNN Metrics Comparison", color="#f8fafc", fontsize=11)
    ax0.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")

    ax1 = axes[1]
    cm_src = np.asarray((trained or baseline)["confusion_matrix"], dtype=int)
    ax1.imshow(cm_src, cmap="Blues")
    ax1.set_xticks(range(4))
    ax1.set_yticks(range(4))
    ax1.set_xticklabels(IDX_TO_CLASS, color="#e2e8f0", fontsize=9)
    ax1.set_yticklabels(IDX_TO_CLASS, color="#e2e8f0", fontsize=9)
    ax1.set_xlabel("Predicted", color="#cbd5e1")
    ax1.set_ylabel("True", color="#cbd5e1")
    ax1.set_title(
        "Confusion Matrix (Trained)" if trained else "Confusion Matrix (Baseline)",
        color="#f8fafc",
        fontsize=11,
    )
    for r in range(4):
        for c in range(4):
            ax1.text(c, r, str(cm_src[r, c]), ha="center", va="center", color="#0f172a" if cm_src[r, c] > cm_src.max() * 0.5 else "#f8fafc")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=140, facecolor="#0f172a")
    plt.close(fig)
    return True


def run_benchmark(
    x: np.ndarray,
    y: np.ndarray,
    *,
    trained_weights_path: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    synthetic_label: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_gnn = MultiPersonSTGNN()
    base_preds, base_ms = _predict_batch(base_gnn, x)
    base_metrics = compute_metrics(y, base_preds)
    base_metrics["latency_ms_per_sample"] = base_ms

    trained_metrics = None
    if trained_weights_path and trained_weights_path.exists():
        tr_gnn = MultiPersonSTGNN(weights_path=trained_weights_path)
        tr_preds, tr_ms = _predict_batch(tr_gnn, x)
        trained_metrics = compute_metrics(y, tr_preds)
        trained_metrics["latency_ms_per_sample"] = tr_ms

    chart_path = out_dir / "benchmark_charts.png"
    chart_saved = _save_charts(base_metrics, trained_metrics, chart_path)

    report = {
        "samples": int(x.shape[0]),
        "synthetic_smoke_test": synthetic_label,
        "baseline_heuristic": base_metrics,
        "trained_stgnn": trained_metrics,
        "chart_path": str(chart_path) if chart_saved else None,
    }
    (out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SafeCampus AI ST-GNN")
    parser.add_argument("--dataset", default=None, help="Path to labeled .npz dataset (X, y)")
    parser.add_argument("--weights", default=str(BASE_DIR / "models" / "stgnn_trained.npz"))
    parser.add_argument("--synthetic-demo", action="store_true", help="Run smoke test on synthetic data")
    args = parser.parse_args()

    if args.dataset:
        d = np.load(args.dataset)
        x, y, is_syn = d["X"], d["y"], False
    elif args.synthetic_demo:
        x, y = generate_synthetic_dataset(samples_per_class=60, seed=99)
        is_syn = True
    else:
        parser.error("Specify --dataset <file.npz> or --synthetic-demo")

    w_path = Path(args.weights)
    rep = run_benchmark(x, y, trained_weights_path=w_path if w_path.exists() else None, synthetic_label=is_syn)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

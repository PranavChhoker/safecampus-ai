#!/usr/bin/env bash
set -euo pipefail

echo "=== SafeCampus AI Setup (macOS / Linux) ==="

if [ ! -d ".venv" ]; then
  echo "[1/4] Creating .venv virtual environment..."
  python3 -m venv .venv
else
  echo "[1/4] .venv already exists."
fi

PY="./.venv/bin/python"

echo "[2/4] Installing Python dependencies..."
"$PY" -m pip install --upgrade pip
"$PY" -m pip install -r requirements.txt

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "[3/4] Created .env from .env.example — add your GEMINI_API_KEY inside .env!"
else
  echo "[3/4] .env already exists (left untouched)."
fi

mkdir -p models
if [ ! -f "models/hand_landmarker.task" ]; then
  echo "[4/4] Downloading MediaPipe hand_landmarker.task (~7.8 MB)..."
  curl -fL "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -o "models/hand_landmarker.task"
else
  echo "[4/4] hand_landmarker.task already downloaded."
fi

echo ""
echo "Setup complete!"
echo "  1) Edit .env and paste your GEMINI_API_KEY (or set VLM_PROVIDER=ollama)."
echo "  2) Start dashboard:  ./.venv/bin/python -m streamlit run app.py"
echo "  3) Open:             http://localhost:8501  (Demo: admin/admin123 or teacher/teacher123)"
echo "  * YOLO weights (yolo26s.pt, yolo26n-pose.pt) auto-download on first monitor start."

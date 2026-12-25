# SafeCampus AI — One-Click Windows Setup Script
$ErrorActionPreference = "Stop"
Write-Host "=== SafeCampus AI Setup (Windows) ===" -ForegroundColor Cyan

# 1. Create virtual environment if missing
if (-not (Test-Path ".venv")) {
    Write-Host "[1/4] Creating .venv virtual environment..."
    python -m venv .venv
} else {
    Write-Host "[1/4] .venv already exists."
}

$py = ".\.venv\Scripts\python.exe"

# 2. Install dependencies
Write-Host "[2/4] Installing Python dependencies from requirements.txt..."
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt

# 3. Create .env from .env.example if missing
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "[3/4] Created .env from .env.example — add your GEMINI_API_KEY inside .env!" -ForegroundColor Yellow
} else {
    Write-Host "[3/4] .env already exists (left untouched)."
}

# 4. Download MediaPipe 21-point HandLandmarker model (7.8 MB)
New-Item -ItemType Directory -Force -Path "models" | Out-Null
$handModel = "models\hand_landmarker.task"
if (-not (Test-Path $handModel)) {
    Write-Host "[4/4] Downloading MediaPipe hand_landmarker.task (~7.8 MB)..."
    Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile $handModel -UseBasicParsing
} else {
    Write-Host "[4/4] hand_landmarker.task already downloaded."
}

Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "  1) Edit .env and paste your GEMINI_API_KEY (or set VLM_PROVIDER=ollama)."
Write-Host "  2) Start dashboard:  .\.venv\Scripts\python.exe -m streamlit run app.py"
Write-Host "  3) Open:             http://localhost:8501  (Demo: admin/admin123 or teacher/teacher123)"
Write-Host "  * YOLO weights (yolo26s.pt, yolo26n-pose.pt) auto-download on first monitor start."

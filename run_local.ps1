$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    python -m venv .venv
}

Set-ExecutionPolicy -Scope Process Bypass -Force
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
}

Write-Host ""
Write-Host "Starting API at http://localhost:8000"
Write-Host "Interactive docs: http://localhost:8000/docs"
Write-Host ""

.\.venv\Scripts\python.exe -m uvicorn app.main:app `
    --host 0.0.0.0 `
    --port 8000 `
    --reload

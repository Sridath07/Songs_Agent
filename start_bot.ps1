$ErrorActionPreference = "Continue"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -Path $ProjectRoot

$ConfigFile = Join-Path $ProjectRoot "config\server.json"
if (-not (Test-Path $ConfigFile)) {
    Write-Host "Run python setup_bot.py first" -ForegroundColor Yellow
    exit 1
}

$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$VenvActivate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $VenvActivate) {
    . $VenvActivate
}
if (Test-Path $VenvPython) {
    $PythonExe = $VenvPython
} else {
    Write-Warning "Virtual environment .venv not found; using system Python."
    $PythonExe = "python"
}

$LogsDir = Join-Path $ProjectRoot "logs"
if (-not (Test-Path $LogsDir)) {
    New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null
}

Write-Host "Starting Meherr Reel Bot supervisor loop (Ctrl+C to stop)..." -ForegroundColor Cyan

while ($true) {
    & $PythonExe -m bot.telegram_bot
    $exitCode = $LASTEXITCODE
    if ($exitCode -eq 0) {
        Write-Host "Bot exited cleanly (exit code 0). Stopping." -ForegroundColor Green
        break
    }
    Write-Warning "Bot exited with code $exitCode. Restarting in 10 seconds..."
    Start-Sleep -Seconds 10
}

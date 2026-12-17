# Build "SmartDesk AI" for Windows 10/11 (x64).
#   .\build.ps1                      venv + deps + tests + model download + app folder + zip
#   $env:SKIP_TESTS = "1"; .\build.ps1
#   $env:PREFETCH_MODEL = "0"; .\build.ps1   (model then downloads on first Smart Scan)
# Output: dist\SmartDesk AI\SmartDesk AI.exe  and  dist\SmartDeskAI-windows-x64.zip
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not $IsWindows -and $env:OS -ne "Windows_NT") {
    Write-Error "build.ps1 packages a Windows app and must run on Windows."
}

$py = if ($env:PYTHON) { $env:PYTHON } else { "py" }
$pyArgs = if ($env:PYTHON) { @() } else { @("-3.11") }
& $py @pyArgs -m venv .venv
if ($LASTEXITCODE -ne 0) { Write-Error "Python 3.11 not found. Install it from python.org (64-bit)." }
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

& $venvPy -m pip install --upgrade pip wheel
# CPU-only PyTorch: much smaller than the default wheel and all SmartDesk AI needs.
& $venvPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
& $venvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Error "Dependency install failed." }

if ($env:SKIP_TESTS -ne "1") {
    & $venvPy -m pytest -q tests
    if ($LASTEXITCODE -ne 0) { Write-Error "Tests failed." }
}

if ($env:PREFETCH_MODEL -ne "0") {
    Write-Host "Downloading all-MiniLM-L6-v2 into %LOCALAPPDATA%\SmartDeskAI\Cache\models (one time, ~90 MB)..."
    & $venvPy -c "import sys; sys.path.insert(0, '.'); from core.embedder import SentenceTransformerEmbedder as E; E.load(); print(f'Model ready (cold load {E.last_load_seconds:.1f}s)')"
}

if (Test-Path build) { Remove-Item -Recurse -Force build }
if (Test-Path "dist\SmartDesk AI") { Remove-Item -Recurse -Force "dist\SmartDesk AI" }
& $venvPy -m PyInstaller --noconfirm SmartDeskAI.spec
if ($LASTEXITCODE -ne 0) { Write-Error "PyInstaller failed." }

$zip = "dist\SmartDeskAI-windows-x64.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path "dist\SmartDesk AI" -DestinationPath $zip
Write-Host ""
Write-Host "Built: dist\SmartDesk AI\SmartDesk AI.exe"
Write-Host "Zip:   $zip  (unzip anywhere and run SmartDesk AI.exe)"

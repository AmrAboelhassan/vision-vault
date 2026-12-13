<#
.SYNOPSIS
  One-time setup for Vision Vault v2 on Windows. Nothing is installed system-wide.

.DESCRIPTION
  * Uses uv (a single binary) to create a project-scoped CPython 3.11 environment.
  * Installs pinned dependencies from requirements-v2.txt (CUDA 12.1 PyTorch wheels;
    pass -Cpu for the CPU-only PyTorch build).
  * Builds the frontend (requires Node.js >= 20).
  * Downloads the default model weights once into the Hugging Face cache, after which
    inference works offline.

  All heavy artifacts go under -Root (default D:\VisionVault if D: exists, else .\.vv).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Root C:\VisionVault -Cpu
#>
param(
  [string]$Root = $(if (Test-Path "D:\") { "D:\VisionVault" } else { Join-Path (Split-Path $PSScriptRoot -Parent) ".vv" }),
  [switch]$Cpu,
  [switch]$SkipFrontend,
  [switch]$SkipModel
)
$ErrorActionPreference = "Stop"
$Repo = Split-Path $PSScriptRoot -Parent
New-Item -ItemType Directory -Force -Path "$Root\tools", "$Root\envs", "$Root\data", "$Root\temp" | Out-Null
$Root = (Resolve-Path -LiteralPath $Root).Path
$env:TEMP = "$Root\temp"
$env:TMP = $env:TEMP
$env:npm_config_cache = "$Root\npm-cache"

$uv = "$Root\tools\uv\uv.exe"
if (-not (Test-Path $uv)) {
  $existing = Get-Command uv -ErrorAction SilentlyContinue
  if ($existing) { $uv = $existing.Source }
  else {
    Write-Host "Downloading uv (official astral-sh release) to $Root\tools\uv ..."
    $zip = "$Root\tools\uv.zip"
    Invoke-WebRequest -Uri "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
    Expand-Archive -Force $zip "$Root\tools\uv"
  }
}

$env:UV_PYTHON_INSTALL_DIR = "$Root\python"
$env:UV_CACHE_DIR = "$Root\uv-cache"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:UV_HTTP_TIMEOUT = "600"
$venv = "$Root\envs\v2"
if (-not (Test-Path "$venv\Scripts\python.exe")) { & $uv venv --python 3.11 $venv }

$req = Join-Path $Repo "requirements-v2.txt"
if ($Cpu) {
  $tmp = Join-Path $env:TEMP "vv-req-cpu.txt"
  (Get-Content $req) -replace "download.pytorch.org/whl/cu121", "download.pytorch.org/whl/cpu" `
                     -replace "\+cu121", "+cpu" | Set-Content -Encoding utf8 $tmp
  $req = $tmp
}
& $uv pip install --python "$venv\Scripts\python.exe" --index-strategy unsafe-best-match -r $req
if ($LASTEXITCODE) { throw "dependency install failed" }

if (-not $SkipFrontend) {
  Push-Location (Join-Path $Repo "frontend")
  npm.cmd ci
  if ($LASTEXITCODE) { Pop-Location; throw "frontend dependency install failed" }
  npm.cmd run build
  if ($LASTEXITCODE) { Pop-Location; throw "frontend build failed" }
  Pop-Location
}

if (-not $SkipModel) {
  $env:HF_HOME = "$Root\hf-cache"
  $env:HF_HUB_CACHE = "$env:HF_HOME\hub"
  $env:PYTHONPATH = Join-Path $Repo "backend"
  & "$venv\Scripts\python.exe" -c "from vision_vault.config import Settings; from vision_vault.models import build_encoder; s=Settings(); e=build_encoder(s.model_key, device=s.device); print('model ready:', e.describe())"
  if ($LASTEXITCODE) { throw "model setup failed" }
}
Write-Host "`nSetup complete. Start with: powershell -ExecutionPolicy Bypass -File scripts\start.ps1"

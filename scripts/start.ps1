<#
.SYNOPSIS
  Start Vision Vault (API + UI) on http://127.0.0.1:8765 . Loopback only.
.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\start.ps1
  powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Port 9000 -Device cpu -Open
#>
param(
  [string]$Root = $(if (Test-Path "D:\VisionVault") { "D:\VisionVault" } else { Join-Path (Split-Path $PSScriptRoot -Parent) ".vv" }),
  [int]$Port = 8765,
  [ValidateSet("auto", "cuda", "cpu")][string]$Device = "auto",
  [string]$Model = "",
  [switch]$Open
)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path -LiteralPath $Root).Path
$Repo = Split-Path $PSScriptRoot -Parent
$py = "$Root\envs\v2\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "Environment not found at $py. Run scripts\setup.ps1 first." }
if (-not (Test-Path (Join-Path $Repo "frontend\dist\index.html"))) { Write-Warning "frontend\dist missing: run 'npm run build' in frontend\ (API will still start)." }

$env:PYTHONPATH = Join-Path $Repo "backend"
$env:HF_HOME = "$Root\hf-cache"
$env:HF_HUB_CACHE = "$env:HF_HOME\hub"
$env:TEMP = (New-Item -ItemType Directory -Force -Path "$Root\temp").FullName
$env:TMP = $env:TEMP
$env:HF_HUB_OFFLINE = "1"          # inference never contacts the Hub after setup
$env:TRANSFORMERS_OFFLINE = "1"
if (-not $env:VV_DATA_DIR) { $env:VV_DATA_DIR = "$Root\data" }
$env:VV_DEVICE = $Device
if ($Model) { $env:VV_MODEL = $Model }

Write-Host "Vision Vault -> http://127.0.0.1:$Port   (data: $env:VV_DATA_DIR)"
if ($Open) { Start-Job { Start-Sleep 6; Start-Process "http://127.0.0.1:$using:Port" } | Out-Null }
& $py -m vision_vault serve --host 127.0.0.1 --port $Port
exit $LASTEXITCODE

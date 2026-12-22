<#
.SYNOPSIS
  Builds S.T.A.L.K.E.R. Ultimate Unpacker for Windows: a folder with the exe and a zip of it.

.DESCRIPTION
  1. Creates .venv-build and installs requirements-build.txt (PyQt6, PyInstaller...).
  2. PyInstaller: dist\StalkerUltimateUnpacker\StalkerUltimateUnpacker.exe (no Python needed to run it).
  3. dist\StalkerUltimateUnpacker-<version>-win64.zip (x64) or -win-arm64.zip (ARM64: run it on an ARM64 Windows
     with an ARM64 Python; the package follows the Python's architecture)

.EXAMPLE
  .\scripts\build-windows.ps1
  .\scripts\build-windows.ps1 -Python "C:\Python312\python.exe" -Clean
  .\scripts\build-windows.ps1 -NoZip
#>
param(
    [string]$Python = "",
    [string]$OutDir = "dist",
    [switch]$NoBuild,
    [switch]$NoZip,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Fail($text) { Write-Host "ERROR: $text" -ForegroundColor Red; exit 1 }

$init = Get-Content (Join-Path $root "suu\__init__.py") -Raw
if ($init -notmatch 'APP_VERSION\s*=\s*"([^"]+)"') { Fail "APP_VERSION not found in suu\__init__.py" }
$version = $Matches[1]
$name = "StalkerUltimateUnpacker"
$out = Join-Path $root $OutDir
$app = Join-Path $out $name

if (-not $NoBuild) {
    $venv = Join-Path $root ".venv-build"
    if ($Clean -and (Test-Path $venv)) { Remove-Item $venv -Recurse -Force }
    if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
        Step "Python environment (.venv-build)"
        if ($Python -ne "") { & $Python -m venv $venv }
        elseif (Get-Command py -ErrorAction SilentlyContinue) { & py -3 -m venv $venv }
        else { & python -m venv $venv }
        if ($LASTEXITCODE -ne 0) { Fail "Could not create the virtual environment. Install Python 3.10+ or pass -Python <path>" }
    }
    $py = Join-Path $venv "Scripts\python.exe"
    Step "Dependencies"
    & $py -m pip install --upgrade pip --quiet
    & $py -m pip install -r (Join-Path $root "requirements-build.txt") --quiet
    if ($LASTEXITCODE -ne 0) { Fail "pip install failed" }

    Step "Native helpers (LZHUF)"
    & $py (Join-Path $root "scripts\build_native.py")
    & $py (Join-Path $root "scripts\build_rust.py")

    Step "PyInstaller ($version)"
    if (Test-Path $app) { Remove-Item $app -Recurse -Force }
    & $py -m PyInstaller --noconfirm --clean --distpath $out --workpath (Join-Path $root "build\pyinstaller") `
        (Join-Path $root "packaging\stalker-unpacker.spec")
    if ($LASTEXITCODE -ne 0) { Fail "PyInstaller failed" }
}
if (-not (Test-Path (Join-Path $app "$name.exe"))) { Fail "$app\$name.exe not found" }
Copy-Item (Join-Path $root "README.md"), (Join-Path $root "README.ru.md") $app -Force

if (-not $NoZip) {
    Step "Zip"
    $pyArch = if ($py) { & $py -c "import platform; print(platform.machine())" } else { $env:PROCESSOR_ARCHITECTURE }
    $suffix = if ("$pyArch".Trim() -match "ARM64|aarch64") { "win-arm64" } else { "win64" }
    $zip = Join-Path $out "$name-$version-$suffix.zip"
    if (Test-Path $zip) { Remove-Item $zip -Force }
    Compress-Archive -Path $app -DestinationPath $zip
    Write-Host "Package: $zip"
}
Write-Host "`nDone: $app\$name.exe" -ForegroundColor Green

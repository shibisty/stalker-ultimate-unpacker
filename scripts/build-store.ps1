<#
.SYNOPSIS
  Builds S.T.A.L.K.E.R. Ultimate Unpacker as an MSIX package for the Microsoft Store.

.DESCRIPTION
  1. Build and folder layout (scripts\build-windows.ps1 -NoZip).
  2. AppxManifest.xml from packaging\msix\AppxManifest.xml.in + store.config.json,
     tile and icon assets from packaging\msix\Assets.
  3. resources.pri (MakePri), so Windows picks the right icon sizes.
  4. MakeAppx: dist-store\StalkerUltimateUnpacker_<version>_x64.msix and .msixupload for Partner Center.
  Optional: -Sign signs with a local test certificate (created on first use) so the package
  can be installed on this PC; -Install installs it; -Wack runs the App Certification Kit.

  Requires the Windows 10/11 SDK (makeappx, makepri, signtool).
  Before uploading fill packaging\msix\store.config.json from Partner Center (App identity).

.EXAMPLE
  .\scripts\build-store.ps1                          # package for upload to the Store
  .\scripts\build-store.ps1 -Version 0.2.0.0
  .\scripts\build-store.ps1 -Sign -Install           # test install on this PC (run as administrator the first time)
  .\scripts\build-store.ps1 -NoBuild -Sign -Install  # repackage the existing build
#>
param(
    [string]$Version = "",
    [string]$Python = "",
    [string]$OutDir = "dist-store",
    [string]$Arch = "x64",
    [switch]$NoBuild,
    [switch]$Sign,
    [switch]$Install,
    [switch]$Wack
)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Fail($text) { Write-Host "ERROR: $text" -ForegroundColor Red; exit 1 }

# ---- settings
$cfg = Get-Content (Join-Path $root "packaging\msix\store.config.json") -Raw -Encoding UTF8 | ConvertFrom-Json
if ($Version -eq "") { $Version = $cfg.version }
if ($Version -notmatch '^\d+\.\d+\.\d+\.\d+$') { Fail "Version must look like 1.0.0.0, not '$Version'" }
if ($Version.Split('.')[3] -ne "0") { Write-Warning "The Store requires the last part of the version to be 0 ($Version)" }
if ($cfg.publisher -like "*00000000-0000*") {
    Write-Warning "store.config.json still has the sample publisher. Fill identityName/publisher/publisherDisplayName from Partner Center before uploading."
}

# ---- Windows SDK
$sdkBin = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin" -Directory -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -match '^10\.' -and (Test-Path (Join-Path $_.FullName "x64\makeappx.exe")) } |
    Sort-Object { [version]$_.Name } -Descending | Select-Object -First 1
if (-not $sdkBin) { Fail "Windows 10/11 SDK not found (makeappx.exe). Install it from https://developer.microsoft.com/windows/downloads/windows-sdk/" }
$sdk = Join-Path $sdkBin.FullName "x64"
$makeappx = Join-Path $sdk "makeappx.exe"
$makepri = Join-Path $sdk "makepri.exe"
$signtool = Join-Path $sdk "signtool.exe"

# ---- build + layout (shared with the portable build)
$out = Join-Path $root $OutDir
$layout = Join-Path $out "layout"
$buildArgs = @{ OutDir = $OutDir; NoZip = $true }
if ($Python -ne "") { $buildArgs.Python = $Python }
if ($NoBuild -and (Test-Path $layout)) {
    Step "Reusing $layout"
    Remove-Item (Join-Path $layout "Assets"), (Join-Path $layout "AppxManifest.xml"), (Join-Path $layout "resources.pri") -Recurse -Force -ErrorAction SilentlyContinue
} else {
    if ($NoBuild) { $buildArgs.NoBuild = $true }
    & (Join-Path $PSScriptRoot "build-windows.ps1") @buildArgs
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne $null) { Fail "build-windows.ps1 failed" }
    if (Test-Path $layout) { Remove-Item $layout -Recurse -Force }
    Move-Item (Join-Path $out "StalkerUltimateUnpacker") $layout
}
Copy-Item (Join-Path $root "packaging\msix\Assets") (Join-Path $layout "Assets") -Recurse

# ---- manifest
Step "AppxManifest.xml ($Version, $Arch)"
function Esc([string]$s) { return [System.Security.SecurityElement]::Escape($s) }
$resources = ($cfg.languages | ForEach-Object { "    <Resource Language=`"$_`" />" }) -join "`r`n"
$manifest = Get-Content (Join-Path $root "packaging\msix\AppxManifest.xml.in") -Raw -Encoding UTF8
$tokens = [ordered]@{
    "@IDENTITY_NAME@"          = (Esc $cfg.identityName)
    "@PUBLISHER_DISPLAY_NAME@" = (Esc $cfg.publisherDisplayName)
    "@PUBLISHER@"              = (Esc $cfg.publisher)
    "@DISPLAY_NAME@"           = (Esc $cfg.displayName)
    "@SHORT_NAME@"             = (Esc $cfg.shortName)
    "@DESCRIPTION@"            = (Esc $cfg.description)
    "@VERSION@"                = $Version
    "@ARCH@"                   = $Arch
    "@MIN_VERSION@"            = $cfg.minWindowsVersion
    "@MAX_VERSION_TESTED@"     = $cfg.maxVersionTested
    "@RESOURCES@"              = $resources
}
foreach ($t in $tokens.GetEnumerator()) { $manifest = $manifest.Replace($t.Key, [string]$t.Value) }
if ($manifest -match "@[A-Z_]+@") { Fail "Unfilled token in the manifest: $($Matches[0])" }
[System.IO.File]::WriteAllText((Join-Path $layout "AppxManifest.xml"), $manifest, (New-Object System.Text.UTF8Encoding($false)))

# ---- resources.pri
Step "resources.pri"
$priCfg = Join-Path $out "priconfig.xml"
& $makepri createconfig /cf $priCfg /dq ($cfg.languages[0]) /pv 10.0.0 /o | Out-Null
if ($LASTEXITCODE -ne 0) { Fail "makepri createconfig failed" }
& $makepri new /pr $layout /cf $priCfg /mn (Join-Path $layout "AppxManifest.xml") /of (Join-Path $layout "resources.pri") /o | Out-Null
if ($LASTEXITCODE -ne 0) { Fail "makepri new failed" }

# ---- MSIX
Step "MSIX"
$name = "StalkerUltimateUnpacker_$($Version)_$Arch"
$msix = Join-Path $out "$name.msix"
& $makeappx pack /d $layout /p $msix /o
if ($LASTEXITCODE -ne 0) { Fail "makeappx pack failed" }
$upload = Join-Path $out "$name.msixupload"
$zip = Join-Path $out "$name.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path $msix -DestinationPath $zip -Force
Move-Item $zip $upload -Force

# ---- local test signing (the Store signs the uploaded package itself)
if ($Sign -or $Install) {
    Step "Signing with a test certificate ($($cfg.publisher))"
    $cert = Get-ChildItem Cert:\CurrentUser\My | Where-Object { $_.Subject -eq $cfg.publisher -and $_.HasPrivateKey -and $_.NotAfter -gt (Get-Date) } | Select-Object -First 1
    if (-not $cert) {
        $cert = New-SelfSignedCertificate -Type Custom -Subject $cfg.publisher -KeyUsage DigitalSignature `
            -FriendlyName "S.T.A.L.K.E.R. Ultimate Unpacker test certificate" -CertStoreLocation "Cert:\CurrentUser\My" `
            -TextExtension @("2.5.29.37={text}1.3.6.1.5.5.7.3.3", "2.5.29.19={text}")
        $cer = Join-Path $out "test-certificate.cer"
        Export-Certificate -Cert $cert -FilePath $cer | Out-Null
        Write-Host "Test certificate created: $cer"
        try { Import-Certificate -FilePath $cer -CertStoreLocation "Cert:\LocalMachine\TrustedPeople" | Out-Null }
        catch { Write-Warning "Could not add the certificate to Trusted People (run PowerShell as administrator once), or import $cer by hand: Local Machine > Trusted People." }
    }
    & $signtool sign /fd SHA256 /sha1 $cert.Thumbprint $msix
    if ($LASTEXITCODE -ne 0) { Fail "signtool failed" }
}
if ($Install) {
    Step "Install"
    Add-AppxPackage -Path $msix -ForceApplicationShutdown
}
if ($Wack) {
    Step "Windows App Certification Kit"
    $appcert = "${env:ProgramFiles(x86)}\Windows Kits\10\App Certification Kit\appcert.exe"
    if (-not (Test-Path $appcert)) { Fail "appcert.exe not found (install the App Certification Kit with the Windows SDK)" }
    $report = Join-Path $out "wack-report.xml"
    if (Test-Path $report) { Remove-Item $report -Force }
    & $appcert test -appxpackagepath $msix -reportoutputpath $report
    Write-Host "Report: $report"
}

Write-Host "`nPackage: $msix" -ForegroundColor Green
Write-Host "Upload to Partner Center: $upload" -ForegroundColor Green

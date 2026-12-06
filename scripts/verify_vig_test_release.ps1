$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/release_install_helpers.ps1"
function Invoke-Checked([string]$File, [string[]]$Arguments) {
    $process = Start-Process $File -ArgumentList $Arguments -WindowStyle Hidden -PassThru
    if (!$process.WaitForExit(360000)) { & taskkill /PID $process.Id /T /F; throw "Timeout: $File" }
    $process.Refresh()
    if ($process.ExitCode -ne 0) { throw "Exit $($process.ExitCode): $File" }
}
$qa = "$PWD/.qa/vig-test"
New-Item -ItemType Directory -Force $qa | Out-Null
$env:SURFACE_ANALYZER_PROFILE_ROOT = "$qa/profile"
$install = "$qa/installed"
Invoke-Checked "$PWD/release/SurfaceRxyZxyAnalyzer_Setup_V5.1.7.exe" @('/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART','/NOICONS',"/DIR=`"$install`"")
$exe = "$install/SurfaceRxyZxyAnalyzer.exe"
Invoke-Checked $exe @('--check')
$extension = "$qa/profile/module_extensions/vig-image"
if (!(Test-Path "$extension/matching_diagnostics.py")) { throw 'Bundled VIG missing' }
Invoke-Checked "$PWD/release/SurfaceAnalyzer_VigImageExtension_Setup_V1.4.1.exe" @('/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART',"/DIR=`"$extension`"")
Invoke-Checked $exe @('--check-module-extension',"`"$extension`"",'--output-json',"`"$qa/extension.json`"")
$check = Get-Content "$qa/extension.json" -Raw | ConvertFrom-Json
if (!$check.ok -or $check.version -ne '1.4.1' -or $check.app_version -ne 'V5.1.7') { throw 'Installed extension check failed' }
Invoke-Checked $exe @('--check-v507','--vig-extension',"`"$extension`"",'--output-json',"`"$qa/frozen.json`"")
$frozen = Get-Content "$qa/frozen.json" -Raw | ConvertFrom-Json
if (!$frozen.ok -or $frozen.version -ne 'V5.1.7' -or $frozen.source_commit -ne $env:GITHUB_SHA) { throw 'Frozen version/source check failed' }
$registry = 'HKCU:/Software/Microsoft/Windows/CurrentVersion/Uninstall/{f019f7c6-33bb-4f69-a1a0-516000000017}_is1'
$uninstall = Resolve-ReleaseUninstaller -InstallRoot $install -UninstallCommand (Get-ItemProperty $registry).UninstallString
Invoke-Checked $uninstall @('/VERYSILENT','/SUPPRESSMSGBOXES','/NORESTART')
if (Test-Path $exe) { throw 'Test application uninstall failed' }
Expand-Archive release/SurfaceRxyZxyAnalyzer_Portable_V5.1.7_VIGTest.zip "$qa/portable"
Invoke-Checked "$qa/portable/SurfaceRxyZxyAnalyzer/SurfaceRxyZxyAnalyzer.exe" @('--check')
Remove-Item Env:SURFACE_ANALYZER_PROFILE_ROOT

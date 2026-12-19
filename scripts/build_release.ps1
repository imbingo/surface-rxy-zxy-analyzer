param(
    [string]$Python = "python",
    [switch]$SkipTests,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$InstallerDir = Join-Path $Root "installer"
$DistDir = Join-Path $Root "dist"
$BuildDir = Join-Path $Root "build"
$ReleaseDir = Join-Path $Root "release"

Push-Location $Root
try {
    $RawVersion = (& $Python -c "from surface_analyzer import APP_VERSION; print(APP_VERSION)").Trim()
    if ($LASTEXITCODE -ne 0 -or -not $RawVersion) {
        throw "Unable to read the application version."
    }
    $Version = $RawVersion.TrimStart("V", "v")
    if ($Version -notmatch '^\d+\.\d+\.\d+(?:\.\d+)?$') {
        throw "Expected version x.y.z or x.y.z.n, got '$RawVersion'."
    }
    Write-Host "Building Surface Rxy/ZXY Analyzer V$Version" -ForegroundColor Cyan

    if (-not $SkipTests) {
        $env:QT_QPA_PLATFORM = "offscreen"
        & $Python -m unittest discover -s tests -v
        if ($LASTEXITCODE -ne 0) {
            throw "Tests failed. Release build stopped."
        }
    }

    New-Item -ItemType Directory -Force $ReleaseDir | Out-Null
    # Icons are committed release inputs. Regenerate artwork explicitly before
    # committing it: differing Pillow encoders must not dirty a clean build.
    if (-not (Test-Path (Join-Path $Root "assets\SurfaceRxyZxyAnalyzer.ico")) -or
        -not (Test-Path (Join-Path $Root "assets\SurfaceRxyZxyAnalyzer.png"))) {
        & $Python ".\scripts\generate_app_icon.py"
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to generate the application icon."
        }
    }
    & $Python ".\scripts\generate_release_metadata.py" `
        --version $Version `
        --version-file ".\installer\generated_version_info.txt" `
        --build-info ".\installer\generated_build_info.json"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to generate Windows version metadata."
    }

    foreach ($BuildTarget in @($DistDir, $BuildDir)) {
        $ResolvedTarget = [IO.Path]::GetFullPath($BuildTarget)
        if ([IO.Path]::GetDirectoryName($ResolvedTarget) -ne [IO.Path]::GetFullPath($Root) -or
            [IO.Path]::GetFileName($ResolvedTarget) -notin @('dist', 'build')) {
            throw "Unsafe build cleanup target: $ResolvedTarget"
        }
        if (Test-Path -LiteralPath $ResolvedTarget) {
            Remove-Item -LiteralPath $ResolvedTarget -Recurse -Force
        }
    }
    & $Python -m PyInstaller `
        --noconfirm `
        --clean `
        --distpath $DistDir `
        --workpath $BuildDir `
        ".\installer\surface_analyzer.spec"
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed."
    }

    $PackagedExe = Join-Path $DistDir "SurfaceRxyZxyAnalyzer\SurfaceRxyZxyAnalyzer.exe"
    if (-not (Test-Path $PackagedExe)) {
        throw "Packaged executable was not found: $PackagedExe"
    }
    $Smoke = Start-Process -FilePath $PackagedExe -ArgumentList "--check" -WindowStyle Hidden -Wait -PassThru
    if ($Smoke.ExitCode -ne 0) {
        throw "Packaged smoke test failed with exit code $($Smoke.ExitCode)."
    }

    if ($SkipInstaller) {
        Write-Host "One-folder application created: $DistDir\SurfaceRxyZxyAnalyzer" -ForegroundColor Green
        return
    }

    $IsccCandidates = @(
        (Get-Command "ISCC.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -ErrorAction SilentlyContinue),
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"),
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe"
    ) | Where-Object { $_ -and (Test-Path $_) }
    $Iscc = $IsccCandidates | Select-Object -First 1
    if (-not $Iscc) {
        throw "Inno Setup 6 is not installed. Install it or use -SkipInstaller."
    }

    & $Iscc "/DAppVersion=$Version" ".\installer\SurfaceRxyZxyAnalyzer.iss"
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup build failed."
    }

    $Setup = Join-Path $ReleaseDir "SurfaceRxyZxyAnalyzer_Setup_V$Version.exe"
    if (-not (Test-Path $Setup)) {
        throw "Installer was not found: $Setup"
    }
    & $Python ".\scripts\generate_release_metadata.py" `
        --version $Version `
        --artifact $Setup `
        --manifest (Join-Path $ReleaseDir "update_manifest.json")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to generate the update manifest."
    }
    Write-Host "Release build completed: $Setup" -ForegroundColor Green
}
finally {
    Pop-Location
}

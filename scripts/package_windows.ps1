#!/usr/bin/env pwsh
<#
.SYNOPSIS
    Build and package Aere Cue (cue-gpui) for Windows x64.
.EXAMPLE
    ./scripts/package_windows.ps1
    ./scripts/package_windows.ps1 -Tag v0.6.0-alpha.1 -Target x86_64-pc-windows-msvc
#>
param(
    [string]$Tag = "",
    [string]$Target = ""
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = (Resolve-Path (Join-Path $ScriptDir "..")).Path
$DistDir = Join-Path $RootDir "dist"

Push-Location $RootDir
try {
    $BuildArgs = @("build", "--release", "-p", "cue-gpui")
    if ($Target -ne "") {
        $BuildArgs += @("--target", $Target)
        $TargetDir = Join-Path $RootDir "target\$Target\release"
    } else {
        $TargetDir = Join-Path $RootDir "target\release"
    }

    Write-Host "==> Building cue-gpui ($($Target ? $Target : 'host'))..."
    & cargo @BuildArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }

    $BinPath = Join-Path $TargetDir "cue-gpui.exe"
    if (-not (Test-Path $BinPath)) {
        $BinPath = Join-Path $TargetDir "cue.exe"
    }
    if (-not (Test-Path $BinPath)) {
        throw "Compiled binary not found in $TargetDir"
    }

    New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

    $StagingDir = Join-Path $DistDir "staging-windows-x64"
    if (Test-Path $StagingDir) {
        Remove-Item -Recurse -Force $StagingDir
    }
    New-Item -ItemType Directory -Force -Path $StagingDir | Out-Null

    Copy-Item -Path $BinPath -Destination (Join-Path $StagingDir "Cue.exe")

    $AssetsDir = Join-Path $RootDir "assets"
    if (Test-Path $AssetsDir) {
        Copy-Item -Recurse -Path $AssetsDir -Destination (Join-Path $StagingDir "assets")
    }

    $LicensePath = Join-Path $RootDir "LICENSE"
    if (Test-Path $LicensePath) {
        Copy-Item -Path $LicensePath -Destination (Join-Path $StagingDir "LICENSE")
    }

    $ZipName = if ($Tag -ne "") { "Cue-$Tag-windows-x64.zip" } else { "Cue-windows-x64.zip" }
    $ZipPath = Join-Path $DistDir $ZipName

    if (Test-Path $ZipPath) {
        Remove-Item -Force $ZipPath
    }

    Write-Host "==> Creating $ZipPath..."
    Compress-Archive -Path (Join-Path $StagingDir "*") -DestinationPath $ZipPath -Force

    Remove-Item -Recurse -Force $StagingDir
    Write-Host "==> Packaged Windows archive: $ZipPath"
}
finally {
    Pop-Location
}

[CmdletBinding()]
param(
    [ValidateSet("Validate", "Build", "Start", "Test", "All", "Stop", "Status", "Logs")]
    [string]$Action = "All",
    [string]$Image = "dsnnml/service:py38-cpu-windows-test",
    [switch]$RemoveData
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version 2.0

$PackageRoot = $PSScriptRoot
$SourceRoot = Join-Path $PackageRoot "source"
$Wheelhouse = Join-Path $PackageRoot "wheelhouse"
$BaseImageArchive = Join-Path $PackageRoot "images\python-3.8.20-slim-bookworm-linux-amd64.tar"
$ManifestPath = Join-Path $PackageRoot "WINDOWS-DEPLOYMENT-MANIFEST.json"
$ComposeFile = Join-Path $SourceRoot "deployment\windows\compose.windows-test.yaml"
$BaseImage = "python:3.8.20-slim-bookworm"
$ExpectedBaseImageId = "sha256:1d52838af602b4b5a831beb13a0e4d073280665ea7be7f69ce2382f29c5a613f"

function Invoke-Native {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program failed with exit code $LASTEXITCODE"
    }
}

function Assert-DockerDesktop {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw "docker command was not found. Install and start Docker Desktop first."
    }
    $osType = (& docker info --format "{{.OSType}}" 2>$null)
    if ($LASTEXITCODE -ne 0) {
        throw "Docker Desktop is not running or the current user cannot access it."
    }
    if (($osType | Out-String).Trim() -ne "linux") {
        throw "Docker Desktop must use Linux containers (WSL2 backend recommended)."
    }
    Invoke-Native "docker" @("compose", "version")
}

function Test-PackageIntegrity {
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        throw "Deployment manifest is missing: $ManifestPath"
    }
    $manifest = Get-Content -LiteralPath $ManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($manifest.artifact_kind -ne "dsnnml_windows10_docker_test_release") {
        throw "Unexpected deployment artifact kind."
    }
    foreach ($entry in $manifest.files) {
        $path = Join-Path $PackageRoot ([string]$entry.path).Replace("/", "\")
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "Package file is missing: $($entry.path)"
        }
        $item = Get-Item -LiteralPath $path
        if ($item.Length -ne [long]$entry.size) {
            throw "Package file size mismatch: $($entry.path)"
        }
        $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
        $expected = ([string]$entry.sha256).Replace("sha256:", "").ToLowerInvariant()
        if ($actual -ne $expected) {
            throw "Package file checksum mismatch: $($entry.path)"
        }
    }
    $wheelCount = @(Get-ChildItem -LiteralPath $Wheelhouse -Filter "*.whl" -File).Count
    if ($wheelCount -ne [int]$manifest.wheel_count) {
        throw "Expected $($manifest.wheel_count) wheels, found $wheelCount."
    }
    Write-Host "Package integrity passed: $($manifest.file_count) files, $wheelCount wheels."
}

function Build-Image {
    Assert-DockerDesktop
    if (-not (Test-Path -LiteralPath $SourceRoot -PathType Container)) {
        throw "Source directory is missing: $SourceRoot"
    }
    if (-not (Test-Path -LiteralPath $Wheelhouse -PathType Container)) {
        throw "Wheelhouse directory is missing: $Wheelhouse"
    }
    if (-not (Test-Path -LiteralPath $BaseImageArchive -PathType Leaf)) {
        throw "Offline base-image archive is missing: $BaseImageArchive"
    }
    Write-Host "Loading the bundled Python 3.8 Linux amd64 base image..."
    Invoke-Native "docker" @("load", "--input", $BaseImageArchive)
    $imageDetails = (& docker image inspect $BaseImage --format "{{json .}}") | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) {
        throw "Bundled base image did not load as $BaseImage"
    }
    if ($imageDetails.Id -ne $ExpectedBaseImageId) {
        throw "Base image ID mismatch: expected $ExpectedBaseImageId, got $($imageDetails.Id)"
    }
    if ($imageDetails.Os -ne "linux" -or $imageDetails.Architecture -ne "amd64") {
        throw "Base image must be linux/amd64, got $($imageDetails.Os)/$($imageDetails.Architecture)"
    }
    $wheelManifest = Join-Path $Wheelhouse "wheelhouse-manifest.json"
    $manifestHash = (Get-FileHash -LiteralPath $wheelManifest -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host "Building $Image from the reviewed Linux CPython 3.8 wheelhouse..."
    Invoke-Native "docker" @(
        "buildx", "build", "--load", "--pull=false", "--network=none",
        "--build-context", "wheelhouse=$Wheelhouse",
        "--build-arg", "PYTHON_BASE_IMAGE=$BaseImage",
        "--build-arg", "WHEELHOUSE_MANIFEST_SHA256=sha256:$manifestHash",
        "-f", (Join-Path $SourceRoot "deployment\docker\Dockerfile.offline"),
        "-t", $Image,
        $SourceRoot
    )
    Invoke-Native "docker" @("run", "--rm", $Image, "python", "-c", "import sys,torch; assert sys.version_info[:2] == (3,8); assert torch.__version__ == '2.4.1+cpu'; assert torch.version.cuda is None; print(sys.version); print(torch.__version__)")
}

function Start-Service {
    Assert-DockerDesktop
    $env:DSNNML_IMAGE = $Image
    Invoke-Native "docker" @("compose", "-f", $ComposeFile, "up", "-d", "api")
    $deadline = (Get-Date).AddSeconds(120)
    do {
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:8080/health" -TimeoutSec 3
            if ($health.status -eq "ok") {
                Write-Host "DSNNML is healthy at http://127.0.0.1:8080"
                return
            }
        } catch {
            Start-Sleep -Seconds 2
        }
    } while ((Get-Date) -lt $deadline)
    Invoke-Native "docker" @("compose", "-f", $ComposeFile, "logs", "--tail", "100", "api")
    throw "DSNNML did not become healthy within 120 seconds."
}

function Test-Service {
    Assert-DockerDesktop
    Write-Host "Running explicit POD/GNN/PODDecoder field-chain and LSTMBlackbox production-order smoke tests..."
    Invoke-Native "docker" @(
        "run", "--rm", "--network", "dsnnml_windows_test",
        $Image, "python", "scripts/verify_deployed_service.py",
        "--base-url", "http://dsnnml-api:8080",
        "--timeout", "600", "--poll-interval", "0.5"
    )
}

function Stop-Service {
    Assert-DockerDesktop
    $arguments = @("compose", "-f", $ComposeFile, "down")
    if ($RemoveData) {
        $arguments += "--volumes"
    }
    Invoke-Native "docker" $arguments
}

switch ($Action) {
    "Validate" { Test-PackageIntegrity }
    "Build" { Test-PackageIntegrity; Build-Image }
    "Start" { Start-Service }
    "Test" { Test-Service }
    "All" { Test-PackageIntegrity; Build-Image; Start-Service; Test-Service }
    "Stop" { Stop-Service }
    "Status" { Assert-DockerDesktop; Invoke-Native "docker" @("compose", "-f", $ComposeFile, "ps") }
    "Logs" { Assert-DockerDesktop; Invoke-Native "docker" @("compose", "-f", $ComposeFile, "logs", "--tail", "200", "api") }
}

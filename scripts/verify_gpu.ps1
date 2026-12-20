param(
    [string]$Arch = "sm_89"
)

# Standalone GPU smoke-test verification script (run on an idle NVIDIA GPU).
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $repoRoot
try {
    if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
        throw "nvcc not found in PATH. Please initialize CUDA & VS Build Tools environment first."
    }

    Write-Host "[1/3] Building CUDA targets ($Arch)..."
    & powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -Arch $Arch
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[2/3] Running quick correctness & bit-unpack verification (--quick)..."
    & .\build\ablation_bench.exe --quick
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "[3/3] Checking Python numerical accuracy & AWQ clamp comparison..."
    if (Get-Command python -ErrorAction SilentlyContinue) {
        python scripts\check_accuracy.py
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Host "python not found; skipped Python accuracy check."
    }

    Write-Host "GPU smoke verification passed."
    exit 0
} finally {
    Pop-Location
}

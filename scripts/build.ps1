param(
    [string]$Arch = "sm_89"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)

# Auto-load MSVC vcvars64.bat if cl.exe is not in PATH
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    $candidates = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    )
    $vcvars = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
    if ($vcvars) {
        Write-Host "Loading MSVC environment from $vcvars ..."
        cmd /c "`"$vcvars`" && set" | ForEach-Object {
            if ($_ -match '^([^=]+)=(.*)$') {
                [Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
            }
        }
    }
}

Push-Location $repoRoot
try {
    New-Item -ItemType Directory -Force -Path "build" | Out-Null
    New-Item -ItemType Directory -Force -Path "results\generated" | Out-Null

    $archFlag = "-arch=$Arch"
    Write-Host "Building W4A16 CUDA targets for $Arch ..."

    & nvcc -O3 $archFlag --use_fast_math src\ablation_bench.cu -lcublas -o build\ablation_bench.exe
    if ($LASTEXITCODE -ne 0) { throw "Failed to build ablation_bench.exe" }

    & nvcc -O3 $archFlag --use_fast_math src\unfused_bench.cu -lcublas -o build\unfused_bench.exe
    if ($LASTEXITCODE -ne 0) { throw "Failed to build unfused_bench.exe" }

    & nvcc -O3 $archFlag --use_fast_math src\cache_sweep.cu -o build\cache_sweep.exe
    if ($LASTEXITCODE -ne 0) { throw "Failed to build cache_sweep.exe" }

    & nvcc -O3 $archFlag --use_fast_math src\batch_splitk.cu -lcublas -o build\batch_splitk.exe
    if ($LASTEXITCODE -ne 0) { throw "Failed to build batch_splitk.exe" }

    & nvcc -O3 $archFlag --use_fast_math -shared src\w4a16_safe_lib.cu -o build\w4a16_safe.dll
    if ($LASTEXITCODE -ne 0) { throw "Failed to build w4a16_safe.dll" }

    & nvcc -O3 $archFlag --use_fast_math src\profile_driver.cu -lcublas -o build\profile_driver.exe
    if ($LASTEXITCODE -ne 0) { throw "Failed to build profile_driver.exe" }

    Write-Host "Build complete. Binaries are in build\"
} finally {
    Pop-Location
}

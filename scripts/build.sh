#!/usr/bin/env bash
# Linux Bash build script (整理自源码接口，尚未在目标 Linux 环境实测)
set -euo pipefail

ARCH="${1:-sm_89}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p build results/generated

echo "Building W4A16 CUDA targets for ${ARCH} ..."
nvcc -O3 -arch="${ARCH}" --use_fast_math src/ablation_bench.cu -lcublas -o build/ablation_bench
nvcc -O3 -arch="${ARCH}" --use_fast_math src/unfused_bench.cu -lcublas -o build/unfused_bench
nvcc -O3 -arch="${ARCH}" --use_fast_math src/cache_sweep.cu -o build/cache_sweep
nvcc -O3 -arch="${ARCH}" --use_fast_math src/batch_splitk.cu -lcublas -o build/batch_splitk
nvcc -O3 -arch="${ARCH}" --use_fast_math -shared -Xcompiler -fPIC src/w4a16_safe_lib.cu -o build/libw4a16_safe.so
nvcc -O3 -arch="${ARCH}" --use_fast_math src/profile_driver.cu -lcublas -o build/profile_driver

echo "Build complete. Binaries are in build/"

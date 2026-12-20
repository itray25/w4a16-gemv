# 详细复现说明（REPRODUCE.md）

本文档说明如何从全新目录获取代码，并按需完成纯 CPU 数据复算绘图、最小 GPU 算子测试、完整 Benchmark 复现以及可选的 Nsight Compute / Compute Sanitizer 分析。

---

## 1. 获取代码与环境准备

假设已将仓库克隆或解压至本地目录 `w4a16-gemv/`：

```bash
cd w4a16-gemv
```

### 1.1 纯 CPU 环境（仅查看数据与重绘图表）

- Python 3.9+
- 依赖安装：

```bash
pip install -r requirements.txt
```

### 1.2 GPU 运行环境（运行 CUDA 算子与 PyTorch 量化脚本）

- 支持 Compute Capability >= 8.0 的 NVIDIA GPU（原始测试环境为 RTX 4060 Laptop GPU，`sm_89`）
- CUDA Toolkit 12.x（需含 `nvcc` 与 `cublas`）
- Windows：Visual Studio 2022 Build Tools（需在启动 `nvcc` 前加载 `vcvars64.bat`）
- Linux：GCC 9+ 与标准 CUDA 工具链（注：`scripts/build.sh` 按源码接口整理，尚未在目标 Linux 环境实测）
- 可选 PyTorch（仅运行 `scripts/quant_and_mlp.py` 与 `scripts/check_accuracy.py` 时需要）：按本机 CUDA 版本安装对应 `torch`（原始环境为 `2.5.1+cu121`）

---

## 2. 层次 A：无 GPU 的指标复算与图表重绘

- **工作目录**：仓库根目录 `w4a16-gemv/`
- **输入目录**：`results/original/`
- **输出目录**：`figures/`
- **命令**：

```bash
python scripts/plot_results.py --input results/original --output figures
```

- **成功判定**：终端打印存储压缩比、消融加速比、缓存扫描降幅、Split-K 收益与 4 层 MLP 显存/误差摘要，并在 `figures/` 下生成 4 组 PDF/PNG 图像（`fig1_memory_ablation` 至 `fig4_awq_alpha_and_mlp`）。

---

## 3. 层次 B：编译核心算子与最小正确性测试

### 3.1 Windows PowerShell

`scripts\build.ps1` 会自动检测常见路径下的 Visual Studio 2022（BuildTools / Community / Professional / Enterprise）`vcvars64.bat`，直接执行即可：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -Arch sm_89
```

运行最小正确性测试（不耗时，不替代正式 Benchmark）：

```powershell
.\build\ablation_bench.exe --quick
```

或使用一键验收脚本（依次执行构建、`--quick` 与 `check_accuracy.py`）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\verify_gpu.ps1 -Arch sm_89
```

### 3.2 Linux Bash（未在目标环境实测）

```bash
bash scripts/build.sh sm_89
./build/ablation_bench --quick
```

- **成功判定**：`TEST A` 256 组位拼接穷举最大绝对误差为 `0.000000e+00`，`TEST B` 正确性检查输出 `Rel-L2` 约 $2\times 10^{-4}\text{--}5\times 10^{-4}$，进程返回码为 0。

---

## 4. 层次 C：完整实验复现

建议在 **GPU 空闲** 时运行以下实验，所有输出均自动写入 `results/generated/`，不覆盖 `results/original/`：

### 4.1 实验 A：递进消融（64 MiB 刷新）与非融合基线（48 MiB 刷新）

```powershell
.\build\ablation_bench.exe
.\build\unfused_bench.exe
```

- **输出**：`results/generated/ablation_results.json`、`results/generated/bench_results.json`。

### 4.2 实验 B：固定形状缓存工作集扫描（21 轮交错）

```powershell
.\build\cache_sweep.exe
```

- **配置**：固定 $M=1, N=2048, K=4096, G=128$，$B \in \{1,2,4,6,8,10,12,16,24,32\}$，对比 `K0..K3`。
- **输出**：`results/generated/cache_sweep_results.json`。

### 4.3 实验 C：3 形状 Batch 性能交叉（19 轮）与 Split-K 边界（17 轮）

```powershell
.\build\batch_splitk.exe
```

- **输出**：`results/generated/batch_crossover_results.json`、`results/generated/tuning_results.json`。

### 4.4 实验 D：数值误差对照、AWQ $\alpha$ 扫描与 4 层合成 MLP

需已构建 `build/w4a16_safe.dll`（Linux 为 `build/libw4a16_safe.so`）并安装 CUDA 版 PyTorch：

```powershell
python scripts\check_accuracy.py
python scripts\quant_and_mlp.py
```

- **输出**：`results/generated/numerical_and_awq_check.json`、`results/generated/quant_and_mlp_results.json`。

### 4.5 使用新生成数据重绘图表

```bash
python scripts/plot_results.py --input results/generated --output figures_generated
```

---

## 5. 可选高级验证：Nsight Compute 与 Compute Sanitizer

### 5.1 Nsight Compute（需开启 GPU 性能计数器权限）

在 Windows 上需在 NVIDIA 控制面板 → 开发者 → 管理 GPU 性能计数器中允许所有用户访问。

消融与 Batch 剖析（默认 `--cache-control all`）：

```powershell
$metrics = "dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct,smsp__inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
ncu --metrics $metrics --csv .\build\profile_driver.exe ablation
ncu --metrics $metrics --csv .\build\profile_driver.exe batch
```

缓存工作集单趟无清缓存采样（防止多趟 Replay 破坏 L2 驻留，示例 `B=8`）：

```powershell
ncu --cache-control none --launch-skip 16 --launch-count 1 --metrics dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct --csv .\build\profile_driver.exe cache 8
```

### 5.2 Compute Sanitizer 内存安全检查

```powershell
compute-sanitizer --tool memcheck .\build\ablation_bench.exe --quick
```

- **成功判定**：输出 `ERROR SUMMARY: 0 errors`。

---

## 6. 常见问题排查

1. **`nvcc` 提示找不到 `cl.exe`**：需先加载 Visual Studio `vcvars64.bat` 或使用 x64 Native Tools Command Prompt。
2. **更换显卡后运行报 `no kernel image is available`**：编译时通过 `-Arch sm_80` / `sm_86` / `sm_89` 指定与本机 GPU 匹配的架构。
3. **`quant_and_mlp.py` 加载动态库失败**：确认已先运行 `scripts/build.ps1` 生成 `build/w4a16_safe.dll`（Linux 为 `build/libw4a16_safe.so`），且 CUDA 运行时库位于系统 `PATH` / `LD_LIBRARY_PATH` 中。
4. **不同 GPU 上绝对延迟或缓存拐点与报告不同**：属正常现象，不同型号 GPU 的 L2 容量、SM 数量与显存带宽均存在差异。

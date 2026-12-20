# W4A16 量化推理算子的 CUDA 复现与性能瓶颈分析

## 1. 项目简介

本项目为《并行计算与算子编程》课程期末个人大作业，面向大语言模型单序列自回归解码（Decode）中的矩阵-向量乘法（GEMV）显存带宽瓶颈，复现了 AWQ 激活感知逐通道缩放思想与分组 W4A16（权重 4-bit 整数、激活 FP16，分组大小 $G=128$）融合 CUDA 推理算子。项目定位为已有量化思想与 GPU 算子优化技术的复现、硬件适配与控制变量性能分析，重点研究三个问题：（1）权重压缩如何通过融合反量化与访存优化转化为实际加速；（2）减少计算指令在不同缓存工作集条件下的收益演变；（3）小批量权重复用与 Split-K 的并行度边界。

## 2. 主要实验结果

下表汇总在单块 NVIDIA GeForce RTX 4060 Laptop GPU（Ada Lovelace `sm_89`，24 SM，32 MiB 标称 L2，CUDA 12.9）上的代表性实测结果（全部数据保存在 `results/original/`，可脱离 GPU 复算与重绘）：

| 实验维度 / 指标 | 测试条件与形状 | 主要结果 |
|---|---|---|
| 权重物理存储 | Llama-3-8B `gate/up` ($14336\times 4096, G=128$) | FP16 $117.44\ \mathrm{MB}$ ($112\ \mathrm{MiB}$) $\to$ W4A16 $30.74\ \mathrm{MB}$ ($29.31\ \mathrm{MiB}$)，压缩 $3.82\times$（$-73.83\%$）；零点 4-bit 打包为 $30.51\ \mathrm{MB}$ |
| 访存递进消融 | `gate/up`, $M=1$, Cold-L2（64 MiB 缓冲写入） | 非融合 `B1*` $0.255\times$（48 MiB 批次）；朴素融合 `A0` $0.90\times$；Warp 合并 `A1` $2.40\times$；128-bit `A2b` $2.86\times$；完整版 `A5` $2.85\times$（`ncu` DRAM 吞吐 $94.2\%$） |
| Warm-L2 匹配对比 | `gate/up`, $M=1$, Warm-L2 | `A5` 相对同条件 Warm-L2 FP16 cuBLAS 加速 $4.89\times$（$0.4762 \to 0.0973\ \mathrm{ms}$）；`A2b -> A5` 延迟下降 $14.4\%$ |
| 计算指令与缓存扫描 | 大矩阵 `A2b -> A5`；固定小矩阵 $2048\times 4096$ | 大矩阵 Warp 指令减少 $45.3\%$，冷缓存延迟基本不变；小矩阵工作集 $\le 33.50\ \mathrm{MiB}$ 时延迟下降 $6.0\%\text{--}11.1\%$，$\ge 41.88\ \mathrm{MiB}$ 时收窄至 $1.9\%\text{--}3.2\%$ |
| 批量交叉与 Split-K | `gate/up`/`down_proj`/`q_proj`；$K=14336$ | 权重复用提速 $1.20\times\text{--}1.60\times$，较大矩阵 $M=4$ 领先、$M=8$ 落后于 cuBLAS（`q_proj` $M=8$ 为 $1.02\times$）；Split-K 在 $N=64, \mathrm{SK}=4/8$ 降 $6.7\%/13.3\%$，$N=256, \mathrm{SK}=2$ 降 $4.3\%$ |
| 数值误差与合成 MLP | 合成离群激活；4 层同权重 SwiGLU MLP | 同源反量化权重下算子实现 `Rel-L2` 为 $3.78\text{--}3.86\times 10^{-4}$（cuBLAS FP16 为 $2.74\text{--}2.78\times 10^{-4}$）；合成离群 $\alpha$ 缩放误差 $10.05\% \to 4.38\%$；4 层无校准 RTN 显存 $1344.0 \to 351.8\ \mathrm{MiB}$，累积 `Rel-L2` 为 $0.7755$ |

> 注：以上性能数值来自特定单卡与合成维度，更换 GPU 型号后 L2 容量、SM 数量与算力平衡点不同，绝对延迟与临界点可能相应变化。

## 3. 项目结构

```text
w4a16-gemv/
├── README.md                     # 项目说明与快速开始
├── .gitignore                    # 忽略构建产物与新生成结果
├── requirements.txt              # Python 依赖（纯 CPU 绘图仅需 numpy、matplotlib）
├── src/
│   ├── ablation_bench.cu         # B0、A0-A5 递进消融（64 MiB 刷新）、256 组位拼接检验与 --quick 模式
│   ├── unfused_bench.cu          # B1 非融合反量化基线（48 MiB 刷新）及早期演进版本
│   ├── cache_sweep.cu            # 固定形状 K0-K3 21 轮交错缓存工作集扫描
│   ├── batch_splitk.cu           # 19 轮 3 形状 Batch 交叉与 17 轮 Split-K 边界实验
│   ├── w4a16_safe_lib.cu         # 带入口参数与 16B 对齐校验的动态库（.dll / .so）
│   └── profile_driver.cu         # Nsight Compute 硬件计数器采集驱动
├── scripts/
│   ├── plot_results.py           # 纯 CPU 指标复算与报告核心图表重绘（无需 GPU）
│   ├── quant_and_mlp.py          # 合成离群 AWQ alpha 扫描与 4 层同权重合成 MLP（需 GPU + PyTorch）
│   ├── check_accuracy.py         # 同源反量化权重 FP16/W4A16/FP32 数值对照与截断次序验证
│   ├── build.ps1                 # Windows PowerShell nvcc 构建脚本
│   ├── build.sh                  # Linux Bash 构建脚本（按接口整理，尚未在 Linux 实测）
│   └── verify_gpu.ps1            # Windows GPU 最小编译与正确性验收脚本
├── results/
│   ├── original/                 # 报告依据的最小原始 JSON/CSV 结果（随仓库提交）
│   └── README.md                 # 原始数据文件索引
└── docs/
    └── REPRODUCE.md              # 详细环境配置、完整复现步骤与故障排查
```

## 4. 快速开始

### 4.1 无 GPU：复算原始数据并重绘图表

只需安装 `numpy` 与 `matplotlib`（无需 CUDA 或 PyTorch）：

```bash
pip install -r requirements.txt
python scripts/plot_results.py --input results/original --output figures
```

如仅查看复算后的关键数值而不生成图像：

```bash
python scripts/plot_results.py --input results/original --summary-only
```

### 4.2 有 GPU：编译并运行最小正确性测试

在已加载 MSVC 与 CUDA 环境的 Windows PowerShell 中（默认 `sm_89`，可按目标显卡修改 `-Arch` 为 `sm_80` / `sm_86` / `sm_89`）：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -Arch sm_89
.\build\ablation_bench.exe --quick
```

`--quick` 模式仅执行 256 组位拼接穷举检验与最小正确性核验，用于快速确认编译与算子功能正常（不用于替代完整 Benchmark）。

### 4.3 有 GPU：完整实验复现

所有新运行的结果均写入 `results/generated/`，不会覆盖 `results/original/`：

```powershell
.\build\ablation_bench.exe
.\build\unfused_bench.exe
.\build\cache_sweep.exe
.\build\batch_splitk.exe
python scripts\check_accuracy.py
python scripts\quant_and_mlp.py
python scripts\plot_results.py --input results\generated --output figures_generated
```

Linux 编译命令及可选的 Nsight Compute / Compute Sanitizer 复现步骤请参见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。

## 5. 报告与代码对应关系

| 报告章节 | 实验与实现内容 | 核心源文件 | 运行入口 | 原始结果文件 |
|---|---|---|---|---|
| 第 3 节 | 线程映射、A0-A5 递进实现、交错打包与 `0x64006400` 位反量化 | `src/ablation_bench.cu`, `src/w4a16_safe_lib.cu` | `build/ablation_bench.exe` | `results/original/ablation_results.json` |
| 第 4.2 节 | 256 组位拼接穷举、8 场景鲁棒性、同源 FP16 误差对照与接口守卫 | `src/ablation_bench.cu`, `scripts/check_accuracy.py` | `build/ablation_bench.exe --quick`, `scripts/check_accuracy.py` | `results/original/numerical_and_awq_check.json` |
| 第 5.1 节 | 访存消融（B0/B1/A0-A5）与 `ncu` 硬件计数器 | `src/ablation_bench.cu`, `src/unfused_bench.cu`, `src/profile_driver.cu` | `build/ablation_bench.exe`, `build/unfused_bench.exe` | `results/original/ablation_results.json`, `bench_results.json`, `ncu_summary.json` |
| 第 5.2 节 | 固定形状缓存工作集扫描（K0-K3）与单趟 `ncu` 采样 | `src/cache_sweep.cu`, `src/profile_driver.cu` | `build/cache_sweep.exe` | `results/original/cache_sweep_results.json`, `ncu_cache/cache_B*.csv` |
| 第 5.3 节 | 3 形状小批量性能交叉与 Split-K 并行度边界 | `src/batch_splitk.cu` | `build/batch_splitk.exe` | `results/original/batch_crossover_results.json`, `tuning_results.json` |
| 第 5.4 节 | 合成离群 AWQ $\alpha$ 扫描与 4 层同权重合成 MLP | `scripts/quant_and_mlp.py`, `src/w4a16_safe_lib.cu` | `python scripts/quant_and_mlp.py` | `results/original/quant_and_mlp_results.json` |

## 6. 实验环境与协议说明

- **原始测试环境**：RTX 4060 Laptop GPU（`sm_89`）、Windows 11、Driver 577.00、CUDA 12.9、VS 2022 Build Tools、PyTorch `2.5.1+cu121`、Nsight Compute `2025.2.0`。
- **缓存刷新协议**：审计消融、Batch 交叉与 Split-K 在计时窗口外通过 `l2_flush_kernel` 写入 `64 MiB` 独立缓冲；独立初版非融合批次（`unfused_bench.cu`）写入 `48 MiB` 独立缓冲。两者保持原始协议未作人为合并。
- **单位约定**：物理权重字节与 DRAM 读取量采用十进制 `MB`（除以 $10^6$）；L2 容量、刷新缓冲、工作集缓冲及 PyTorch 显存统计采用二进制 `MiB`（除以 $1024^2$）。

## 7. 方法来源、局限与工具说明

- **已有方法来源**：AWQ 激活感知逐通道缩放思想来自 Lin 等人及 MIT HAN Lab `llm-awq / TinyChat`；IEEE-754 `0x64006400` 位拼接快速反量化参考 NVIDIA FasterTransformer `interleaved_numeric_conversion.h`；融合反量化、Warp 协作、128-bit 加载、Warp Shuffle、Split-K 与寄存器权重复用均为 GPU 算子领域已有经典技术。
- **主要局限**：未在真实预训练大语言模型上评测完整 AWQ 块级校准、权重裁剪与困惑度；4 层合成 MLP 使用随机权重与无校准 RTN；尚未与 MARLIN 或官方 TinyChat 编译内核做同卡实测；当前算子仅使用 CUDA Core 并要求 $K, G$ 为 32 的倍数。
- **工具使用说明**：本项目在代码实现、实验自动化、数据整理、技术分析辅助及文档撰写过程中使用了生成式 AI 工具辅助。

## 8. 参考资料

1. S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4):65-76, 2009.
2. J. Lin et al. *AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration*. MLSys 2024 (arXiv:2306.00978).
3. MIT HAN Lab. *llm-awq / TinyChat Reference Implementation* (`awq/quantize/auto_scale.py`, `gemv_cuda.cu`, `dequantize.cuh`). https://github.com/mit-han-lab/llm-awq
4. NVIDIA Corporation. *FasterTransformer CUTLASS Extensions* (`interleaved_numeric_conversion.h`). https://github.com/NVIDIA/FasterTransformer/blob/main/src/fastertransformer/cutlass_extensions/include/cutlass_extensions/interleaved_numeric_conversion.h
5. Y. J. Kim et al. *Who Says Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production*. arXiv:2211.10017, 2022.
6. E. Frantar et al. *MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models*. PPoPP 2025 (arXiv:2408.11743).
7. NVIDIA Corporation. *CUDA C++ Programming Guide* & *Nsight Compute Profiling Guide*. https://docs.nvidia.com/cuda/cuda-c-programming-guide/ , https://docs.nvidia.com/nsight-compute/ProfilingGuide/

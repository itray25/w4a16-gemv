# 实验结果目录说明

- `original/`：报告正文与图表所依据的原始实测数据（随仓库提交，运行新实验不会覆盖本目录）：
  - `ablation_results.json`：实验 A（64 MiB 缓冲写入 Cold-L2 与 Warm-L2 消融）
  - `bench_results.json`：非融合反量化对照批次（48 MiB 缓冲写入）
  - `cache_sweep_results.json`：实验 B（固定形状 $M=1, N=2048, K=4096, G=128$，21 轮交错缓存工作集扫描）
  - `tuning_results.json`：实验 C Split-K 边界数据（17 轮交错）
  - `batch_crossover_results.json`：实验 C 三种形状小批量性能交叉数据（19 轮交错）
  - `quant_and_mlp_results.json`：合成离群 AWQ $\alpha$ 扫描与 4 层同权重合成 MLP 数据
  - `numerical_and_awq_check.json`：同源反量化权重数值误差对照与 AWQ 截断顺序一致性验证
  - `ncu_summary.json` 与 `ncu_cache/cache_B*.csv`：Nsight Compute 2025.2 硬件计数器数据（已去除本地路径与进程号头信息，数值未作改动）
- `generated/`：用户自行编译运行实验后生成的输出目录（默认被 `.gitignore` 忽略）。

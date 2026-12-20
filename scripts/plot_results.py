#!/usr/bin/env python3
"""
Pure-CPU metrics verification and figure generation for w4a16-gemv.
Requires only Python 3, numpy, and matplotlib (no GPU / CUDA / PyTorch).

Usage:
    python scripts/plot_results.py --input results/original --output figures
    python scripts/plot_results.py --input results/original --summary-only
"""
import argparse
import csv
import json
import pathlib
import numpy as np


def pnum(s):
    return float(str(s).replace(",", ""))


def load_dataset(in_dir: pathlib.Path):
    data = {}
    for name in [
        "ablation_results.json",
        "bench_results.json",
        "cache_sweep_results.json",
        "tuning_results.json",
        "batch_crossover_results.json",
        "quant_and_mlp_results.json",
        "numerical_and_awq_check.json",
        "ncu_summary.json",
    ]:
        p = in_dir / name
        if p.exists():
            data[name] = json.loads(p.read_text(encoding="utf-8"))

    ncu_cache = []
    cache_dir = in_dir / "ncu_cache"
    if cache_dir.exists():
        for B in [1, 4, 6, 8, 10, 12, 16, 24]:
            p = cache_dir / f"cache_B{B}.csv"
            if p.exists():
                lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith('"')]
                vals = {r["Metric Name"]: pnum(r["Metric Value"]) for r in csv.DictReader(lines)}
                ncu_cache.append({
                    "B": B,
                    "ws_mib": round(B * 4.1875, 4),
                    "l2_hit_pct": vals["lts__t_sector_hit_rate.pct"],
                    "dram_read_MB": round(vals["dram__bytes_read.sum"] / 1e6, 3),
                    "dram_tp_pct": vals["dram__throughput.avg.pct_of_peak_sustained_elapsed"],
                })
    data["ncu_cache"] = ncu_cache
    return data


def print_summary(data):
    print("=== Recomputed Key Metrics (from raw JSON/CSV) ===")
    N, K, G = 14336, 4096, 128
    b_fp16 = N * K * 2
    b_u8 = (N * K // 2) + (N * K // G) * 2 + (N * K // G)
    b_i4 = (N * K // 2) + (N * K // G) * 2 + (N * K // G // 2)
    print(f"[Storage gate/up] FP16={b_fp16/1e6:.2f} MB ({b_fp16/1024**2:.2f} MiB) | "
          f"W4A16(u8 zero)={b_u8/1e6:.2f} MB ({b_u8/1024**2:.2f} MiB, {b_fp16/b_u8:.2f}x, -{(1-b_u8/b_fp16)*100:.2f}%) | "
          f"W4A16(i4 zero)={b_i4/1e6:.2f} MB")

    if "bench_results.json" in data:
        rows = data["bench_results.json"]
        rows = rows if isinstance(rows, list) else rows.get("results", rows.get("benchmarks", []))
        m = {r["kernel"]: r["latency_ms"] for r in rows if r.get("shape") == "Llama3-8B_gate_up_M1"}
        if "cublas_fp16" in m and "unfused_dequant_cublas" in m:
            print(f"[Unfused 48 MiB batch] cublas={m['cublas_fp16']:.4f} ms, unfused={m['unfused_dequant_cublas']:.4f} ms -> {m['cublas_fp16']/m['unfused_dequant_cublas']:.3f}x")

    if "ablation_results.json" in data:
        ab = data["ablation_results.json"]["ablations"]
        cold = {r["kernel"]: r["median_ms"] for r in ab if r["shape"] == "Llama3_gate_up_M1" and r["cache"] == "Cold-L2"}
        warm = {r["kernel"]: r["median_ms"] for r in ab if r["shape"] == "Llama3_gate_up_M1" and r["cache"] == "Warm-L2"}
        b0c, b0w = cold["cublas_fp16"], warm["cublas_fp16"]
        print(f"[Ablation 64 MiB Cold-L2] B0={b0c:.4f} ms | A0={b0c/cold['A0_1thr_scalar']:.2f}x | "
              f"A1={b0c/cold['A1_1warp_scalar']:.2f}x | A2b={b0c/cold['A2b_vec128_scale_in']:.2f}x | "
              f"A5={b0c/cold['A5_reuse_shfl_sk1']:.2f}x")
        print(f"[Ablation Warm-L2 matched] B0={b0w:.4f} ms | A2b={b0w/warm['A2b_vec128_scale_in']:.2f}x | "
              f"A5={b0w/warm['A5_reuse_shfl_sk1']:.2f}x (A2b->A5: {(1-warm['A5_reuse_shfl_sk1']/warm['A2b_vec128_scale_in'])*100:.1f}%)")

    if "cache_sweep_results.json" in data:
        by_b = {}
        for p in data["cache_sweep_results.json"]["points"]:
            by_b.setdefault(p["buffers"], {})[p["kernel"]] = p
        small = [(by_b[b]["K0_vec128_scale_in"]["median_ms"] - by_b[b]["K3_ieee_half2_shfl"]["median_ms"]) / by_b[b]["K0_vec128_scale_in"]["median_ms"] * 100 for b in [1, 2, 4, 6, 8]]
        large = [(by_b[b]["K0_vec128_scale_in"]["median_ms"] - by_b[b]["K3_ieee_half2_shfl"]["median_ms"]) / by_b[b]["K0_vec128_scale_in"]["median_ms"] * 100 for b in [10, 12, 16, 24, 32]]
        print(f"[Cache Sweep K0->K3] B<=8: {min(small):.2f}%..{max(small):.2f}% | B>=10: {min(large):.2f}%..{max(large):.2f}%")

    if "tuning_results.json" in data:
        w4 = [r for r in data["tuning_results.json"]["tuning"] if r["warps"] == 4]
        for N, sk in [(64, 4), (64, 8), (256, 2)]:
            b = [r["median_ms"] for r in w4 if r["N"] == N and r["split_k"] == 1][0]
            v = [r["median_ms"] for r in w4 if r["N"] == N and r["split_k"] == sk][0]
            print(f"[Split-K] N={N}, SK={sk}: {b:.6f} -> {v:.6f} ms (red={(1-v/b)*100:+.2f}%, sp={b/v:.3f}x)")

    if "quant_and_mlp_results.json" in data:
        qm = data["quant_and_mlp_results.json"]
        c0 = qm["awq_alpha_sweep"][0]
        mlp = qm["aligned_synthetic_mlp"]
        fp_m = mlp["modes"]["FP16_PyTorch"]["allocated_mb"]
        w4_m = mlp["modes"]["W4A16_SafeAWQ"]["allocated_mb"]
        print(f"[AWQ alpha sweep] RTN={c0['curve'][0]['mean_rel_l2']*100:.2f}% -> best(alpha={c0['best']['alpha']})={c0['best']['mean_rel_l2']*100:.2f}%")
        print(f"[4-layer MLP] allocated={fp_m:.1f} -> {w4_m:.1f} MiB | RTN Rel-L2={mlp['four_layer_rtn_rel_l2']:.4f}")


def plot_all(data, out_dir: pathlib.Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9.3,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "figure.dpi": 200,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    C_NAVY, C_BLUE, C_TEAL, C_ORANGE, C_RED, C_GRAY, C_LIGHT = (
        "#1F4E79", "#2E75B6", "#1B9E77", "#D95F02", "#C0392B", "#5D6D7E", "#A6BDD7"
    )

    # 1. Ablation + NCU
    if "ablation_results.json" in data and "ncu_summary.json" in data:
        ab = data["ablation_results.json"]["ablations"]
        cold = {r["kernel"]: r["median_ms"] for r in ab if r["shape"] == "Llama3_gate_up_M1" and r["cache"] == "Cold-L2"}
        warm = {r["kernel"]: r["median_ms"] for r in ab if r["shape"] == "Llama3_gate_up_M1" and r["cache"] == "Warm-L2"}
        unf_rows = data.get("bench_results.json", [])
        if isinstance(unf_rows, dict):
            unf_rows = unf_rows.get("results", unf_rows.get("benchmarks", []))
        unf = {r["kernel"]: r["latency_ms"] for r in unf_rows if r.get("shape") == "Llama3-8B_gate_up_M1"}

        items = [
            ("B1*\nUnfused", unf.get("unfused_dequant_cublas"), None, unf.get("cublas_fp16"), None),
            ("B0\ncuBLAS", cold["cublas_fp16"], warm["cublas_fp16"], cold["cublas_fp16"], warm["cublas_fp16"]),
            ("A0\nNaive", cold["A0_1thr_scalar"], warm["A0_1thr_scalar"], cold["cublas_fp16"], warm["cublas_fp16"]),
            ("A1\nWarp", cold["A1_1warp_scalar"], warm["A1_1warp_scalar"], cold["cublas_fp16"], warm["cublas_fp16"]),
            ("A2b\n128-bit", cold["A2b_vec128_scale_in"], warm["A2b_vec128_scale_in"], cold["cublas_fp16"], warm["cublas_fp16"]),
            ("A2\nHoist", cold["A2_vec128_fp32_smem"], warm["A2_vec128_fp32_smem"], cold["cublas_fp16"], warm["cublas_fp16"]),
            ("A3\nIEEE+h2", cold["A3_vec128_ieee_smem"], warm["A3_vec128_ieee_smem"], cold["cublas_fp16"], warm["cublas_fp16"]),
            ("A5\nShuffle", cold["A5_reuse_shfl_sk1"], warm["A5_reuse_shfl_sk1"], cold["cublas_fp16"], warm["cublas_fp16"]),
        ]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.7), gridspec_kw={"width_ratios": [1.22, 1.0]})
        x, w = np.arange(len(items)), 0.36
        for i, (lbl, c_ms, w_ms, c_base, w_base) in enumerate(items):
            if c_ms is None:
                continue
            if w_ms is None:
                ax1.bar(x[i], c_ms, width=w, color=C_GRAY, edgecolor=C_NAVY, hatch="//", linewidth=0.6, label="Cold-L2* (48 MiB batch)")
                ax1.text(x[i], c_ms * 1.07, f"{c_ms:.2f}\n({c_base/c_ms:.2f}x)", ha="center", va="bottom", fontsize=6.4, color=C_GRAY, fontweight="bold")
            else:
                ax1.bar(x[i] - w / 2, c_ms, width=w, color=C_NAVY, label="Cold-L2 (64 MiB flush)" if i == 1 else None)
                ax1.bar(x[i] + w / 2, w_ms, width=w, color=C_LIGHT, edgecolor=C_NAVY, linewidth=0.6, label="Warm-L2" if i == 1 else None)
                if i in (2, 3, 4, 7):
                    ax1.text(x[i] - w / 2, c_ms * 1.07, f"{c_base/c_ms:.2f}x", ha="center", va="bottom", fontsize=6.4, color=C_NAVY, fontweight="bold")
                    if i in (4, 7):
                        ax1.text(x[i] + w / 2, w_ms * 1.08, f"{w_base/w_ms:.2f}x", ha="center", va="bottom", fontsize=6.3, color=C_BLUE, fontweight="bold")
        ax1.set_yscale("log")
        ax1.set_ylim(0.06, 3.6)
        ax1.set_xticks(x)
        ax1.set_xticklabels([it[0] for it in items], fontsize=7.6)
        ax1.set_ylabel("Median Latency (ms, log scale)")
        ax1.set_title("(a) gate/up Latency & Matched Speedup (N=14336, K=4096)")
        ax1.legend(loc="upper right", frameon=True, fontsize=7.2)

        ncu_raw = data["ncu_summary.json"]
        ncu_map = {r["kernel"]: r["metrics"] for r in ncu_raw["ablation"]}
        for r in ncu_raw.get("batch", []):
            if r["kernel"] == "void prof_A5_reuse_shfl<1>" and r["kernel"] not in ncu_map:
                ncu_map[r["kernel"]] = r["metrics"]
        k_order = [("prof_A0_1thr_scalar", "A0"), ("prof_A1_1warp_scalar", "A1"), ("prof_A2b_vec128_scale_in", "A2b"),
                   ("prof_A2_vec128_scale_hoist", "A2"), ("prof_A3_ieee_smem", "A3"), ("void prof_A5_reuse_shfl<1>", "A5")]
        x2 = np.arange(len(k_order))
        dram_tp = [pnum(ncu_map[k]["dram__throughput.avg.pct_of_peak_sustained_elapsed"]["value"]) for k, _ in k_order]
        sec_pct = [pnum(ncu_map[k]["smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct"]["value"]) for k, _ in k_order]
        inst_m = [pnum(ncu_map[k]["smsp__inst_executed.sum"]["value"]) / 1e6 for k, _ in k_order]
        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        l1 = ax2.plot(x2, dram_tp, "o-", color=C_NAVY, lw=2.0, label="DRAM Throughput (% peak)")
        l2 = ax2.plot(x2, sec_pct, "s--", color=C_TEAL, lw=1.8, label="GLD Useful Bytes/Sector (%)")
        l3 = ax2_r.plot(x2, inst_m, "^-.", color=C_ORANGE, lw=1.8, label="Warp Instructions ($\\times 10^6$)")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([s for _, s in k_order])
        ax2.set_ylabel("Hardware Utilization (%)")
        ax2.set_ylim(0, 112)
        ax2_r.set_ylabel("Warp Instructions ($\\times 10^6$)", color=C_ORANGE)
        ax2_r.set_ylim(0, 27)
        ax2.set_title("(b) Nsight Compute Hardware Counters")
        lines = l1 + l2 + l3
        ax2.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=7.2)
        fig.tight_layout()
        fig.savefig(out_dir / "fig1_memory_ablation.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig1_memory_ablation.png", bbox_inches="tight")
        plt.close(fig)

    # 2. Cache Working-Set Sweep
    if "cache_sweep_results.json" in data:
        by_b = {}
        for p in data["cache_sweep_results.json"]["points"]:
            by_b.setdefault(p["buffers"], {})[p["kernel"]] = p
        Bs = sorted(by_b)
        ws_x = [by_b[b]["K0_vec128_scale_in"]["working_set_mib"] for b in Bs]
        k0_med = np.array([by_b[b]["K0_vec128_scale_in"]["median_ms"] for b in Bs]) * 1000
        k0_p10 = np.array([by_b[b]["K0_vec128_scale_in"]["p10_ms"] for b in Bs]) * 1000
        k0_p90 = np.array([by_b[b]["K0_vec128_scale_in"]["p90_ms"] for b in Bs]) * 1000
        k3_med = np.array([by_b[b]["K3_ieee_half2_shfl"]["median_ms"] for b in Bs]) * 1000
        k3_p10 = np.array([by_b[b]["K3_ieee_half2_shfl"]["p10_ms"] for b in Bs]) * 1000
        k3_p90 = np.array([by_b[b]["K3_ieee_half2_shfl"]["p90_ms"] for b in Bs]) * 1000
        gain = (k0_med - k3_med) / k0_med * 100

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.65))
        if data["ncu_cache"]:
            ncu_x = [r["ws_mib"] for r in data["ncu_cache"]]
            l2_hit = [r["l2_hit_pct"] for r in data["ncu_cache"]]
            dram_mb = [r["dram_read_MB"] for r in data["ncu_cache"]]
            ax1_r = ax1.twinx()
            ax1_r.spines["top"].set_visible(False)
            ax1.axvline(32.0, color=C_RED, ls="--", lw=1.1)
            l1 = ax1.plot(ncu_x, l2_hit, "o-", color=C_NAVY, lw=1.8, label="A5<1> L2 Sector Hit Rate (%)")
            l2 = ax1_r.plot(ncu_x, dram_mb, "s--", color=C_ORANGE, lw=1.8, label="A5<1> DRAM Read (MB/call)")
            ax1.set_xlim(0, 140); ax1.set_ylim(-5, 114); ax1_r.set_ylim(-0.2, 5.2)
            ax1.set_xlabel("Working Set Size (MiB)"); ax1.set_ylabel("L2 Hit Rate (%)", color=C_NAVY)
            ax1_r.set_ylabel("DRAM Read (MB)", color=C_ORANGE)
            ax1.set_title("(a) A5<1> Hardware Counters (B=1,4,6,8,10,12,16,24)")
            lines1 = l1 + l2
            ax1.legend(lines1, [l.get_label() for l in lines1], loc="center right", fontsize=7.2)

        ax2_r = ax2.twinx(); ax2_r.spines["top"].set_visible(False)
        ax2.axvline(32.0, color=C_RED, ls="--", lw=1.1)
        ax2.errorbar(ws_x, k0_med, yerr=[k0_med - k0_p10, k0_p90 - k0_med], fmt="o-", color=C_GRAY, lw=1.3, capsize=2.2, label="K0 median (P10-P90)")
        ax2.errorbar(ws_x, k3_med, yerr=[k3_med - k3_p10, k3_p90 - k3_med], fmt="s-", color=C_BLUE, lw=1.4, capsize=2.2, label="K3 median (P10-P90)")
        ax2_r.plot(ws_x, gain, "^-", color=C_TEAL, lw=1.9, label="K0->K3 Reduction (%)")
        ax2.set_xlim(0, 140); ax2.set_ylim(14, 26.5); ax2_r.set_ylim(0, 14.5)
        ax2.set_xlabel("Working Set Size (MiB)"); ax2.set_ylabel("Latency (us)")
        ax2_r.set_ylabel("Latency Reduction (%)", color=C_TEAL)
        ax2.set_title("(b) K0 vs K3 Latency & Compute Optimization Gain")
        h1, lb1 = ax2.get_legend_handles_labels(); h2, lb2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=7.0)
        fig.tight_layout()
        fig.savefig(out_dir / "fig2_cache_working_set.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig2_cache_working_set.png", bbox_inches="tight")
        plt.close(fig)

    # 3. Batch Crossover & Split-K
    if "batch_crossover_results.json" in data and "tuning_results.json" in data:
        bx = data["batch_crossover_results.json"]["batch_crossover"]
        by_m = {}
        for r in bx:
            if r["shape"] == "Llama3_gate_up":
                by_m.setdefault(r["M"], {})[r["kernel"]] = r["median_ms"]
        Ms = [1, 2, 4, 8]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6))
        ax1.plot(Ms, [by_m[m]["cublas_fp16"] for m in Ms], "o--", color=C_GRAY, lw=2.0, label="FP16 cuBLAS (Tensor Core at tested M=4,8)")
        ax1.plot(Ms, [by_m[m]["w4a16_noreuse"] for m in Ms], "^-", color=C_ORANGE, lw=1.8, label="W4A16 No Reuse")
        ax1.plot(Ms, [by_m[m]["w4a16_reuse"] for m in Ms], "s-", color=C_TEAL, lw=2.2, label="W4A16 Weight Reuse (A5<BM>)")
        ax1.set_xticks(Ms); ax1.set_xlabel("Batch Size M (gate/up)"); ax1.set_ylabel("Latency (ms)")
        ax1.set_ylim(0, 0.96); ax1.set_title("(a) Small-Batch Weight Reuse vs FP16 cuBLAS")
        ax1.legend(loc="upper left", fontsize=7.3)

        w4 = [r for r in data["tuning_results.json"]["tuning"] if r["warps"] == 4]
        Ns, sks = [64, 128, 256, 512, 4096], [2, 4, 8]
        red = {}
        for N in Ns:
            sub = {r["split_k"]: r["median_ms"] for r in w4 if r["N"] == N}
            for sk in sks:
                red[(N, sk)] = (sub[1] - sub[sk]) / sub[1] * 100
        x, w = np.arange(len(Ns)), 0.25
        for idx, (sk, col) in enumerate(zip(sks, [C_BLUE, C_TEAL, C_NAVY])):
            ys = [red[(N, sk)] for N in Ns]
            ax2.bar(x + (idx - 1) * w, ys, width=w, color=col, label=f"SK={sk}")
            for i, yv in enumerate(ys):
                if yv > 0:
                    ax2.text(x[i] + (idx - 1) * w, yv + 0.6, f"+{yv:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)
        ax2.axhline(0, color="black", lw=0.9)
        ax2.set_xticks(x); ax2.set_xticklabels([f"N={N}" for N in Ns])
        ax2.set_ylabel("Latency Reduction vs SK=1 (%)"); ax2.set_ylim(-27, 19)
        ax2.set_title("(b) Split-K Parallelism Boundary (K=14336, 4 Warps/Blk)")
        ax2.legend(loc="lower right", ncol=3, fontsize=7.4)
        fig.tight_layout()
        fig.savefig(out_dir / "fig3_batch_and_splitk.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig3_batch_and_splitk.png", bbox_inches="tight")
        plt.close(fig)

    # 4. AWQ Alpha Sweep & 4-Layer Synthetic MLP
    if "quant_and_mlp_results.json" in data:
        qm = data["quant_and_mlp_results.json"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.1, 1.0]})
        styles = [("1% x50, G=128", C_NAVY, "o-"), ("1% x20, G=128", C_BLUE, "d--"),
                  ("2% x50, G=128", C_TEAL, "s-"), ("1% x50, G=64", C_ORANGE, "^-.")]
        for item, (lbl, col, fmt) in zip(qm["awq_alpha_sweep"], styles):
            ax1.plot([p["alpha"] for p in item["curve"]], [p["mean_rel_l2"] * 100 for p in item["curve"]], fmt, color=col, lw=1.7, ms=3.5, label=lbl)
        ax1.set_xlabel("Scaling Exponent alpha"); ax1.set_ylabel("Layer Output Rel-L2 (%)")
        ax1.set_title("(a) Synthetic Outlier AWQ Alpha Sweep"); ax1.legend(loc="upper left", fontsize=7.3)

        mlp = qm["aligned_synthetic_mlp"]
        fp_m, w4_m = mlp["modes"]["FP16_PyTorch"], mlp["modes"]["W4A16_SafeAWQ"]
        ms_lbl = ["M=1", "M=2", "M=4"]
        fp_l = [fp_m["latency"][k]["median_ms"] for k in ["M1", "M2", "M4"]]
        w4_l = [w4_m["latency"][k]["median_ms"] for k in ["M1", "M2", "M4"]]
        x, w = np.arange(3), 0.34
        ax2.bar(x - w / 2, fp_l, width=w, color=C_GRAY, label=f"FP16 PyTorch ({fp_m['allocated_mb']:.1f} MiB)")
        ax2.bar(x + w / 2, w4_l, width=w, color=C_TEAL, label=f"W4A16 Uncalibrated RTN ({w4_m['allocated_mb']:.1f} MiB)")
        for i, (fv, wv) in enumerate(zip(fp_l, w4_l)):
            ax2.text(x[i] + w / 2, wv + 0.12, f"{wv:.2f}\n({fv/wv:.2f}x)", ha="center", va="bottom", fontsize=7.4, color=C_TEAL, fontweight="bold")
        ax2.set_xticks(x); ax2.set_xticklabels(ms_lbl); ax2.set_ylabel("4-Layer MLP Latency (ms)")
        ax2.set_ylim(0, 7.4); ax2.set_title(f"(b) 4-Layer Synthetic MLP (RTN Rel-L2={mlp['four_layer_rtn_rel_l2']:.4f})")
        ax2.legend(loc="lower right", fontsize=7.2)
        fig.tight_layout()
        fig.savefig(out_dir / "fig4_awq_alpha_and_mlp.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig4_awq_alpha_and_mlp.png", bbox_inches="tight")
        plt.close(fig)

    print("Saved figures to", out_dir)


def main():
    parser = argparse.ArgumentParser(description="Verify metrics and regenerate figures on CPU.")
    parser.add_argument("--input", type=pathlib.Path, default=pathlib.Path("results/original"), help="Directory with JSON/CSV results")
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("figures"), help="Output figure directory")
    parser.add_argument("--summary-only", action="store_true", help="Only print recomputed metrics without plotting")
    args = parser.parse_args()

    data = load_dataset(args.input)
    if not data:
        raise SystemExit(f"No result files found in {args.input}")
    print_summary(data)
    if not args.summary_only:
        plot_all(data, args.output)


if __name__ == "__main__":
    main()

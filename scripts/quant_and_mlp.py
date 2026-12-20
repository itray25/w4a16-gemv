import ctypes
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.resolve().parents[3]
RES_DIR = ROOT / "results" / "generated"
import sys
SAFE_DLL = ROOT / "build" / ("w4a16_safe.dll" if sys.platform == "win32" else "libw4a16_safe.so")

_lib = ctypes.CDLL(str(SAFE_DLL))
_lib.launch_awq_w4a16_gemv_safe.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_void_p,
]
_lib.launch_awq_w4a16_gemv_safe.restype = ctypes.c_int


def quantize_group_int4_interleaved(W_fp16: torch.Tensor, group_size: int = 128):
    N, K = W_fp16.shape
    ng = K // group_size
    W = W_fp16.float().view(N, ng, group_size)
    w_min = W.amin(dim=-1)
    w_max = W.amax(dim=-1)
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    zeros = torch.round(-w_min / scales).clamp(0, 15).to(torch.uint8)
    q = torch.round(W / scales.unsqueeze(-1) + zeros.float().unsqueeze(-1)).clamp(0, 15).to(torch.int32)

    q8 = q.view(N, K // 8, 8)
    packed = (
        (q8[..., 0] << 0)  | (q8[..., 2] << 4)  |
        (q8[..., 4] << 8)  | (q8[..., 6] << 12) |
        (q8[..., 1] << 16) | (q8[..., 3] << 20) |
        (q8[..., 5] << 24) | (q8[..., 7] << 28)
    ).to(torch.int32).contiguous()

    scales_h = scales.half().contiguous()
    W_deq = ((q.float() - zeros.float().unsqueeze(-1)) * scales_h.float().unsqueeze(-1)).view(N, K)
    return packed, scales_h, zeros.contiguous(), W_deq


class SafeAWQLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, group_size: int = 128):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("qweight", torch.empty((out_features, in_features // 8), dtype=torch.int32))
        self.register_buffer("scales", torch.empty((out_features, in_features // group_size), dtype=torch.float16))
        self.register_buffer("zeros", torch.empty((out_features, in_features // group_size), dtype=torch.uint8))

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128):
        mod = cls(linear.in_features, linear.out_features, group_size).to(linear.weight.device)
        qw, sc, zp, _ = quantize_group_int4_interleaved(linear.weight.data, group_size)
        mod.qweight.copy_(qw)
        mod.scales.copy_(sc)
        mod.zeros.copy_(zp)
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features).contiguous()
        M = x2d.shape[0]
        y = torch.empty((M, self.out_features), dtype=torch.float16, device=x.device)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        err = _lib.launch_awq_w4a16_gemv_safe(
            x2d.data_ptr(), self.qweight.data_ptr(), self.scales.data_ptr(),
            self.zeros.data_ptr(), y.data_ptr(),
            M, self.out_features, self.in_features, self.group_size, stream
        )
        if err != 0:
            raise RuntimeError(f"SafeAWQLinear CUDA error code: {err}")
        return y.view(*orig_shape[:-1], self.out_features)


def test_safe_dll_guards(device):
    """Verify hardened DLL rejects invalid M, K, group_size, and null pointers cleanly."""
    x = torch.randn((1, 128), dtype=torch.float16, device=device)
    qw = torch.zeros((128, 16), dtype=torch.int32, device=device)
    sc = torch.ones((128, 1), dtype=torch.float16, device=device)
    zp = torch.zeros((128, 1), dtype=torch.uint8, device=device)
    y = torch.empty((1, 128), dtype=torch.float16, device=device)
    st = torch.cuda.current_stream(device).cuda_stream

    checks = {
        "valid_M1": _lib.launch_awq_w4a16_gemv_safe(x.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp.data_ptr(), y.data_ptr(), 1, 128, 128, 128, st),
        "invalid_M3_expect_-1": _lib.launch_awq_w4a16_gemv_safe(x.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp.data_ptr(), y.data_ptr(), 3, 128, 128, 128, st),
        "invalid_K100_expect_-2": _lib.launch_awq_w4a16_gemv_safe(x.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp.data_ptr(), y.data_ptr(), 1, 128, 100, 128, st),
        "invalid_G48_expect_-3": _lib.launch_awq_w4a16_gemv_safe(x.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp.data_ptr(), y.data_ptr(), 1, 128, 128, 48, st),
        "null_ptr_expect_-4": _lib.launch_awq_w4a16_gemv_safe(0, qw.data_ptr(), sc.data_ptr(), zp.data_ptr(), y.data_ptr(), 1, 128, 128, 128, st),
    }
    print("[Safe DLL Guard Tests]", checks)
    assert checks["valid_M1"] == 0
    assert checks["invalid_M3_expect_-1"] == -1
    assert checks["invalid_K100_expect_-2"] == -2
    assert checks["invalid_G48_expect_-3"] == -3
    assert checks["null_ptr_expect_-4"] == -4
    return checks


def run_awq_alpha_sweep(device):
    """Part 1: Multi-seed AWQ alpha sweep separating calibration vs evaluation samples."""
    N, K = 2048, 4096
    alphas = [round(i * 0.05, 2) for i in range(21)]
    configs = [
        {"label": "outlier_1pct_50x_G128", "ratio": 0.01, "mag": 50.0, "G": 128},
        {"label": "outlier_1pct_20x_G128", "ratio": 0.01, "mag": 20.0, "G": 128},
        {"label": "outlier_2pct_50x_G128", "ratio": 0.02, "mag": 50.0, "G": 128},
        {"label": "outlier_1pct_50x_G64",  "ratio": 0.01, "mag": 50.0, "G": 64},
    ]
    seeds = [42, 123, 777]
    out = []

    for cfg in configs:
        step = max(1, int(round(1.0 / cfg["ratio"])))
        alpha_errs = {a: [] for a in alphas}
        kern_errs = []

        for sd in seeds:
            torch.manual_seed(sd)
            W = torch.randn((N, K), dtype=torch.float16, device=device) * 0.02
            outlier_idx = torch.arange(0, K, step, device=device)

            # Separate calibration set (64 tokens) and held-out evaluation set (32 tokens)
            X_cal = torch.randn((64, K), dtype=torch.float16, device=device) * 0.5
            X_cal[:, outlier_idx] *= cfg["mag"]
            X_eval = torch.randn((32, K), dtype=torch.float16, device=device) * 0.5
            X_eval[:, outlier_idx] *= cfg["mag"]

            Y_orig = F.linear(X_eval.float(), W.float())
            s_x = X_cal.float().abs().mean(dim=0).clamp(min=1e-4)

            for a in alphas:
                if a == 0.0:
                    s = torch.ones_like(s_x)
                else:
                    s = s_x.pow(a)
                    s = s / (s.max() * s.min()).sqrt()
                W_sc = (W.float() * s.unsqueeze(0)).half()
                qw, sc, zp, W_deq = quantize_group_int4_interleaved(W_sc, cfg["G"])
                X_ev_sc = (X_eval.float() / s.unsqueeze(0)).half()
                Y_q = F.linear(X_ev_sc.float(), W_deq.float())
                rel_l2 = ((Y_orig - Y_q).norm() / Y_orig.norm()).item()
                alpha_errs[a].append(rel_l2)

                if sd == seeds[0] and a in (0.0, 0.35):
                    # Also verify SafeAWQLinear kernel error on M=1
                    x1 = X_ev_sc[:1].contiguous()
                    y1_ref = F.linear(x1.float(), W_deq.float())
                    y1_k = torch.empty((1, N), dtype=torch.float16, device=device)
                    st = torch.cuda.current_stream(device).cuda_stream
                    err = _lib.launch_awq_w4a16_gemv_safe(
                        x1.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp.data_ptr(),
                        y1_k.data_ptr(), 1, N, K, cfg["G"], st
                    )
                    assert err == 0
                    k_rel = ((y1_ref - y1_k.float()).norm() / y1_ref.norm()).item()
                    kern_errs.append({"alpha": a, "kernel_rel_l2": round(k_rel, 6)})

        curve = []
        for a in alphas:
            vals = alpha_errs[a]
            curve.append({"alpha": a, "mean_rel_l2": round(float(np.mean(vals)), 6), "std_rel_l2": round(float(np.std(vals)), 6)})
        best = min(curve, key=lambda x: x["mean_rel_l2"])
        print(f"[AWQ Alpha Sweep] {cfg['label']}: RTN(a=0)={curve[0]['mean_rel_l2']:.4f} -> Best(a={best['alpha']})={best['mean_rel_l2']:.4f} ({curve[0]['mean_rel_l2']/best['mean_rel_l2']:.2f}x lower), a=1.0={curve[-1]['mean_rel_l2']:.4f}")
        out.append({"config": cfg, "curve": curve, "best": best, "kernel_checks": kern_errs})

    return out


class AlignedSwiGLUMLP(nn.Module):
    def __init__(self, hidden=4096, inter=14336):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.float16)
        self.up_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.float16)
        self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.float16)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def to_awq(self, group_size=128):
        awq_mlp = nn.Module()
        awq_mlp.gate_proj = SafeAWQLinear.from_linear(self.gate_proj, group_size)
        awq_mlp.up_proj = SafeAWQLinear.from_linear(self.up_proj, group_size)
        awq_mlp.down_proj = SafeAWQLinear.from_linear(self.down_proj, group_size)
        return awq_mlp


def run_aligned_mlp_bench(device):
    """Part 2: Aligned 4-Layer Synthetic Llama3-8B MLP Benchmark (same initial FP16 weights!)."""
    torch.manual_seed(42)
    num_layers, hidden, inter = 4, 4096, 14336
    fp16_layers = nn.ModuleList([AlignedSwiGLUMLP(hidden, inter) for _ in range(num_layers)]).to(device)
    for l in fp16_layers:
        for p in l.parameters():
            nn.init.normal_(p, mean=0.0, std=0.015)

    # Quantize exact same weights into SafeAWQLinear
    t0 = time.perf_counter()
    awq_layers = nn.ModuleList([l.to_awq(128) for l in fp16_layers])
    torch.cuda.synchronize()
    pack_time_s = time.perf_counter() - t0

    # Verify 4-layer output divergence (quantization + kernel combined)
    x_test = torch.randn((1, hidden), dtype=torch.float16, device=device) * 0.5
    with torch.no_grad():
        y_fp16 = x_test
        for l in fp16_layers:
            y_fp16 = l(y_fp16)
        y_awq = x_test
        for l in awq_layers:
            y_awq = l.down_proj(F.silu(l.gate_proj(y_awq)) * l.up_proj(y_awq))
    e2e_rel_l2 = ((y_fp16.float() - y_awq.float()).norm() / y_fp16.float().norm()).item()
    print(f"[Aligned 4-Layer Synthetic MLP] Quant+Pack time: {pack_time_s:.2f}s | 4-layer RTN output rel_l2 vs FP16: {e2e_rel_l2:.4f}")

    # Measure memory & interleaved latency cleanly (one model resident at a time)
    # Save state dicts on CPU briefly so VRAM stats are 100% isolated
    fp16_cpu = [l.cpu() for l in fp16_layers]
    awq_cpu = [l.cpu() for l in awq_layers]
    del fp16_layers, awq_layers, x_test, y_fp16, y_awq
    torch.cuda.empty_cache()

    results = {"num_layers": num_layers, "hidden": hidden, "inter": inter,
               "pack_time_s": round(pack_time_s, 3), "four_layer_rtn_rel_l2": round(e2e_rel_l2, 5), "modes": {}}

    for mode, mods_cpu in [("FP16_PyTorch", fp16_cpu), ("W4A16_SafeAWQ", awq_cpu)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        mods = nn.ModuleList([m.to(device) for m in mods_cpu])
        torch.cuda.synchronize()
        alloc_mb = (torch.cuda.memory_allocated() - base_alloc) / 1024**2
        res_mb = torch.cuda.memory_reserved() / 1024**2

        lat_by_m = {}
        for M in [1, 2, 4]:
            x = torch.randn((M, hidden), dtype=torch.float16, device=device)
            with torch.no_grad():
                for _ in range(5):
                    out = x
                    for l in mods:
                        out = l(out) if mode == "FP16_PyTorch" else l.down_proj(F.silu(l.gate_proj(out)) * l.up_proj(out))
                torch.cuda.synchronize()

                times = []
                st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                for _ in range(21):
                    st.record()
                    out = x
                    for l in mods:
                        out = l(out) if mode == "FP16_PyTorch" else l.down_proj(F.silu(l.gate_proj(out)) * l.up_proj(out))
                    ed.record()
                    torch.cuda.synchronize()
                    times.append(st.elapsed_time(ed))
            times.sort()
            med = times[len(times) // 2]
            sd = float(np.std(times))
            lat_by_m[f"M{M}"] = {"median_ms": round(med, 4), "std_ms": round(sd, 4),
                                 "p10_ms": round(times[2], 4), "p90_ms": round(times[18], 4)}
            print(f"  [{mode}] M={M}: med={med:.3f} ms (std={sd:.3f}) | alloc={alloc_mb:.1f} MB, reserved={res_mb:.1f} MB")

        peak_alloc_mb = (torch.cuda.max_memory_allocated() - base_alloc) / 1024**2
        peak_res_mb = torch.cuda.max_memory_reserved() / 1024**2
        results["modes"][mode] = {
            "allocated_mb": round(alloc_mb, 2),
            "reserved_mb": round(res_mb, 2),
            "peak_allocated_mb": round(peak_alloc_mb, 2),
            "peak_reserved_mb": round(peak_res_mb, 2),
            "latency": lat_by_m,
        }
        for m in mods:
            m.cpu()
        del mods
        torch.cuda.empty_cache()
        time.sleep(0.4)

    return results


def main():
    device = torch.device("cuda")
    guards = test_safe_dll_guards(device)
    alpha_sweep = run_awq_alpha_sweep(device)
    mlp_bench = run_aligned_mlp_bench(device)

    payload = {
        "safe_dll_guards": guards,
        "awq_alpha_sweep": alpha_sweep,
        "aligned_synthetic_mlp": mlp_bench,
    }
    out_path = RES_DIR / "quant_and_mlp_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()

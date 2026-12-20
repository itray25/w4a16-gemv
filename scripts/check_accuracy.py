import ctypes
import json
from pathlib import Path
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "generated"
OUT_DIR.mkdir(parents=True, exist_ok=True)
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
    W_deq_fp32 = ((q.float() - zeros.float().unsqueeze(-1)) * scales_h.float().unsqueeze(-1)).view(N, K)
    return packed, scales_h, zeros.contiguous(), W_deq_fp32


def main():
    device = torch.device("cuda")
    out = {"numerical_comparison": [], "awq_clamp_order_comparison": []}

    # 1) P0-2: Identical dequantized weights: FP32 ref vs FP16 cuBLAS vs W4A16 CUDA kernel
    N, K, G = 4096, 4096, 128
    for M in (1, 4):
        for seed in (42, 123, 777):
            torch.manual_seed(seed)
            W = torch.randn((N, K), dtype=torch.float16, device=device) * 0.02
            X = torch.randn((M, K), dtype=torch.float16, device=device) * 0.5
            qw, sc, zp, W_deq_fp32 = quantize_group_int4_interleaved(W, G)
            W_deq_fp16 = W_deq_fp32.half().contiguous()

            Y_fp32_ref = F.linear(X.float(), W_deq_fp32)
            Y_cublas_fp16 = F.linear(X, W_deq_fp16).float()
            Y_kernel = torch.empty((M, N), dtype=torch.float16, device=device)
            st = torch.cuda.current_stream(device).cuda_stream
            err = _lib.launch_awq_w4a16_gemv_safe(
                X.data_ptr(), qw.data_ptr(), sc.data_ptr(), zp.data_ptr(), Y_kernel.data_ptr(),
                M, N, K, G, st
            )
            assert err == 0
            torch.cuda.synchronize()
            Y_k_f = Y_kernel.float()

            ref_norm = Y_fp32_ref.norm().item()
            cb_rel = (Y_cublas_fp16 - Y_fp32_ref).norm().item() / ref_norm
            cb_max = (Y_cublas_fp16 - Y_fp32_ref).abs().max().item()
            k_rel = (Y_k_f - Y_fp32_ref).norm().item() / ref_norm
            k_max = (Y_k_f - Y_fp32_ref).abs().max().item()
            out["numerical_comparison"].append({
                "M": M, "seed": seed,
                "cublas_fp16_rel_l2": round(cb_rel, 7), "cublas_fp16_max_abs": round(cb_max, 7),
                "w4a16_kernel_rel_l2": round(k_rel, 7), "w4a16_kernel_max_abs": round(k_max, 7),
            })
            print(f"[Num] M={M} seed={seed}: cuBLAS_FP16 relL2={cb_rel:.3e} maxAbs={cb_max:.3e} | W4A16_Kernel relL2={k_rel:.3e} maxAbs={k_max:.3e}")

    # 2) P0-1: AWQ clamp order comparison (clamp-before-pow vs official pow-before-clamp)
    N2, K2 = 2048, 4096
    torch.manual_seed(42)
    W2 = torch.randn((N2, K2), dtype=torch.float16, device=device) * 0.02
    X_cal = torch.randn((64, K2), dtype=torch.float16, device=device) * 0.5
    X_eval = torch.randn((32, K2), dtype=torch.float16, device=device) * 0.5
    outlier_idx = torch.arange(0, K2, 100, device=device)
    X_cal[:, outlier_idx] *= 50.0
    X_eval[:, outlier_idx] *= 50.0
    Y_orig = F.linear(X_eval.float(), W2.float())
    a_raw = X_cal.float().abs().mean(dim=0)

    for a in [0.0, 0.2, 0.35, 0.5, 0.75, 0.95, 1.0]:
        # Variant A (ours): clamp before pow
        s_a = a_raw.clamp(min=1e-4).pow(a) if a > 0 else torch.ones_like(a_raw)
        if a > 0:
            s_a = s_a / (s_a.max() * s_a.min()).sqrt()
        # Variant B (official llm-awq auto_scale.py): pow before clamp
        s_b = a_raw.pow(a).clamp(min=1e-4) if a > 0 else torch.ones_like(a_raw)
        if a > 0:
            s_b = s_b / (s_b.max() * s_b.min()).sqrt()

        _, _, _, Wd_a = quantize_group_int4_interleaved((W2.float() * s_a.unsqueeze(0)).half(), 128)
        _, _, _, Wd_b = quantize_group_int4_interleaved((W2.float() * s_b.unsqueeze(0)).half(), 128)
        e_a = ((Y_orig - F.linear((X_eval.float() / s_a.unsqueeze(0)).half().float(), Wd_a)).norm() / Y_orig.norm()).item()
        e_b = ((Y_orig - F.linear((X_eval.float() / s_b.unsqueeze(0)).half().float(), Wd_b)).norm() / Y_orig.norm()).item()
        max_s_diff = (s_a - s_b).abs().max().item()
        out["awq_clamp_order_comparison"].append({
            "alpha": a, "ours_clamp_then_pow_rel_l2": round(e_a, 6),
            "official_pow_then_clamp_rel_l2": round(e_b, 6),
            "max_scale_diff": round(max_s_diff, 8),
        })
        print(f"[AWQ Clamp] alpha={a:.2f}: ours={e_a*100:.3f}% vs official={e_b*100:.3f}% (max|s_a-s_b|={max_s_diff:.2e})")

    (OUT_DIR / "numerical_and_awq_check.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print("Saved numerical & AWQ clamp comparison to", OUT_DIR / "numerical_and_awq_check.json")


if __name__ == "__main__":
    main()

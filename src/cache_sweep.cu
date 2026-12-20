// Research A: Working-Set Cache Sweep Experiment
// Fixed single-kernel shape: M=1, N=2048, K=4096, G=128
//   Weight (INT4):      2048 * 4096 / 2     = 4,194,304 B (4.00 MiB)
//   Scales (FP16):      2048 * 32 * 2       =   131,072 B (0.125 MiB)
//   Zeros  (uint8):     2048 * 32 * 1       =    65,536 B (0.0625 MiB)
//   Total per buffer:                       = 4,390,912 B (~4.19 MiB)
//
// By rotating across B in {1, 2, 4, 6, 8, 12, 16, 24, 32} independent distinct
// weight buffers, total working set sweeps ~4.2 MiB -> 134.0 MiB across RTX 4060's
// 32 MiB L2 cache while keeping M, N, K, Grid, Block, and FLOPs 100% CONSTANT!
//
// Compares 4 isolated kernels in interleaved order:
//   K0: A2_vec128_scale_in  (128-bit coalesced load, FP32 unpack, scale inside, smem reduce)
//   K1: A3_scale_hoist      (+ hoist scale multiplication per 32 weights)
//   K2: A4_ieee_half2       (+ interleaved layout + IEEE-754 0x64006400 + half2 SIMD)
//   K3: A5_warp_shfl        (+ Warp Shuffle __shfl_down_sync replacing smem reduce)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <iomanip>
#include <thread>
#include <chrono>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

constexpr int WARPS_PER_BLOCK = 4;

__global__ void k0_vec128_scale_in(const half* __restrict__ X,
                                   const uint32_t* __restrict__ qw,
                                   const half* __restrict__ sc,
                                   const uint8_t* __restrict__ zp,
                                   half* __restrict__ Y,
                                   int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (n >= N) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw + (size_t)n * (K / 8));
    int ng = K / G;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    int nv = K / 32;
    float acc = 0.0f;
    for (int v = lid; v < nv; v += 32) {
        uint4 p4 = wv[v];
        int kb = v * 32;
        int g = kb / G;
        float s = __half2float(sr[g]), z = (float)zr[g];
        const float4* xv = reinterpret_cast<const float4*>(X + kb);
        uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 xj = xv[j];
            const half* xh = reinterpret_cast<const half*>(&xj);
            uint32_t w = words[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (((float)((w >> (4 * i)) & 0xF) - z) * s) * __half2float(xh[i]);
            }
        }
    }
    __shared__ float smem[WARPS_PER_BLOCK][32];
    smem[wid][lid] = acc;
    __syncwarp();
    for (int off = 16; off > 0; off >>= 1) {
        if (lid < off) smem[wid][lid] += smem[wid][lid + off];
        __syncwarp();
    }
    if (lid == 0) Y[n] = __float2half(smem[wid][0]);
}

__global__ void k1_scale_hoist(const half* __restrict__ X,
                               const uint32_t* __restrict__ qw,
                               const half* __restrict__ sc,
                               const uint8_t* __restrict__ zp,
                               half* __restrict__ Y,
                               int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (n >= N) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw + (size_t)n * (K / 8));
    int ng = K / G;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    int nv = K / 32;
    float acc = 0.0f;
    for (int v = lid; v < nv; v += 32) {
        uint4 p4 = wv[v];
        int kb = v * 32;
        int g = kb / G;
        float s = __half2float(sr[g]), z = (float)zr[g];
        const float4* xv = reinterpret_cast<const float4*>(X + kb);
        uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
        float ls = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 xj = xv[j];
            const half* xh = reinterpret_cast<const half*>(&xj);
            uint32_t w = words[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ls += ((float)((w >> (4 * i)) & 0xF) - z) * __half2float(xh[i]);
            }
        }
        acc += ls * s;
    }
    __shared__ float smem[WARPS_PER_BLOCK][32];
    smem[wid][lid] = acc;
    __syncwarp();
    for (int off = 16; off > 0; off >>= 1) {
        if (lid < off) smem[wid][lid] += smem[wid][lid + off];
        __syncwarp();
    }
    if (lid == 0) Y[n] = __float2half(smem[wid][0]);
}

__device__ __forceinline__ float dot8_ieee(uint32_t q, const half2* xh2, half2 bias2) {
    uint32_t h01 = ((q      ) & 0x000F000Fu) | 0x64006400u;
    uint32_t h23 = ((q >>  4) & 0x000F000Fu) | 0x64006400u;
    uint32_t h45 = ((q >>  8) & 0x000F000Fu) | 0x64006400u;
    uint32_t h67 = ((q >> 12) & 0x000F000Fu) | 0x64006400u;
    half2 s = __hmul2(__hsub2(*reinterpret_cast<half2*>(&h01), bias2), xh2[0]);
    s = __hfma2(__hsub2(*reinterpret_cast<half2*>(&h23), bias2), xh2[1], s);
    s = __hfma2(__hsub2(*reinterpret_cast<half2*>(&h45), bias2), xh2[2], s);
    s = __hfma2(__hsub2(*reinterpret_cast<half2*>(&h67), bias2), xh2[3], s);
    float2 f2 = __half22float2(s);
    return f2.x + f2.y;
}

__global__ void k2_ieee_half2_smem(const half* __restrict__ X,
                                   const uint32_t* __restrict__ qw_inter,
                                   const half* __restrict__ sc,
                                   const uint8_t* __restrict__ zp,
                                   half* __restrict__ Y,
                                   int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (n >= N) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw_inter + (size_t)n * (K / 8));
    int ng = K / G;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    int nv = K / 32;
    float acc = 0.0f;
    for (int v = lid; v < nv; v += 32) {
        uint4 p4 = wv[v];
        int kb = v * 32;
        int g = kb / G;
        float s = __half2float(sr[g]);
        half2 b2 = __half2half2(__float2half(1024.0f + (float)zr[g]));
        const float4* xv = reinterpret_cast<const float4*>(X + kb);
        float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
        float ls = dot8_ieee(p4.x, reinterpret_cast<const half2*>(&x0), b2)
                 + dot8_ieee(p4.y, reinterpret_cast<const half2*>(&x1), b2)
                 + dot8_ieee(p4.z, reinterpret_cast<const half2*>(&x2), b2)
                 + dot8_ieee(p4.w, reinterpret_cast<const half2*>(&x3), b2);
        acc += ls * s;
    }
    __shared__ float smem[WARPS_PER_BLOCK][32];
    smem[wid][lid] = acc;
    __syncwarp();
    for (int off = 16; off > 0; off >>= 1) {
        if (lid < off) smem[wid][lid] += smem[wid][lid + off];
        __syncwarp();
    }
    if (lid == 0) Y[n] = __float2half(smem[wid][0]);
}

__global__ void k3_ieee_half2_shfl(const half* __restrict__ X,
                                   const uint32_t* __restrict__ qw_inter,
                                   const half* __restrict__ sc,
                                   const uint8_t* __restrict__ zp,
                                   half* __restrict__ Y,
                                   int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
    if (n >= N) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw_inter + (size_t)n * (K / 8));
    int ng = K / G;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    int nv = K / 32;
    float acc = 0.0f;
    for (int v = lid; v < nv; v += 32) {
        uint4 p4 = wv[v];
        int kb = v * 32;
        int g = kb / G;
        float s = __half2float(sr[g]);
        half2 b2 = __half2half2(__float2half(1024.0f + (float)zr[g]));
        const float4* xv = reinterpret_cast<const float4*>(X + kb);
        float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
        float ls = dot8_ieee(p4.x, reinterpret_cast<const half2*>(&x0), b2)
                 + dot8_ieee(p4.y, reinterpret_cast<const half2*>(&x1), b2)
                 + dot8_ieee(p4.z, reinterpret_cast<const half2*>(&x2), b2)
                 + dot8_ieee(p4.w, reinterpret_cast<const half2*>(&x3), b2);
        acc += ls * s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
    if (lid == 0) Y[n] = __float2half(acc);
}

struct Stats { double med, mean, sd, p10, p90; };

Stats summarize(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    int n = (int)v.size();
    double mean = std::accumulate(v.begin(), v.end(), 0.0) / n;
    double var = 0.0;
    for (double x : v) var += (x - mean) * (x - mean);
    return {v[n / 2], mean, std::sqrt(var / n), v[(int)(n * 0.1)], v[std::min(n - 1, (int)(n * 0.9))]};
}

int main() {
    const int N = 2048, K = 4096, G = 128;
    const int MAX_BUFS = 32; // 32 * 4.19 MiB = 134 MiB (> 4x 32 MiB L2)
    const size_t qw_elems = (size_t)N * (K / 8);
    const size_t meta_elems = (size_t)N * (K / G);
    const double bytes_per_call = (double)(qw_elems * 4 + meta_elems * 2 + meta_elems * 1 + K * 2 + N * 2);
    const double mib_per_buf = (double)(qw_elems * 4 + meta_elems * 2 + meta_elems * 1) / (1024.0 * 1024.0);

    printf("=== Research A: Working-Set Cache Sweep ===\n");
    printf("Fixed shape: M=1, N=%d, K=%d, G=%d | Per-buffer footprint: %.3f MiB\n", N, K, G, mib_per_buf);

    // Allocate contiguous pool of MAX_BUFS independent buffers on GPU
    uint32_t *d_qw_std = nullptr, *d_qw_inter = nullptr;
    half *d_sc = nullptr, *d_X = nullptr, *d_Y = nullptr;
    uint8_t *d_zp = nullptr;

    CUDA_CHECK(cudaMalloc(&d_qw_std, (size_t)MAX_BUFS * qw_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_qw_inter, (size_t)MAX_BUFS * qw_elems * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, (size_t)MAX_BUFS * meta_elems * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_zp, (size_t)MAX_BUFS * meta_elems * sizeof(uint8_t)));
    CUDA_CHECK(cudaMalloc(&d_X, K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_Y, N * sizeof(half)));

    // Initialize distinct non-zero data across buffers
    std::vector<uint32_t> h_qw(qw_elems, 0x3A5C1E79u);
    std::vector<half> h_sc(meta_elems, __float2half(0.01f));
    std::vector<uint8_t> h_zp(meta_elems, 8);
    std::vector<half> h_X(K, __float2half(0.25f));
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), K * sizeof(half), cudaMemcpyHostToDevice));
    for (int b = 0; b < MAX_BUFS; ++b) {
        h_qw[0] = 0x3A5C1E79u ^ (uint32_t)(b * 2654435761u);
        CUDA_CHECK(cudaMemcpy(d_qw_std + (size_t)b * qw_elems, h_qw.data(), qw_elems * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qw_inter + (size_t)b * qw_elems, h_qw.data(), qw_elems * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc + (size_t)b * meta_elems, h_sc.data(), meta_elems * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_zp + (size_t)b * meta_elems, h_zp.data(), meta_elems * sizeof(uint8_t), cudaMemcpyHostToDevice));
    }

    std::vector<int> buf_counts = {1, 2, 4, 6, 8, 10, 12, 16, 24, 32};
    const char* knames[4] = {"K0_vec128_scale_in", "K1_scale_hoist", "K2_ieee_half2_smem", "K3_ieee_half2_shfl"};

    dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    dim3 block(WARPS_PER_BLOCK * 32);

    // Brief GPU P0 ramp-up
    for (int i = 0; i < 50; ++i) {
        k3_ieee_half2_shfl<<<grid, block>>>(d_X, d_qw_inter, d_sc, d_zp, d_Y, N, K, G);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::ofstream ofs("results/generated/cache_sweep_results.json");
    ofs << "{\n  \"fixed_shape\": {\"M\": 1, \"N\": " << N << ", \"K\": " << K << ", \"G\": " << G
        << ", \"mib_per_buf\": " << std::fixed << std::setprecision(4) << mib_per_buf << "},\n  \"points\": [\n";
    bool first = true;

    cudaEvent_t st, ed;
    CUDA_CHECK(cudaEventCreate(&st));
    CUDA_CHECK(cudaEventCreate(&ed));

    for (int B : buf_counts) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        double ws_mib = B * mib_per_buf;
        printf("\n--- Working Set: B=%2d buffers (%.2f MiB) ---\n", B, ws_mib);

        // Interleaved rounds: 21 independent trials per kernel; each trial runs 32 rotated launches
        const int TRIALS = 21;
        const int LAUNCHES_PER_TRIAL = 32;
        std::vector<double> samples[4];

        for (int t = 0; t < TRIALS; ++t) {
            // Rotate kernel order per trial to cancel thermal/clock drift
            for (int k_off = 0; k_off < 4; ++k_off) {
                int kid = (k_off + t) % 4;
                // Warm the working set for this kernel
                for (int w = 0; w < B; ++w) {
                    int bi = w % B;
                    const uint32_t* qw_ptr = (kid < 2 ? d_qw_std : d_qw_inter) + (size_t)bi * qw_elems;
                    const half* sc_ptr = d_sc + (size_t)bi * meta_elems;
                    const uint8_t* zp_ptr = d_zp + (size_t)bi * meta_elems;
                    if (kid == 0) k0_vec128_scale_in<<<grid, block>>>(d_X, qw_ptr, sc_ptr, zp_ptr, d_Y, N, K, G);
                    else if (kid == 1) k1_scale_hoist<<<grid, block>>>(d_X, qw_ptr, sc_ptr, zp_ptr, d_Y, N, K, G);
                    else if (kid == 2) k2_ieee_half2_smem<<<grid, block>>>(d_X, qw_ptr, sc_ptr, zp_ptr, d_Y, N, K, G);
                    else k3_ieee_half2_shfl<<<grid, block>>>(d_X, qw_ptr, sc_ptr, zp_ptr, d_Y, N, K, G);
                }
                CUDA_CHECK(cudaDeviceSynchronize());

                CUDA_CHECK(cudaEventRecord(st));
                for (int r = 0; r < LAUNCHES_PER_TRIAL; ++r) {
                    int bi = r % B;
                    const uint32_t* qw_ptr = (kid < 2 ? d_qw_std : d_qw_inter) + (size_t)bi * qw_elems;
                    const half* sc_ptr = d_sc + (size_t)bi * meta_elems;
                    const uint8_t* zp_ptr = d_zp + (size_t)bi * meta_elems;
                    if (kid == 0) k0_vec128_scale_in<<<grid, block>>>(d_X, qw_ptr, sc_ptr, zp_ptr, d_Y, N, K, G);
                    else if (kid == 1) k1_scale_hoist<<<grid, block>>>(d_X, qw_ptr, sc_ptr, zp_ptr, d_Y, N, K, G);
                    else if (kid == 2) k2_ieee_half2_smem<<<grid, block>>>(d_X, qw_ptr, sc_ptr, zp_ptr, d_Y, N, K, G);
                    else k3_ieee_half2_shfl<<<grid, block>>>(d_X, qw_ptr, sc_ptr, zp_ptr, d_Y, N, K, G);
                }
                CUDA_CHECK(cudaEventRecord(ed));
                CUDA_CHECK(cudaEventSynchronize(ed));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, st, ed));
                samples[kid].push_back((double)ms / LAUNCHES_PER_TRIAL);
            }
        }

        Stats s0 = summarize(samples[0]);
        for (int kid = 0; kid < 4; ++kid) {
            Stats sk = summarize(samples[kid]);
            double bw = bytes_per_call / (sk.med / 1000.0) / 1e9;
            double gain_pct = (s0.med - sk.med) / s0.med * 100.0;
            printf("  %-20s | med=%7.4f ms (std=%.4f, p10=%.4f, p90=%.4f) | %6.1f GB/s | vs K0: %+5.2f%%\n",
                   knames[kid], sk.med, sk.sd, sk.p10, sk.p90, bw, gain_pct);
            if (!first) ofs << ",\n";
            first = false;
            ofs << "    {\"buffers\": " << B << ", \"working_set_mib\": " << std::setprecision(3) << ws_mib
                << ", \"kernel\": \"" << knames[kid]
                << "\", \"median_ms\": " << std::setprecision(6) << sk.med
                << ", \"mean_ms\": " << sk.mean << ", \"std_ms\": " << sk.sd
                << ", \"p10_ms\": " << sk.p10 << ", \"p90_ms\": " << sk.p90
                << ", \"eff_bw_gbps\": " << std::setprecision(2) << bw
                << ", \"gain_vs_k0_pct\": " << std::setprecision(3) << gain_pct << "}";
        }
    }

    ofs << "\n  ]\n}\n";
    ofs.close();
    CUDA_CHECK(cudaEventDestroy(st));
    CUDA_CHECK(cudaEventDestroy(ed));
    CUDA_CHECK(cudaFree(d_qw_std)); CUDA_CHECK(cudaFree(d_qw_inter));
    CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_zp));
    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y));
    printf("\nSaved results/generated/cache_sweep_results.json\n");
    return 0;
}

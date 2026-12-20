// Research B: Hardware & Shape-Aware Kernel Config Tuning + Interleaved Batch Crossover
// Part 1: Sweep WARPS_PER_BLOCK in {2, 4, 8} and Split-K in {1, 2, 4, 8} across
//         N in {64, 128, 256, 512, 4096}, K = 14336 (Cold-L2, interleaved order).
// Part 2: Fair interleaved Batch Crossover (M in {1, 2, 4, 8}) across 3 real LLM shapes:
//         Llama3-8B q_proj (4096x4096), gate_up (14336x4096), down_proj (4096x14336).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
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

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t st = (call);                                            \
        if (st != CUBLAS_STATUS_SUCCESS) {                                     \
            fprintf(stderr, "cuBLAS Error at %s:%d: %d\n", __FILE__, __LINE__, \
                    (int)st);                                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

__global__ void l2_flush_kernel(uint32_t* __restrict__ buf, size_t n, uint32_t val) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) buf[i] = val + (uint32_t)i;
}

__global__ void fp32_to_fp16_kernel(const float* src, half* dst, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] = __float2half(src[idx]);
}

template <int WARPS, int BM>
__global__ void w4a16_tuned_kernel(const half* __restrict__ X,
                                   const uint32_t* __restrict__ qw_inter,
                                   const half* __restrict__ sc,
                                   const uint8_t* __restrict__ zp,
                                   float* __restrict__ Y_fp32,
                                   half* __restrict__ Y_fp16,
                                   int N, int K, int G, int split_k) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS + wid;
    int split_id = blockIdx.y;
    if (n >= N) return;

    int nv = K / 32;
    int vps = (nv + split_k - 1) / split_k;
    int vs = split_id * vps;
    int ve = min(vs + vps, nv);

    const uint4* wv = reinterpret_cast<const uint4*>(qw_inter + (size_t)n * (K / 8));
    int ng = K / G;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    #pragma unroll 2
    for (int v = vs + lid; v < ve; v += 32) {
        uint4 p4 = __ldg(&wv[v]);
        int kb = v * 32;
        int g = kb / G;
        float s = __half2float(__ldg(&sr[g]));
        half2 b2 = __half2half2(__float2half(1024.0f + (float)__ldg(&zr[g])));

        uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
        float gacc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) gacc[m] = 0.0f;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t q = words[j];
            uint32_t h01 = ((q      ) & 0x000F000Fu) | 0x64006400u;
            uint32_t h23 = ((q >>  4) & 0x000F000Fu) | 0x64006400u;
            uint32_t h45 = ((q >>  8) & 0x000F000Fu) | 0x64006400u;
            uint32_t h67 = ((q >> 12) & 0x000F000Fu) | 0x64006400u;
            half2 w01 = __hsub2(*reinterpret_cast<half2*>(&h01), b2);
            half2 w23 = __hsub2(*reinterpret_cast<half2*>(&h23), b2);
            half2 w45 = __hsub2(*reinterpret_cast<half2*>(&h45), b2);
            half2 w67 = __hsub2(*reinterpret_cast<half2*>(&h67), b2);
            int ksub = kb + j * 8;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                float4 xv = *reinterpret_cast<const float4*>(X + (size_t)m * K + ksub);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                half2 s2 = __hmul2(w01, xh[0]);
                s2 = __hfma2(w23, xh[1], s2);
                s2 = __hfma2(w45, xh[2], s2);
                s2 = __hfma2(w67, xh[3], s2);
                float2 f2 = __half22float2(s2);
                gacc[m] += f2.x + f2.y;
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] += gacc[m] * s;
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float val = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xFFFFFFFF, val, off);
        if (lid == 0) {
            if (split_k == 1) Y_fp16[(size_t)m * N + n] = __float2half(val);
            else atomicAdd(&Y_fp32[(size_t)m * N + n], val);
        }
    }
}

// No-reuse kernel for fair batch comparison (blockIdx.y = m)
__global__ void w4a16_noreuse_kernel(const half* __restrict__ X,
                                     const uint32_t* __restrict__ qw_inter,
                                     const half* __restrict__ sc,
                                     const uint8_t* __restrict__ zp,
                                     half* __restrict__ Y,
                                     int M, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * 4 + wid;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw_inter + (size_t)n * (K / 8));
    const half* xr = X + (size_t)m * K;
    int ng = K / G;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    int nv = K / 32;
    float acc = 0.0f;
    #pragma unroll 2
    for (int v = lid; v < nv; v += 32) {
        uint4 p4 = __ldg(&wv[v]);
        int kb = v * 32;
        int g = kb / G;
        float s = __half2float(__ldg(&sr[g]));
        half2 b2 = __half2half2(__float2half(1024.0f + (float)__ldg(&zr[g])));
        uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
        float gacc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t q = words[j];
            uint32_t h01 = ((q      ) & 0x000F000Fu) | 0x64006400u;
            uint32_t h23 = ((q >>  4) & 0x000F000Fu) | 0x64006400u;
            uint32_t h45 = ((q >>  8) & 0x000F000Fu) | 0x64006400u;
            uint32_t h67 = ((q >> 12) & 0x000F000Fu) | 0x64006400u;
            float4 xv = *reinterpret_cast<const float4*>(xr + kb + j * 8);
            const half2* xh = reinterpret_cast<const half2*>(&xv);
            half2 s2 = __hmul2(__hsub2(*reinterpret_cast<half2*>(&h01), b2), xh[0]);
            s2 = __hfma2(__hsub2(*reinterpret_cast<half2*>(&h23), b2), xh[1], s2);
            s2 = __hfma2(__hsub2(*reinterpret_cast<half2*>(&h45), b2), xh[2], s2);
            s2 = __hfma2(__hsub2(*reinterpret_cast<half2*>(&h67), b2), xh[3], s2);
            float2 f2 = __half22float2(s2);
            gacc += f2.x + f2.y;
        }
        acc += gacc * s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
    if (lid == 0) Y[(size_t)m * N + n] = __float2half(acc);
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
    const size_t flush_bytes = 64ULL * 1024ULL * 1024ULL;
    const size_t flush_elems = flush_bytes / sizeof(uint32_t);
    uint32_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    cudaEvent_t st, ed;
    CUDA_CHECK(cudaEventCreate(&st));
    CUDA_CHECK(cudaEventCreate(&ed));

    // =========================================================================
    // PART 1: Kernel Config Tuning (WARPS_PER_BLOCK & Split-K) across N
    // =========================================================================
    printf("=== PART 1: KERNEL CONFIG TUNING (WARPS & SPLIT-K, K=14336, M=1, Cold-L2) ===\n");
    std::ofstream ofs_t("results/generated/tuning_results.json");
    ofs_t << "{\n  \"tuning\": [\n";
    bool first_t = true;

    const int K_tune = 14336, G = 128;
    std::vector<int> N_list = {64, 128, 256, 512, 4096};
    struct Cfg { int warps; int sk; std::string name; };
    std::vector<Cfg> cfgs = {
        {2, 1, "W2_SK1"}, {4, 1, "W4_SK1"}, {8, 1, "W8_SK1"},
        {4, 2, "W4_SK2"}, {4, 4, "W4_SK4"}, {4, 8, "W4_SK8"},
        {2, 4, "W2_SK4"},
    };

    for (int N : N_list) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        printf("\n--- N=%d, K=%d (M=1, Cold-L2) ---\n", N, K_tune);
        uint32_t *d_qw; half *d_sc, *d_X, *d_Y; uint8_t *d_zp; float *d_Y32;
        CUDA_CHECK(cudaMalloc(&d_qw, (size_t)N * (K_tune / 8) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sc, (size_t)N * (K_tune / G) * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_zp, (size_t)N * (K_tune / G) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_X, K_tune * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Y, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Y32, N * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_qw, 0x5A, (size_t)N * (K_tune / 8) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_sc, 0x3C, (size_t)N * (K_tune / G) * sizeof(half)));
        CUDA_CHECK(cudaMemset(d_zp, 8, (size_t)N * (K_tune / G) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(d_X, 0x34, K_tune * sizeof(half)));

        const int TRIALS = 17;
        std::vector<std::vector<double>> samples(cfgs.size());
        auto launch_cfg = [&](const Cfg& c) {
            if (c.sk > 1) CUDA_CHECK(cudaMemsetAsync(d_Y32, 0, N * sizeof(float)));
            dim3 g((N + c.warps - 1) / c.warps, c.sk);
            int th = c.warps * 32;
            if (c.warps == 2) w4a16_tuned_kernel<2, 1><<<g, th>>>(d_X, d_qw, d_sc, d_zp, d_Y32, d_Y, N, K_tune, G, c.sk);
            else if (c.warps == 4) w4a16_tuned_kernel<4, 1><<<g, th>>>(d_X, d_qw, d_sc, d_zp, d_Y32, d_Y, N, K_tune, G, c.sk);
            else w4a16_tuned_kernel<8, 1><<<g, th>>>(d_X, d_qw, d_sc, d_zp, d_Y32, d_Y, N, K_tune, G, c.sk);
            if (c.sk > 1) fp32_to_fp16_kernel<<<(N + 255) / 256, 256>>>(d_Y32, d_Y, N);
        };

        // Warmup
        for (int i = 0; i < 4; ++i) for (const auto& c : cfgs) launch_cfg(c);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Interleaved trials
        for (int t = 0; t < TRIALS; ++t) {
            for (size_t ci = 0; ci < cfgs.size(); ++ci) {
                size_t idx = (ci + t) % cfgs.size();
                l2_flush_kernel<<<1024, 256>>>(d_flush, flush_elems, (uint32_t)(t * 17 + idx));
                CUDA_CHECK(cudaEventRecord(st));
                launch_cfg(cfgs[idx]);
                CUDA_CHECK(cudaEventRecord(ed));
                CUDA_CHECK(cudaEventSynchronize(ed));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, st, ed));
                samples[idx].push_back(ms);
            }
        }

        double bytes = (double)((size_t)N * (K_tune / 2) + (size_t)N * (K_tune / G) * 3 + K_tune * 2 + N * 2);
        for (size_t ci = 0; ci < cfgs.size(); ++ci) {
            Stats s = summarize(samples[ci]);
            double bw = bytes / (s.med / 1000.0) / 1e9;
            printf("  %-8s | med=%7.4f ms (std=%.4f, p10=%.4f, p90=%.4f) | %6.1f GB/s\n",
                   cfgs[ci].name.c_str(), s.med, s.sd, s.p10, s.p90, bw);
            if (!first_t) ofs_t << ",\n";
            first_t = false;
            ofs_t << "    {\"N\": " << N << ", \"K\": " << K_tune << ", \"warps\": " << cfgs[ci].warps
                  << ", \"split_k\": " << cfgs[ci].sk << ", \"cfg\": \"" << cfgs[ci].name
                  << "\", \"median_ms\": " << std::fixed << std::setprecision(6) << s.med
                  << ", \"std_ms\": " << s.sd << ", \"p10_ms\": " << s.p10 << ", \"p90_ms\": " << s.p90
                  << ", \"eff_bw_gbps\": " << std::setprecision(2) << bw << "}";
        }
        CUDA_CHECK(cudaFree(d_qw)); CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_zp));
        CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y)); CUDA_CHECK(cudaFree(d_Y32));
    }
    ofs_t << "\n  ]\n}\n";
    ofs_t.close();

    // =========================================================================
    // PART 2: Fair Interleaved Batch Crossover (M in {1, 2, 4, 8}) across 3 LLM shapes
    // =========================================================================
    printf("\n=== PART 2: INTERLEAVED BATCH CROSSOVER (M=1,2,4,8, Cold-L2) ===\n");
    std::ofstream ofs_b("results/generated/batch_crossover_results.json");
    ofs_b << "{\n  \"batch_crossover\": [\n";
    bool first_b = true;

    struct BShape { std::string name; int N, K; };
    std::vector<BShape> bshapes = {
        {"Llama3_q_proj",    4096,  4096},
        {"Llama3_gate_up",  14336,  4096},
        {"Llama3_down_proj", 4096, 14336},
    };
    std::vector<int> M_list = {1, 2, 4, 8};

    for (const auto& sh : bshapes) {
        for (int M : M_list) {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            printf("\n--- %s (M=%d, N=%d, K=%d, Cold-L2) ---\n", sh.name.c_str(), M, sh.N, sh.K);
            uint32_t *d_qw; half *d_W, *d_sc, *d_X, *d_Y; uint8_t *d_zp; float *d_Y32;
            CUDA_CHECK(cudaMalloc(&d_qw, (size_t)sh.N * (sh.K / 8) * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_W, (size_t)sh.N * sh.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_sc, (size_t)sh.N * (sh.K / G) * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_zp, (size_t)sh.N * (sh.K / G) * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_X, (size_t)M * sh.K * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_Y, (size_t)M * sh.N * sizeof(half)));
            CUDA_CHECK(cudaMalloc(&d_Y32, (size_t)M * sh.N * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_qw, 0x5A, (size_t)sh.N * (sh.K / 8) * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_W, 0x34, (size_t)sh.N * sh.K * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_sc, 0x3C, (size_t)sh.N * (sh.K / G) * sizeof(half)));
            CUDA_CHECK(cudaMemset(d_zp, 8, (size_t)sh.N * (sh.K / G) * sizeof(uint8_t)));
            CUDA_CHECK(cudaMemset(d_X, 0x34, (size_t)M * sh.K * sizeof(half)));

            const char* klabels[3] = {"cublas_fp16", "w4a16_noreuse", "w4a16_reuse"};
            std::vector<double> samples[3];
            float alpha = 1.0f, beta = 0.0f;

            auto launch_k = [&](int kid) {
                if (kid == 0) {
                    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        sh.N, M, sh.K, &alpha, d_W, CUDA_R_16F, sh.K,
                        d_X, CUDA_R_16F, sh.K, &beta, d_Y, CUDA_R_16F, sh.N,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                } else if (kid == 1) {
                    w4a16_noreuse_kernel<<<dim3((sh.N + 3) / 4, M), 128>>>(d_X, d_qw, d_sc, d_zp, d_Y, M, sh.N, sh.K, G);
                } else {
                    dim3 g((sh.N + 3) / 4, 1);
                    if (M == 1) w4a16_tuned_kernel<4, 1><<<g, 128>>>(d_X, d_qw, d_sc, d_zp, d_Y32, d_Y, sh.N, sh.K, G, 1);
                    else if (M == 2) w4a16_tuned_kernel<4, 2><<<g, 128>>>(d_X, d_qw, d_sc, d_zp, d_Y32, d_Y, sh.N, sh.K, G, 1);
                    else if (M == 4) w4a16_tuned_kernel<4, 4><<<g, 128>>>(d_X, d_qw, d_sc, d_zp, d_Y32, d_Y, sh.N, sh.K, G, 1);
                    else w4a16_tuned_kernel<4, 8><<<g, 128>>>(d_X, d_qw, d_sc, d_zp, d_Y32, d_Y, sh.N, sh.K, G, 1);
                }
            };

            for (int w = 0; w < 4; ++w) for (int k = 0; k < 3; ++k) launch_k(k);
            CUDA_CHECK(cudaDeviceSynchronize());

            const int TRIALS = 19;
            for (int t = 0; t < TRIALS; ++t) {
                for (int ko = 0; ko < 3; ++ko) {
                    int kid = (ko + t) % 3;
                    l2_flush_kernel<<<1024, 256>>>(d_flush, flush_elems, (uint32_t)(t * 7 + kid));
                    CUDA_CHECK(cudaEventRecord(st));
                    launch_k(kid);
                    CUDA_CHECK(cudaEventRecord(ed));
                    CUDA_CHECK(cudaEventSynchronize(ed));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, st, ed));
                    samples[kid].push_back(ms);
                }
            }

            double flops = 2.0 * (double)M * sh.N * sh.K;
            for (int kid = 0; kid < 3; ++kid) {
                Stats s = summarize(samples[kid]);
                double gf = flops / (s.med / 1000.0) / 1e9;
                printf("  %-16s | med=%7.4f ms (std=%.4f, p10=%.4f, p90=%.4f) | %7.1f GFLOP/s\n",
                       klabels[kid], s.med, s.sd, s.p10, s.p90, gf);
                if (!first_b) ofs_b << ",\n";
                first_b = false;
                ofs_b << "    {\"shape\": \"" << sh.name << "\", \"M\": " << M << ", \"N\": " << sh.N << ", \"K\": " << sh.K
                      << ", \"kernel\": \"" << klabels[kid]
                      << "\", \"median_ms\": " << std::fixed << std::setprecision(6) << s.med
                      << ", \"std_ms\": " << s.sd << ", \"p10_ms\": " << s.p10 << ", \"p90_ms\": " << s.p90
                      << ", \"gflops\": " << std::setprecision(2) << gf << "}";
            }

            CUDA_CHECK(cudaFree(d_qw)); CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_sc));
            CUDA_CHECK(cudaFree(d_zp)); CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y));
            CUDA_CHECK(cudaFree(d_Y32));
        }
    }
    ofs_b << "\n  ]\n}\n";
    ofs_b.close();

    CUDA_CHECK(cudaEventDestroy(st));
    CUDA_CHECK(cudaEventDestroy(ed));
    CUDA_CHECK(cudaFree(d_flush));
    CUBLAS_CHECK(cublasDestroy(handle));
    printf("\nSaved tuning_results.json and batch_crossover_results.json\n");
    return 0;
}

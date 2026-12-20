#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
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

// ============================================================================
// TEST A: Exhaustive IEEE-754 0x64006400 Bit-Exactness Verification (256 cases)
// ============================================================================
__global__ void test_ieee_0x6400_kernel(float* out_diff) {
    int idx = threadIdx.x; // 0..255 -> q = idx / 16, z = idx % 16
    uint32_t q = idx / 16;
    uint32_t z = idx % 16;

    // Pack (q, q) into low & high 16-bit lanes
    uint32_t packed = q | (q << 16);
    uint32_t h_u = (packed & 0x000F000Fu) | 0x64006400u;
    half2 bias2 = __half2half2(__float2half(1024.0f + (float)z));
    half2 res = __hsub2(*reinterpret_cast<half2*>(&h_u), bias2);
    float2 f2 = __half22float2(res);
    float expected = (float)((int)q - (int)z);
    out_diff[idx] = fmaxf(fabsf(f2.x - expected), fabsf(f2.y - expected));
}

// ============================================================================
// Helper: L2 Cache Flusher & Exact FP32 Reference
// ============================================================================
__global__ void l2_flush_kernel(uint32_t* __restrict__ buf, size_t n, uint32_t val) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) buf[i] = val + (uint32_t)i;
}

__global__ void fp32_ref_gemv_kernel(const half* __restrict__ X,
                                     const half* __restrict__ W_fp16,
                                     float* __restrict__ Y_ref,
                                     int M, int N, int K) {
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int n = blockIdx.x * 4 + warp_id;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const half* x_row = X + (size_t)m * K;
    const half* w_row = W_fp16 + (size_t)n * K;
    float sum = 0.0f;
    for (int k = lane_id; k < K; k += 32) {
        sum += __half2float(x_row[k]) * __half2float(w_row[k]);
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFF, sum, off);
    if (lane_id == 0) Y_ref[(size_t)m * N + n] = sum;
}

// ============================================================================
// Single-Variable Controlled Ablation Kernels (M=1 unless templated)
// ============================================================================
constexpr int WARPS_PER_BLOCK = 4;

// A0: 1 thread/row, scalar uint32 load, FP32 unpack (strided/non-coalesced)
__global__ void k_A0_1thr_scalar(const half* __restrict__ X,
                                 const uint32_t* __restrict__ qw,
                                 const half* __restrict__ sc,
                                 const uint8_t* __restrict__ zp,
                                 half* __restrict__ Y,
                                 int M, int N, int K, int G) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    int Kp = K / 8, ng = K / G;
    const half* xr = X + (size_t)m * K;
    const uint32_t* wr = qw + (size_t)n * Kp;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    float acc = 0.0f;
    for (int p = 0; p < Kp; ++p) {
        uint32_t w = wr[p];
        int kb = p * 8;
        int g = kb / G;
        float s = __half2float(sr[g]), z = (float)zr[g];
        float ls = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float q = (float)((w >> (4 * i)) & 0xF);
            ls += (q - z) * __half2float(xr[kb + i]);
        }
        acc += ls * s;
    }
    Y[(size_t)m * N + n] = __float2half(acc);
}

// A1: ONLY change thread mapping -> 1 warp/row (still scalar uint32 load, FP32 unpack, smem reduce)
__global__ void k_A1_1warp_scalar(const half* __restrict__ X,
                                  const uint32_t* __restrict__ qw,
                                  const half* __restrict__ sc,
                                  const uint8_t* __restrict__ zp,
                                  half* __restrict__ Y,
                                  int M, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    int Kp = K / 8, ng = K / G;
    const half* xr = X + (size_t)m * K;
    const uint32_t* wr = qw + (size_t)n * Kp;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    float acc = 0.0f;
    for (int p = lid; p < Kp; p += 32) {
        uint32_t w = wr[p];
        int kb = p * 8;
        int g = kb / G;
        float s = __half2float(sr[g]), z = (float)zr[g];
        float ls = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float q = (float)((w >> (4 * i)) & 0xF);
            ls += (q - z) * __half2float(xr[kb + i]);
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
    if (lid == 0) Y[(size_t)m * N + n] = __float2half(smem[wid][0]);
}

// A2: ONLY change load width -> uint4 128-bit load (still std layout, FP32 unpack, smem reduce)
__global__ void k_A2_vec128_fp32_smem(const half* __restrict__ X,
                                      const uint32_t* __restrict__ qw,
                                      const half* __restrict__ sc,
                                      const uint8_t* __restrict__ zp,
                                      half* __restrict__ Y,
                                      int M, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw + (size_t)n * (K / 8));
    const half* xr = X + (size_t)m * K;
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
        const float4* xv = reinterpret_cast<const float4*>(xr + kb);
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
    if (lid == 0) Y[(size_t)m * N + n] = __float2half(smem[wid][0]);
}

// A2b: Scale inside vs hoisted (same as A2, but multiplies scale per element inside)
__global__ void k_A2b_scale_inside(const half* __restrict__ X,
                                   const uint32_t* __restrict__ qw,
                                   const half* __restrict__ sc,
                                   const uint8_t* __restrict__ zp,
                                   half* __restrict__ Y,
                                   int M, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw + (size_t)n * (K / 8));
    const half* xr = X + (size_t)m * K;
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
        const float4* xv = reinterpret_cast<const float4*>(xr + kb);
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
    if (lid == 0) Y[(size_t)m * N + n] = __float2half(smem[wid][0]);
}

// A3: ONLY change unpack+dot -> Interleaved + IEEE-754 0x6400 + half2 (still smem reduce)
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

__global__ void k_A3_vec128_ieee_smem(const half* __restrict__ X,
                                      const uint32_t* __restrict__ qw_inter,
                                      const half* __restrict__ sc,
                                      const uint8_t* __restrict__ zp,
                                      half* __restrict__ Y,
                                      int M, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw_inter + (size_t)n * (K / 8));
    const half* xr = X + (size_t)m * K;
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
        const float4* xv = reinterpret_cast<const float4*>(xr + kb);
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
    if (lid == 0) Y[(size_t)m * N + n] = __float2half(smem[wid][0]);
}

// A4: ONLY change reduction -> Warp Shuffle (still M=1 or blockIdx.y=m, NO batch reuse)
__global__ void k_A4_vec128_ieee_shfl(const half* __restrict__ X,
                                      const uint32_t* __restrict__ qw_inter,
                                      const half* __restrict__ sc,
                                      const uint8_t* __restrict__ zp,
                                      half* __restrict__ Y,
                                      int M, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw_inter + (size_t)n * (K / 8));
    const half* xr = X + (size_t)m * K;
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
        const float4* xv = reinterpret_cast<const float4*>(xr + kb);
        float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
        float ls = dot8_ieee(p4.x, reinterpret_cast<const half2*>(&x0), b2)
                 + dot8_ieee(p4.y, reinterpret_cast<const half2*>(&x1), b2)
                 + dot8_ieee(p4.z, reinterpret_cast<const half2*>(&x2), b2)
                 + dot8_ieee(p4.w, reinterpret_cast<const half2*>(&x3), b2);
        acc += ls * s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFF, acc, off);
    if (lid == 0) Y[(size_t)m * N + n] = __float2half(acc);
}

// A5: Add Multi-Batch Register Weight Reuse + Split-K
template <int BM>
__global__ void k_A5_reuse_splitk(const half* __restrict__ X,
                                  const uint32_t* __restrict__ qw_inter,
                                  const half* __restrict__ sc,
                                  const uint8_t* __restrict__ zp,
                                  float* __restrict__ Y_fp32,
                                  half* __restrict__ Y_fp16,
                                  int N, int K, int G, int split_k) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + wid;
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

__global__ void fp32_to_fp16_kernel(const float* src, half* dst, int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] = __float2half(src[idx]);
}

// ============================================================================
// Stats Helper: Median, Mean, Std, P10, P90
// ============================================================================
struct TimingStats {
    double median, mean, std_dev, p10, p90;
};

template <typename Fn>
TimingStats time_kernel(Fn&& fn, uint32_t* d_flush, size_t flush_elems, bool cold_l2, int warmup = 6, int iters = 25) {
    for (int i = 0; i < warmup; ++i) {
        if (cold_l2) l2_flush_kernel<<<1024, 256>>>(d_flush, flush_elems, (uint32_t)i);
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> ts(iters);
    cudaEvent_t st, ed;
    CUDA_CHECK(cudaEventCreate(&st));
    CUDA_CHECK(cudaEventCreate(&ed));
    for (int i = 0; i < iters; ++i) {
        if (cold_l2) l2_flush_kernel<<<1024, 256>>>(d_flush, flush_elems, (uint32_t)(i + 100));
        CUDA_CHECK(cudaEventRecord(st));
        fn();
        CUDA_CHECK(cudaEventRecord(ed));
        CUDA_CHECK(cudaEventSynchronize(ed));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, st, ed));
        ts[i] = (double)ms;
    }
    CUDA_CHECK(cudaEventDestroy(st));
    CUDA_CHECK(cudaEventDestroy(ed));

    std::sort(ts.begin(), ts.end());
    double mean = std::accumulate(ts.begin(), ts.end(), 0.0) / iters;
    double var = 0.0;
    for (double v : ts) var += (v - mean) * (v - mean);
    double sd = std::sqrt(var / iters);
    double med = ts[iters / 2];
    double p10 = ts[(int)(iters * 0.1)];
    double p90 = ts[std::min(iters - 1, (int)(iters * 0.9))];
    return {med, mean, sd, p10, p90};
}

struct ErrStats {
    double max_abs, mae, rel_l2;
};

ErrStats compute_err(const std::vector<float>& ref, const std::vector<half>& got) {
    double max_a = 0.0, sum_a = 0.0, esq = 0.0, rsq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i], g = __half2float(got[i]);
        double d = std::abs(r - g);
        if (d > max_a) max_a = d;
        sum_a += d;
        esq += d * d;
        rsq += r * r;
    }
    return {max_a, sum_a / ref.size(), (rsq > 0.0) ? std::sqrt(esq / rsq) : 0.0};
}

// Pack synthetic test data with configurable distribution
struct TestCaseData {
    int M, N, K, G;
    std::vector<half> h_X, h_W_deq;
    std::vector<uint32_t> h_qw_std, h_qw_inter;
    std::vector<half> h_sc;
    std::vector<uint8_t> h_zp;
};

TestCaseData make_data(int M, int N, int K, int G, uint32_t seed,
                       bool with_outliers, float scale_val, int fixed_zp) {
    TestCaseData d;
    d.M = M; d.N = N; d.K = K; d.G = G;
    int Kp = K / 8, ng = K / G;
    d.h_X.resize((size_t)M * K);
    d.h_W_deq.resize((size_t)N * K);
    d.h_qw_std.assign((size_t)N * Kp, 0);
    d.h_qw_inter.assign((size_t)N * Kp, 0);
    d.h_sc.resize((size_t)N * ng);
    d.h_zp.resize((size_t)N * ng);

    uint64_t rng = seed;
    auto nxt = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(rng >> 32);
    };

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float u = ((nxt() & 0xFFFF) / 65535.0f - 0.5f) * 1.0f;
            if (with_outliers && (k % 128 == 7)) u *= 50.0f; // 0.8% outlier channels
            d.h_X[(size_t)m * K + k] = __float2half(u);
        }
    }
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < ng; ++g) {
            float s = (scale_val > 0.0f) ? scale_val : (0.005f + 0.015f * ((nxt() & 0xFFFF) / 65535.0f));
            half sh = __float2half(s);
            float se = __half2float(sh);
            uint8_t z = (fixed_zp >= 0) ? (uint8_t)fixed_zp : (uint8_t)(nxt() % 16);
            d.h_sc[(size_t)n * ng + g] = sh;
            d.h_zp[(size_t)n * ng + g] = z;
            int ps = (g * G) / 8, pe = ((g + 1) * G) / 8;
            for (int p = ps; p < pe; ++p) {
                uint8_t w[8];
                uint32_t sw = 0;
                for (int i = 0; i < 8; ++i) {
                    w[i] = (uint8_t)(nxt() & 0xF);
                    sw |= ((uint32_t)w[i] << (4 * i));
                    d.h_W_deq[(size_t)n * K + p * 8 + i] = __float2half(((float)w[i] - (float)z) * se);
                }
                d.h_qw_std[(size_t)n * Kp + p] = sw;
                d.h_qw_inter[(size_t)n * Kp + p] =
                    ((uint32_t)w[0] << 0)  | ((uint32_t)w[2] << 4)  |
                    ((uint32_t)w[4] << 8)  | ((uint32_t)w[6] << 12) |
                    ((uint32_t)w[1] << 16) | ((uint32_t)w[3] << 20) |
                    ((uint32_t)w[5] << 24) | ((uint32_t)w[7] << 28);
            }
        }
    }
    return d;
}

int main(int argc, char** argv) {
    bool sanitizer_mode = (argc > 1 && (std::string(argv[1]) == "--sanitizer" || std::string(argv[1]) == "--quick"));

    // 1. Exhaustive 0x64006400 bit test
    {
        float *d_diff = nullptr;
        CUDA_CHECK(cudaMalloc(&d_diff, 256 * sizeof(float)));
        test_ieee_0x6400_kernel<<<1, 256>>>(d_diff);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_diff(256);
        CUDA_CHECK(cudaMemcpy(h_diff.data(), d_diff, 256 * sizeof(float), cudaMemcpyDeviceToHost));
        float max_d = *std::max_element(h_diff.begin(), h_diff.end());
        printf("[TEST A: Exhaustive IEEE-754 0x64006400 (256 q,z pairs)] max_error = %.6e (%s)\n\n",
               max_d, (max_d == 0.0f ? "BIT-EXACT PASS" : "FAIL"));
        CUDA_CHECK(cudaFree(d_diff));
    }

    // 2. Robustness & Edge-Case Correctness Suite
    struct RobCase { std::string name; int M, N, K, G; uint32_t seed; bool outlier; float sc; int zp; };
    std::vector<RobCase> rob_cases = {
        {"std_M1_N4096_K4096_G128",    1, 4096, 4096, 128, 101, false, -1.0f, -1},
        {"nondivN_M1_N4097_K4096_G128",1, 4097, 4096, 128, 202, false, -1.0f, -1},
        {"outliers_50x_M1_G128",       1, 2048, 4096, 128, 303, true,  -1.0f, -1},
        {"tiny_scale_1e-4_M1",         1, 1024, 2048, 128, 404, false, 1e-4f,  8},
        {"large_scale_1.0_zp0_M1",     1, 1024, 2048, 128, 505, false, 1.0f,   0},
        {"extreme_zp15_G64_M2",        2, 1024, 2048,  64, 606, false, 0.01f, 15},
        {"group_G256_M4",              4, 1024, 2048, 256, 707, false, -1.0f, -1},
        {"batch_M8_outliers",          8, 1024, 2048, 128, 808, true,  -1.0f, -1},
    };
    if (sanitizer_mode) rob_cases.resize(3);

    printf("=== TEST B: ROBUSTNESS & EDGE-CASE CORRECTNESS ===\n");
    for (const auto& c : rob_cases) {
        auto d = make_data(c.M, c.N, c.K, c.G, c.seed, c.outlier, c.sc, c.zp);
        half *dX, *dW, *dY, *dSc;
        uint32_t *dQs, *dQi;
        uint8_t *dZp;
        float *dY32, *dRef;
        CUDA_CHECK(cudaMalloc(&dX, d.h_X.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dW, d.h_W_deq.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dY, (size_t)c.M * c.N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dY32, (size_t)c.M * c.N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dRef, (size_t)c.M * c.N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dQs, d.h_qw_std.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dQi, d.h_qw_inter.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dSc, d.h_sc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dZp, d.h_zp.size() * sizeof(uint8_t)));

        CUDA_CHECK(cudaMemcpy(dX, d.h_X.data(), d.h_X.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW, d.h_W_deq.data(), d.h_W_deq.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dQs, d.h_qw_std.data(), d.h_qw_std.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dQi, d.h_qw_inter.data(), d.h_qw_inter.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dSc, d.h_sc.data(), d.h_sc.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dZp, d.h_zp.data(), d.h_zp.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));

        fp32_ref_gemv_kernel<<<dim3((c.N + 3) / 4, c.M), 128>>>(dX, dW, dRef, c.M, c.N, c.K);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_ref((size_t)c.M * c.N);
        std::vector<half> h_Y((size_t)c.M * c.N);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), dRef, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

        // Run A2 (FP32 accum) and A5 (half2 + reuse + split_k=2)
        k_A2_vec128_fp32_smem<<<dim3((c.N + 3) / 4, c.M), 128>>>(dX, dQs, dSc, dZp, dY, c.M, c.N, c.K, c.G);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_Y.data(), dY, h_Y.size() * sizeof(half), cudaMemcpyDeviceToHost));
        auto e_fp32 = compute_err(h_ref, h_Y);

        CUDA_CHECK(cudaMemset(dY32, 0, h_ref.size() * sizeof(float)));
        dim3 g_sk((c.N + 3) / 4, 2);
        if (c.M == 1) k_A5_reuse_splitk<1><<<g_sk, 128>>>(dX, dQi, dSc, dZp, dY32, dY, c.N, c.K, c.G, 2);
        else if (c.M == 2) k_A5_reuse_splitk<2><<<g_sk, 128>>>(dX, dQi, dSc, dZp, dY32, dY, c.N, c.K, c.G, 2);
        else if (c.M == 4) k_A5_reuse_splitk<4><<<g_sk, 128>>>(dX, dQi, dSc, dZp, dY32, dY, c.N, c.K, c.G, 2);
        else if (c.M == 8) k_A5_reuse_splitk<8><<<g_sk, 128>>>(dX, dQi, dSc, dZp, dY32, dY, c.N, c.K, c.G, 2);
        fp32_to_fp16_kernel<<<((int)h_ref.size() + 255) / 256, 256>>>(dY32, dY, (int)h_ref.size());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_Y.data(), dY, h_Y.size() * sizeof(half), cudaMemcpyDeviceToHost));
        auto e_h2 = compute_err(h_ref, h_Y);

        printf("  %-28s | FP32acc relL2=%.2e max=%.2e | H2acc+SK2 relL2=%.2e max=%.2e mae=%.2e\n",
               c.name.c_str(), e_fp32.rel_l2, e_fp32.max_abs, e_h2.rel_l2, e_h2.max_abs, e_h2.mae);

        CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dY));
        CUDA_CHECK(cudaFree(dY32)); CUDA_CHECK(cudaFree(dRef));
        CUDA_CHECK(cudaFree(dQs)); CUDA_CHECK(cudaFree(dQi));
        CUDA_CHECK(cudaFree(dSc)); CUDA_CHECK(cudaFree(dZp));
    }
    if (sanitizer_mode) {
        printf("\nSanitizer mode complete.\n");
        return 0;
    }

    // 3. Single-Variable Controlled Ablations (BOTH Warm-L2 and Cold-L2)
    printf("\n=== TEST C: SINGLE-VARIABLE CONTROLLED ABLATIONS ===\n");
    const size_t flush_bytes = 64ULL * 1024ULL * 1024ULL;
    const size_t flush_elems = flush_bytes / sizeof(uint32_t);
    uint32_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    struct AblShape { std::string name; int M, N, K, G; };
    std::vector<AblShape> abl_shapes = {
        {"Llama3_gate_up_M1",   1, 14336,  4096, 128},
        {"Llama3_down_proj_M1", 1,  4096, 14336, 128},
        {"SmallN_down_M1",      1,   512, 14336, 128}, // Tests if Split-K helps when N is small!
        {"Llama3_gate_up_M2",   2, 14336,  4096, 128},
        {"Llama3_gate_up_M4",   4, 14336,  4096, 128},
        {"Llama3_gate_up_M8",   8, 14336,  4096, 128},
    };

    std::ofstream ofs("results/generated/ablation_results.json");
    ofs << "{\n  \"ablations\": [\n";
    bool first_json = true;

    for (const auto& sh : abl_shapes) {
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        auto d = make_data(sh.M, sh.N, sh.K, sh.G, 42, false, -1.0f, -1);
        half *dX, *dW, *dY, *dSc;
        uint32_t *dQs, *dQi;
        uint8_t *dZp;
        float *dY32;
        CUDA_CHECK(cudaMalloc(&dX, d.h_X.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dW, d.h_W_deq.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dY, (size_t)sh.M * sh.N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dY32, (size_t)sh.M * sh.N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dQs, d.h_qw_std.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dQi, d.h_qw_inter.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dSc, d.h_sc.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dZp, d.h_zp.size() * sizeof(uint8_t)));

        CUDA_CHECK(cudaMemcpy(dX, d.h_X.data(), d.h_X.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dW, d.h_W_deq.data(), d.h_W_deq.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dQs, d.h_qw_std.data(), d.h_qw_std.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dQi, d.h_qw_inter.data(), d.h_qw_inter.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dSc, d.h_sc.data(), d.h_sc.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dZp, d.h_zp.data(), d.h_zp.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));

        double w4_bytes = (double)((size_t)sh.N * (sh.K / 2) + (size_t)sh.N * (sh.K / sh.G) * 3 + (size_t)sh.M * sh.K * 2 + (size_t)sh.M * sh.N * 2);
        double fp16_bytes = (double)((size_t)sh.N * sh.K * 2 + (size_t)sh.M * sh.K * 2 + (size_t)sh.M * sh.N * 2);

        for (bool cold : {false, true}) {
            std::string cache_mode = cold ? "Cold-L2" : "Warm-L2";
            printf("\n--- %s [%s] (M=%d, N=%d, K=%d) ---\n", sh.name.c_str(), cache_mode.c_str(), sh.M, sh.N, sh.K);

            auto log_res = [&](const std::string& kname, TimingStats st, double bytes) {
                double bw = bytes / (st.median / 1000.0) / 1e9;
                printf("  %-26s | med=%7.4f ms (mean=%.4f, std=%.4f, p10=%.4f, p90=%.4f) | %.1f GB/s\n",
                       kname.c_str(), st.median, st.mean, st.std_dev, st.p10, st.p90, bw);
                if (!first_json) ofs << ",\n";
                first_json = false;
                ofs << "    {\"shape\": \"" << sh.name << "\", \"cache\": \"" << cache_mode
                    << "\", \"M\": " << sh.M << ", \"N\": " << sh.N << ", \"K\": " << sh.K
                    << ", \"kernel\": \"" << kname
                    << "\", \"median_ms\": " << std::fixed << std::setprecision(6) << st.median
                    << ", \"mean_ms\": " << st.mean << ", \"std_ms\": " << st.std_dev
                    << ", \"p10_ms\": " << st.p10 << ", \"p90_ms\": " << st.p90
                    << ", \"eff_bw_gbps\": " << std::setprecision(2) << bw << "}";
            };

            // cuBLAS FP16
            {
                float alpha = 1.0f, beta = 0.0f;
                auto fn = [&]() {
                    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                        sh.N, sh.M, sh.K, &alpha, dW, CUDA_R_16F, sh.K,
                        dX, CUDA_R_16F, sh.K, &beta, dY, CUDA_R_16F, sh.N,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                };
                log_res("cublas_fp16", time_kernel(fn, d_flush, flush_elems, cold, 5, 19), fp16_bytes);
            }

            if (sh.M == 1) {
                log_res("A0_1thr_scalar", time_kernel([&]() {
                    k_A0_1thr_scalar<<<dim3((sh.N + 127) / 128, 1), 128>>>(dX, dQs, dSc, dZp, dY, 1, sh.N, sh.K, sh.G);
                }, d_flush, flush_elems, cold, 3, 11), w4_bytes);

                log_res("A1_1warp_scalar", time_kernel([&]() {
                    k_A1_1warp_scalar<<<dim3((sh.N + 3) / 4, 1), 128>>>(dX, dQs, dSc, dZp, dY, 1, sh.N, sh.K, sh.G);
                }, d_flush, flush_elems, cold, 5, 19), w4_bytes);

                log_res("A2b_vec128_scale_in", time_kernel([&]() {
                    k_A2b_scale_inside<<<dim3((sh.N + 3) / 4, 1), 128>>>(dX, dQs, dSc, dZp, dY, 1, sh.N, sh.K, sh.G);
                }, d_flush, flush_elems, cold, 5, 19), w4_bytes);

                log_res("A2_vec128_fp32_smem", time_kernel([&]() {
                    k_A2_vec128_fp32_smem<<<dim3((sh.N + 3) / 4, 1), 128>>>(dX, dQs, dSc, dZp, dY, 1, sh.N, sh.K, sh.G);
                }, d_flush, flush_elems, cold, 5, 19), w4_bytes);

                log_res("A3_vec128_ieee_smem", time_kernel([&]() {
                    k_A3_vec128_ieee_smem<<<dim3((sh.N + 3) / 4, 1), 128>>>(dX, dQi, dSc, dZp, dY, 1, sh.N, sh.K, sh.G);
                }, d_flush, flush_elems, cold, 5, 19), w4_bytes);
            }

            log_res("A4_vec128_ieee_shfl_noreuse", time_kernel([&]() {
                k_A4_vec128_ieee_shfl<<<dim3((sh.N + 3) / 4, sh.M), 128>>>(dX, dQi, dSc, dZp, dY, sh.M, sh.N, sh.K, sh.G);
            }, d_flush, flush_elems, cold, 5, 19), w4_bytes);

            auto run_a5 = [&](int sk, const std::string& lbl) {
                int tot = sh.M * sh.N;
                log_res(lbl, time_kernel([&]() {
                    if (sk > 1) CUDA_CHECK(cudaMemsetAsync(dY32, 0, tot * sizeof(float)));
                    dim3 g((sh.N + 3) / 4, sk);
                    if (sh.M == 1) k_A5_reuse_splitk<1><<<g, 128>>>(dX, dQi, dSc, dZp, dY32, dY, sh.N, sh.K, sh.G, sk);
                    else if (sh.M == 2) k_A5_reuse_splitk<2><<<g, 128>>>(dX, dQi, dSc, dZp, dY32, dY, sh.N, sh.K, sh.G, sk);
                    else if (sh.M == 4) k_A5_reuse_splitk<4><<<g, 128>>>(dX, dQi, dSc, dZp, dY32, dY, sh.N, sh.K, sh.G, sk);
                    else if (sh.M == 8) k_A5_reuse_splitk<8><<<g, 128>>>(dX, dQi, dSc, dZp, dY32, dY, sh.N, sh.K, sh.G, sk);
                    if (sk > 1) fp32_to_fp16_kernel<<<(tot + 255) / 256, 256>>>(dY32, dY, tot);
                }, d_flush, flush_elems, cold, 5, 19), w4_bytes);
            };
            run_a5(1, "A5_reuse_shfl_sk1");
            if (sh.K >= 8192 && sh.M == 1) {
                run_a5(2, "A5_reuse_shfl_sk2");
                run_a5(4, "A5_reuse_shfl_sk4");
            }
        }

        CUDA_CHECK(cudaFree(dX)); CUDA_CHECK(cudaFree(dW)); CUDA_CHECK(cudaFree(dY));
        CUDA_CHECK(cudaFree(dY32)); CUDA_CHECK(cudaFree(dQs)); CUDA_CHECK(cudaFree(dQi));
        CUDA_CHECK(cudaFree(dSc)); CUDA_CHECK(cudaFree(dZp));
    }

    ofs << "\n  ]\n}\n";
    ofs.close();
    CUDA_CHECK(cudaFree(d_flush));
    CUBLAS_CHECK(cublasDestroy(handle));
    printf("\nSaved results/generated/ablation_results.json\n");
    return 0;
}

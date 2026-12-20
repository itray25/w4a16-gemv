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
#include <fstream>
#include <iostream>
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
// 0. Empirical Hardware Bandwidth Microbenchmark & L2 Cache Flusher
// ============================================================================
__global__ void bandwidth_copy_kernel(const float4* __restrict__ src,
                                      float4* __restrict__ dst,
                                      size_t n_vec) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void l2_flush_kernel(uint32_t* __restrict__ buf, size_t n, uint32_t val) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        buf[i] = val + (uint32_t)i;
    }
}

// Fast exact FP32 GPU reference: Y_ref[m, n] = sum_k X[m, k] * W_fp16[n, k]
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
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
    }
    if (lane_id == 0) {
        Y_ref[(size_t)m * N + n] = sum;
    }
}

double measure_empirical_bandwidth_gbps() {
    const size_t bytes = 128ULL * 1024ULL * 1024ULL; // 128 MB src + 128 MB dst = 256 MB >> 32MB L2
    const size_t n_vec = bytes / sizeof(float4);
    float4 *d_src = nullptr, *d_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, bytes));
    CUDA_CHECK(cudaMalloc(&d_dst, bytes));
    CUDA_CHECK(cudaMemset(d_src, 1, bytes));

    int threads = 256;
    int blocks = 1024;
    // Brief ramp-up into P0 boost clock without overheating laptop GPU
    for (int i = 0; i < 8; ++i) {
        bandwidth_copy_kernel<<<blocks, threads>>>(d_src, d_dst, n_vec);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    const int iters = 15;
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        bandwidth_copy_kernel<<<blocks, threads>>>(d_src, d_dst, n_vec);
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    double avg_s = (ms / 1000.0) / iters;
    double gbps = (2.0 * (double)bytes) / avg_s / 1e9;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    return gbps;
}

// ============================================================================
// 1. Baseline 1: Unfused Dequantize -> Global Memory FP16 + cuBLAS
// ============================================================================
__global__ void unfused_dequant_kernel(const uint32_t* __restrict__ qweight,
                                       const half* __restrict__ scales,
                                       const uint8_t* __restrict__ zeros,
                                       half* __restrict__ W_fp16,
                                       int N, int K, int group_size) {
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    int k_pack = blockIdx.x * blockDim.x + threadIdx.x;
    int K_pack = K / 8;
    if (n >= N || k_pack >= K_pack) return;

    int k_base = k_pack * 8;
    int g = k_base / group_size;
    int num_groups = K / group_size;
    float s = __half2float(scales[(size_t)n * num_groups + g]);
    float z = (float)zeros[(size_t)n * num_groups + g];
    uint32_t packed = qweight[(size_t)n * K_pack + k_pack];

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int q = (packed >> (4 * i)) & 0xF;
        W_fp16[(size_t)n * K + k_base + i] = __float2half((q - z) * s);
    }
}

// ============================================================================
// 2. Baseline 2 (Paper Reproduction): Naive Fused W4A16 GEMV
//    1 thread computes 1 output element y[m, n].
//    Row-major qweight [N, K/8] -> strided non-coalesced loads across threads.
// ============================================================================
__global__ void v0_awq_naive_kernel(const half* __restrict__ X,
                                    const uint32_t* __restrict__ qweight,
                                    const half* __restrict__ scales,
                                    const uint8_t* __restrict__ zeros,
                                    half* __restrict__ Y,
                                    int M, int N, int K, int group_size) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;

    int K_pack = K / 8;
    int num_groups = K / group_size;
    const half* x_row = X + (size_t)m * K;
    const uint32_t* w_row = qweight + (size_t)n * K_pack;
    const half* s_row = scales + (size_t)n * num_groups;
    const uint8_t* z_row = zeros + (size_t)n * num_groups;

    float acc = 0.0f;
    for (int g = 0; g < num_groups; ++g) {
        float s = __half2float(s_row[g]);
        float z = (float)z_row[g];
        int p_start = (g * group_size) / 8;
        int p_end = ((g + 1) * group_size) / 8;
        float g_acc = 0.0f;
        for (int p = p_start; p < p_end; ++p) {
            uint32_t packed = w_row[p];
            int k_base = p * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float q = (float)((packed >> (4 * i)) & 0xF);
                g_acc += (q - z) * __half2float(x_row[k_base + i]);
            }
        }
        acc += g_acc * s;
    }
    Y[(size_t)m * N + n] = __float2half(acc);
}

// ============================================================================
// 3. Improvement 1: Coalesced 1-Warp-per-Row + uint4 (128-bit) Vectorized Loads
//    Each block has 4 warps (128 threads), computing 4 output rows.
//    Within each warp, 32 threads cooperatively read contiguous uint4 (32 INT4
//    weights per thread = 1024 weights per warp step = 100% coalesced).
//    Uses shared memory for warp reduction (to isolate Warp Shuffle gain in v3).
// ============================================================================
constexpr int V1_WARPS_PER_BLOCK = 4;

__global__ void v1_coalesced_vec128_kernel(const half* __restrict__ X,
                                           const uint32_t* __restrict__ qweight,
                                           const half* __restrict__ scales,
                                           const uint8_t* __restrict__ zeros,
                                           half* __restrict__ Y,
                                           int M, int N, int K, int group_size) {
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int n = blockIdx.x * V1_WARPS_PER_BLOCK + warp_id;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(qweight + (size_t)n * (K / 8));
    const half* x_row = X + (size_t)m * K;
    const int num_groups = K / group_size;
    const half* s_row = scales + (size_t)n * num_groups;
    const uint8_t* z_row = zeros + (size_t)n * num_groups;

    const int n_vec = K / 32;
    float acc = 0.0f;

    for (int v = lane_id; v < n_vec; v += 32) {
        uint4 packed4 = w_vec[v];
        int k_base = v * 32;
        int g = k_base / group_size;
        float s = __half2float(s_row[g]);
        float z = (float)z_row[g];

        const float4* x_vec = reinterpret_cast<const float4*>(x_row + k_base);
        uint32_t words[4] = {packed4.x, packed4.y, packed4.z, packed4.w};
        float local_sum = 0.0f;

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 xv = x_vec[j];
            const half* xh = reinterpret_cast<const half*>(&xv);
            uint32_t w = words[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float q = (float)((w >> (4 * i)) & 0xF);
                local_sum += (q - z) * __half2float(xh[i]);
            }
        }
        acc += local_sum * s;
    }

    __shared__ float smem[V1_WARPS_PER_BLOCK][32];
    smem[warp_id][lane_id] = acc;
    __syncwarp();
    for (int offset = 16; offset > 0; offset >>= 1) {
        if (lane_id < offset) {
            smem[warp_id][lane_id] += smem[warp_id][lane_id + offset];
        }
        __syncwarp();
    }
    if (lane_id == 0) {
        Y[(size_t)m * N + n] = __float2half(smem[warp_id][0]);
    }
}

// ============================================================================
// 4. Improvement 2: Interleaved Layout + IEEE-754 0x6400 Branchless INT4->FP16
//    Unpack + half2 SIMD FMA
// ============================================================================
__device__ __forceinline__ float unpack_and_dot8_ieee(uint32_t q,
                                                      const half2* xh2,
                                                      half2 bias2) {
    constexpr uint32_t MASK = 0x000F000Fu;
    constexpr uint32_t EXPONENT_1024 = 0x64006400u;

    uint32_t h01_u = ((q      ) & MASK) | EXPONENT_1024;
    uint32_t h23_u = ((q >>  4) & MASK) | EXPONENT_1024;
    uint32_t h45_u = ((q >>  8) & MASK) | EXPONENT_1024;
    uint32_t h67_u = ((q >> 12) & MASK) | EXPONENT_1024;

    half2 w01 = __hsub2(*reinterpret_cast<half2*>(&h01_u), bias2);
    half2 w23 = __hsub2(*reinterpret_cast<half2*>(&h23_u), bias2);
    half2 w45 = __hsub2(*reinterpret_cast<half2*>(&h45_u), bias2);
    half2 w67 = __hsub2(*reinterpret_cast<half2*>(&h67_u), bias2);

    half2 sum2 = __hmul2(w01, xh2[0]);
    sum2 = __hfma2(w23, xh2[1], sum2);
    sum2 = __hfma2(w45, xh2[2], sum2);
    sum2 = __hfma2(w67, xh2[3], sum2);

    float2 f2 = __half22float2(sum2);
    return f2.x + f2.y;
}

__global__ void v2_fast_ieee_unpack_kernel(const half* __restrict__ X,
                                           const uint32_t* __restrict__ qweight_interleaved,
                                           const half* __restrict__ scales,
                                           const uint8_t* __restrict__ zeros,
                                           half* __restrict__ Y,
                                           int M, int N, int K, int group_size) {
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int n = blockIdx.x * V1_WARPS_PER_BLOCK + warp_id;
    int m = blockIdx.y;
    if (n >= N || m >= M) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(qweight_interleaved + (size_t)n * (K / 8));
    const half* x_row = X + (size_t)m * K;
    const int num_groups = K / group_size;
    const half* s_row = scales + (size_t)n * num_groups;
    const uint8_t* z_row = zeros + (size_t)n * num_groups;

    const int n_vec = K / 32;
    float acc = 0.0f;

    for (int v = lane_id; v < n_vec; v += 32) {
        uint4 packed4 = w_vec[v];
        int k_base = v * 32;
        int g = k_base / group_size;
        float s = __half2float(s_row[g]);
        half2 bias2 = __half2half2(__float2half(1024.0f + (float)z_row[g]));

        const float4* x_vec = reinterpret_cast<const float4*>(x_row + k_base);
        float4 x0 = x_vec[0];
        float4 x1 = x_vec[1];
        float4 x2 = x_vec[2];
        float4 x3 = x_vec[3];

        float local_sum = 0.0f;
        local_sum += unpack_and_dot8_ieee(packed4.x, reinterpret_cast<const half2*>(&x0), bias2);
        local_sum += unpack_and_dot8_ieee(packed4.y, reinterpret_cast<const half2*>(&x1), bias2);
        local_sum += unpack_and_dot8_ieee(packed4.z, reinterpret_cast<const half2*>(&x2), bias2);
        local_sum += unpack_and_dot8_ieee(packed4.w, reinterpret_cast<const half2*>(&x3), bias2);
        acc += local_sum * s;
    }

    __shared__ float smem[V1_WARPS_PER_BLOCK][32];
    smem[warp_id][lane_id] = acc;
    __syncwarp();
    for (int offset = 16; offset > 0; offset >>= 1) {
        if (lane_id < offset) {
            smem[warp_id][lane_id] += smem[warp_id][lane_id + offset];
        }
        __syncwarp();
    }
    if (lane_id == 0) {
        Y[(size_t)m * N + n] = __float2half(smem[warp_id][0]);
    }
}

// ============================================================================
// 5. Improvement 3: Zero-Spill Warp Shuffle + Adaptive Split-K + Multi-Batch
//    Weight Reuse
//    - Unpacks 1 uint32 (4 half2 registers) at a time & reuses across all BM
//      batch vectors -> eliminates register spilling even at M=8!
//    - Register-only Warp Shuffle reduction via __shfl_down_sync
// ============================================================================
constexpr int V3_WARPS_PER_BLOCK = 4;

template <int BM>
__global__ void v3_warp_splitk_kernel(const half* __restrict__ X,
                                      const uint32_t* __restrict__ qweight_interleaved,
                                      const half* __restrict__ scales,
                                      const uint8_t* __restrict__ zeros,
                                      float* __restrict__ Y_fp32,
                                      half* __restrict__ Y_fp16,
                                      int N, int K, int group_size, int split_k) {
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int n = blockIdx.x * V3_WARPS_PER_BLOCK + warp_id;
    int split_id = blockIdx.y;
    if (n >= N) return;

    const int n_vec = K / 32;
    const int vec_per_split = (n_vec + split_k - 1) / split_k;
    const int v_start = split_id * vec_per_split;
    const int v_end = min(v_start + vec_per_split, n_vec);

    const uint4* w_vec = reinterpret_cast<const uint4*>(qweight_interleaved + (size_t)n * (K / 8));
    const int num_groups = K / group_size;
    const half* s_row = scales + (size_t)n * num_groups;
    const uint8_t* z_row = zeros + (size_t)n * num_groups;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    constexpr uint32_t MASK = 0x000F000Fu;
    constexpr uint32_t EXPONENT_1024 = 0x64006400u;

    #pragma unroll 2
    for (int v = v_start + lane_id; v < v_end; v += 32) {
        uint4 packed4 = __ldg(&w_vec[v]);
        int k_base = v * 32;
        int g = k_base / group_size;
        float s = __half2float(__ldg(&s_row[g]));
        half2 bias2 = __half2half2(__float2half(1024.0f + (float)__ldg(&z_row[g])));

        uint32_t words[4] = {packed4.x, packed4.y, packed4.z, packed4.w};
        float g_acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) g_acc[m] = 0.0f;

        // Process 1 uint32 (8 weights = 4 half2) at a time -> only 4 half2 live regs!
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t q = words[j];
            uint32_t h01_u = ((q      ) & MASK) | EXPONENT_1024;
            uint32_t h23_u = ((q >>  4) & MASK) | EXPONENT_1024;
            uint32_t h45_u = ((q >>  8) & MASK) | EXPONENT_1024;
            uint32_t h67_u = ((q >> 12) & MASK) | EXPONENT_1024;

            half2 w01 = __hsub2(*reinterpret_cast<half2*>(&h01_u), bias2);
            half2 w23 = __hsub2(*reinterpret_cast<half2*>(&h23_u), bias2);
            half2 w45 = __hsub2(*reinterpret_cast<half2*>(&h45_u), bias2);
            half2 w67 = __hsub2(*reinterpret_cast<half2*>(&h67_u), bias2);

            int k_sub = k_base + j * 8;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                float4 xv = *reinterpret_cast<const float4*>(X + (size_t)m * K + k_sub);
                const half2* xh = reinterpret_cast<const half2*>(&xv);
                half2 s2 = __hmul2(w01, xh[0]);
                s2 = __hfma2(w23, xh[1], s2);
                s2 = __hfma2(w45, xh[2], s2);
                s2 = __hfma2(w67, xh[3], s2);
                float2 f2 = __half22float2(s2);
                g_acc[m] += (f2.x + f2.y);
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            acc[m] += g_acc[m] * s;
        }
    }

    // Register-only Warp Shuffle Reduction
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float val = acc[m];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }
        if (lane_id == 0) {
            if (split_k == 1) {
                Y_fp16[(size_t)m * N + n] = __float2half(val);
            } else {
                atomicAdd(&Y_fp32[(size_t)m * N + n], val);
            }
        }
    }
}

__global__ void fp32_to_fp16_kernel(const float* __restrict__ src,
                                    half* __restrict__ dst,
                                    int total) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) dst[idx] = __float2half(src[idx]);
}

// ============================================================================
// Host Utilities
// ============================================================================
struct QuantizedMatrix {
    int N, K, group_size;
    std::vector<uint32_t> qweight_std;
    std::vector<uint32_t> qweight_interleaved;
    std::vector<half> scales;
    std::vector<uint8_t> zeros;
    std::vector<half> W_dequant_fp16;
};

QuantizedMatrix generate_awq_matrix(int N, int K, int group_size, uint32_t seed) {
    QuantizedMatrix qm;
    qm.N = N;
    qm.K = K;
    qm.group_size = group_size;
    int K_pack = K / 8;
    int num_groups = K / group_size;

    qm.qweight_std.assign((size_t)N * K_pack, 0);
    qm.qweight_interleaved.assign((size_t)N * K_pack, 0);
    qm.scales.resize((size_t)N * num_groups);
    qm.zeros.resize((size_t)N * num_groups);
    qm.W_dequant_fp16.resize((size_t)N * K);

    uint64_t rng = seed;
    auto next_u32 = [&]() -> uint32_t {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t)(rng >> 32);
    };

    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < num_groups; ++g) {
            float s = 0.005f + 0.015f * ((next_u32() & 0xFFFF) / 65535.0f);
            half s_h = __float2half(s);
            float s_exact = __half2float(s_h);
            uint8_t z = (uint8_t)(6 + (next_u32() % 5));
            qm.scales[(size_t)n * num_groups + g] = s_h;
            qm.zeros[(size_t)n * num_groups + g] = z;

            int p_start = (g * group_size) / 8;
            int p_end = ((g + 1) * group_size) / 8;
            for (int p = p_start; p < p_end; ++p) {
                uint8_t w[8];
                uint32_t std_word = 0;
                for (int i = 0; i < 8; ++i) {
                    w[i] = (uint8_t)(next_u32() & 0xF);
                    std_word |= ((uint32_t)w[i] << (4 * i));
                    qm.W_dequant_fp16[(size_t)n * K + p * 8 + i] =
                        __float2half(((float)w[i] - (float)z) * s_exact);
                }
                qm.qweight_std[(size_t)n * K_pack + p] = std_word;

                uint32_t inter_word =
                    ((uint32_t)w[0] <<  0) | ((uint32_t)w[2] <<  4) |
                    ((uint32_t)w[4] <<  8) | ((uint32_t)w[6] << 12) |
                    ((uint32_t)w[1] << 16) | ((uint32_t)w[3] << 20) |
                    ((uint32_t)w[5] << 24) | ((uint32_t)w[7] << 28);
                qm.qweight_interleaved[(size_t)n * K_pack + p] = inter_word;
            }
        }
    }
    return qm;
}

void check_accuracy(const std::vector<float>& ref, const std::vector<half>& got,
                    double& max_abs_err, double& rel_l2_err) {
    max_abs_err = 0.0;
    double err_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i];
        double g = (double)__half2float(got[i]);
        double d = std::abs(r - g);
        if (d > max_abs_err) max_abs_err = d;
        err_sq += d * d;
        ref_sq += r * r;
    }
    rel_l2_err = (ref_sq > 0.0) ? std::sqrt(err_sq / ref_sq) : 0.0;
}

// Cold-L2 benchmark: flushes the 32MB L2 cache before EACH timed iteration
// using a 48MB buffer, and reports trimmed mean latency across iters.
template <typename Fn>
double benchmark_cold_l2_ms(Fn&& fn, uint32_t* d_l2_flush, size_t flush_elems,
                            int warmup = 4, int iters = 12) {
    for (int i = 0; i < warmup; ++i) {
        l2_flush_kernel<<<1024, 256>>>(d_l2_flush, flush_elems, (uint32_t)i);
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times(iters);
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < iters; ++i) {
        l2_flush_kernel<<<1024, 256>>>(d_l2_flush, flush_elems, (uint32_t)(i + 100));
        CUDA_CHECK(cudaEventRecord(start));
        fn();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        CUDA_CHECK(cudaEventElapsedTime(&times[i], start, stop));
    }

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    std::sort(times.begin(), times.end());
    // Trimmed mean of middle 50% for low variance
    int lo = iters / 4;
    int hi = iters - lo;
    double sum = 0.0;
    for (int i = lo; i < hi; ++i) sum += times[i];
    return sum / (hi - lo);
}

struct BenchEntry {
    std::string shape_name;
    int M, N, K, group_size;
    std::string kernel_name;
    int split_k;
    double latency_ms;
    double eff_bw_gbps;
    double gflops;
    double max_abs_err;
    double rel_l2_err;
};

int main(int argc, char** argv) {
    std::string out_json = "results/generated/bench_results.json";
    if (argc > 1) out_json = argv[1];

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    double empirical_bw = measure_empirical_bandwidth_gbps();

    printf("==================================================================\n");
    printf("GPU: %s (SM %d.%d, %d SMs, %.2f GB VRAM, L2=%d MB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.l2CacheSize / (1024 * 1024));
    printf("Empirical DRAM Copy Bandwidth Ceiling: %.2f GB/s\n", empirical_bw);
    printf("Benchmark Mode: Cold-L2 (64 MB L2 flush before every timed iter)\n");
    printf("==================================================================\n\n");

    // 48 MB L2 flush buffer (> 1.5x RTX 4060 32MB L2 cache)
    const size_t flush_bytes = 48ULL * 1024ULL * 1024ULL;
    const size_t flush_elems = flush_bytes / sizeof(uint32_t);
    uint32_t* d_l2_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_l2_flush, flush_bytes));

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));

    struct Shape { std::string name; int M; int N; int K; int G; };
    std::vector<Shape> shapes = {
        // Real Llama-3-8B / Qwen2.5-7B Decode (M=1) layers
        {"Llama3-8B_q_proj_M1",       1,  4096,  4096, 128},
        {"Llama3-8B_gate_up_M1",      1, 14336,  4096, 128},
        {"Llama3-8B_down_proj_M1",    1,  4096, 14336, 128},
        {"Qwen2.5-7B_qkv_M1",         1,  5120,  3584, 128},
        {"Qwen2.5-7B_gate_up_M1",     1, 18944,  3584, 128},
        {"Qwen2.5-7B_down_proj_M1",   1,  3584, 18944, 128},
        // Small-Batch Decode Scaling (M = 2, 4, 8)
        {"Llama3-8B_down_proj_M2",    2,  4096, 14336, 128},
        {"Llama3-8B_down_proj_M4",    4,  4096, 14336, 128},
        {"Llama3-8B_down_proj_M8",    8,  4096, 14336, 128},
        {"Llama3-8B_gate_up_M2",      2, 14336,  4096, 128},
        {"Llama3-8B_gate_up_M4",      4, 14336,  4096, 128},
        {"Llama3-8B_gate_up_M8",      8, 14336,  4096, 128},
        // Group size ablation (G=64 vs G=128)
        {"Llama3-8B_down_proj_G64",   1,  4096, 14336,  64},
    };

    std::vector<BenchEntry> results;

    for (const auto& sh : shapes) {
        // Brief thermal cool-down between shapes to prevent laptop GPU throttling
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        int M = sh.M, N = sh.N, K = sh.K, G = sh.G;
        printf("--- Shape: %s (M=%d, N=%d, K=%d, G=%d) ---\n",
               sh.name.c_str(), M, N, K, G);

        QuantizedMatrix qm = generate_awq_matrix(N, K, G, 42);

        std::vector<half> h_X((size_t)M * K);
        uint64_t rng = 12345;
        for (size_t i = 0; i < h_X.size(); ++i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float v = (((uint32_t)(rng >> 32) & 0xFFFF) / 65535.0f - 0.5f) * 1.0f;
            h_X[i] = __float2half(v);
        }

        half *d_X = nullptr, *d_W_fp16 = nullptr, *d_W_tmp = nullptr, *d_Y = nullptr;
        uint32_t *d_qw_std = nullptr, *d_qw_inter = nullptr;
        half *d_scales = nullptr;
        uint8_t *d_zeros = nullptr;
        float *d_Y_fp32 = nullptr, *d_Y_ref = nullptr;

        CUDA_CHECK(cudaMalloc(&d_X, (size_t)M * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_W_fp16, (size_t)N * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_W_tmp, (size_t)N * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Y, (size_t)M * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_Y_fp32, (size_t)M * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Y_ref, (size_t)M * N * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qw_std, qm.qweight_std.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_qw_inter, qm.qweight_interleaved.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_scales, qm.scales.size() * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&d_zeros, qm.zeros.size() * sizeof(uint8_t)));

        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), (size_t)M * K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_fp16, qm.W_dequant_fp16.data(), (size_t)N * K * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qw_std, qm.qweight_std.data(), qm.qweight_std.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qw_inter, qm.qweight_interleaved.data(), qm.qweight_interleaved.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scales, qm.scales.data(), qm.scales.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_zeros, qm.zeros.data(), qm.zeros.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));

        // Exact FP32 GPU reference
        {
            dim3 grid((N + 3) / 4, M);
            fp32_ref_gemv_kernel<<<grid, 128>>>(d_X, d_W_fp16, d_Y_ref, M, N, K);
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        std::vector<float> h_ref((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_Y_ref, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<half> h_Y((size_t)M * N);

        double flops = 2.0 * (double)M * (double)N * (double)K;
        double fp16_bytes = (double)((size_t)N * K * 2 + (size_t)M * K * 2 + (size_t)M * N * 2);
        double w4_bytes = (double)((size_t)N * (K / 2) + (size_t)N * (K / G) * 3 + (size_t)M * K * 2 + (size_t)M * N * 2);

        auto record = [&](const std::string& kname, int sk, double ms, double bytes) {
            CUDA_CHECK(cudaMemcpy(h_Y.data(), d_Y, (size_t)M * N * sizeof(half), cudaMemcpyDeviceToHost));
            double max_e = 0.0, rel_e = 0.0;
            check_accuracy(h_ref, h_Y, max_e, rel_e);
            double bw = bytes / (ms / 1000.0) / 1e9;
            double gf = flops / (ms / 1000.0) / 1e9;
            printf("  %-26s | %7.4f ms | %6.1f GB/s | %7.1f GFLOP/s | maxErr=%.2e relL2=%.2e\n",
                   kname.c_str(), ms, bw, gf, max_e, rel_e);
            results.push_back({sh.name, M, N, K, G, kname, sk, ms, bw, gf, max_e, rel_e});
        };

        // 0. Baseline 0: cuBLAS FP16
        {
            float alpha = 1.0f, beta = 0.0f;
            auto run = [&]() {
                CUBLAS_CHECK(cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K,
                    &alpha,
                    d_W_fp16, CUDA_R_16F, K,
                    d_X, CUDA_R_16F, K,
                    &beta,
                    d_Y, CUDA_R_16F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            };
            double ms = benchmark_cold_l2_ms(run, d_l2_flush, flush_elems);
            record("cublas_fp16", 1, ms, fp16_bytes);
        }

        // 1. Baseline 1: Unfused Dequant + cuBLAS
        {
            float alpha = 1.0f, beta = 0.0f;
            dim3 block(32, 8);
            dim3 grid((K / 8 + block.x - 1) / block.x, (N + block.y - 1) / block.y);
            auto run = [&]() {
                unfused_dequant_kernel<<<grid, block>>>(d_qw_std, d_scales, d_zeros, d_W_tmp, N, K, G);
                CUBLAS_CHECK(cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N,
                    N, M, K,
                    &alpha,
                    d_W_tmp, CUDA_R_16F, K,
                    d_X, CUDA_R_16F, K,
                    &beta,
                    d_Y, CUDA_R_16F, N,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            };
            double ms = benchmark_cold_l2_ms(run, d_l2_flush, flush_elems);
            record("unfused_dequant_cublas", 1, ms, w4_bytes);
        }

        // 2. Baseline 2: v0_awq_naive
        {
            int threads = 128;
            dim3 grid((N + threads - 1) / threads, M);
            auto run = [&]() {
                v0_awq_naive_kernel<<<grid, threads>>>(d_X, d_qw_std, d_scales, d_zeros, d_Y, M, N, K, G);
            };
            double ms = benchmark_cold_l2_ms(run, d_l2_flush, flush_elems, 2, 8);
            record("v0_awq_naive", 1, ms, w4_bytes);
        }

        // 3. Improvement 1: v1_coalesced_vec128
        {
            int threads = V1_WARPS_PER_BLOCK * 32;
            dim3 grid((N + V1_WARPS_PER_BLOCK - 1) / V1_WARPS_PER_BLOCK, M);
            auto run = [&]() {
                v1_coalesced_vec128_kernel<<<grid, threads>>>(d_X, d_qw_std, d_scales, d_zeros, d_Y, M, N, K, G);
            };
            double ms = benchmark_cold_l2_ms(run, d_l2_flush, flush_elems);
            record("v1_coalesced_vec128", 1, ms, w4_bytes);
        }

        // 4. Improvement 2: v2_fast_ieee_unpack
        {
            int threads = V1_WARPS_PER_BLOCK * 32;
            dim3 grid((N + V1_WARPS_PER_BLOCK - 1) / V1_WARPS_PER_BLOCK, M);
            auto run = [&]() {
                v2_fast_ieee_unpack_kernel<<<grid, threads>>>(d_X, d_qw_inter, d_scales, d_zeros, d_Y, M, N, K, G);
            };
            double ms = benchmark_cold_l2_ms(run, d_l2_flush, flush_elems);
            record("v2_fast_ieee_unpack", 1, ms, w4_bytes);
        }

        // 5. Improvement 3: v3_warp_splitk
        auto run_v3 = [&](int split_k, const std::string& label) {
            int threads = V3_WARPS_PER_BLOCK * 32;
            dim3 grid((N + V3_WARPS_PER_BLOCK - 1) / V3_WARPS_PER_BLOCK, split_k);
            int total_out = M * N;
            auto run = [&]() {
                if (split_k > 1) {
                    CUDA_CHECK(cudaMemsetAsync(d_Y_fp32, 0, (size_t)total_out * sizeof(float)));
                }
                if (M == 1) {
                    v3_warp_splitk_kernel<1><<<grid, threads>>>(d_X, d_qw_inter, d_scales, d_zeros, d_Y_fp32, d_Y, N, K, G, split_k);
                } else if (M == 2) {
                    v3_warp_splitk_kernel<2><<<grid, threads>>>(d_X, d_qw_inter, d_scales, d_zeros, d_Y_fp32, d_Y, N, K, G, split_k);
                } else if (M == 4) {
                    v3_warp_splitk_kernel<4><<<grid, threads>>>(d_X, d_qw_inter, d_scales, d_zeros, d_Y_fp32, d_Y, N, K, G, split_k);
                } else if (M == 8) {
                    v3_warp_splitk_kernel<8><<<grid, threads>>>(d_X, d_qw_inter, d_scales, d_zeros, d_Y_fp32, d_Y, N, K, G, split_k);
                }
                if (split_k > 1) {
                    fp32_to_fp16_kernel<<<(total_out + 255) / 256, 256>>>(d_Y_fp32, d_Y, total_out);
                }
            };
            double ms = benchmark_cold_l2_ms(run, d_l2_flush, flush_elems);
            record(label, split_k, ms, w4_bytes);
        };

        run_v3(1, "v3_warp_shfl_sk1");
        if (K >= 8192) {
            run_v3(2, "v3_warp_shfl_sk2");
            run_v3(4, "v3_warp_shfl_sk4");
        }

        printf("\n");
        CUDA_CHECK(cudaFree(d_X));
        CUDA_CHECK(cudaFree(d_W_fp16));
        CUDA_CHECK(cudaFree(d_W_tmp));
        CUDA_CHECK(cudaFree(d_Y));
        CUDA_CHECK(cudaFree(d_Y_fp32));
        CUDA_CHECK(cudaFree(d_Y_ref));
        CUDA_CHECK(cudaFree(d_qw_std));
        CUDA_CHECK(cudaFree(d_qw_inter));
        CUDA_CHECK(cudaFree(d_scales));
        CUDA_CHECK(cudaFree(d_zeros));
    }

    CUDA_CHECK(cudaFree(d_l2_flush));
    CUBLAS_CHECK(cublasDestroy(handle));

    std::ofstream ofs(out_json);
    ofs << "{\n";
    ofs << "  \"gpu_name\": \"" << prop.name << "\",\n";
    ofs << "  \"sm\": \"" << prop.major << "." << prop.minor << "\",\n";
    ofs << "  \"sm_count\": " << prop.multiProcessorCount << ",\n";
    ofs << "  \"l2_mb\": " << (prop.l2CacheSize / (1024 * 1024)) << ",\n";
    ofs << "  \"vram_gb\": " << std::fixed << std::setprecision(2)
        << (prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0)) << ",\n";
    ofs << "  \"empirical_bw_gbps\": " << std::fixed << std::setprecision(2) << empirical_bw << ",\n";
    ofs << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        ofs << "    {"
            << "\"shape\": \"" << r.shape_name << "\", "
            << "\"M\": " << r.M << ", "
            << "\"N\": " << r.N << ", "
            << "\"K\": " << r.K << ", "
            << "\"G\": " << r.group_size << ", "
            << "\"kernel\": \"" << r.kernel_name << "\", "
            << "\"split_k\": " << r.split_k << ", "
            << "\"latency_ms\": " << std::setprecision(6) << r.latency_ms << ", "
            << "\"eff_bw_gbps\": " << std::setprecision(3) << r.eff_bw_gbps << ", "
            << "\"gflops\": " << std::setprecision(3) << r.gflops << ", "
            << "\"max_abs_err\": " << std::scientific << std::setprecision(3) << r.max_abs_err << ", "
            << "\"rel_l2_err\": " << std::scientific << std::setprecision(3) << r.rel_l2_err
            << "}" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    ofs.close();
    printf("Saved results to %s\n", out_json.c_str());
    return 0;
}

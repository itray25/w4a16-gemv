// Minimal single-launch driver for Nsight Compute (ncu) hardware counter profiling
// Mode 1: --ablation  (runs A0, A1, A2b, A2, A3, A4 on Llama3 gate_up M=1)
// Mode 2: --batch     (runs cublas_fp16 and w4a16_reuse on Llama3 gate_up M=1, M=4, M=8)
// Mode 3: --cache B   (warms B independent 4.19 MiB buffers and profiles the next launch with --cache-control none)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>

#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);} } while(0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s=(x); if(s!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS %d\n",(int)s);exit(1);} } while(0)

constexpr int WARPS = 4;

__global__ void prof_A0_1thr_scalar(const half* __restrict__ X, const uint32_t* __restrict__ qw, const half* __restrict__ sc, const uint8_t* __restrict__ zp, half* __restrict__ Y, int N, int K, int G) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    int Kp = K / 8, ng = K / G;
    const uint32_t* wr = qw + (size_t)n * Kp;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    float acc = 0.0f;
    for (int p = 0; p < Kp; ++p) {
        uint32_t w = wr[p]; int kb = p * 8; int g = kb / G;
        float s = __half2float(sr[g]), z = (float)zr[g], ls = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ls += ((float)((w >> (4 * i)) & 0xF) - z) * __half2float(X[kb + i]);
        acc += ls * s;
    }
    Y[n] = __float2half(acc);
}

__global__ void prof_A1_1warp_scalar(const half* __restrict__ X, const uint32_t* __restrict__ qw, const half* __restrict__ sc, const uint8_t* __restrict__ zp, half* __restrict__ Y, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS + wid;
    if (n >= N) return;
    int Kp = K / 8, ng = K / G;
    const uint32_t* wr = qw + (size_t)n * Kp;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    float acc = 0.0f;
    for (int p = lid; p < Kp; p += 32) {
        uint32_t w = wr[p]; int kb = p * 8; int g = kb / G;
        float s = __half2float(sr[g]), z = (float)zr[g], ls = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) ls += ((float)((w >> (4 * i)) & 0xF) - z) * __half2float(X[kb + i]);
        acc += ls * s;
    }
    __shared__ float smem[WARPS][32];
    smem[wid][lid] = acc; __syncwarp();
    for (int off = 16; off > 0; off >>= 1) { if (lid < off) smem[wid][lid] += smem[wid][lid + off]; __syncwarp(); }
    if (lid == 0) Y[n] = __float2half(smem[wid][0]);
}

__global__ void prof_A2b_vec128_scale_in(const half* __restrict__ X, const uint32_t* __restrict__ qw, const half* __restrict__ sc, const uint8_t* __restrict__ zp, half* __restrict__ Y, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS + wid;
    if (n >= N) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw + (size_t)n * (K / 8));
    int ng = K / G, nv = K / 32;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    float acc = 0.0f;
    for (int v = lid; v < nv; v += 32) {
        uint4 p4 = wv[v]; int kb = v * 32; int g = kb / G;
        float s = __half2float(sr[g]), z = (float)zr[g];
        const float4* xv = reinterpret_cast<const float4*>(X + kb);
        uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 xj = xv[j]; const half* xh = reinterpret_cast<const half*>(&xj); uint32_t w = words[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc += (((float)((w >> (4 * i)) & 0xF) - z) * s) * __half2float(xh[i]);
        }
    }
    __shared__ float smem[WARPS][32];
    smem[wid][lid] = acc; __syncwarp();
    for (int off = 16; off > 0; off >>= 1) { if (lid < off) smem[wid][lid] += smem[wid][lid + off]; __syncwarp(); }
    if (lid == 0) Y[n] = __float2half(smem[wid][0]);
}

__global__ void prof_A2_vec128_scale_hoist(const half* __restrict__ X, const uint32_t* __restrict__ qw, const half* __restrict__ sc, const uint8_t* __restrict__ zp, half* __restrict__ Y, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS + wid;
    if (n >= N) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw + (size_t)n * (K / 8));
    int ng = K / G, nv = K / 32;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    float acc = 0.0f;
    for (int v = lid; v < nv; v += 32) {
        uint4 p4 = wv[v]; int kb = v * 32; int g = kb / G;
        float s = __half2float(sr[g]), z = (float)zr[g];
        const float4* xv = reinterpret_cast<const float4*>(X + kb);
        uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
        float ls = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 xj = xv[j]; const half* xh = reinterpret_cast<const half*>(&xj); uint32_t w = words[j];
            #pragma unroll
            for (int i = 0; i < 8; ++i) ls += ((float)((w >> (4 * i)) & 0xF) - z) * __half2float(xh[i]);
        }
        acc += ls * s;
    }
    __shared__ float smem[WARPS][32];
    smem[wid][lid] = acc; __syncwarp();
    for (int off = 16; off > 0; off >>= 1) { if (lid < off) smem[wid][lid] += smem[wid][lid + off]; __syncwarp(); }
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

__global__ void prof_A3_ieee_smem(const half* __restrict__ X, const uint32_t* __restrict__ qw, const half* __restrict__ sc, const uint8_t* __restrict__ zp, half* __restrict__ Y, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS + wid;
    if (n >= N) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw + (size_t)n * (K / 8));
    int ng = K / G, nv = K / 32;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    float acc = 0.0f;
    for (int v = lid; v < nv; v += 32) {
        uint4 p4 = wv[v]; int kb = v * 32; int g = kb / G;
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
    __shared__ float smem[WARPS][32];
    smem[wid][lid] = acc; __syncwarp();
    for (int off = 16; off > 0; off >>= 1) { if (lid < off) smem[wid][lid] += smem[wid][lid + off]; __syncwarp(); }
    if (lid == 0) Y[n] = __float2half(smem[wid][0]);
}

template <int BM>
__global__ void prof_A5_reuse_shfl(const half* __restrict__ X, const uint32_t* __restrict__ qw, const half* __restrict__ sc, const uint8_t* __restrict__ zp, half* __restrict__ Y, int N, int K, int G) {
    int wid = threadIdx.x / 32, lid = threadIdx.x % 32;
    int n = blockIdx.x * WARPS + wid;
    if (n >= N) return;
    const uint4* wv = reinterpret_cast<const uint4*>(qw + (size_t)n * (K / 8));
    int ng = K / G, nv = K / 32;
    const half* sr = sc + (size_t)n * ng;
    const uint8_t* zr = zp + (size_t)n * ng;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    #pragma unroll 2
    for (int v = lid; v < nv; v += 32) {
        uint4 p4 = __ldg(&wv[v]); int kb = v * 32; int g = kb / G;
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
        if (lid == 0) Y[(size_t)m * N + n] = __float2half(val);
    }
}

int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "--ablation";

    if (mode == "--ablation") {
        const int N = 14336, K = 4096, G = 128;
        half *dX, *dY, *dSc; uint32_t *dQw; uint8_t *dZp;
        CUDA_CHECK(cudaMalloc(&dX, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dY, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dQw, (size_t)N * (K / 8) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dSc, (size_t)N * (K / G) * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dZp, (size_t)N * (K / G) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(dX, 0x34, K * sizeof(half)));
        CUDA_CHECK(cudaMemset(dQw, 0x5A, (size_t)N * (K / 8) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(dSc, 0x3C, (size_t)N * (K / G) * sizeof(half)));
        CUDA_CHECK(cudaMemset(dZp, 8, (size_t)N * (K / G) * sizeof(uint8_t)));

        prof_A0_1thr_scalar<<<(N + 127) / 128, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
        prof_A1_1warp_scalar<<<(N + 3) / 4, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
        prof_A2b_vec128_scale_in<<<(N + 3) / 4, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
        prof_A2_vec128_scale_hoist<<<(N + 3) / 4, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
        prof_A3_ieee_smem<<<(N + 3) / 4, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
        prof_A5_reuse_shfl<1><<<(N + 3) / 4, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
        CUDA_CHECK(cudaDeviceSynchronize());
    } else if (mode == "--batch") {
        const int N = 14336, K = 4096, G = 128;
        half *dX, *dW, *dY, *dSc; uint32_t *dQw; uint8_t *dZp;
        CUDA_CHECK(cudaMalloc(&dX, 8 * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dW, (size_t)N * K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dY, 8 * N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dQw, (size_t)N * (K / 8) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dSc, (size_t)N * (K / G) * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dZp, (size_t)N * (K / G) * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(dX, 0x34, 8 * K * sizeof(half)));
        CUDA_CHECK(cudaMemset(dW, 0x34, (size_t)N * K * sizeof(half)));
        CUDA_CHECK(cudaMemset(dQw, 0x5A, (size_t)N * (K / 8) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(dSc, 0x3C, (size_t)N * (K / G) * sizeof(half)));
        CUDA_CHECK(cudaMemset(dZp, 8, (size_t)N * (K / G) * sizeof(uint8_t)));

        cublasHandle_t h; CUBLAS_CHECK(cublasCreate(&h));
        float a = 1.0f, b = 0.0f;
        for (int M : {1, 4, 8}) {
            CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &a, dW, CUDA_R_16F, K, dX, CUDA_R_16F, K, &b, dY, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            if (M == 1) prof_A5_reuse_shfl<1><<<(N + 3) / 4, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
            else if (M == 4) prof_A5_reuse_shfl<4><<<(N + 3) / 4, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
            else prof_A5_reuse_shfl<8><<<(N + 3) / 4, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUBLAS_CHECK(cublasDestroy(h));
    } else if (mode == "--cache") {
        int B = (argc > 2) ? atoi(argv[2]) : 1;
        const int N = 2048, K = 4096, G = 128;
        const size_t qwe = (size_t)N * (K / 8), me = (size_t)N * (K / G);
        half *dX, *dY, *dSc; uint32_t *dQw; uint8_t *dZp;
        CUDA_CHECK(cudaMalloc(&dX, K * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dY, N * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dQw, (size_t)B * qwe * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dSc, (size_t)B * me * sizeof(half)));
        CUDA_CHECK(cudaMalloc(&dZp, (size_t)B * me * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemset(dX, 0x34, K * sizeof(half)));
        CUDA_CHECK(cudaMemset(dQw, 0x5A, (size_t)B * qwe * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(dSc, 0x3C, (size_t)B * me * sizeof(half)));
        CUDA_CHECK(cudaMemset(dZp, 8, (size_t)B * me * sizeof(uint8_t)));

        // Warm B distinct buffers twice (2*B launches) so L2 reaches steady-state residency for working set B
        for (int r = 0; r < 2 * B; ++r) {
            int bi = r % B;
            prof_A5_reuse_shfl<1><<<(N + 3) / 4, 128>>>(dX, dQw + (size_t)bi * qwe, dSc + (size_t)bi * me, dZp + (size_t)bi * me, dY, N, K, G);
        }
        // Target launch (launch index = 2*B): reads buffer 0 after cycling through all B buffers!
        prof_A5_reuse_shfl<1><<<(N + 3) / 4, 128>>>(dX, dQw, dSc, dZp, dY, N, K, G);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    return 0;
}

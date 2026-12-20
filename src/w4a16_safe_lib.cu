#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

constexpr int WARPS_PER_BLOCK = 4;

template <int BM>
__global__ void awq_w4a16_gemv_safe_kernel(const half* __restrict__ X,
                                           const uint32_t* __restrict__ qweight_interleaved,
                                           const half* __restrict__ scales,
                                           const uint8_t* __restrict__ zeros,
                                           half* __restrict__ Y,
                                           int N, int K, int group_size) {
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    int n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (n >= N) return;

    const int n_vec = K / 32;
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
    for (int v = lane_id; v < n_vec; v += 32) {
        uint4 packed4 = __ldg(&w_vec[v]);
        int k_base = v * 32;
        int g = k_base / group_size;
        float s = __half2float(__ldg(&s_row[g]));
        half2 bias2 = __half2half2(__float2half(1024.0f + (float)__ldg(&z_row[g])));

        uint32_t words[4] = {packed4.x, packed4.y, packed4.z, packed4.w};
        float g_acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) g_acc[m] = 0.0f;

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

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float val = acc[m];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);
        }
        if (lane_id == 0) {
            Y[(size_t)m * N + n] = __float2half(val);
        }
    }
}

// Explicit error codes for safe host-side validation:
//   0: success
//  -1: unsupported M (only M in {1, 2, 4, 8} supported)
//  -2: invalid dimensions (N <= 0, K <= 0, K % 32 != 0)
//  -3: invalid group_size (G <= 0, G % 32 != 0, K % G != 0)
//  -4: null pointer
//  -5: pointer not 16-byte aligned (required for uint4/float4 128-bit loads)
//  >0: cudaError_t returned by cudaGetLastError()
#ifdef _WIN32
#define W4A16_EXPORT __declspec(dllexport)
#else
#define W4A16_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

W4A16_EXPORT int launch_awq_w4a16_gemv_safe(
    const void* X,
    const void* qweight_interleaved,
    const void* scales,
    const void* zeros,
    void* Y,
    int M, int N, int K, int group_size,
    void* stream_ptr)
{
    if (!X || !qweight_interleaved || !scales || !zeros || !Y) return -4;
    if (N <= 0 || K <= 0 || (K % 32) != 0) return -2;
    if (group_size <= 0 || (group_size % 32) != 0 || (K % group_size) != 0) return -3;
    if ((((uintptr_t)X & 15u) != 0) || (((uintptr_t)qweight_interleaved & 15u) != 0)) return -5;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);
    dim3 block(WARPS_PER_BLOCK * 32);

    const half* x_h = reinterpret_cast<const half*>(X);
    const uint32_t* qw = reinterpret_cast<const uint32_t*>(qweight_interleaved);
    const half* s_h = reinterpret_cast<const half*>(scales);
    const uint8_t* z_u = reinterpret_cast<const uint8_t*>(zeros);
    half* y_h = reinterpret_cast<half*>(Y);

    if (M == 1) {
        awq_w4a16_gemv_safe_kernel<1><<<grid, block, 0, stream>>>(x_h, qw, s_h, z_u, y_h, N, K, group_size);
    } else if (M == 2) {
        awq_w4a16_gemv_safe_kernel<2><<<grid, block, 0, stream>>>(x_h, qw, s_h, z_u, y_h, N, K, group_size);
    } else if (M == 4) {
        awq_w4a16_gemv_safe_kernel<4><<<grid, block, 0, stream>>>(x_h, qw, s_h, z_u, y_h, N, K, group_size);
    } else if (M == 8) {
        awq_w4a16_gemv_safe_kernel<8><<<grid, block, 0, stream>>>(x_h, qw, s_h, z_u, y_h, N, K, group_size);
    } else {
        return -1;
    }
    return (int)cudaGetLastError();
}

}

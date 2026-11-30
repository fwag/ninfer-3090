#pragma once
// Minimal stand-in for CUDA 12.8's cuda_fp4.h, for toolkits that predate it (CUDA 12.4 is the last
// ppc64le release). Covers what NInfer uses: __nv_fp4x2_e2m1 with a raw __x byte, construction from
// float2 (round to nearest even, saturating, like __nv_cvt_float2_to_fp4x2 with __NV_SATFINITE), and
// conversion to float2 / __half2. Element .x is the low nibble, .y the high nibble, as in cuda_fp4.h.
// E2M1 magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6.

#include <cuda_fp16.h>

namespace ninfer_compat_fp4 {

__host__ __device__ __forceinline__ float e2m1_to_float(unsigned nibble) {
    const unsigned e   = (nibble >> 1) & 0x3u;
    const unsigned m   = nibble & 0x1u;
    const float mag    = e == 0 ? 0.5f * static_cast<float>(m)
                                : (1.0f + 0.5f * static_cast<float>(m)) * static_cast<float>(1u << (e - 1));
    return (nibble & 0x8u) ? -mag : mag;
}

// Round to nearest, ties to even code, saturating at 6. NaN maps to +6 (saturating behaviour).
__host__ __device__ __forceinline__ unsigned float_to_e2m1(float v) {
    const unsigned sign = (v < 0.0f) ? 0x8u : 0x0u;
    const float a       = v < 0.0f ? -v : v;
    unsigned code;
    if (!(a == a))      { return 0x7u; }
    if (a <= 0.25f)     { code = 0; }      // 0.25 ties to 0 (even)
    else if (a < 0.75f) { code = 1; }      // 0.5
    else if (a <= 1.25f){ code = 2; }      // 1.0 (0.75 and 1.25 tie to even)
    else if (a < 1.75f) { code = 3; }      // 1.5
    else if (a <= 2.5f) { code = 4; }      // 2.0 (1.75 and 2.5 tie to even)
    else if (a < 3.5f)  { code = 5; }      // 3.0
    else if (a <= 5.0f) { code = 6; }      // 4.0 (3.5 and 5.0 tie to even)
    else                { code = 7; }      // 6.0 (saturate)
    return code == 0 ? 0u : (code | sign); // keep +0 for zero
}

} // namespace ninfer_compat_fp4

struct __nv_fp4x2_e2m1 {
    unsigned char __x;

    __nv_fp4x2_e2m1() = default;

    __host__ __device__ explicit __nv_fp4x2_e2m1(const float2 pair)
        : __x(static_cast<unsigned char>(ninfer_compat_fp4::float_to_e2m1(pair.x) |
                                         (ninfer_compat_fp4::float_to_e2m1(pair.y) << 4))) {}

    // Device decode without branches, as nvfp4_codec.cuh's sm_70 route does: E2M1 s.ee.m placed as
    // FP16 s.00ee.m000000000 is the value times 2^-14 (0.5 lands on the subnormal 2^-15), so one
    // power-of-two scale gives the exact value. Low nibble -> .x, high nibble -> .y.
    __device__ __forceinline__ __half2 scaled_down_pair() const {
        const unsigned c    = __x;
        const unsigned bits = ((c & 0x7u) << 9) | ((c & 0x8u) << 12) | ((c & 0x70u) << 21) | ((c & 0x80u) << 24);
        return *reinterpret_cast<const __half2*>(&bits);
    }

    __host__ __device__ explicit operator float2() const {
#if defined(__CUDA_ARCH__)
        const float2 f = __half22float2(scaled_down_pair());
        return make_float2(f.x * 16384.0f, f.y * 16384.0f);
#else
        return make_float2(ninfer_compat_fp4::e2m1_to_float(__x & 0xFu),
                           ninfer_compat_fp4::e2m1_to_float((__x >> 4) & 0xFu));
#endif
    }

    __host__ __device__ explicit operator __half2() const {
#if defined(__CUDA_ARCH__)
        return __hmul2(scaled_down_pair(), __float2half2_rn(16384.0f)); // exact: power-of-two scale
#else
        const float2 f = static_cast<float2>(*this);
        return __floats2half2_rn(f.x, f.y);
#endif
    }
};

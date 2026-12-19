#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Degree-5 least-squares fit coefficients for `2^f` on `f in [-0.5, 0.5]` (max rel err = `2.29e-7`).
/// Shared as a single source of truth across `exp2_ps_512`, `exp2_4x_512`, `silu_4x_512`, and `SILU_CONSTS`.
const EXP2_MIN_T: f32 = -126.0_f32;
const EXP2_MAX_T: f32 = 127.0_f32;
const EXP2_C5: f32 = 1.3395341e-3_f32;
const EXP2_C4: f32 = 9.6708152e-3_f32;
const EXP2_C3: f32 = 5.55034054e-2_f32;
const EXP2_C2: f32 = 2.402221087e-1_f32;
const EXP2_C1: f32 = 6.931472001e-1_f32;
const EXP2_C0: f32 = 1.0000000524_f32;
const EXP2_BIAS: i32 = 0x7f;
const NEG_LOG2E: f32 = -1.4426950408889634_f32;

/// Fast AVX-512F 2^t for FP32 via range reduction `t = n + f` (`f in [-0.5, 0.5]`),
/// degree-5 minimax polynomial for `2^f`, and IEEE-754 exponent scaling.
/// Avoids the 2 extra `fnmadd` instructions of `exp(x)` range reduction (`ln2_hi/lo`)!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
pub unsafe fn exp2_ps_512(t: __m512) -> __m512 {
    let min_t = _mm512_set1_ps(EXP2_MIN_T);
    let max_t = _mm512_set1_ps(EXP2_MAX_T);
    let t = _mm512_min_ps(_mm512_max_ps(t, min_t), max_t);
    let n = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let f = _mm512_sub_ps(t, n);

    let c5 = _mm512_set1_ps(EXP2_C5);
    let c4 = _mm512_set1_ps(EXP2_C4);
    let c3 = _mm512_set1_ps(EXP2_C3);
    let c2 = _mm512_set1_ps(EXP2_C2);
    let c1 = _mm512_set1_ps(EXP2_C1);
    let c0 = _mm512_set1_ps(EXP2_C0);

    let mut y = _mm512_fmadd_ps(c5, f, c4);
    y = _mm512_fmadd_ps(y, f, c3);
    y = _mm512_fmadd_ps(y, f, c2);
    y = _mm512_fmadd_ps(y, f, c1);
    y = _mm512_fmadd_ps(y, f, c0);

    let emm0 = _mm512_cvtps_epi32(n);
    let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(emm0, _mm512_set1_epi32(EXP2_BIAS)), 23));
    _mm512_mul_ps(y, pow2n)
    
}

/// 4-way interleaved `2^t` for hiding Skylake-SP 4-cycle FMA latency in Softmax.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
pub unsafe fn exp2_4x_512(t0: __m512, t1: __m512, t2: __m512, t3: __m512) -> [__m512; 4] {
    let min_t = _mm512_set1_ps(EXP2_MIN_T);
    let max_t = _mm512_set1_ps(EXP2_MAX_T);
    let c5 = _mm512_set1_ps(EXP2_C5);
    let c4 = _mm512_set1_ps(EXP2_C4);
    let c3 = _mm512_set1_ps(EXP2_C3);
    let c2 = _mm512_set1_ps(EXP2_C2);
    let c1 = _mm512_set1_ps(EXP2_C1);
    let c0 = _mm512_set1_ps(EXP2_C0);
    let bias = _mm512_set1_epi32(EXP2_BIAS);

    let t0 = _mm512_min_ps(_mm512_max_ps(t0, min_t), max_t);
    let t1 = _mm512_min_ps(_mm512_max_ps(t1, min_t), max_t);
    let t2 = _mm512_min_ps(_mm512_max_ps(t2, min_t), max_t);
    let t3 = _mm512_min_ps(_mm512_max_ps(t3, min_t), max_t);

    let n0 = _mm512_roundscale_ps(t0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let n1 = _mm512_roundscale_ps(t1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let n2 = _mm512_roundscale_ps(t2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let n3 = _mm512_roundscale_ps(t3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    let f0 = _mm512_sub_ps(t0, n0);
    let f1 = _mm512_sub_ps(t1, n1);
    let f2 = _mm512_sub_ps(t2, n2);
    let f3 = _mm512_sub_ps(t3, n3);

    let mut y0 = _mm512_fmadd_ps(c5, f0, c4);
    let mut y1 = _mm512_fmadd_ps(c5, f1, c4);
    let mut y2 = _mm512_fmadd_ps(c5, f2, c4);
    let mut y3 = _mm512_fmadd_ps(c5, f3, c4);

    y0 = _mm512_fmadd_ps(y0, f0, c3); y1 = _mm512_fmadd_ps(y1, f1, c3);
    y2 = _mm512_fmadd_ps(y2, f2, c3); y3 = _mm512_fmadd_ps(y3, f3, c3);
    y0 = _mm512_fmadd_ps(y0, f0, c2); y1 = _mm512_fmadd_ps(y1, f1, c2);
    y2 = _mm512_fmadd_ps(y2, f2, c2); y3 = _mm512_fmadd_ps(y3, f3, c2);
    y0 = _mm512_fmadd_ps(y0, f0, c1); y1 = _mm512_fmadd_ps(y1, f1, c1);
    y2 = _mm512_fmadd_ps(y2, f2, c1); y3 = _mm512_fmadd_ps(y3, f3, c1);
    y0 = _mm512_fmadd_ps(y0, f0, c0); y1 = _mm512_fmadd_ps(y1, f1, c0);
    y2 = _mm512_fmadd_ps(y2, f2, c0); y3 = _mm512_fmadd_ps(y3, f3, c0);

    let p0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n0), bias), 23));
    let p1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n1), bias), 23));
    let p2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n2), bias), 23));
    let p3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n3), bias), 23));

    [
        _mm512_mul_ps(y0, p0),
        _mm512_mul_ps(y1, p1),
        _mm512_mul_ps(y2, p2),
        _mm512_mul_ps(y3, p3),
    ]
    
}

/// Fast AVX-512F SiLU(x) = x / (1 + 2^(-x * log2e)) using rcp14 + 1 Newton-Raphson step.
/// Accuracy < 1e-6 relative error in FP32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
pub unsafe fn silu_ps_512(x: __m512) -> __m512 {
    unsafe {
    let one = _mm512_set1_ps(1.0_f32);
    let two = _mm512_set1_ps(2.0_f32);
    let neg_log2e = _mm512_set1_ps(NEG_LOG2E);
    let denom = _mm512_add_ps(one, exp2_ps_512(_mm512_mul_ps(x, neg_log2e)));
    let r = _mm512_rcp14_ps(denom);
    let r = _mm512_mul_ps(r, _mm512_fnmadd_ps(denom, r, two));
    _mm512_mul_ps(x, r)
    }
}

/// 4-way interleaved SiLU for hiding Skylake-SP 4-cycle FMA/RCP latency (4x throughput!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
pub unsafe fn silu_4x_512(x0: __m512, x1: __m512, x2: __m512, x3: __m512) -> [__m512; 4] {
    let neg_log2e = _mm512_set1_ps(NEG_LOG2E);
    let min_t = _mm512_set1_ps(EXP2_MIN_T);
    let max_t = _mm512_set1_ps(EXP2_MAX_T);
    let c5 = _mm512_set1_ps(EXP2_C5);
    let c4 = _mm512_set1_ps(EXP2_C4);
    let c3 = _mm512_set1_ps(EXP2_C3);
    let c2 = _mm512_set1_ps(EXP2_C2);
    let c1 = _mm512_set1_ps(EXP2_C1);
    let one = _mm512_set1_ps(1.0_f32);
    let c0 = _mm512_set1_ps(EXP2_C0);
    let two = _mm512_set1_ps(2.0_f32);
    let bias = _mm512_set1_epi32(EXP2_BIAS);

    let t0 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x0, neg_log2e), min_t), max_t);
    let t1 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x1, neg_log2e), min_t), max_t);
    let t2 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x2, neg_log2e), min_t), max_t);
    let t3 = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(x3, neg_log2e), min_t), max_t);

    let n0 = _mm512_roundscale_ps(t0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let n1 = _mm512_roundscale_ps(t1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let n2 = _mm512_roundscale_ps(t2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    let n3 = _mm512_roundscale_ps(t3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);

    let f0 = _mm512_sub_ps(t0, n0);
    let f1 = _mm512_sub_ps(t1, n1);
    let f2 = _mm512_sub_ps(t2, n2);
    let f3 = _mm512_sub_ps(t3, n3);

    let mut y0 = _mm512_fmadd_ps(c5, f0, c4);
    let mut y1 = _mm512_fmadd_ps(c5, f1, c4);
    let mut y2 = _mm512_fmadd_ps(c5, f2, c4);
    let mut y3 = _mm512_fmadd_ps(c5, f3, c4);

    y0 = _mm512_fmadd_ps(y0, f0, c3); y1 = _mm512_fmadd_ps(y1, f1, c3);
    y2 = _mm512_fmadd_ps(y2, f2, c3); y3 = _mm512_fmadd_ps(y3, f3, c3);
    y0 = _mm512_fmadd_ps(y0, f0, c2); y1 = _mm512_fmadd_ps(y1, f1, c2);
    y2 = _mm512_fmadd_ps(y2, f2, c2); y3 = _mm512_fmadd_ps(y3, f3, c2);
    y0 = _mm512_fmadd_ps(y0, f0, c1); y1 = _mm512_fmadd_ps(y1, f1, c1);
    y2 = _mm512_fmadd_ps(y2, f2, c1); y3 = _mm512_fmadd_ps(y3, f3, c1);
    y0 = _mm512_fmadd_ps(y0, f0, c0); y1 = _mm512_fmadd_ps(y1, f1, c0);
    y2 = _mm512_fmadd_ps(y2, f2, c0); y3 = _mm512_fmadd_ps(y3, f3, c0);

    let p0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n0), bias), 23));
    let p1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n1), bias), 23));
    let p2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n2), bias), 23));
    let p3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n3), bias), 23));

    let d0 = _mm512_fmadd_ps(y0, p0, one);
    let d1 = _mm512_fmadd_ps(y1, p1, one);
    let d2 = _mm512_fmadd_ps(y2, p2, one);
    let d3 = _mm512_fmadd_ps(y3, p3, one);

    let r0 = _mm512_rcp14_ps(d0); let r1 = _mm512_rcp14_ps(d1);
    let r2 = _mm512_rcp14_ps(d2); let r3 = _mm512_rcp14_ps(d3);

    let r0 = _mm512_mul_ps(r0, _mm512_fnmadd_ps(d0, r0, two));
    let r1 = _mm512_mul_ps(r1, _mm512_fnmadd_ps(d1, r1, two));
    let r2 = _mm512_mul_ps(r2, _mm512_fnmadd_ps(d2, r2, two));
    let r3 = _mm512_mul_ps(r3, _mm512_fnmadd_ps(d3, r3, two));

    [_mm512_mul_ps(x0, r0), _mm512_mul_ps(x1, r1), _mm512_mul_ps(x2, r2), _mm512_mul_ps(x3, r3)]
    
}

/// 64B-aligned constant table for inline ASM fused SiLU `{1to16}` broadcasts (zero register pressure!).
#[repr(C, align(64))]
pub struct SiluConsts {
    pub neg_log2e: f32, // 0
    pub min_t: f32,     // 4
    pub max_t: f32,     // 8
    pub c5: f32,        // 12
    pub c4: f32,        // 16
    pub c3: f32,        // 20
    pub c2: f32,        // 24
    pub c1: f32,        // 28
    pub one: f32,       // 32
    pub two: f32,       // 36
    pub bias: i32,      // 40
    pub _pad: [i32; 5],
}

pub static SILU_CONSTS: SiluConsts = SiluConsts {
    neg_log2e: NEG_LOG2E,
    min_t: EXP2_MIN_T,
    max_t: EXP2_MAX_T,
    c5: EXP2_C5,
    c4: EXP2_C4,
    c3: EXP2_C3,
    c2: EXP2_C2,
    c1: EXP2_C1,
    one: 1.0_f32,
    two: 2.0_f32,
    bias: EXP2_BIAS,
    _pad: [0; 5],
};

// Compile-time layout assertions guarding inline ASM `{1to16}` constant offsets.
const _: () = {
    use core::mem::offset_of;
    assert!(offset_of!(SiluConsts, neg_log2e) == 0);
    assert!(offset_of!(SiluConsts, min_t) == 4);
    assert!(offset_of!(SiluConsts, max_t) == 8);
    assert!(offset_of!(SiluConsts, c5) == 12);
    assert!(offset_of!(SiluConsts, c4) == 16);
    assert!(offset_of!(SiluConsts, c3) == 20);
    assert!(offset_of!(SiluConsts, c2) == 24);
    assert!(offset_of!(SiluConsts, c1) == 28);
    assert!(offset_of!(SiluConsts, one) == 32);
    assert!(offset_of!(SiluConsts, two) == 36);
    assert!(offset_of!(SiluConsts, bias) == 40);
};

/// Fast AVX-512F Sigmoid(x) = 1 / (1 + exp(-x))
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
pub unsafe fn sigmoid_ps_512(x: __m512) -> __m512 {
    unsafe {
    let one = _mm512_set1_ps(1.0_f32);
    let two = _mm512_set1_ps(2.0_f32);
    let neg_log2e = _mm512_set1_ps(NEG_LOG2E);
    let denom = _mm512_add_ps(one, exp2_ps_512(_mm512_mul_ps(x, neg_log2e)));
    let r = _mm512_rcp14_ps(denom);
    _mm512_mul_ps(r, _mm512_fnmadd_ps(denom, r, two))
    }
}

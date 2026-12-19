//! Shared AVX-512F inline ASM macro fragments and epilogue helpers.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::super::math::{silu_4x_512, silu_ps_512};

/// Inline ASM 2-wide in-place SiLU: `x0, x1` -> `silu(x0), silu(x1)` using ONLY 6 temp ZMMs!
/// Constant table pointer `sc` points to `SILU_CONSTS`.
macro_rules! silu_2_asm {
    ($x0:literal, $x1:literal, $t0:literal, $t1:literal, $f0:literal, $f1:literal, $y0:literal, $y1:literal) => {
        concat!(
            "vmulps ", $t0, ", ", $x0, ", [{sc} + 0]{{1to16}}\n",
            "vmulps ", $t1, ", ", $x1, ", [{sc} + 0]{{1to16}}\n",
            "vmaxps ", $t0, ", ", $t0, ", [{sc} + 4]{{1to16}}\n",
            "vmaxps ", $t1, ", ", $t1, ", [{sc} + 4]{{1to16}}\n",
            "vminps ", $t0, ", ", $t0, ", [{sc} + 8]{{1to16}}\n",
            "vminps ", $t1, ", ", $t1, ", [{sc} + 8]{{1to16}}\n",
            "vrndscaleps ", $f0, ", ", $t0, ", 0x08\n",
            "vrndscaleps ", $f1, ", ", $t1, ", 0x08\n",
            "vsubps ", $t0, ", ", $t0, ", ", $f0, "\n",
            "vsubps ", $t1, ", ", $t1, ", ", $f1, "\n",
            "vcvtps2dq ", $f0, ", ", $f0, "\n",
            "vcvtps2dq ", $f1, ", ", $f1, "\n",
            "vpaddd ", $f0, ", ", $f0, ", [{sc} + 40]{{1to16}}\n",
            "vpaddd ", $f1, ", ", $f1, ", [{sc} + 40]{{1to16}}\n",
            "vpslld ", $f0, ", ", $f0, ", 23\n",
            "vpslld ", $f1, ", ", $f1, ", 23\n",
            "vbroadcastss ", $y0, ", dword ptr [{sc} + 12]\n",
            "vmovaps ", $y1, ", ", $y0, "\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 16]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 16]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 20]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 20]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 24]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 24]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 28]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 28]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $f0, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $f1, ", [{sc} + 32]{{1to16}}\n",
            "vrcp14ps ", $t0, ", ", $y0, "\n",
            "vrcp14ps ", $t1, ", ", $y1, "\n",
            "vbroadcastss ", $f0, ", dword ptr [{sc} + 36]\n",
            "vmovaps ", $f1, ", ", $f0, "\n",
            "vfnmadd231ps ", $f0, ", ", $y0, ", ", $t0, "\n",
            "vfnmadd231ps ", $f1, ", ", $y1, ", ", $t1, "\n",
            "vmulps ", $t0, ", ", $t0, ", ", $f0, "\n",
            "vmulps ", $t1, ", ", $t1, ", ", $f1, "\n",
            "vmulps ", $x0, ", ", $x0, ", ", $t0, "\n",
            "vmulps ", $x1, ", ", $x1, ", ", $t1, "\n",
        )
    };
}

/// Inline ASM 4-wide in-place SiLU: uses 12 temp ZMMs (`zmm24..31` + 4 already-stored accs!).
macro_rules! silu_4_asm {
    ($x0:literal, $x1:literal, $x2:literal, $x3:literal,
     $t0:literal, $t1:literal, $t2:literal, $t3:literal,
     $f0:literal, $f1:literal, $f2:literal, $f3:literal,
     $y0:literal, $y1:literal, $y2:literal, $y3:literal) => {
        concat!(
            "vmulps ", $t0, ", ", $x0, ", [{sc} + 0]{{1to16}}\n",
            "vmulps ", $t1, ", ", $x1, ", [{sc} + 0]{{1to16}}\n",
            "vmulps ", $t2, ", ", $x2, ", [{sc} + 0]{{1to16}}\n",
            "vmulps ", $t3, ", ", $x3, ", [{sc} + 0]{{1to16}}\n",
            "vmaxps ", $t0, ", ", $t0, ", [{sc} + 4]{{1to16}}\n",
            "vmaxps ", $t1, ", ", $t1, ", [{sc} + 4]{{1to16}}\n",
            "vmaxps ", $t2, ", ", $t2, ", [{sc} + 4]{{1to16}}\n",
            "vmaxps ", $t3, ", ", $t3, ", [{sc} + 4]{{1to16}}\n",
            "vminps ", $t0, ", ", $t0, ", [{sc} + 8]{{1to16}}\n",
            "vminps ", $t1, ", ", $t1, ", [{sc} + 8]{{1to16}}\n",
            "vminps ", $t2, ", ", $t2, ", [{sc} + 8]{{1to16}}\n",
            "vminps ", $t3, ", ", $t3, ", [{sc} + 8]{{1to16}}\n",
            "vrndscaleps ", $f0, ", ", $t0, ", 0x08\n",
            "vrndscaleps ", $f1, ", ", $t1, ", 0x08\n",
            "vrndscaleps ", $f2, ", ", $t2, ", 0x08\n",
            "vrndscaleps ", $f3, ", ", $t3, ", 0x08\n",
            "vsubps ", $t0, ", ", $t0, ", ", $f0, "\n",
            "vsubps ", $t1, ", ", $t1, ", ", $f1, "\n",
            "vsubps ", $t2, ", ", $t2, ", ", $f2, "\n",
            "vsubps ", $t3, ", ", $t3, ", ", $f3, "\n",
            "vcvtps2dq ", $f0, ", ", $f0, "\n",
            "vcvtps2dq ", $f1, ", ", $f1, "\n",
            "vcvtps2dq ", $f2, ", ", $f2, "\n",
            "vcvtps2dq ", $f3, ", ", $f3, "\n",
            "vpaddd ", $f0, ", ", $f0, ", [{sc} + 40]{{1to16}}\n",
            "vpaddd ", $f1, ", ", $f1, ", [{sc} + 40]{{1to16}}\n",
            "vpaddd ", $f2, ", ", $f2, ", [{sc} + 40]{{1to16}}\n",
            "vpaddd ", $f3, ", ", $f3, ", [{sc} + 40]{{1to16}}\n",
            "vpslld ", $f0, ", ", $f0, ", 23\n",
            "vpslld ", $f1, ", ", $f1, ", 23\n",
            "vpslld ", $f2, ", ", $f2, ", 23\n",
            "vpslld ", $f3, ", ", $f3, ", 23\n",
            "vbroadcastss ", $y0, ", dword ptr [{sc} + 12]\n",
            "vmovaps ", $y1, ", ", $y0, "\n",
            "vmovaps ", $y2, ", ", $y0, "\n",
            "vmovaps ", $y3, ", ", $y0, "\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 16]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 16]{{1to16}}\n",
            "vfmadd213ps ", $y2, ", ", $t2, ", [{sc} + 16]{{1to16}}\n",
            "vfmadd213ps ", $y3, ", ", $t3, ", [{sc} + 16]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 20]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 20]{{1to16}}\n",
            "vfmadd213ps ", $y2, ", ", $t2, ", [{sc} + 20]{{1to16}}\n",
            "vfmadd213ps ", $y3, ", ", $t3, ", [{sc} + 20]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 24]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 24]{{1to16}}\n",
            "vfmadd213ps ", $y2, ", ", $t2, ", [{sc} + 24]{{1to16}}\n",
            "vfmadd213ps ", $y3, ", ", $t3, ", [{sc} + 24]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 28]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 28]{{1to16}}\n",
            "vfmadd213ps ", $y2, ", ", $t2, ", [{sc} + 28]{{1to16}}\n",
            "vfmadd213ps ", $y3, ", ", $t3, ", [{sc} + 28]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $t0, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $t1, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y2, ", ", $t2, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y3, ", ", $t3, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y0, ", ", $f0, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y1, ", ", $f1, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y2, ", ", $f2, ", [{sc} + 32]{{1to16}}\n",
            "vfmadd213ps ", $y3, ", ", $f3, ", [{sc} + 32]{{1to16}}\n",
            "vrcp14ps ", $t0, ", ", $y0, "\n",
            "vrcp14ps ", $t1, ", ", $y1, "\n",
            "vrcp14ps ", $t2, ", ", $y2, "\n",
            "vrcp14ps ", $t3, ", ", $y3, "\n",
            "vbroadcastss ", $f0, ", dword ptr [{sc} + 36]\n",
            "vmovaps ", $f1, ", ", $f0, "\n",
            "vmovaps ", $f2, ", ", $f0, "\n",
            "vmovaps ", $f3, ", ", $f0, "\n",
            "vfnmadd231ps ", $f0, ", ", $y0, ", ", $t0, "\n",
            "vfnmadd231ps ", $f1, ", ", $y1, ", ", $t1, "\n",
            "vfnmadd231ps ", $f2, ", ", $y2, ", ", $t2, "\n",
            "vfnmadd231ps ", $f3, ", ", $y3, ", ", $t3, "\n",
            "vmulps ", $t0, ", ", $t0, ", ", $f0, "\n",
            "vmulps ", $t1, ", ", $t1, ", ", $f1, "\n",
            "vmulps ", $t2, ", ", $t2, ", ", $f2, "\n",
            "vmulps ", $t3, ", ", $t3, ", ", $f3, "\n",
            "vmulps ", $x0, ", ", $x0, ", ", $t0, "\n",
            "vmulps ", $x1, ", ", $x1, ", ", $t1, "\n",
            "vmulps ", $x2, ", ", $x2, ", ", $t2, "\n",
            "vmulps ", $x3, ", ", $x3, ", ", $t3, "\n",
        )
    };
}

/// Apply fused in-register SiLU to ALL 24 ZMM accumulators (zmm0..zmm23) and store ONCE!
/// Zero stack spills, zero L1d store->load roundtrip, 4-wide interleaved for rows 1..5!
macro_rules! silu_store_6x4 {
    ($o:ident, $plane:ident) => {
        concat!(
            // Pixel 0 (zmm0..3): two 2-wide batches using zmm24..29, freeing zmm0..3 immediately!
            silu_2_asm!("zmm0", "zmm1", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29"),
            silu_2_asm!("zmm2", "zmm3", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29"),
            "vmovaps [{", stringify!($o), "} + 0*64], zmm0\n",
            "add {", stringify!($o), "}, {", stringify!($plane), "}\n",
            "vmovaps [{", stringify!($o), "} + 0*64], zmm1\n",
            "add {", stringify!($o), "}, {", stringify!($plane), "}\n",
            "vmovaps [{", stringify!($o), "} + 0*64], zmm2\n",
            "add {", stringify!($o), "}, {", stringify!($plane), "}\n",
            "vmovaps [{", stringify!($o), "} + 0*64], zmm3\n",
            // Now zmm0..3 are FREE! Use zmm0..3 + zmm24..31 = 12 temp ZMMs for full 4-wide SiLU on pixels 1..5!
            silu_4_asm!("zmm4",  "zmm5",  "zmm6",  "zmm7",  "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            silu_4_asm!("zmm8",  "zmm9",  "zmm10", "zmm11", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            silu_4_asm!("zmm12", "zmm13", "zmm14", "zmm15", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            silu_4_asm!("zmm16", "zmm17", "zmm18", "zmm19", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            silu_4_asm!("zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            // Store remaining 5 pixels across the 4 OC planes (walking back from plane 3 -> 0)
            "vmovaps [{", stringify!($o), "} + 1*64], zmm7\n",
            "vmovaps [{", stringify!($o), "} + 2*64], zmm11\n",
            "vmovaps [{", stringify!($o), "} + 3*64], zmm15\n",
            "vmovaps [{", stringify!($o), "} + 4*64], zmm19\n",
            "vmovaps [{", stringify!($o), "} + 5*64], zmm23\n",
            "sub {", stringify!($o), "}, {", stringify!($plane), "}\n",
            "vmovaps [{", stringify!($o), "} + 1*64], zmm6\n",
            "vmovaps [{", stringify!($o), "} + 2*64], zmm10\n",
            "vmovaps [{", stringify!($o), "} + 3*64], zmm14\n",
            "vmovaps [{", stringify!($o), "} + 4*64], zmm18\n",
            "vmovaps [{", stringify!($o), "} + 5*64], zmm22\n",
            "sub {", stringify!($o), "}, {", stringify!($plane), "}\n",
            "vmovaps [{", stringify!($o), "} + 1*64], zmm5\n",
            "vmovaps [{", stringify!($o), "} + 2*64], zmm9\n",
            "vmovaps [{", stringify!($o), "} + 3*64], zmm13\n",
            "vmovaps [{", stringify!($o), "} + 4*64], zmm17\n",
            "vmovaps [{", stringify!($o), "} + 5*64], zmm21\n",
            "sub {", stringify!($o), "}, {", stringify!($plane), "}\n",
            "vmovaps [{", stringify!($o), "} + 1*64], zmm4\n",
            "vmovaps [{", stringify!($o), "} + 2*64], zmm8\n",
            "vmovaps [{", stringify!($o), "} + 3*64], zmm12\n",
            "vmovaps [{", stringify!($o), "} + 4*64], zmm16\n",
            "vmovaps [{", stringify!($o), "} + 5*64], zmm20\n",
        )
    };
}

/// Macro: execute one `c` slice (for `6x4`) reading directly from `nChw16c` pixels spaced by `$px_step` bytes!
macro_rules! fma_6x4_step {
    ($c_off:literal, $b_off:literal, $px_step:literal) => {
        concat!(
            "vmovaps zmm24, [{b} + ", stringify!($b_off), " + 0]\n",
            "vmovaps zmm25, [{b} + ", stringify!($b_off), " + 64]\n",
            "vmovaps zmm26, [{b} + ", stringify!($b_off), " + 128]\n",
            "vmovaps zmm27, [{b} + ", stringify!($b_off), " + 192]\n",
            "vbroadcastss zmm28, dword ptr [{ip} + 0*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm29, dword ptr [{ip} + 1*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm30, dword ptr [{ip} + 2*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm31, dword ptr [{ip} + 3*", $px_step, " + ", stringify!($c_off), "]\n",
            "vfmadd231ps zmm0,  zmm24, zmm28\nvfmadd231ps zmm1,  zmm25, zmm28\nvfmadd231ps zmm2,  zmm26, zmm28\nvfmadd231ps zmm3,  zmm27, zmm28\n",
            "vbroadcastss zmm28, dword ptr [{ip} + 4*", $px_step, " + ", stringify!($c_off), "]\n",
            "vfmadd231ps zmm4,  zmm24, zmm29\nvfmadd231ps zmm5,  zmm25, zmm29\nvfmadd231ps zmm6,  zmm26, zmm29\nvfmadd231ps zmm7,  zmm27, zmm29\n",
            "vbroadcastss zmm29, dword ptr [{ip} + 5*", $px_step, " + ", stringify!($c_off), "]\n",
            "vfmadd231ps zmm8,  zmm24, zmm30\nvfmadd231ps zmm9,  zmm25, zmm30\nvfmadd231ps zmm10, zmm26, zmm30\nvfmadd231ps zmm11, zmm27, zmm30\n",
            "vfmadd231ps zmm12, zmm24, zmm31\nvfmadd231ps zmm13, zmm25, zmm31\nvfmadd231ps zmm14, zmm26, zmm31\nvfmadd231ps zmm15, zmm27, zmm31\n",
            "vfmadd231ps zmm16, zmm24, zmm28\nvfmadd231ps zmm17, zmm25, zmm28\nvfmadd231ps zmm18, zmm26, zmm28\nvfmadd231ps zmm19, zmm27, zmm28\n",
            "vfmadd231ps zmm20, zmm24, zmm29\nvfmadd231ps zmm21, zmm25, zmm29\nvfmadd231ps zmm22, zmm26, zmm29\nvfmadd231ps zmm23, zmm27, zmm29\n",
        )
    };
}

/// Macro: execute one `c` slice (for `12x2`) reading directly from `nChw16c` pixels spaced by `$px_step` bytes!
macro_rules! fma_12x2_step {
    ($c_off:literal, $b_off:literal, $px_step:literal) => {
        concat!(
            "vmovaps zmm24, [{b} + ", stringify!($b_off), " + 0]\n",
            "vmovaps zmm25, [{b} + ", stringify!($b_off), " + 64]\n",
            "vbroadcastss zmm26, dword ptr [{ip} + 0*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm27, dword ptr [{ip} + 1*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm28, dword ptr [{ip} + 2*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm29, dword ptr [{ip} + 3*", $px_step, " + ", stringify!($c_off), "]\n",
            "vfmadd231ps zmm0,  zmm24, zmm26\nvfmadd231ps zmm1,  zmm25, zmm26\n",
            "vfmadd231ps zmm2,  zmm24, zmm27\nvfmadd231ps zmm3,  zmm25, zmm27\n",
            "vfmadd231ps zmm4,  zmm24, zmm28\nvfmadd231ps zmm5,  zmm25, zmm28\n",
            "vfmadd231ps zmm6,  zmm24, zmm29\nvfmadd231ps zmm7,  zmm25, zmm29\n",
            "vbroadcastss zmm26, dword ptr [{ip} + 4*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm27, dword ptr [{ip} + 5*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm28, dword ptr [{ip} + 6*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm29, dword ptr [{ip} + 7*", $px_step, " + ", stringify!($c_off), "]\n",
            "vfmadd231ps zmm8,  zmm24, zmm26\nvfmadd231ps zmm9,  zmm25, zmm26\n",
            "vfmadd231ps zmm10, zmm24, zmm27\nvfmadd231ps zmm11, zmm25, zmm27\n",
            "vfmadd231ps zmm12, zmm24, zmm28\nvfmadd231ps zmm13, zmm25, zmm28\n",
            "vfmadd231ps zmm14, zmm24, zmm29\nvfmadd231ps zmm15, zmm25, zmm29\n",
            "vbroadcastss zmm26, dword ptr [{ip} + 8*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm27, dword ptr [{ip} + 9*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm28, dword ptr [{ip} + 10*", $px_step, " + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm29, dword ptr [{ip} + 11*", $px_step, " + ", stringify!($c_off), "]\n",
            "vfmadd231ps zmm16, zmm24, zmm26\nvfmadd231ps zmm17, zmm25, zmm26\n",
            "vfmadd231ps zmm18, zmm24, zmm27\nvfmadd231ps zmm19, zmm25, zmm27\n",
            "vfmadd231ps zmm20, zmm24, zmm28\nvfmadd231ps zmm21, zmm25, zmm28\n",
            "vfmadd231ps zmm22, zmm24, zmm29\nvfmadd231ps zmm23, zmm25, zmm29\n",
        )
    };
}

#[repr(C)]
pub(super) struct Direct3x3Args {
    pub bias: *const f32,
    pub out0: *mut f32,
    pub out_plane_bytes: usize,
    pub in_plane_bytes: usize,
    pub row_bytes: usize,
}

// Compile-time layout assertions guarding inline ASM struct offsets.
const _: () = {
    use core::mem::offset_of;
    assert!(offset_of!(Direct3x3Args, bias) == 0);
    assert!(offset_of!(Direct3x3Args, out0) == 8);
    assert!(offset_of!(Direct3x3Args, out_plane_bytes) == 16);
    assert!(offset_of!(Direct3x3Args, in_plane_bytes) == 24);
    assert!(offset_of!(Direct3x3Args, row_bytes) == 32);
};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
pub(super) unsafe fn epilogue_span(dst: *mut f32, res: *const f32, n_pixels: usize, apply_silu: bool) {
    unsafe {
    if !apply_silu && res.is_null() { return; }
    let len = n_pixels * 16;
    let mut i = 0;
    if apply_silu {
        while i + 64 <= len {
            let s = silu_4x_512(
                _mm512_load_ps(dst.add(i + 0)),
                _mm512_load_ps(dst.add(i + 16)),
                _mm512_load_ps(dst.add(i + 32)),
                _mm512_load_ps(dst.add(i + 48)),
            );
            if res.is_null() {
                _mm512_store_ps(dst.add(i + 0), s[0]);
                _mm512_store_ps(dst.add(i + 16), s[1]);
                _mm512_store_ps(dst.add(i + 32), s[2]);
                _mm512_store_ps(dst.add(i + 48), s[3]);
            } else {
                _mm512_store_ps(dst.add(i + 0), _mm512_add_ps(s[0], _mm512_load_ps(res.add(i + 0))));
                _mm512_store_ps(dst.add(i + 16), _mm512_add_ps(s[1], _mm512_load_ps(res.add(i + 16))));
                _mm512_store_ps(dst.add(i + 32), _mm512_add_ps(s[2], _mm512_load_ps(res.add(i + 32))));
                _mm512_store_ps(dst.add(i + 48), _mm512_add_ps(s[3], _mm512_load_ps(res.add(i + 48))));
            }
            i += 64;
        }
    }
    while i < len {
        let mut v = _mm512_load_ps(dst.add(i));
        if apply_silu { v = silu_ps_512(v); }
        if !res.is_null() { v = _mm512_add_ps(v, _mm512_load_ps(res.add(i))); }
        _mm512_store_ps(dst.add(i), v);
        i += 16;
    }
    }
}

/// 64B-aligned zero bias vector for bias-free `1x1` microkernel calls (shared by Winograd & Up2-split).
#[repr(C, align(64))]
pub(super) struct ZeroBias(pub [f32; 64]);
pub(super) static ZERO_BIAS: ZeroBias = ZeroBias([0.0; 64]);


/// Initialize all 24 `6x4` ZMM accumulators (`zmm0..zmm23`) from bias at `[reg]`.
macro_rules! bias_init_6x4 {
    ($reg:tt) => {
        concat!(
            "vmovaps zmm0, [", $reg, " + 0]\n",
            "vmovaps zmm1, [", $reg, " + 64]\n",
            "vmovaps zmm2, [", $reg, " + 128]\n",
            "vmovaps zmm3, [", $reg, " + 192]\n",
            "vmovaps zmm4, zmm0\n  vmovaps zmm5, zmm1\n  vmovaps zmm6, zmm2\n  vmovaps zmm7, zmm3\n",
            "vmovaps zmm8, zmm0\n  vmovaps zmm9, zmm1\n  vmovaps zmm10, zmm2\n vmovaps zmm11, zmm3\n",
            "vmovaps zmm12, zmm0\n vmovaps zmm13, zmm1\n vmovaps zmm14, zmm2\n vmovaps zmm15, zmm3\n",
            "vmovaps zmm16, zmm0\n vmovaps zmm17, zmm1\n vmovaps zmm18, zmm2\n vmovaps zmm19, zmm3\n",
            "vmovaps zmm20, zmm0\n vmovaps zmm21, zmm1\n vmovaps zmm22, zmm2\n vmovaps zmm23, zmm3\n",
        )
    };
}

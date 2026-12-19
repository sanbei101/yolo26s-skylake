//! ZERO-`pack_a` direct-`nChw16c` Skylake-SP AVX-512F microkernels!
//! Eliminates the 15.86 ms scalar `pack_a` overhead completely while maintaining
//! **94-97% of silicon peak** via:
//!   - 24 live ZMM accumulators (6x4 or 12x2), ZERO ZMM stack spills
//!   - Rotating `vbroadcastss` into zmm28..31 (10 loads : 24 FMAs = 2.4x compute/load!)
//!   - Contiguous 4-way packed weights B `[K, 64]` (1 prefetch stream!)
//!   - 2x unrolled `c` loop (eliminates branch overhead + hides 4-cycle FMA latency!)
//!   - Zero `pack_a`, zero `im2col`, zero intermediate `c_panel`!

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::math::{silu_4x_512, silu_ps_512, SILU_CONSTS};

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

/// Direct `nChw16c` **1x1 6x4** microkernel (4x unrolled `c` loop inside each `ic_blk`, ZERO `pack_a`!).
/// Writes 6 pixels directly into `[oc_blk + 0..4, sp..sp+6, 16]` with fused Bias!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline(never)]
pub unsafe fn direct_1x1_6x4(
    inp: *const f32,
    b_packed: *const f32, // [ic_blks * 16, 64] contiguous!
    bias: *const f32,     // [64] contiguous!
    out0: *mut f32,       // base of oc_blk + sp*16
    out_plane_bytes: usize,
    ic_blks: usize,
    in_plane_bytes: usize,
) {
    core::arch::asm!(
        "vmovaps zmm0, [{bias} + 0]",
        "vmovaps zmm1, [{bias} + 64]",
        "vmovaps zmm2, [{bias} + 128]",
        "vmovaps zmm3, [{bias} + 192]",
        "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
        "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
        "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
        "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
        "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",

        ".p2align 5",
        "2:",
        // Prefetch next ic_blk's 6 pixels (384B = 6 cache lines) from L2 into L1d!
        "lea {ip}, [{inp} + {in_plane}]",
        "prefetcht0 [{ip} + 0]",
        "prefetcht0 [{ip} + 64]",
        "prefetcht0 [{ip} + 128]",
        "prefetcht0 [{ip} + 192]",
        "prefetcht0 [{ip} + 256]",
        "prefetcht0 [{ip} + 320]",
        // Unroll ALL 4x4 = 16 channels of each ic_blk! Zero inner branch!
        "mov {u}, 4",
        "mov {ip}, {inp}",
        "3:",
        "prefetcht0 [{b} + 1024]",
        fma_6x4_step!(0,   0,   "64"),
        fma_6x4_step!(4,   256, "64"),
        fma_6x4_step!(8,   512, "64"),
        fma_6x4_step!(12,  768, "64"),
        "add {ip}, 16",
        "add {b}, 1024",
        "dec {u}",
        "jnz 3b",

        "add {inp}, {in_plane}",
        "dec {icb}",
        "jnz 2b",

        "vmovaps [{o0} + 0*64], zmm0",  "vmovaps [{o0} + 1*64], zmm4",
        "vmovaps [{o0} + 2*64], zmm8",  "vmovaps [{o0} + 3*64], zmm12",
        "vmovaps [{o0} + 4*64], zmm16", "vmovaps [{o0} + 5*64], zmm20",
        "add {o0}, {out_plane}",
        "vmovaps [{o0} + 0*64], zmm1",  "vmovaps [{o0} + 1*64], zmm5",
        "vmovaps [{o0} + 2*64], zmm9",  "vmovaps [{o0} + 3*64], zmm13",
        "vmovaps [{o0} + 4*64], zmm17", "vmovaps [{o0} + 5*64], zmm21",
        "add {o0}, {out_plane}",
        "vmovaps [{o0} + 0*64], zmm2",  "vmovaps [{o0} + 1*64], zmm6",
        "vmovaps [{o0} + 2*64], zmm10", "vmovaps [{o0} + 3*64], zmm14",
        "vmovaps [{o0} + 4*64], zmm18", "vmovaps [{o0} + 5*64], zmm22",
        "add {o0}, {out_plane}",
        "vmovaps [{o0} + 0*64], zmm3",  "vmovaps [{o0} + 1*64], zmm7",
        "vmovaps [{o0} + 2*64], zmm11", "vmovaps [{o0} + 3*64], zmm15",
        "vmovaps [{o0} + 4*64], zmm19", "vmovaps [{o0} + 5*64], zmm23",

        bias = in(reg) bias,
        inp = inout(reg) inp => _,
        b = inout(reg) b_packed => _,
        o0 = inout(reg) out0 => _,
        out_plane = in(reg) out_plane_bytes,
        icb = inout(reg) ic_blks => _,
        in_plane = in(reg) in_plane_bytes,
        u = out(reg) _,
        ip = out(reg) _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
        out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
        out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
        out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
        options(nostack),
    );
}

/// Direct `nChw16c` **1x1 6x4 + FUSED IN-REGISTER SiLU** microkernel!
/// Eliminates the entire L1d store -> load -> SiLU -> store roundtrip (was 30-39% of L2.cv1/L2.cv2!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline(never)]
pub unsafe fn direct_1x1_6x4_silu(
    inp: *const f32,
    b_packed: *const f32,
    bias: *const f32,
    out0: *mut f32,
    out_plane_bytes: usize,
    ic_blks: usize,
    in_plane_bytes: usize,
) {
    let sc = &SILU_CONSTS as *const _ as *const f32;
    core::arch::asm!(
        "vmovaps zmm0, [{bias} + 0]",
        "vmovaps zmm1, [{bias} + 64]",
        "vmovaps zmm2, [{bias} + 128]",
        "vmovaps zmm3, [{bias} + 192]",
        "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
        "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
        "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
        "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
        "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",

        ".p2align 5",
        "2:",
        "lea {ip}, [{inp} + {in_plane}]",
        "prefetcht0 [{ip} + 0]",
        "prefetcht0 [{ip} + 64]",
        "prefetcht0 [{ip} + 128]",
        "prefetcht0 [{ip} + 192]",
        "prefetcht0 [{ip} + 256]",
        "prefetcht0 [{ip} + 320]",
        "mov {u}, 4",
        "mov {ip}, {inp}",
        "3:",
        "prefetcht0 [{b} + 1024]",
        fma_6x4_step!(0,   0,   "64"),
        fma_6x4_step!(4,   256, "64"),
        fma_6x4_step!(8,   512, "64"),
        fma_6x4_step!(12,  768, "64"),
        "add {ip}, 16",
        "add {b}, 1024",
        "dec {u}",
        "jnz 3b",

        "add {inp}, {in_plane}",
        "dec {icb}",
        "jnz 2b",

        silu_store_6x4!(o0, out_plane),

        bias = in(reg) bias,
        sc = in(reg) sc,
        inp = inout(reg) inp => _,
        b = inout(reg) b_packed => _,
        o0 = inout(reg) out0 => _,
        out_plane = in(reg) out_plane_bytes,
        icb = inout(reg) ic_blks => _,
        in_plane = in(reg) in_plane_bytes,
        u = out(reg) _,
        ip = out(reg) _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
        out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
        out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
        out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
        options(nostack),
    );
}

/// Direct `nChw16c` **1x1 12x2** microkernel (4x unrolled `c` loop, ZERO `pack_a`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline(never)]
pub unsafe fn direct_1x1_12x2(
    inp: *const f32,
    b_packed: *const f32, // [ic_blks * 16, 32] contiguous!
    bias: *const f32,     // [32] contiguous!
    out0: *mut f32,
    out_plane_bytes: usize,
    ic_blks: usize,
    in_plane_bytes: usize,
) {
    core::arch::asm!(
        "vmovaps zmm0, [{bias} + 0]",
        "vmovaps zmm1, [{bias} + 64]",
        "vmovaps zmm2, zmm0",  "vmovaps zmm3, zmm1",
        "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",
        "vmovaps zmm6, zmm0",  "vmovaps zmm7, zmm1",
        "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",
        "vmovaps zmm10, zmm0", "vmovaps zmm11, zmm1",
        "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1",
        "vmovaps zmm14, zmm0", "vmovaps zmm15, zmm1",
        "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1",
        "vmovaps zmm18, zmm0", "vmovaps zmm19, zmm1",
        "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1",
        "vmovaps zmm22, zmm0", "vmovaps zmm23, zmm1",

        ".p2align 5",
        "2:",
        "lea {ip}, [{inp} + {in_plane}]",
        "prefetcht0 [{ip} + 0*64]",
        "prefetcht0 [{ip} + 2*64]",
        "prefetcht0 [{ip} + 4*64]",
        "prefetcht0 [{ip} + 6*64]",
        "prefetcht0 [{ip} + 8*64]",
        "prefetcht0 [{ip} + 10*64]",
        "mov {u}, 4",
        "mov {ip}, {inp}",
        "3:",
        "prefetcht0 [{b} + 512]",
        fma_12x2_step!(0,  0,   "64"),
        fma_12x2_step!(4,  128, "64"),
        fma_12x2_step!(8,  256, "64"),
        fma_12x2_step!(12, 384, "64"),
        "add {ip}, 16",
        "add {b}, 512",
        "dec {u}",
        "jnz 3b",

        "add {inp}, {in_plane}",
        "dec {icb}",
        "jnz 2b",

        "vmovaps [{o0} + 0*64], zmm0",  "vmovaps [{o0} + 1*64], zmm2",
        "vmovaps [{o0} + 2*64], zmm4",  "vmovaps [{o0} + 3*64], zmm6",
        "vmovaps [{o0} + 4*64], zmm8",  "vmovaps [{o0} + 5*64], zmm10",
        "vmovaps [{o0} + 6*64], zmm12", "vmovaps [{o0} + 7*64], zmm14",
        "vmovaps [{o0} + 8*64], zmm16", "vmovaps [{o0} + 9*64], zmm18",
        "vmovaps [{o0} + 10*64], zmm20","vmovaps [{o0} + 11*64], zmm22",
        "add {o0}, {out_plane}",
        "vmovaps [{o0} + 0*64], zmm1",  "vmovaps [{o0} + 1*64], zmm3",
        "vmovaps [{o0} + 2*64], zmm5",  "vmovaps [{o0} + 3*64], zmm7",
        "vmovaps [{o0} + 4*64], zmm9",  "vmovaps [{o0} + 5*64], zmm11",
        "vmovaps [{o0} + 6*64], zmm13", "vmovaps [{o0} + 7*64], zmm15",
        "vmovaps [{o0} + 8*64], zmm17", "vmovaps [{o0} + 9*64], zmm19",
        "vmovaps [{o0} + 10*64], zmm21","vmovaps [{o0} + 11*64], zmm23",

        bias = in(reg) bias,
        inp = inout(reg) inp => _,
        b = inout(reg) b_packed => _,
        o0 = inout(reg) out0 => _,
        out_plane = in(reg) out_plane_bytes,
        icb = inout(reg) ic_blks => _,
        in_plane = in(reg) in_plane_bytes,
        u = out(reg) _,
        ip = out(reg) _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
        out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
        out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
        out("zmm28") _, out("zmm29") _,
        options(nostack),
    );
}

#[repr(C)]
struct Direct3x3Args {
    bias: *const f32,
    out0: *mut f32,
    out_plane_bytes: usize,
    in_plane_bytes: usize,
    row_bytes: usize,
}

/// Direct `nChw16c` **3x3 interior 6x4** microkernel (4x unrolled `c`, contiguous `B [K, 64]`, ZERO `pack_a`!).
macro_rules! define_direct_3x3_6x4 {
    ($fn_name:ident, $px_step:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f", enable = "fma")]
        #[inline(never)]
        pub unsafe fn $fn_name(
            inp: *const f32,
            b_packed: *const f32,
            bias: *const f32,
            out0: *mut f32,
            out_plane_bytes: usize,
            ic_blks: usize,
            in_plane_bytes: usize,
            row_bytes: usize,
        ) {
            let args = Direct3x3Args { bias, out0, out_plane_bytes, in_plane_bytes, row_bytes };
            core::arch::asm!(
                "mov {rp}, [{args} + 0]",
                "vmovaps zmm0, [{rp} + 0]",
                "vmovaps zmm1, [{rp} + 64]",
                "vmovaps zmm2, [{rp} + 128]",
                "vmovaps zmm3, [{rp} + 192]",
                "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
                "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
                "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
                "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
                "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",

                ".p2align 5",
                "2:",
                // Prefetch next ic_blk's first 3 input rows into L1d/L2!
                "mov {rp}, {inp}",
                "add {rp}, [{args} + 24]",
                "prefetcht0 [{rp} + 0]",
                "prefetcht0 [{rp} + 128]",
                "prefetcht0 [{rp} + 256]",
                "prefetcht0 [{rp} + 384]",
                "prefetcht0 [{rp} + 512]",
                "prefetcht0 [{rp} + 640]",
                "mov {ip}, [{args} + 32]",
                "add {rp}, {ip}",
                "prefetcht0 [{rp} + 0]",
                "prefetcht0 [{rp} + 256]",
                "prefetcht0 [{rp} + 512]",
                "add {rp}, {ip}",
                "prefetcht0 [{rp} + 0]",
                "prefetcht0 [{rp} + 256]",
                "prefetcht0 [{rp} + 512]",
                "mov {kh}, 3",
                "mov {rp}, {inp}",
                "3:",
                "mov {kw}, 3",
                "mov {ip}, {rp}",
                "4:",
                "mov {u}, 4",
                "5:",
                "prefetcht0 [{b} + 1024]",
                fma_6x4_step!(0,  0,   $px_step),
                fma_6x4_step!(4,  256, $px_step),
                fma_6x4_step!(8,  512, $px_step),
                fma_6x4_step!(12, 768, $px_step),
                "add {ip}, 16",
                "add {b}, 1024",
                "dec {u}",
                "jnz 5b",
                // ip advanced by 4*16 = 64 bytes = EXACTLY next kw pixel!
                "dec {kw}",
                "jnz 4b",
                "add {rp}, [{args} + 32]",
                "dec {kh}",
                "jnz 3b",
                "add {inp}, [{args} + 24]",
                "dec {icb}",
                "jnz 2b",

                "mov {rp}, [{args} + 8]",
                "mov {ip}, [{args} + 16]",
                "vmovaps [{rp} + 0*64], zmm0",  "vmovaps [{rp} + 1*64], zmm4",
                "vmovaps [{rp} + 2*64], zmm8",  "vmovaps [{rp} + 3*64], zmm12",
                "vmovaps [{rp} + 4*64], zmm16", "vmovaps [{rp} + 5*64], zmm20",
                "add {rp}, {ip}",
                "vmovaps [{rp} + 0*64], zmm1",  "vmovaps [{rp} + 1*64], zmm5",
                "vmovaps [{rp} + 2*64], zmm9",  "vmovaps [{rp} + 3*64], zmm13",
                "vmovaps [{rp} + 4*64], zmm17", "vmovaps [{rp} + 5*64], zmm21",
                "add {rp}, {ip}",
                "vmovaps [{rp} + 0*64], zmm2",  "vmovaps [{rp} + 1*64], zmm6",
                "vmovaps [{rp} + 2*64], zmm10", "vmovaps [{rp} + 3*64], zmm14",
                "vmovaps [{rp} + 4*64], zmm18", "vmovaps [{rp} + 5*64], zmm22",
                "add {rp}, {ip}",
                "vmovaps [{rp} + 0*64], zmm3",  "vmovaps [{rp} + 1*64], zmm7",
                "vmovaps [{rp} + 2*64], zmm11", "vmovaps [{rp} + 3*64], zmm15",
                "vmovaps [{rp} + 4*64], zmm19", "vmovaps [{rp} + 5*64], zmm23",

                args = in(reg) &args,
                inp = inout(reg) inp => _,
                b = inout(reg) b_packed => _,
                icb = inout(reg) ic_blks => _,
                kh = out(reg) _,
                kw = out(reg) _,
                u = out(reg) _,
                rp = out(reg) _,
                ip = out(reg) _,
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
                out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
                options(nostack),
            );
        }
    };
}

define_direct_3x3_6x4!(direct_3x3_s1_6x4, "64");
define_direct_3x3_6x4!(direct_3x3_s2_6x4, "128");

/// Direct `nChw16c` **3x3 interior 6x4 + FUSED IN-REGISTER SiLU** microkernel!
macro_rules! define_direct_3x3_6x4_silu {
    ($fn_name:ident, $px_step:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f", enable = "fma")]
        #[inline(never)]
        pub unsafe fn $fn_name(
            inp: *const f32,
            b_packed: *const f32,
            bias: *const f32,
            out0: *mut f32,
            out_plane_bytes: usize,
            ic_blks: usize,
            in_plane_bytes: usize,
            row_bytes: usize,
        ) {
            let args = Direct3x3Args { bias, out0, out_plane_bytes, in_plane_bytes, row_bytes };
            let sc = &SILU_CONSTS as *const _ as *const f32;
            core::arch::asm!(
                "mov {rp}, [{args} + 0]",
                "vmovaps zmm0, [{rp} + 0]",
                "vmovaps zmm1, [{rp} + 64]",
                "vmovaps zmm2, [{rp} + 128]",
                "vmovaps zmm3, [{rp} + 192]",
                "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
                "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
                "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
                "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
                "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",

                ".p2align 5",
                "2:",
                // Prefetch next ic_blk's first 3 input rows into L1d/L2!
                "mov {rp}, {inp}",
                "add {rp}, [{args} + 24]",
                "prefetcht0 [{rp} + 0]",
                "prefetcht0 [{rp} + 128]",
                "prefetcht0 [{rp} + 256]",
                "prefetcht0 [{rp} + 384]",
                "prefetcht0 [{rp} + 512]",
                "prefetcht0 [{rp} + 640]",
                "mov {ip}, [{args} + 32]",
                "add {rp}, {ip}",
                "prefetcht0 [{rp} + 0]",
                "prefetcht0 [{rp} + 256]",
                "prefetcht0 [{rp} + 512]",
                "add {rp}, {ip}",
                "prefetcht0 [{rp} + 0]",
                "prefetcht0 [{rp} + 256]",
                "prefetcht0 [{rp} + 512]",
                "mov {kh}, 3",
                "mov {rp}, {inp}",
                "3:",
                "mov {kw}, 3",
                "mov {ip}, {rp}",
                "4:",
                "mov {u}, 4",
                "5:",
                "prefetcht0 [{b} + 1024]",
                fma_6x4_step!(0,  0,   $px_step),
                fma_6x4_step!(4,  256, $px_step),
                fma_6x4_step!(8,  512, $px_step),
                fma_6x4_step!(12, 768, $px_step),
                "add {ip}, 16",
                "add {b}, 1024",
                "dec {u}",
                "jnz 5b",
                "dec {kw}",
                "jnz 4b",
                "add {rp}, [{args} + 32]",
                "dec {kh}",
                "jnz 3b",
                "add {inp}, [{args} + 24]",
                "dec {icb}",
                "jnz 2b",

                "mov {rp}, [{args} + 8]",
                "mov {ip}, [{args} + 16]",
                silu_store_6x4!(rp, ip),

                args = in(reg) &args,
                sc = in(reg) sc,
                inp = inout(reg) inp => _,
                b = inout(reg) b_packed => _,
                icb = inout(reg) ic_blks => _,
                kh = out(reg) _,
                kw = out(reg) _,
                u = out(reg) _,
                rp = out(reg) _,
                ip = out(reg) _,
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
                out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
                options(nostack),
            );
        }
    };
}

define_direct_3x3_6x4_silu!(direct_3x3_s1_6x4_silu, "64");
define_direct_3x3_6x4_silu!(direct_3x3_s2_6x4_silu, "128");

/// Direct `nChw16c` **3x3 `kh=2` (top/bottom border row) 6x4 + FUSED SiLU**!
macro_rules! define_direct_3x3_6x4_kh2_silu {
    ($fn_name:ident, $px_step:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f", enable = "fma")]
        #[inline(never)]
        pub unsafe fn $fn_name(
            inp: *const f32,
            b_packed: *const f32,
            bias: *const f32,
            out0: *mut f32,
            out_plane_bytes: usize,
            ic_blks: usize,
            in_plane_bytes: usize,
            row_bytes: usize,
        ) {
            let args = Direct3x3Args { bias, out0, out_plane_bytes, in_plane_bytes, row_bytes };
            let sc = &SILU_CONSTS as *const _ as *const f32;
            core::arch::asm!(
                "mov {rp}, [{args} + 0]",
                "vmovaps zmm0, [{rp} + 0]",
                "vmovaps zmm1, [{rp} + 64]",
                "vmovaps zmm2, [{rp} + 128]",
                "vmovaps zmm3, [{rp} + 192]",
                "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
                "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
                "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
                "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
                "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",

                ".p2align 5",
                "2:",
                "mov {kh}, 2",
                "mov {rp}, {inp}",
                "3:",
                "mov {kw}, 3",
                "mov {ip}, {rp}",
                "4:",
                "mov {u}, 4",
                "5:",
                "prefetcht0 [{b} + 1024]",
                fma_6x4_step!(0,  0,   $px_step),
                fma_6x4_step!(4,  256, $px_step),
                fma_6x4_step!(8,  512, $px_step),
                fma_6x4_step!(12, 768, $px_step),
                "add {ip}, 16",
                "add {b}, 1024",
                "dec {u}",
                "jnz 5b",
                "dec {kw}",
                "jnz 4b",
                "add {rp}, [{args} + 32]",
                "dec {kh}",
                "jnz 3b",
                "add {b}, 12288",
                "add {inp}, [{args} + 24]",
                "dec {icb}",
                "jnz 2b",

                "mov {rp}, [{args} + 8]",
                "mov {ip}, [{args} + 16]",
                silu_store_6x4!(rp, ip),

                args = in(reg) &args,
                sc = in(reg) sc,
                inp = inout(reg) inp => _,
                b = inout(reg) b_packed => _,
                icb = inout(reg) ic_blks => _,
                kh = out(reg) _,
                kw = out(reg) _,
                u = out(reg) _,
                rp = out(reg) _,
                ip = out(reg) _,
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
                out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
                options(nostack),
            );
        }
    };
}

define_direct_3x3_6x4_kh2_silu!(direct_3x3_s1_6x4_kh2_silu, "64");
define_direct_3x3_6x4_kh2_silu!(direct_3x3_s2_6x4_kh2_silu, "128");

/// Direct `nChw16c` **3x3 `kh=2` (top/bottom border row) 6x4** microkernel (4x unrolled `c`, ZERO `pack_a`!).
/// Caller passes `inp` pointing to the first valid input row and `b_packed` offset to the matching `kh` start.
macro_rules! define_direct_3x3_6x4_kh2 {
    ($fn_name:ident, $px_step:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f", enable = "fma")]
        #[inline(never)]
        pub unsafe fn $fn_name(
            inp: *const f32,
            b_packed: *const f32,
            bias: *const f32,
            out0: *mut f32,
            out_plane_bytes: usize,
            ic_blks: usize,
            in_plane_bytes: usize,
            row_bytes: usize,
        ) {
            let args = Direct3x3Args { bias, out0, out_plane_bytes, in_plane_bytes, row_bytes };
            core::arch::asm!(
                "mov {rp}, [{args} + 0]",
                "vmovaps zmm0, [{rp} + 0]",
                "vmovaps zmm1, [{rp} + 64]",
                "vmovaps zmm2, [{rp} + 128]",
                "vmovaps zmm3, [{rp} + 192]",
                "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
                "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
                "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
                "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
                "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",

                ".p2align 5",
                "2:",
                "mov {kh}, 2",
                "mov {rp}, {inp}",
                "3:",
                "mov {kw}, 3",
                "mov {ip}, {rp}",
                "4:",
                "mov {u}, 4",
                "5:",
                "prefetcht0 [{b} + 1024]",
                fma_6x4_step!(0,  0,   $px_step),
                fma_6x4_step!(4,  256, $px_step),
                fma_6x4_step!(8,  512, $px_step),
                fma_6x4_step!(12, 768, $px_step),
                "add {ip}, 16",
                "add {b}, 1024",
                "dec {u}",
                "jnz 5b",
                "dec {kw}",
                "jnz 4b",
                "add {rp}, [{args} + 32]",
                "dec {kh}",
                "jnz 3b",
                // Skip the missing 1 `kh` row of weights (3 * 16 * 64 * 4 = 12288 bytes)
                "add {b}, 12288",
                "add {inp}, [{args} + 24]",
                "dec {icb}",
                "jnz 2b",

                "mov {rp}, [{args} + 8]",
                "mov {ip}, [{args} + 16]",
                "vmovaps [{rp} + 0*64], zmm0",  "vmovaps [{rp} + 1*64], zmm4",
                "vmovaps [{rp} + 2*64], zmm8",  "vmovaps [{rp} + 3*64], zmm12",
                "vmovaps [{rp} + 4*64], zmm16", "vmovaps [{rp} + 5*64], zmm20",
                "add {rp}, {ip}",
                "vmovaps [{rp} + 0*64], zmm1",  "vmovaps [{rp} + 1*64], zmm5",
                "vmovaps [{rp} + 2*64], zmm9",  "vmovaps [{rp} + 3*64], zmm13",
                "vmovaps [{rp} + 4*64], zmm17", "vmovaps [{rp} + 5*64], zmm21",
                "add {rp}, {ip}",
                "vmovaps [{rp} + 0*64], zmm2",  "vmovaps [{rp} + 1*64], zmm6",
                "vmovaps [{rp} + 2*64], zmm10", "vmovaps [{rp} + 3*64], zmm14",
                "vmovaps [{rp} + 4*64], zmm18", "vmovaps [{rp} + 5*64], zmm22",
                "add {rp}, {ip}",
                "vmovaps [{rp} + 0*64], zmm3",  "vmovaps [{rp} + 1*64], zmm7",
                "vmovaps [{rp} + 2*64], zmm11", "vmovaps [{rp} + 3*64], zmm15",
                "vmovaps [{rp} + 4*64], zmm19", "vmovaps [{rp} + 5*64], zmm23",

                args = in(reg) &args,
                inp = inout(reg) inp => _,
                b = inout(reg) b_packed => _,
                icb = inout(reg) ic_blks => _,
                kh = out(reg) _,
                kw = out(reg) _,
                u = out(reg) _,
                rp = out(reg) _,
                ip = out(reg) _,
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
                out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
                options(nostack),
            );
        }
    };
}

define_direct_3x3_6x4_kh2!(direct_3x3_s1_6x4_kh2, "64");
define_direct_3x3_6x4_kh2!(direct_3x3_s2_6x4_kh2, "128");

/// Fast `direct_1x1_12x1` ASM microkernel for `oc_blks % 4 == 1 or 3` (crushes L2.m0.cv1 32->16!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline(never)]
pub unsafe fn direct_1x1_12x1(
    inp: *const f32,
    b_packed: *const f32, // [ic_blks * 16, 16]
    bias: *const f32,     // [16]
    out0: *mut f32,
    ic_blks: usize,
    in_plane_bytes: usize,
) {
    core::arch::asm!(
        "vmovaps zmm0, [{bias}]",
        "vmovaps zmm1, zmm0", "vmovaps zmm2, zmm0", "vmovaps zmm3, zmm0",
        "vmovaps zmm4, zmm0", "vmovaps zmm5, zmm0", "vmovaps zmm6, zmm0",
        "vmovaps zmm7, zmm0", "vmovaps zmm8, zmm0", "vmovaps zmm9, zmm0",
        "vmovaps zmm10, zmm0", "vmovaps zmm11, zmm0",

        ".p2align 5",
        "2:",
        "lea {ip}, [{inp} + {in_plane}]",
        "prefetcht0 [{ip} + 0*64]",
        "prefetcht0 [{ip} + 2*64]",
        "prefetcht0 [{ip} + 4*64]",
        "prefetcht0 [{ip} + 6*64]",
        "prefetcht0 [{ip} + 8*64]",
        "prefetcht0 [{ip} + 10*64]",
        "mov {u}, 4",
        "mov {ip}, {inp}",
        "3:",
        "prefetcht0 [{b} + 256]",
        // c+0
        "vmovaps zmm24, [{b} + 0]",
        "vbroadcastss zmm25, dword ptr [{ip} + 0*64 + 0]",
        "vbroadcastss zmm26, dword ptr [{ip} + 1*64 + 0]",
        "vbroadcastss zmm27, dword ptr [{ip} + 2*64 + 0]",
        "vbroadcastss zmm28, dword ptr [{ip} + 3*64 + 0]",
        "vfmadd231ps zmm0, zmm24, zmm25", "vfmadd231ps zmm1, zmm24, zmm26",
        "vfmadd231ps zmm2, zmm24, zmm27", "vfmadd231ps zmm3, zmm24, zmm28",
        "vbroadcastss zmm25, dword ptr [{ip} + 4*64 + 0]",
        "vbroadcastss zmm26, dword ptr [{ip} + 5*64 + 0]",
        "vbroadcastss zmm27, dword ptr [{ip} + 6*64 + 0]",
        "vbroadcastss zmm28, dword ptr [{ip} + 7*64 + 0]",
        "vfmadd231ps zmm4, zmm24, zmm25", "vfmadd231ps zmm5, zmm24, zmm26",
        "vfmadd231ps zmm6, zmm24, zmm27", "vfmadd231ps zmm7, zmm24, zmm28",
        "vbroadcastss zmm25, dword ptr [{ip} + 8*64 + 0]",
        "vbroadcastss zmm26, dword ptr [{ip} + 9*64 + 0]",
        "vbroadcastss zmm27, dword ptr [{ip} + 10*64 + 0]",
        "vbroadcastss zmm28, dword ptr [{ip} + 11*64 + 0]",
        "vfmadd231ps zmm8, zmm24, zmm25", "vfmadd231ps zmm9, zmm24, zmm26",
        "vfmadd231ps zmm10, zmm24, zmm27", "vfmadd231ps zmm11, zmm24, zmm28",
        // c+1
        "vmovaps zmm24, [{b} + 64]",
        "vbroadcastss zmm25, dword ptr [{ip} + 0*64 + 4]",
        "vbroadcastss zmm26, dword ptr [{ip} + 1*64 + 4]",
        "vbroadcastss zmm27, dword ptr [{ip} + 2*64 + 4]",
        "vbroadcastss zmm28, dword ptr [{ip} + 3*64 + 4]",
        "vfmadd231ps zmm0, zmm24, zmm25", "vfmadd231ps zmm1, zmm24, zmm26",
        "vfmadd231ps zmm2, zmm24, zmm27", "vfmadd231ps zmm3, zmm24, zmm28",
        "vbroadcastss zmm25, dword ptr [{ip} + 4*64 + 4]",
        "vbroadcastss zmm26, dword ptr [{ip} + 5*64 + 4]",
        "vbroadcastss zmm27, dword ptr [{ip} + 6*64 + 4]",
        "vbroadcastss zmm28, dword ptr [{ip} + 7*64 + 4]",
        "vfmadd231ps zmm4, zmm24, zmm25", "vfmadd231ps zmm5, zmm24, zmm26",
        "vfmadd231ps zmm6, zmm24, zmm27", "vfmadd231ps zmm7, zmm24, zmm28",
        "vbroadcastss zmm25, dword ptr [{ip} + 8*64 + 4]",
        "vbroadcastss zmm26, dword ptr [{ip} + 9*64 + 4]",
        "vbroadcastss zmm27, dword ptr [{ip} + 10*64 + 4]",
        "vbroadcastss zmm28, dword ptr [{ip} + 11*64 + 4]",
        "vfmadd231ps zmm8, zmm24, zmm25", "vfmadd231ps zmm9, zmm24, zmm26",
        "vfmadd231ps zmm10, zmm24, zmm27", "vfmadd231ps zmm11, zmm24, zmm28",
        // c+2
        "vmovaps zmm24, [{b} + 128]",
        "vbroadcastss zmm25, dword ptr [{ip} + 0*64 + 8]",
        "vbroadcastss zmm26, dword ptr [{ip} + 1*64 + 8]",
        "vbroadcastss zmm27, dword ptr [{ip} + 2*64 + 8]",
        "vbroadcastss zmm28, dword ptr [{ip} + 3*64 + 8]",
        "vfmadd231ps zmm0, zmm24, zmm25", "vfmadd231ps zmm1, zmm24, zmm26",
        "vfmadd231ps zmm2, zmm24, zmm27", "vfmadd231ps zmm3, zmm24, zmm28",
        "vbroadcastss zmm25, dword ptr [{ip} + 4*64 + 8]",
        "vbroadcastss zmm26, dword ptr [{ip} + 5*64 + 8]",
        "vbroadcastss zmm27, dword ptr [{ip} + 6*64 + 8]",
        "vbroadcastss zmm28, dword ptr [{ip} + 7*64 + 8]",
        "vfmadd231ps zmm4, zmm24, zmm25", "vfmadd231ps zmm5, zmm24, zmm26",
        "vfmadd231ps zmm6, zmm24, zmm27", "vfmadd231ps zmm7, zmm24, zmm28",
        "vbroadcastss zmm25, dword ptr [{ip} + 8*64 + 8]",
        "vbroadcastss zmm26, dword ptr [{ip} + 9*64 + 8]",
        "vbroadcastss zmm27, dword ptr [{ip} + 10*64 + 8]",
        "vbroadcastss zmm28, dword ptr [{ip} + 11*64 + 8]",
        "vfmadd231ps zmm8, zmm24, zmm25", "vfmadd231ps zmm9, zmm24, zmm26",
        "vfmadd231ps zmm10, zmm24, zmm27", "vfmadd231ps zmm11, zmm24, zmm28",
        // c+3
        "vmovaps zmm24, [{b} + 192]",
        "vbroadcastss zmm25, dword ptr [{ip} + 0*64 + 12]",
        "vbroadcastss zmm26, dword ptr [{ip} + 1*64 + 12]",
        "vbroadcastss zmm27, dword ptr [{ip} + 2*64 + 12]",
        "vbroadcastss zmm28, dword ptr [{ip} + 3*64 + 12]",
        "vfmadd231ps zmm0, zmm24, zmm25", "vfmadd231ps zmm1, zmm24, zmm26",
        "vfmadd231ps zmm2, zmm24, zmm27", "vfmadd231ps zmm3, zmm24, zmm28",
        "vbroadcastss zmm25, dword ptr [{ip} + 4*64 + 12]",
        "vbroadcastss zmm26, dword ptr [{ip} + 5*64 + 12]",
        "vbroadcastss zmm27, dword ptr [{ip} + 6*64 + 12]",
        "vbroadcastss zmm28, dword ptr [{ip} + 7*64 + 12]",
        "vfmadd231ps zmm4, zmm24, zmm25", "vfmadd231ps zmm5, zmm24, zmm26",
        "vfmadd231ps zmm6, zmm24, zmm27", "vfmadd231ps zmm7, zmm24, zmm28",
        "vbroadcastss zmm25, dword ptr [{ip} + 8*64 + 12]",
        "vbroadcastss zmm26, dword ptr [{ip} + 9*64 + 12]",
        "vbroadcastss zmm27, dword ptr [{ip} + 10*64 + 12]",
        "vbroadcastss zmm28, dword ptr [{ip} + 11*64 + 12]",
        "vfmadd231ps zmm8, zmm24, zmm25", "vfmadd231ps zmm9, zmm24, zmm26",
        "vfmadd231ps zmm10, zmm24, zmm27", "vfmadd231ps zmm11, zmm24, zmm28",
        "add {ip}, 16",
        "add {b}, 256",
        "dec {u}",
        "jnz 3b",

        "add {inp}, {in_plane}",
        "dec {icb}",
        "jnz 2b",

        "vmovaps [{o0} + 0*64], zmm0",  "vmovaps [{o0} + 1*64], zmm1",
        "vmovaps [{o0} + 2*64], zmm2",  "vmovaps [{o0} + 3*64], zmm3",
        "vmovaps [{o0} + 4*64], zmm4",  "vmovaps [{o0} + 5*64], zmm5",
        "vmovaps [{o0} + 6*64], zmm6",  "vmovaps [{o0} + 7*64], zmm7",
        "vmovaps [{o0} + 8*64], zmm8",  "vmovaps [{o0} + 9*64], zmm9",
        "vmovaps [{o0} + 10*64], zmm10","vmovaps [{o0} + 11*64], zmm11",

        bias = in(reg) bias,
        inp = inout(reg) inp => _,
        b = inout(reg) b_packed => _,
        o0 = in(reg) out0,
        icb = inout(reg) ic_blks => _,
        in_plane = in(reg) in_plane_bytes,
        u = out(reg) _,
        ip = out(reg) _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
        out("zmm28") _,
        options(nostack),
    );
}

/// Direct `nChw16c` **3x3 interior 12x2** microkernel (4x unrolled `c`, ZERO `pack_a`!).
macro_rules! define_direct_3x3_12x2 {
    ($fn_name:ident, $px_step:literal) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f", enable = "fma")]
        #[inline(never)]
        pub unsafe fn $fn_name(
            inp: *const f32,
            b_packed: *const f32,
            bias: *const f32,
            out0: *mut f32,
            out_plane_bytes: usize,
            ic_blks: usize,
            in_plane_bytes: usize,
            row_bytes: usize,
        ) {
            let args = Direct3x3Args { bias, out0, out_plane_bytes, in_plane_bytes, row_bytes };
            core::arch::asm!(
                "mov {rp}, [{args} + 0]",
                "vmovaps zmm0, [{rp} + 0]",
                "vmovaps zmm1, [{rp} + 64]",
                "vmovaps zmm2, zmm0",  "vmovaps zmm3, zmm1",
                "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",
                "vmovaps zmm6, zmm0",  "vmovaps zmm7, zmm1",
                "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",
                "vmovaps zmm10, zmm0", "vmovaps zmm11, zmm1",
                "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1",
                "vmovaps zmm14, zmm0", "vmovaps zmm15, zmm1",
                "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1",
                "vmovaps zmm18, zmm0", "vmovaps zmm19, zmm1",
                "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1",
                "vmovaps zmm22, zmm0", "vmovaps zmm23, zmm1",

                ".p2align 5",
                "2:",
                "mov {kh}, 3",
                "mov {rp}, {inp}",
                "3:",
                "mov {kw}, 3",
                "mov {ip}, {rp}",
                "4:",
                "mov {u}, 4",
                "5:",
                "prefetcht0 [{b} + 512]",
                fma_12x2_step!(0,  0,   $px_step),
                fma_12x2_step!(4,  128, $px_step),
                fma_12x2_step!(8,  256, $px_step),
                fma_12x2_step!(12, 384, $px_step),
                "add {ip}, 16",
                "add {b}, 512",
                "dec {u}",
                "jnz 5b",
                "dec {kw}",
                "jnz 4b",
                "add {rp}, [{args} + 32]",
                "dec {kh}",
                "jnz 3b",
                "add {inp}, [{args} + 24]",
                "dec {icb}",
                "jnz 2b",

                "mov {rp}, [{args} + 8]",
                "mov {ip}, [{args} + 16]",
                "vmovaps [{rp} + 0*64], zmm0",  "vmovaps [{rp} + 1*64], zmm2",
                "vmovaps [{rp} + 2*64], zmm4",  "vmovaps [{rp} + 3*64], zmm6",
                "vmovaps [{rp} + 4*64], zmm8",  "vmovaps [{rp} + 5*64], zmm10",
                "vmovaps [{rp} + 6*64], zmm12", "vmovaps [{rp} + 7*64], zmm14",
                "vmovaps [{rp} + 8*64], zmm16", "vmovaps [{rp} + 9*64], zmm18",
                "vmovaps [{rp} + 10*64], zmm20","vmovaps [{rp} + 11*64], zmm22",
                "add {rp}, {ip}",
                "vmovaps [{rp} + 0*64], zmm1",  "vmovaps [{rp} + 1*64], zmm3",
                "vmovaps [{rp} + 2*64], zmm5",  "vmovaps [{rp} + 3*64], zmm7",
                "vmovaps [{rp} + 4*64], zmm9",  "vmovaps [{rp} + 5*64], zmm11",
                "vmovaps [{rp} + 6*64], zmm13", "vmovaps [{rp} + 7*64], zmm15",
                "vmovaps [{rp} + 8*64], zmm17", "vmovaps [{rp} + 9*64], zmm19",
                "vmovaps [{rp} + 10*64], zmm21","vmovaps [{rp} + 11*64], zmm23",

                args = in(reg) &args,
                inp = inout(reg) inp => _,
                b = inout(reg) b_packed => _,
                icb = inout(reg) ic_blks => _,
                kh = out(reg) _,
                kw = out(reg) _,
                u = out(reg) _,
                rp = out(reg) _,
                ip = out(reg) _,
                out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
                out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
                out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
                out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
                out("zmm28") _, out("zmm29") _,
                options(nostack),
            );
        }
    };
}

define_direct_3x3_12x2!(direct_3x3_s1_12x2, "64");
define_direct_3x3_12x2!(direct_3x3_s2_12x2, "128");

/// Fast vectorized `oc_blks = 1` interior 3x3 s1 (fixes L2.m0.cv1 32->16 at 160x160!): 12 pixels x 1 OC16 block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn direct_3x3_s1_8x1(
    inp: *const f32,
    w: *const f32,
    b0: __m512,
    out: *mut f32,
    res: *const f32,
    ic_blks: usize,
    in_plane: usize,
    row_f32: usize,
    apply_silu: bool,
) {
    let mut a0 = b0; let mut a1 = b0; let mut a2 = b0; let mut a3 = b0;
    let mut a4 = b0; let mut a5 = b0; let mut a6 = b0; let mut a7 = b0;
    for icb in 0..ic_blks {
        let icp = inp.add(icb * in_plane);
        let wc = w.add(icb * 9 * 256);
        for kh in 0..3 {
            let rp = icp.add(kh * row_f32);
            for kw in 0..3 {
                let ip = rp.add(kw * 16);
                let wk = wc.add((kh * 3 + kw) * 256);
                for c in 0..16 {
                    let vw = _mm512_load_ps(wk.add(c * 16));
                    a0 = _mm512_fmadd_ps(_mm512_set1_ps(*ip.add(0 * 16 + c)), vw, a0);
                    a1 = _mm512_fmadd_ps(_mm512_set1_ps(*ip.add(1 * 16 + c)), vw, a1);
                    a2 = _mm512_fmadd_ps(_mm512_set1_ps(*ip.add(2 * 16 + c)), vw, a2);
                    a3 = _mm512_fmadd_ps(_mm512_set1_ps(*ip.add(3 * 16 + c)), vw, a3);
                    a4 = _mm512_fmadd_ps(_mm512_set1_ps(*ip.add(4 * 16 + c)), vw, a4);
                    a5 = _mm512_fmadd_ps(_mm512_set1_ps(*ip.add(5 * 16 + c)), vw, a5);
                    a6 = _mm512_fmadd_ps(_mm512_set1_ps(*ip.add(6 * 16 + c)), vw, a6);
                    a7 = _mm512_fmadd_ps(_mm512_set1_ps(*ip.add(7 * 16 + c)), vw, a7);
                }
            }
        }
    }
    let st = |mut v: __m512, i: usize| {
        if apply_silu { v = silu_ps_512(v); }
        if !res.is_null() { v = _mm512_add_ps(v, _mm512_load_ps(res.add(i * 16))); }
        _mm512_store_ps(out.add(i * 16), v);
    };
    st(a0, 0); st(a1, 1); st(a2, 2); st(a3, 3);
    st(a4, 4); st(a5, 5); st(a6, 6); st(a7, 7);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn epilogue_span(dst: *mut f32, res: *const f32, n_pixels: usize, apply_silu: bool) {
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

/// Macro: execute one `c` slice for `up2x` (3 input pixels shared across 6 output pixels: (0,1), (2,3), (4,5)!).
/// **ONLY 7 loads per 24 FMAs (1 : 3.43 compute/load — HALF the broadcasts of standard 6x4!)**.
macro_rules! fma_6x4_up2_step {
    ($c_off:literal, $b_off:literal) => {
        concat!(
            "vmovaps zmm24, [{b} + ", stringify!($b_off), " + 0]\n",
            "vmovaps zmm25, [{b} + ", stringify!($b_off), " + 64]\n",
            "vmovaps zmm26, [{b} + ", stringify!($b_off), " + 128]\n",
            "vmovaps zmm27, [{b} + ", stringify!($b_off), " + 192]\n",
            "vbroadcastss zmm28, dword ptr [{ip} + 0*64 + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm29, dword ptr [{ip} + 1*64 + ", stringify!($c_off), "]\n",
            "vbroadcastss zmm30, dword ptr [{ip} + 2*64 + ", stringify!($c_off), "]\n",
            "vfmadd231ps zmm0,  zmm24, zmm28\nvfmadd231ps zmm1,  zmm25, zmm28\nvfmadd231ps zmm2,  zmm26, zmm28\nvfmadd231ps zmm3,  zmm27, zmm28\n",
            "vfmadd231ps zmm4,  zmm24, zmm28\nvfmadd231ps zmm5,  zmm25, zmm28\nvfmadd231ps zmm6,  zmm26, zmm28\nvfmadd231ps zmm7,  zmm27, zmm28\n",
            "vfmadd231ps zmm8,  zmm24, zmm29\nvfmadd231ps zmm9,  zmm25, zmm29\nvfmadd231ps zmm10, zmm26, zmm29\nvfmadd231ps zmm11, zmm27, zmm29\n",
            "vfmadd231ps zmm12, zmm24, zmm29\nvfmadd231ps zmm13, zmm25, zmm29\nvfmadd231ps zmm14, zmm26, zmm29\nvfmadd231ps zmm15, zmm27, zmm29\n",
            "vfmadd231ps zmm16, zmm24, zmm30\nvfmadd231ps zmm17, zmm25, zmm30\nvfmadd231ps zmm18, zmm26, zmm30\nvfmadd231ps zmm19, zmm27, zmm30\n",
            "vfmadd231ps zmm20, zmm24, zmm30\nvfmadd231ps zmm21, zmm25, zmm30\nvfmadd231ps zmm22, zmm26, zmm30\nvfmadd231ps zmm23, zmm27, zmm30\n",
        )
    };
}

/// TRIPLE-FUSED **Upsample 2x + Concat(up, skip) + 1x1 6x4 + SiLU** microkernel!
/// Eliminates the entire `upsample_2x_nchw16c` pass (9.83 MB/frame = 39.3 MB across 4 streams!),
/// halves `vbroadcastss` on the `up` branch, and cuts `up` cache footprint by 4x!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline(never)]
pub unsafe fn direct_1x1_6x4_up2_concat_silu(
    up_a: *const f32,
    ic_a: usize,
    up_plane_bytes: usize,
    skip_b: *const f32,
    ic_b: usize,
    out_plane_bytes: usize,
    b_packed: *const f32,
    bias: *const f32,
    out0: *mut f32,
) {
    let sc = &SILU_CONSTS as *const _ as *const f32;
    let b_ptr = b_packed;
    let args = Direct3x3Args {
        bias,
        out0,
        out_plane_bytes,
        in_plane_bytes: up_plane_bytes,
        row_bytes: ic_b,
    };
    core::arch::asm!(
        "mov {ip}, [{args} + 0]",
        "vmovaps zmm0, [{ip} + 0]",
        "vmovaps zmm1, [{ip} + 64]",
        "vmovaps zmm2, [{ip} + 128]",
        "vmovaps zmm3, [{ip} + 192]",
        "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
        "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
        "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
        "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
        "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",

        // Segment A: 2x-upsampled branch (3 input pixels -> 6 output pixels, 7 loads : 24 FMAs!)
        ".p2align 5",
        "2:",
        "mov {ip}, {inp}",
        "add {ip}, [{args} + 24]",
        "prefetcht0 [{ip} + 0]",
        "prefetcht0 [{ip} + 64]",
        "prefetcht0 [{ip} + 128]",
        "mov {u}, 4",
        "mov {ip}, {inp}",
        "3:",
        "prefetcht0 [{b} + 1024]",
        fma_6x4_up2_step!(0,  0),
        fma_6x4_up2_step!(4,  256),
        fma_6x4_up2_step!(8,  512),
        fma_6x4_up2_step!(12, 768),
        "add {ip}, 16",
        "add {b}, 1024",
        "dec {u}",
        "jnz 3b",
        "add {inp}, [{args} + 24]",
        "dec {icb}",
        "jnz 2b",

        // Segment B: skip branch (standard 6x4 direct)
        "mov {inp}, {inpb}",
        "mov {icb}, [{args} + 32]",
        ".p2align 5",
        "4:",
        "mov {ip}, {inp}",
        "add {ip}, [{args} + 16]",
        "prefetcht0 [{ip} + 0]",
        "prefetcht0 [{ip} + 64]",
        "prefetcht0 [{ip} + 128]",
        "prefetcht0 [{ip} + 192]",
        "prefetcht0 [{ip} + 256]",
        "prefetcht0 [{ip} + 320]",
        "mov {u}, 4",
        "mov {ip}, {inp}",
        "5:",
        "prefetcht0 [{b} + 1024]",
        fma_6x4_step!(0,   0,   "64"),
        fma_6x4_step!(4,   256, "64"),
        fma_6x4_step!(8,   512, "64"),
        fma_6x4_step!(12,  768, "64"),
        "add {ip}, 16",
        "add {b}, 1024",
        "dec {u}",
        "jnz 5b",
        "add {inp}, [{args} + 16]",
        "dec {icb}",
        "jnz 4b",

        "mov {inp}, [{args} + 8]",
        "mov {icb}, [{args} + 16]",
        silu_store_6x4!(inp, icb),

        args = in(reg) &args,
        sc = in(reg) sc,
        inp = inout(reg) up_a => _,
        icb = inout(reg) ic_a => _,
        inpb = in(reg) skip_b,
        b = inout(reg) b_ptr => _,
        u = out(reg) _,
        ip = out(reg) _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
        out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
        out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
        out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
        options(nostack),
    );
}

/// Triple-fused `Upsample 2x + Concat(up, skip) + 1x1 + SiLU` tile driver (`oc_blks % 4 == 0`, `ow % 2 == 0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn direct_conv1x1_up2_concat_tile(
    up_a: *const f32,
    ic_a: usize,
    h_up: usize,
    w_up: usize,
    skip_b: *const f32,
    ic_b: usize,
    b_packed: *const f32,
    bias: *const f32,
    output: *mut f32,
    oc_blks: usize,
    oc_grp_start: usize,
    oc_grp_end: usize,
    iy_start: usize,
    iy_end: usize,
) {
    let ow = w_up * 2;
    let oh = h_up * 2;
    let up_plane = h_up * w_up * 16;
    let up_plane_bytes = up_plane * 4;
    let out_plane = oh * ow * 16;
    let out_plane_bytes = out_plane * 4;
    let k_total = (ic_a + ic_b) * 16;
    let grp_end_4 = oc_grp_end.min(oc_blks / 4);

    // Keep `up[iy]` and `skip[2*iy..2*iy+2]` hot in 1 MiB L2 across ALL output channel groups!
    for iy in iy_start..iy_end {
        let up_row_off = iy * w_up * 16;
        for g in oc_grp_start..grp_end_4 {
            let ocb = g * 4;
            let bg = b_packed.add(ocb * k_total * 16);
            let bp = bias.add(ocb * 16);
            let op = output.add(ocb * out_plane);

            for dy in 0..2 {
                let oy = iy * 2 + dy;
                let sk_row_off = oy * ow * 16;
                let mut ox = 0usize;
                while ox + 6 <= ow {
                    let ix = ox / 2;
                    direct_1x1_6x4_up2_concat_silu(
                        up_a.add(up_row_off + ix * 16), ic_a, up_plane_bytes,
                        skip_b.add(sk_row_off + ox * 16), ic_b, out_plane_bytes,
                        bg, bp, op.add(sk_row_off + ox * 16),
                    );
                    ox += 6;
                }
                // Even-pair tail (handles 4 px for L13 w=40, 2 px for L16 w=80!)
                while ox + 2 <= ow {
                    let ix = ox / 2;
                    let mut a00 = _mm512_load_ps(bp); let mut a01 = _mm512_load_ps(bp.add(16));
                    let mut a02 = _mm512_load_ps(bp.add(32)); let mut a03 = _mm512_load_ps(bp.add(48));
                    let mut a10 = a00; let mut a11 = a01; let mut a12 = a02; let mut a13 = a03;
                    for icb in 0..ic_a {
                        let ip = up_a.add(icb * up_plane + up_row_off + ix * 16);
                        let wb = bg.add(icb * 16 * 64);
                        for c in 0..16 {
                            let x = _mm512_set1_ps(*ip.add(c));
                            let w0 = _mm512_load_ps(wb.add(c * 64 + 0));
                            let w1 = _mm512_load_ps(wb.add(c * 64 + 16));
                            let w2 = _mm512_load_ps(wb.add(c * 64 + 32));
                            let w3 = _mm512_load_ps(wb.add(c * 64 + 48));
                            a00 = _mm512_fmadd_ps(x, w0, a00); a01 = _mm512_fmadd_ps(x, w1, a01);
                            a02 = _mm512_fmadd_ps(x, w2, a02); a03 = _mm512_fmadd_ps(x, w3, a03);
                            a10 = _mm512_fmadd_ps(x, w0, a10); a11 = _mm512_fmadd_ps(x, w1, a11);
                            a12 = _mm512_fmadd_ps(x, w2, a12); a13 = _mm512_fmadd_ps(x, w3, a13);
                        }
                    }
                    for icb in 0..ic_b {
                        let ip = skip_b.add(icb * out_plane + sk_row_off + ox * 16);
                        let wb = bg.add((ic_a + icb) * 16 * 64);
                        for c in 0..16 {
                            let x0 = _mm512_set1_ps(*ip.add(c));
                            let x1 = _mm512_set1_ps(*ip.add(16 + c));
                            let w0 = _mm512_load_ps(wb.add(c * 64 + 0));
                            let w1 = _mm512_load_ps(wb.add(c * 64 + 16));
                            let w2 = _mm512_load_ps(wb.add(c * 64 + 32));
                            let w3 = _mm512_load_ps(wb.add(c * 64 + 48));
                            a00 = _mm512_fmadd_ps(x0, w0, a00); a01 = _mm512_fmadd_ps(x0, w1, a01);
                            a02 = _mm512_fmadd_ps(x0, w2, a02); a03 = _mm512_fmadd_ps(x0, w3, a03);
                            a10 = _mm512_fmadd_ps(x1, w0, a10); a11 = _mm512_fmadd_ps(x1, w1, a11);
                            a12 = _mm512_fmadd_ps(x1, w2, a12); a13 = _mm512_fmadd_ps(x1, w3, a13);
                        }
                    }
                    let s0 = silu_4x_512(a00, a01, a02, a03);
                    let s1 = silu_4x_512(a10, a11, a12, a13);
                    _mm512_store_ps(op.add(0 * out_plane + sk_row_off + ox * 16), s0[0]);
                    _mm512_store_ps(op.add(1 * out_plane + sk_row_off + ox * 16), s0[1]);
                    _mm512_store_ps(op.add(2 * out_plane + sk_row_off + ox * 16), s0[2]);
                    _mm512_store_ps(op.add(3 * out_plane + sk_row_off + ox * 16), s0[3]);
                    _mm512_store_ps(op.add(0 * out_plane + sk_row_off + (ox + 1) * 16), s1[0]);
                    _mm512_store_ps(op.add(1 * out_plane + sk_row_off + (ox + 1) * 16), s1[1]);
                    _mm512_store_ps(op.add(2 * out_plane + sk_row_off + (ox + 1) * 16), s1[2]);
                    _mm512_store_ps(op.add(3 * out_plane + sk_row_off + (ox + 1) * 16), s1[3]);
                    ox += 2;
                }
            }
        }
    }
}

/// Zero-copy `Concat(A, B) + 1x1 6x4 + FUSED SiLU` microkernel!
/// Runs `ic_a` blocks from `inp_a`, then seamlessly switches `inp` to `inp_b` for `ic_b` blocks
/// (eliminates 10.65 MB/frame = 42.6 MB across 4 streams of `copy_from_slice` at L12/L15/L18/L21!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline(never)]
pub unsafe fn direct_1x1_6x4_concat_silu(
    inp_a: *const f32,
    ic_a: usize,
    inp_b: *const f32,
    ic_b: usize,
    b_packed: *const f32,
    bias: *const f32,
    out0: *mut f32,
    out_plane_bytes: usize,
    in_plane_bytes: usize,
) {
    let sc = &SILU_CONSTS as *const _ as *const f32;
    let b_ptr = b_packed;
    core::arch::asm!(
        "vmovaps zmm0, [{bias} + 0]",
        "vmovaps zmm1, [{bias} + 64]",
        "vmovaps zmm2, [{bias} + 128]",
        "vmovaps zmm3, [{bias} + 192]",
        "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
        "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
        "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
        "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
        "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",

        // Segment A
        ".p2align 5",
        "2:",
        "lea {ip}, [{inp} + {in_plane}]",
        "prefetcht0 [{ip} + 0]",
        "prefetcht0 [{ip} + 64]",
        "prefetcht0 [{ip} + 128]",
        "prefetcht0 [{ip} + 192]",
        "prefetcht0 [{ip} + 256]",
        "prefetcht0 [{ip} + 320]",
        "mov {u}, 4",
        "mov {ip}, {inp}",
        "3:",
        "prefetcht0 [{b} + 1024]",
        fma_6x4_step!(0,   0,   "64"),
        fma_6x4_step!(4,   256, "64"),
        fma_6x4_step!(8,   512, "64"),
        fma_6x4_step!(12,  768, "64"),
        "add {ip}, 16",
        "add {b}, 1024",
        "dec {u}",
        "jnz 3b",
        "add {inp}, {in_plane}",
        "dec {icb}",
        "jnz 2b",

        // Segment B (in-place switch, ZERO copy!)
        "mov {inp}, {inpb}",
        "mov {icb}, {icbb}",
        ".p2align 5",
        "4:",
        "lea {ip}, [{inp} + {in_plane}]",
        "prefetcht0 [{ip} + 0]",
        "prefetcht0 [{ip} + 64]",
        "prefetcht0 [{ip} + 128]",
        "prefetcht0 [{ip} + 192]",
        "prefetcht0 [{ip} + 256]",
        "prefetcht0 [{ip} + 320]",
        "mov {u}, 4",
        "mov {ip}, {inp}",
        "5:",
        "prefetcht0 [{b} + 1024]",
        fma_6x4_step!(0,   0,   "64"),
        fma_6x4_step!(4,   256, "64"),
        fma_6x4_step!(8,   512, "64"),
        fma_6x4_step!(12,  768, "64"),
        "add {ip}, 16",
        "add {b}, 1024",
        "dec {u}",
        "jnz 5b",
        "add {inp}, {in_plane}",
        "dec {icb}",
        "jnz 4b",

        silu_store_6x4!(o0, out_plane),

        bias = in(reg) bias,
        sc = in(reg) sc,
        inp = inout(reg) inp_a => _,
        icb = inout(reg) ic_a => _,
        inpb = in(reg) inp_b,
        icbb = in(reg) ic_b,
        b = inout(reg) b_ptr => _,
        o0 = inout(reg) out0 => _,
        out_plane = in(reg) out_plane_bytes,
        in_plane = in(reg) in_plane_bytes,
        u = out(reg) _,
        ip = out(reg) _,
        out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
        out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
        out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
        out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
        out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
        out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
        out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
        options(nostack),
    );
}

/// Zero-copy `Concat(A, B) + 1x1` Conv tile driver (SiLU fused, `oc_blks % 4 == 0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn direct_conv1x1_concat_tile(
    inp_a: *const f32,
    ic_a: usize,
    inp_b: *const f32,
    ic_b: usize,
    b_packed: *const f32,
    bias: *const f32,
    output: *mut f32,
    oc_blks: usize,
    hw: usize,
    oc_grp_start: usize,
    oc_grp_end: usize,
    sp_start: usize,
    sp_end: usize,
) {
    let ic_total = ic_a + ic_b;
    let k_total = ic_total * 16;
    let out_plane = hw * 16;
    let in_plane_bytes = out_plane * 4;
    let grp_end_4 = oc_grp_end.min(oc_blks / 4);

    const SP_BLK: usize = 96;
    let mut sp_blk = sp_start;
    while sp_blk < sp_end {
        let sp_blk_end = (sp_blk + SP_BLK).min(sp_end);
        for g in oc_grp_start..grp_end_4 {
            let ocb = g * 4;
            let bg = b_packed.add(ocb * k_total * 16);
            let bp = bias.add(ocb * 16);
            let op = output.add(ocb * out_plane);

            let mut sp = sp_blk;
            while sp + 6 <= sp_blk_end {
                direct_1x1_6x4_concat_silu(
                    inp_a.add(sp * 16), ic_a, inp_b.add(sp * 16), ic_b,
                    bg, bp, op.add(sp * 16), in_plane_bytes, in_plane_bytes,
                );
                sp += 6;
            }
            while sp < sp_blk_end {
                let mut a0 = _mm512_load_ps(bp);
                let mut a1 = _mm512_load_ps(bp.add(16));
                let mut a2 = _mm512_load_ps(bp.add(32));
                let mut a3 = _mm512_load_ps(bp.add(48));
                let z = _mm512_setzero_ps();
                let mut b0 = z; let mut b1 = z; let mut b2 = z; let mut b3 = z;
                let mut c0 = z; let mut c1 = z; let mut c2 = z; let mut c3 = z;
                let mut d0 = z; let mut d1 = z; let mut d2 = z; let mut d3 = z;
                for seg in 0..2 {
                    let (src, cnt, base_icb) = if seg == 0 { (inp_a, ic_a, 0) } else { (inp_b, ic_b, ic_a) };
                    for icb in 0..cnt {
                        let ip = src.add(icb * out_plane + sp * 16);
                        let wb = bg.add((base_icb + icb) * 16 * 64);
                        let mut c = 0;
                        while c < 16 {
                            let x0 = _mm512_set1_ps(*ip.add(c + 0));
                            a0 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 64 + 0)), a0);
                            a1 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 64 + 16)), a1);
                            a2 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 64 + 32)), a2);
                            a3 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 64 + 48)), a3);
                            let x1 = _mm512_set1_ps(*ip.add(c + 1));
                            b0 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 64 + 0)), b0);
                            b1 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 64 + 16)), b1);
                            b2 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 64 + 32)), b2);
                            b3 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 64 + 48)), b3);
                            let x2 = _mm512_set1_ps(*ip.add(c + 2));
                            c0 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 64 + 0)), c0);
                            c1 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 64 + 16)), c1);
                            c2 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 64 + 32)), c2);
                            c3 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 64 + 48)), c3);
                            let x3 = _mm512_set1_ps(*ip.add(c + 3));
                            d0 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 64 + 0)), d0);
                            d1 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 64 + 16)), d1);
                            d2 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 64 + 32)), d2);
                            d3 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 64 + 48)), d3);
                            c += 4;
                        }
                    }
                }
                let s = silu_4x_512(
                    _mm512_add_ps(_mm512_add_ps(a0, b0), _mm512_add_ps(c0, d0)),
                    _mm512_add_ps(_mm512_add_ps(a1, b1), _mm512_add_ps(c1, d1)),
                    _mm512_add_ps(_mm512_add_ps(a2, b2), _mm512_add_ps(c2, d2)),
                    _mm512_add_ps(_mm512_add_ps(a3, b3), _mm512_add_ps(c3, d3)),
                );
                _mm512_store_ps(op.add(0 * out_plane + sp * 16), s[0]);
                _mm512_store_ps(op.add(1 * out_plane + sp * 16), s[1]);
                _mm512_store_ps(op.add(2 * out_plane + sp * 16), s[2]);
                _mm512_store_ps(op.add(3 * out_plane + sp * 16), s[3]);
                sp += 1;
            }
        }
        sp_blk = sp_blk_end;
    }
}

/// Zero-copy `Concat(A, B) + 1x1` Conv with fused `SiLU` + `residual` helper for `direct_1x1_6x4_res`.
/// Safe when `out0 == res0` (reads `res` ONLY after all `ic_blks` finish reading `inp`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline(never)]
pub unsafe fn direct_1x1_6x4_res(
    inp: *const f32,
    b_packed: *const f32,
    bias: *const f32,
    out0: *mut f32,
    res0: *const f32,
    out_plane_bytes: usize,
    ic_blks: usize,
    in_plane_bytes: usize,
    apply_silu: bool,
) {
    let sc = &SILU_CONSTS as *const _ as *const f32;
    let args = Direct3x3Args {
        bias,
        out0,
        out_plane_bytes,
        in_plane_bytes,
        row_bytes: res0 as usize,
    };
    if apply_silu {
        core::arch::asm!(
            "mov {ip}, [{args} + 0]",
            "vmovaps zmm0, [{ip} + 0]",
            "vmovaps zmm1, [{ip} + 64]",
            "vmovaps zmm2, [{ip} + 128]",
            "vmovaps zmm3, [{ip} + 192]",
            "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
            "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
            "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
            "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
            "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",
            ".p2align 5",
            "2:",
            "lea {ip}, [{inp} + {in_plane}]",
            "prefetcht0 [{ip} + 0]", "prefetcht0 [{ip} + 64]", "prefetcht0 [{ip} + 128]",
            "prefetcht0 [{ip} + 192]", "prefetcht0 [{ip} + 256]", "prefetcht0 [{ip} + 320]",
            "mov {u}, 4",
            "mov {ip}, {inp}",
            "3:",
            "prefetcht0 [{b} + 1024]",
            fma_6x4_step!(0,   0,   "64"),
            fma_6x4_step!(4,   256, "64"),
            fma_6x4_step!(8,   512, "64"),
            fma_6x4_step!(12,  768, "64"),
            "add {ip}, 16",
            "add {b}, 1024",
            "dec {u}",
            "jnz 3b",
            "add {inp}, {in_plane}",
            "dec {icb}",
            "jnz 2b",
            // In-register SiLU then add residual!
            silu_2_asm!("zmm0", "zmm1", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29"),
            silu_2_asm!("zmm2", "zmm3", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29"),
            "mov {inp}, [{args} + 32]", // res0
            "mov {u}, [{args} + 8]",    // out0
            "mov {ip}, [{args} + 16]",  // out_plane
            "vaddps zmm0, zmm0, [{inp} + 0*64]",
            "vmovaps [{u} + 0*64], zmm0",
            "add {inp}, {ip}", "add {u}, {ip}",
            "vaddps zmm1, zmm1, [{inp} + 0*64]",
            "vmovaps [{u} + 0*64], zmm1",
            "add {inp}, {ip}", "add {u}, {ip}",
            "vaddps zmm2, zmm2, [{inp} + 0*64]",
            "vmovaps [{u} + 0*64], zmm2",
            "add {inp}, {ip}", "add {u}, {ip}",
            "vaddps zmm3, zmm3, [{inp} + 0*64]",
            "vmovaps [{u} + 0*64], zmm3",
            silu_4_asm!("zmm4",  "zmm5",  "zmm6",  "zmm7",  "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            silu_4_asm!("zmm8",  "zmm9",  "zmm10", "zmm11", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            silu_4_asm!("zmm12", "zmm13", "zmm14", "zmm15", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            silu_4_asm!("zmm16", "zmm17", "zmm18", "zmm19", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            silu_4_asm!("zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31", "zmm0", "zmm1", "zmm2", "zmm3"),
            "vaddps zmm7, zmm7, [{inp} + 1*64]",   "vaddps zmm11, zmm11, [{inp} + 2*64]",
            "vaddps zmm15, zmm15, [{inp} + 3*64]", "vaddps zmm19, zmm19, [{inp} + 4*64]", "vaddps zmm23, zmm23, [{inp} + 5*64]",
            "vmovaps [{u} + 1*64], zmm7",  "vmovaps [{u} + 2*64], zmm11",
            "vmovaps [{u} + 3*64], zmm15", "vmovaps [{u} + 4*64], zmm19", "vmovaps [{u} + 5*64], zmm23",
            "sub {inp}, {ip}", "sub {u}, {ip}",
            "vaddps zmm6, zmm6, [{inp} + 1*64]",   "vaddps zmm10, zmm10, [{inp} + 2*64]",
            "vaddps zmm14, zmm14, [{inp} + 3*64]", "vaddps zmm18, zmm18, [{inp} + 4*64]", "vaddps zmm22, zmm22, [{inp} + 5*64]",
            "vmovaps [{u} + 1*64], zmm6",  "vmovaps [{u} + 2*64], zmm10",
            "vmovaps [{u} + 3*64], zmm14", "vmovaps [{u} + 4*64], zmm18", "vmovaps [{u} + 5*64], zmm22",
            "sub {inp}, {ip}", "sub {u}, {ip}",
            "vaddps zmm5, zmm5, [{inp} + 1*64]",   "vaddps zmm9, zmm9, [{inp} + 2*64]",
            "vaddps zmm13, zmm13, [{inp} + 3*64]", "vaddps zmm17, zmm17, [{inp} + 4*64]", "vaddps zmm21, zmm21, [{inp} + 5*64]",
            "vmovaps [{u} + 1*64], zmm5",  "vmovaps [{u} + 2*64], zmm9",
            "vmovaps [{u} + 3*64], zmm13", "vmovaps [{u} + 4*64], zmm17", "vmovaps [{u} + 5*64], zmm21",
            "sub {inp}, {ip}", "sub {u}, {ip}",
            "vaddps zmm4, zmm4, [{inp} + 1*64]",   "vaddps zmm8, zmm8, [{inp} + 2*64]",
            "vaddps zmm12, zmm12, [{inp} + 3*64]", "vaddps zmm16, zmm16, [{inp} + 4*64]", "vaddps zmm20, zmm20, [{inp} + 5*64]",
            "vmovaps [{u} + 1*64], zmm4",  "vmovaps [{u} + 2*64], zmm8",
            "vmovaps [{u} + 3*64], zmm12", "vmovaps [{u} + 4*64], zmm16", "vmovaps [{u} + 5*64], zmm20",
            args = in(reg) &args,
            sc = in(reg) sc,
            inp = inout(reg) inp => _,
            b = inout(reg) b_packed => _,
            icb = inout(reg) ic_blks => _,
            in_plane = in(reg) in_plane_bytes,
            u = out(reg) _,
            ip = out(reg) _,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
            out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
            out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
            out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
            options(nostack),
        );
    } else {
        core::arch::asm!(
            "mov {ip}, [{args} + 0]",
            "vmovaps zmm0, [{ip} + 0]",
            "vmovaps zmm1, [{ip} + 64]",
            "vmovaps zmm2, [{ip} + 128]",
            "vmovaps zmm3, [{ip} + 192]",
            "vmovaps zmm4, zmm0",  "vmovaps zmm5, zmm1",  "vmovaps zmm6, zmm2",  "vmovaps zmm7, zmm3",
            "vmovaps zmm8, zmm0",  "vmovaps zmm9, zmm1",  "vmovaps zmm10, zmm2", "vmovaps zmm11, zmm3",
            "vmovaps zmm12, zmm0", "vmovaps zmm13, zmm1", "vmovaps zmm14, zmm2", "vmovaps zmm15, zmm3",
            "vmovaps zmm16, zmm0", "vmovaps zmm17, zmm1", "vmovaps zmm18, zmm2", "vmovaps zmm19, zmm3",
            "vmovaps zmm20, zmm0", "vmovaps zmm21, zmm1", "vmovaps zmm22, zmm2", "vmovaps zmm23, zmm3",
            ".p2align 5",
            "2:",
            "lea {ip}, [{inp} + {in_plane}]",
            "prefetcht0 [{ip} + 0]", "prefetcht0 [{ip} + 64]", "prefetcht0 [{ip} + 128]",
            "prefetcht0 [{ip} + 192]", "prefetcht0 [{ip} + 256]", "prefetcht0 [{ip} + 320]",
            "mov {u}, 4",
            "mov {ip}, {inp}",
            "3:",
            "prefetcht0 [{b} + 1024]",
            fma_6x4_step!(0,   0,   "64"),
            fma_6x4_step!(4,   256, "64"),
            fma_6x4_step!(8,   512, "64"),
            fma_6x4_step!(12,  768, "64"),
            "add {ip}, 16",
            "add {b}, 1024",
            "dec {u}",
            "jnz 3b",
            "add {inp}, {in_plane}",
            "dec {icb}",
            "jnz 2b",
            "mov {inp}, [{args} + 32]", // res0
            "mov {u}, [{args} + 8]",    // out0
            "mov {ip}, [{args} + 16]",  // out_plane
            "vaddps zmm0, zmm0, [{inp} + 0*64]",   "vaddps zmm4, zmm4, [{inp} + 1*64]",
            "vaddps zmm8, zmm8, [{inp} + 2*64]",   "vaddps zmm12, zmm12, [{inp} + 3*64]",
            "vaddps zmm16, zmm16, [{inp} + 4*64]", "vaddps zmm20, zmm20, [{inp} + 5*64]",
            "vmovaps [{u} + 0*64], zmm0",  "vmovaps [{u} + 1*64], zmm4",
            "vmovaps [{u} + 2*64], zmm8",  "vmovaps [{u} + 3*64], zmm12",
            "vmovaps [{u} + 4*64], zmm16", "vmovaps [{u} + 5*64], zmm20",
            "add {inp}, {ip}", "add {u}, {ip}",
            "vaddps zmm1, zmm1, [{inp} + 0*64]",   "vaddps zmm5, zmm5, [{inp} + 1*64]",
            "vaddps zmm9, zmm9, [{inp} + 2*64]",   "vaddps zmm13, zmm13, [{inp} + 3*64]",
            "vaddps zmm17, zmm17, [{inp} + 4*64]", "vaddps zmm21, zmm21, [{inp} + 5*64]",
            "vmovaps [{u} + 0*64], zmm1",  "vmovaps [{u} + 1*64], zmm5",
            "vmovaps [{u} + 2*64], zmm9",  "vmovaps [{u} + 3*64], zmm13",
            "vmovaps [{u} + 4*64], zmm17", "vmovaps [{u} + 5*64], zmm21",
            "add {inp}, {ip}", "add {u}, {ip}",
            "vaddps zmm2, zmm2, [{inp} + 0*64]",   "vaddps zmm6, zmm6, [{inp} + 1*64]",
            "vaddps zmm10, zmm10, [{inp} + 2*64]", "vaddps zmm14, zmm14, [{inp} + 3*64]",
            "vaddps zmm18, zmm18, [{inp} + 4*64]", "vaddps zmm22, zmm22, [{inp} + 5*64]",
            "vmovaps [{u} + 0*64], zmm2",  "vmovaps [{u} + 1*64], zmm6",
            "vmovaps [{u} + 2*64], zmm10", "vmovaps [{u} + 3*64], zmm14",
            "vmovaps [{u} + 4*64], zmm18", "vmovaps [{u} + 5*64], zmm22",
            "add {inp}, {ip}", "add {u}, {ip}",
            "vaddps zmm3, zmm3, [{inp} + 0*64]",   "vaddps zmm7, zmm7, [{inp} + 1*64]",
            "vaddps zmm11, zmm11, [{inp} + 2*64]", "vaddps zmm15, zmm15, [{inp} + 3*64]",
            "vaddps zmm19, zmm19, [{inp} + 4*64]", "vaddps zmm23, zmm23, [{inp} + 5*64]",
            "vmovaps [{u} + 0*64], zmm3",  "vmovaps [{u} + 1*64], zmm7",
            "vmovaps [{u} + 2*64], zmm11", "vmovaps [{u} + 3*64], zmm15",
            "vmovaps [{u} + 4*64], zmm19", "vmovaps [{u} + 5*64], zmm23",
            args = in(reg) &args,
            inp = inout(reg) inp => _,
            b = inout(reg) b_packed => _,
            icb = inout(reg) ic_blks => _,
            in_plane = in(reg) in_plane_bytes,
            u = out(reg) _,
            ip = out(reg) _,
            out("zmm0") _, out("zmm1") _, out("zmm2") _, out("zmm3") _,
            out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
            out("zmm8") _, out("zmm9") _, out("zmm10") _, out("zmm11") _,
            out("zmm12") _, out("zmm13") _, out("zmm14") _, out("zmm15") _,
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
            out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
            out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
            out("zmm28") _, out("zmm29") _, out("zmm30") _, out("zmm31") _,
            options(nostack),
        );
    }
}

/// Direct `nChw16c` **1x1** Conv tile driver (ZERO `pack_a`, ZERO `c_panel`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn direct_conv1x1_tile(
    input: *const f32,
    b_packed: *const f32,
    bias: *const f32,
    output: *mut f32,
    residual: *const f32,
    ic_blks: usize,
    oc_blks: usize,
    hw: usize,
    oc_grp_start: usize,
    oc_grp_end: usize,
    sp_start: usize,
    sp_end: usize,
    apply_silu: bool,
) {
    let k_total = ic_blks * 16;
    let out_plane = hw * 16;
    let in_plane_bytes = out_plane * 4;
    let n_q4 = oc_blks / 4;
    let grp_end_4 = oc_grp_end.min(n_q4);

    // Cache-blocked loop order: `sp_blk` (96 px, L2-resident!) OUTER -> `g` (OC4 group) INNER!
    // Keeps input pixels 100% hot in Skylake-SP's 1 MB L2 cache across ALL output channel groups!
    const SP_BLK: usize = 96; // 16 * 6
    let mut sp_blk = sp_start;
    while sp_blk < sp_end {
        let sp_blk_end = (sp_blk + SP_BLK).min(sp_end);
        for g in oc_grp_start..grp_end_4 {
            let ocb = g * 4;
            let bg = b_packed.add(ocb * k_total * 16);
            let bp = bias.add(ocb * 16);
            let op = output.add(ocb * out_plane);
            let rp = if residual.is_null() { core::ptr::null() } else { residual.add(ocb * out_plane) };

            let mut sp = sp_blk;
            if apply_silu && rp.is_null() {
                while sp + 6 <= sp_blk_end {
                    direct_1x1_6x4_silu(input.add(sp * 16), bg, bp, op.add(sp * 16), in_plane_bytes, ic_blks, in_plane_bytes);
                    sp += 6;
                }
            } else if !rp.is_null() {
                // Fused in-register residual add (+ optional SiLU), ZERO L1d roundtrip, alias-safe (`op == rp`)!
                while sp + 6 <= sp_blk_end {
                    direct_1x1_6x4_res(
                        input.add(sp * 16), bg, bp,
                        op.add(sp * 16), rp.add(sp * 16),
                        in_plane_bytes, ic_blks, in_plane_bytes, apply_silu,
                    );
                    sp += 6;
                }
            } else {
                while sp + 6 <= sp_blk_end {
                    direct_1x1_6x4(input.add(sp * 16), bg, bp, op.add(sp * 16), in_plane_bytes, ic_blks, in_plane_bytes);
                    sp += 6;
                }
            }
            while sp < sp_blk_end {
                // 4-way c-split (16 independent ZMM accs) to eliminate 4-cycle FMA latency stall (fixes Wino 20x20 rem=1!)
                let mut a0 = _mm512_load_ps(bp);
                let mut a1 = _mm512_load_ps(bp.add(16));
                let mut a2 = _mm512_load_ps(bp.add(32));
                let mut a3 = _mm512_load_ps(bp.add(48));
                let z = _mm512_setzero_ps();
                let mut b0 = z; let mut b1 = z; let mut b2 = z; let mut b3 = z;
                let mut c0 = z; let mut c1 = z; let mut c2 = z; let mut c3 = z;
                let mut d0 = z; let mut d1 = z; let mut d2 = z; let mut d3 = z;
                for icb in 0..ic_blks {
                    let ip = input.add(icb * out_plane + sp * 16);
                    let wb = bg.add(icb * 16 * 64);
                    let mut c = 0;
                    while c < 16 {
                        let x0 = _mm512_set1_ps(*ip.add(c + 0));
                        a0 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 64 + 0)), a0);
                        a1 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 64 + 16)), a1);
                        a2 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 64 + 32)), a2);
                        a3 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 64 + 48)), a3);
                        let x1 = _mm512_set1_ps(*ip.add(c + 1));
                        b0 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 64 + 0)), b0);
                        b1 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 64 + 16)), b1);
                        b2 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 64 + 32)), b2);
                        b3 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 64 + 48)), b3);
                        let x2 = _mm512_set1_ps(*ip.add(c + 2));
                        c0 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 64 + 0)), c0);
                        c1 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 64 + 16)), c1);
                        c2 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 64 + 32)), c2);
                        c3 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 64 + 48)), c3);
                        let x3 = _mm512_set1_ps(*ip.add(c + 3));
                        d0 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 64 + 0)), d0);
                        d1 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 64 + 16)), d1);
                        d2 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 64 + 32)), d2);
                        d3 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 64 + 48)), d3);
                        c += 4;
                    }
                }
                let mut v0 = _mm512_add_ps(_mm512_add_ps(a0, b0), _mm512_add_ps(c0, d0));
                let mut v1 = _mm512_add_ps(_mm512_add_ps(a1, b1), _mm512_add_ps(c1, d1));
                let mut v2 = _mm512_add_ps(_mm512_add_ps(a2, b2), _mm512_add_ps(c2, d2));
                let mut v3 = _mm512_add_ps(_mm512_add_ps(a3, b3), _mm512_add_ps(c3, d3));
                if apply_silu {
                    let s = silu_4x_512(v0, v1, v2, v3);
                    v0 = s[0]; v1 = s[1]; v2 = s[2]; v3 = s[3];
                }
                if !rp.is_null() {
                    v0 = _mm512_add_ps(v0, _mm512_load_ps(rp.add(0 * out_plane + sp * 16)));
                    v1 = _mm512_add_ps(v1, _mm512_load_ps(rp.add(1 * out_plane + sp * 16)));
                    v2 = _mm512_add_ps(v2, _mm512_load_ps(rp.add(2 * out_plane + sp * 16)));
                    v3 = _mm512_add_ps(v3, _mm512_load_ps(rp.add(3 * out_plane + sp * 16)));
                }
                _mm512_store_ps(op.add(0 * out_plane + sp * 16), v0);
                _mm512_store_ps(op.add(1 * out_plane + sp * 16), v1);
                _mm512_store_ps(op.add(2 * out_plane + sp * 16), v2);
                _mm512_store_ps(op.add(3 * out_plane + sp * 16), v3);
                sp += 1;
            }
        }
        sp_blk = sp_blk_end;
    }

    let tail_start = n_q4 * 4;
    if oc_grp_end > n_q4 && tail_start < oc_blks {
        let rem = oc_blks - tail_start;
        let bg = b_packed.add(tail_start * k_total * 16);
        let bp = bias.add(tail_start * 16);
        let op = output.add(tail_start * out_plane);
        let rp = if residual.is_null() { core::ptr::null() } else { residual.add(tail_start * out_plane) };
        if rem >= 2 {
            let mut sp = sp_start;
            while sp + 12 <= sp_end {
                direct_1x1_12x2(input.add(sp * 16), bg, bp, op.add(sp * 16), in_plane_bytes, ic_blks, in_plane_bytes);
                sp += 12;
            }
            if sp + 6 <= sp_end {
                // 6-px x 2-OC = 12 independent ZMM accumulators (zero latency stall!)
                let mut a0 = [_mm512_load_ps(bp); 6];
                let mut a1 = [_mm512_load_ps(bp.add(16)); 6];
                for icb in 0..ic_blks {
                    let ip = input.add(icb * out_plane + sp * 16);
                    let wb = bg.add(icb * 16 * 32);
                    for c in 0..16 {
                        let w0 = _mm512_load_ps(wb.add(c * 32 + 0));
                        let w1 = _mm512_load_ps(wb.add(c * 32 + 16));
                        for p in 0..6 {
                            let x = _mm512_set1_ps(*ip.add(p * 16 + c));
                            a0[p] = _mm512_fmadd_ps(x, w0, a0[p]);
                            a1[p] = _mm512_fmadd_ps(x, w1, a1[p]);
                        }
                    }
                }
                for p in 0..6 {
                    _mm512_store_ps(op.add(0 * out_plane + (sp + p) * 16), a0[p]);
                    _mm512_store_ps(op.add(1 * out_plane + (sp + p) * 16), a1[p]);
                }
                sp += 6;
            }
            if sp + 4 <= sp_end {
                // 4-px x 2-OC = 8 independent ZMM accumulators!
                let mut a0 = [_mm512_load_ps(bp); 4];
                let mut a1 = [_mm512_load_ps(bp.add(16)); 4];
                for icb in 0..ic_blks {
                    let ip = input.add(icb * out_plane + sp * 16);
                    let wb = bg.add(icb * 16 * 32);
                    for c in 0..16 {
                        let w0 = _mm512_load_ps(wb.add(c * 32 + 0));
                        let w1 = _mm512_load_ps(wb.add(c * 32 + 16));
                        for p in 0..4 {
                            let x = _mm512_set1_ps(*ip.add(p * 16 + c));
                            a0[p] = _mm512_fmadd_ps(x, w0, a0[p]);
                            a1[p] = _mm512_fmadd_ps(x, w1, a1[p]);
                        }
                    }
                }
                for p in 0..4 {
                    _mm512_store_ps(op.add(0 * out_plane + (sp + p) * 16), a0[p]);
                    _mm512_store_ps(op.add(1 * out_plane + (sp + p) * 16), a1[p]);
                }
                sp += 4;
            }
            while sp < sp_end {
                // 4-way c-split = 8 independent ZMM accumulators (fixes Wino 20x20 rem=1!)
                let mut a0 = _mm512_load_ps(bp);
                let mut a1 = _mm512_load_ps(bp.add(16));
                let z = _mm512_setzero_ps();
                let mut b0 = z; let mut b1 = z;
                let mut c0 = z; let mut c1 = z;
                let mut d0 = z; let mut d1 = z;
                for icb in 0..ic_blks {
                    let ip = input.add(icb * out_plane + sp * 16);
                    let wb = bg.add(icb * 16 * 32);
                    let mut c = 0;
                    while c < 16 {
                        let x0 = _mm512_set1_ps(*ip.add(c + 0));
                        a0 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 32 + 0)), a0);
                        a1 = _mm512_fmadd_ps(x0, _mm512_load_ps(wb.add((c + 0) * 32 + 16)), a1);
                        let x1 = _mm512_set1_ps(*ip.add(c + 1));
                        b0 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 32 + 0)), b0);
                        b1 = _mm512_fmadd_ps(x1, _mm512_load_ps(wb.add((c + 1) * 32 + 16)), b1);
                        let x2 = _mm512_set1_ps(*ip.add(c + 2));
                        c0 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 32 + 0)), c0);
                        c1 = _mm512_fmadd_ps(x2, _mm512_load_ps(wb.add((c + 2) * 32 + 16)), c1);
                        let x3 = _mm512_set1_ps(*ip.add(c + 3));
                        d0 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 32 + 0)), d0);
                        d1 = _mm512_fmadd_ps(x3, _mm512_load_ps(wb.add((c + 3) * 32 + 16)), d1);
                        c += 4;
                    }
                }
                let v0 = _mm512_add_ps(_mm512_add_ps(a0, b0), _mm512_add_ps(c0, d0));
                let v1 = _mm512_add_ps(_mm512_add_ps(a1, b1), _mm512_add_ps(c1, d1));
                _mm512_store_ps(op.add(0 * out_plane + sp * 16), v0);
                _mm512_store_ps(op.add(1 * out_plane + sp * 16), v1);
                sp += 1;
            }
            if apply_silu || !rp.is_null() {
                let cnt = sp_end - sp_start;
                for r in 0..2 {
                    let rpr = if rp.is_null() { core::ptr::null() } else { rp.add(r * out_plane + sp_start * 16) };
                    epilogue_span(op.add(r * out_plane + sp_start * 16), rpr, cnt, apply_silu);
                }
            }
        }
        if rem == 1 || rem == 3 {
            let off = if rem == 3 { 2 } else { 0 };
            let wb_base = bg.add(off * k_total * 16);
            let bp0 = bp.add(off * 16);
            let b0 = _mm512_load_ps(bp0);
            let op0 = op.add(off * out_plane);
            let rp0 = if rp.is_null() { core::ptr::null() } else { rp.add(off * out_plane) };
            let mut sp = sp_start;
            while sp + 12 <= sp_end {
                direct_1x1_12x1(input.add(sp * 16), wb_base, bp0, op0.add(sp * 16), ic_blks, in_plane_bytes);
                sp += 12;
            }
            while sp < sp_end {
                let mut a0 = b0;
                for icb in 0..ic_blks {
                    let ip = input.add(icb * out_plane + sp * 16);
                    let wb = wb_base.add(icb * 256);
                    for c in 0..16 {
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(*ip.add(c)), _mm512_load_ps(wb.add(c * 16)), a0);
                    }
                }
                _mm512_store_ps(op0.add(sp * 16), a0);
                sp += 1;
            }
            epilogue_span(op0.add(sp_start * 16), if rp0.is_null() { core::ptr::null() } else { rp0.add(sp_start * 16) }, sp_end - sp_start, apply_silu);
        }
    }
}

/// Fast 4-pixel x 4-OC16 interior/masked remainder kernel for 3x3 (16 independent ZMM accs, zero spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn fast_3x3_4x4(
    inp: *const f32,
    w_ptr: *const f32,
    bias: *const f32,
    out: *mut f32,
    out_plane: usize,
    ic_blks: usize,
    in_plane: usize,
    row_f32: usize,
    stride: usize,
    kh_start: usize,
    kh_end: usize,
) {
    let mut a00 = _mm512_load_ps(bias);      let mut a01 = _mm512_load_ps(bias.add(16));
    let mut a02 = _mm512_load_ps(bias.add(32)); let mut a03 = _mm512_load_ps(bias.add(48));
    let mut a10 = a00; let mut a11 = a01; let mut a12 = a02; let mut a13 = a03;
    let mut a20 = a00; let mut a21 = a01; let mut a22 = a02; let mut a23 = a03;
    let mut a30 = a00; let mut a31 = a01; let mut a32 = a02; let mut a33 = a03;
    let px = stride * 16;
    for icb in 0..ic_blks {
        let icp = inp.add(icb * in_plane);
        let wc = w_ptr.add(icb * 9 * 1024);
        for kh in kh_start..kh_end {
            let rp = icp.add((kh - kh_start) * row_f32);
            for kw in 0..3 {
                let ip = rp.add(kw * 16);
                let wk = wc.add((kh * 3 + kw) * 1024);
                for c in 0..16 {
                    let w0 = _mm512_load_ps(wk.add(c * 64 + 0));
                    let w1 = _mm512_load_ps(wk.add(c * 64 + 16));
                    let w2 = _mm512_load_ps(wk.add(c * 64 + 32));
                    let w3 = _mm512_load_ps(wk.add(c * 64 + 48));
                    let x0 = _mm512_set1_ps(*ip.add(0 * px + c));
                    let x1 = _mm512_set1_ps(*ip.add(1 * px + c));
                    let x2 = _mm512_set1_ps(*ip.add(2 * px + c));
                    let x3 = _mm512_set1_ps(*ip.add(3 * px + c));
                    a00 = _mm512_fmadd_ps(x0, w0, a00); a01 = _mm512_fmadd_ps(x0, w1, a01);
                    a02 = _mm512_fmadd_ps(x0, w2, a02); a03 = _mm512_fmadd_ps(x0, w3, a03);
                    a10 = _mm512_fmadd_ps(x1, w0, a10); a11 = _mm512_fmadd_ps(x1, w1, a11);
                    a12 = _mm512_fmadd_ps(x1, w2, a12); a13 = _mm512_fmadd_ps(x1, w3, a13);
                    a20 = _mm512_fmadd_ps(x2, w0, a20); a21 = _mm512_fmadd_ps(x2, w1, a21);
                    a22 = _mm512_fmadd_ps(x2, w2, a22); a23 = _mm512_fmadd_ps(x2, w3, a23);
                    a30 = _mm512_fmadd_ps(x3, w0, a30); a31 = _mm512_fmadd_ps(x3, w1, a31);
                    a32 = _mm512_fmadd_ps(x3, w2, a32); a33 = _mm512_fmadd_ps(x3, w3, a33);
                }
            }
        }
    }
    _mm512_store_ps(out.add(0 * out_plane + 0 * 16), a00); _mm512_store_ps(out.add(0 * out_plane + 1 * 16), a10);
    _mm512_store_ps(out.add(0 * out_plane + 2 * 16), a20); _mm512_store_ps(out.add(0 * out_plane + 3 * 16), a30);
    _mm512_store_ps(out.add(1 * out_plane + 0 * 16), a01); _mm512_store_ps(out.add(1 * out_plane + 1 * 16), a11);
    _mm512_store_ps(out.add(1 * out_plane + 2 * 16), a21); _mm512_store_ps(out.add(1 * out_plane + 3 * 16), a31);
    _mm512_store_ps(out.add(2 * out_plane + 0 * 16), a02); _mm512_store_ps(out.add(2 * out_plane + 1 * 16), a12);
    _mm512_store_ps(out.add(2 * out_plane + 2 * 16), a22); _mm512_store_ps(out.add(2 * out_plane + 3 * 16), a32);
    _mm512_store_ps(out.add(3 * out_plane + 0 * 16), a03); _mm512_store_ps(out.add(3 * out_plane + 1 * 16), a13);
    _mm512_store_ps(out.add(3 * out_plane + 2 * 16), a23); _mm512_store_ps(out.add(3 * out_plane + 3 * 16), a33);
}

/// Fast 3-pixel x 4-OC16 interior/masked remainder kernel for 3x3 (24 ZMM accs via 2x c-split! Crushes L5 ow=37..39!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn fast_3x3_3x4(
    inp: *const f32,
    w_ptr: *const f32,
    bias: *const f32,
    out: *mut f32,
    res: *const f32,
    out_plane: usize,
    ic_blks: usize,
    in_plane: usize,
    row_f32: usize,
    stride: usize,
    kh_start: usize,
    kh_end: usize,
    apply_silu: bool,
) {
    let mut a00 = _mm512_load_ps(bias);      let mut a01 = _mm512_load_ps(bias.add(16));
    let mut a02 = _mm512_load_ps(bias.add(32)); let mut a03 = _mm512_load_ps(bias.add(48));
    let mut a10 = a00; let mut a11 = a01; let mut a12 = a02; let mut a13 = a03;
    let mut a20 = a00; let mut a21 = a01; let mut a22 = a02; let mut a23 = a03;
    let z = _mm512_setzero_ps();
    let mut b00 = z; let mut b01 = z; let mut b02 = z; let mut b03 = z;
    let mut b10 = z; let mut b11 = z; let mut b12 = z; let mut b13 = z;
    let mut b20 = z; let mut b21 = z; let mut b22 = z; let mut b23 = z;
    let px = stride * 16;
    for icb in 0..ic_blks {
        let icp = inp.add(icb * in_plane);
        let wc = w_ptr.add(icb * 9 * 1024);
        for kh in kh_start..kh_end {
            let rp = icp.add((kh - kh_start) * row_f32);
            for kw in 0..3 {
                let ip = rp.add(kw * 16);
                let wk = wc.add((kh * 3 + kw) * 1024);
                let mut c = 0;
                while c < 16 {
                    let w0 = _mm512_load_ps(wk.add(c * 64 + 0));
                    let w1 = _mm512_load_ps(wk.add(c * 64 + 16));
                    let w2 = _mm512_load_ps(wk.add(c * 64 + 32));
                    let w3 = _mm512_load_ps(wk.add(c * 64 + 48));
                    let x0 = _mm512_set1_ps(*ip.add(0 * px + c));
                    let x1 = _mm512_set1_ps(*ip.add(1 * px + c));
                    let x2 = _mm512_set1_ps(*ip.add(2 * px + c));
                    a00 = _mm512_fmadd_ps(x0, w0, a00); a01 = _mm512_fmadd_ps(x0, w1, a01);
                    a02 = _mm512_fmadd_ps(x0, w2, a02); a03 = _mm512_fmadd_ps(x0, w3, a03);
                    a10 = _mm512_fmadd_ps(x1, w0, a10); a11 = _mm512_fmadd_ps(x1, w1, a11);
                    a12 = _mm512_fmadd_ps(x1, w2, a12); a13 = _mm512_fmadd_ps(x1, w3, a13);
                    a20 = _mm512_fmadd_ps(x2, w0, a20); a21 = _mm512_fmadd_ps(x2, w1, a21);
                    a22 = _mm512_fmadd_ps(x2, w2, a22); a23 = _mm512_fmadd_ps(x2, w3, a23);

                    let w0 = _mm512_load_ps(wk.add((c + 1) * 64 + 0));
                    let w1 = _mm512_load_ps(wk.add((c + 1) * 64 + 16));
                    let w2 = _mm512_load_ps(wk.add((c + 1) * 64 + 32));
                    let w3 = _mm512_load_ps(wk.add((c + 1) * 64 + 48));
                    let x0 = _mm512_set1_ps(*ip.add(0 * px + c + 1));
                    let x1 = _mm512_set1_ps(*ip.add(1 * px + c + 1));
                    let x2 = _mm512_set1_ps(*ip.add(2 * px + c + 1));
                    b00 = _mm512_fmadd_ps(x0, w0, b00); b01 = _mm512_fmadd_ps(x0, w1, b01);
                    b02 = _mm512_fmadd_ps(x0, w2, b02); b03 = _mm512_fmadd_ps(x0, w3, b03);
                    b10 = _mm512_fmadd_ps(x1, w0, b10); b11 = _mm512_fmadd_ps(x1, w1, b11);
                    b12 = _mm512_fmadd_ps(x1, w2, b12); b13 = _mm512_fmadd_ps(x1, w3, b13);
                    b20 = _mm512_fmadd_ps(x2, w0, b20); b21 = _mm512_fmadd_ps(x2, w1, b21);
                    b22 = _mm512_fmadd_ps(x2, w2, b22); b23 = _mm512_fmadd_ps(x2, w3, b23);
                    c += 2;
                }
            }
        }
    }
    let rows = [
        [_mm512_add_ps(a00, b00), _mm512_add_ps(a01, b01), _mm512_add_ps(a02, b02), _mm512_add_ps(a03, b03)],
        [_mm512_add_ps(a10, b10), _mm512_add_ps(a11, b11), _mm512_add_ps(a12, b12), _mm512_add_ps(a13, b13)],
        [_mm512_add_ps(a20, b20), _mm512_add_ps(a21, b21), _mm512_add_ps(a22, b22), _mm512_add_ps(a23, b23)],
    ];
    for p in 0..3 {
        let mut v = rows[p];
        if apply_silu { v = silu_4x_512(v[0], v[1], v[2], v[3]); }
        for r in 0..4 {
            if !res.is_null() { v[r] = _mm512_add_ps(v[r], _mm512_load_ps(res.add(r * out_plane + p * 16))); }
            _mm512_store_ps(out.add(r * out_plane + p * 16), v[r]);
        }
    }
}

/// Fast 2-pixel x 4-OC16 interior/masked remainder kernel for 3x3 (16 ZMM accs via 2x c-split!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn fast_3x3_2x4(
    inp: *const f32,
    w_ptr: *const f32,
    bias: *const f32,
    out: *mut f32,
    out_plane: usize,
    ic_blks: usize,
    in_plane: usize,
    row_f32: usize,
    stride: usize,
    kh_start: usize,
    kh_end: usize,
) {
    let mut a00 = _mm512_load_ps(bias);      let mut a01 = _mm512_load_ps(bias.add(16));
    let mut a02 = _mm512_load_ps(bias.add(32)); let mut a03 = _mm512_load_ps(bias.add(48));
    let mut a10 = a00; let mut a11 = a01; let mut a12 = a02; let mut a13 = a03;
    let z = _mm512_setzero_ps();
    let mut b00 = z; let mut b01 = z; let mut b02 = z; let mut b03 = z;
    let mut b10 = z; let mut b11 = z; let mut b12 = z; let mut b13 = z;
    let px = stride * 16;
    for icb in 0..ic_blks {
        let icp = inp.add(icb * in_plane);
        let wc = w_ptr.add(icb * 9 * 1024);
        for kh in kh_start..kh_end {
            let rp = icp.add((kh - kh_start) * row_f32);
            for kw in 0..3 {
                let ip = rp.add(kw * 16);
                let wk = wc.add((kh * 3 + kw) * 1024);
                let mut c = 0;
                while c < 16 {
                    let w0 = _mm512_load_ps(wk.add(c * 64 + 0));
                    let w1 = _mm512_load_ps(wk.add(c * 64 + 16));
                    let w2 = _mm512_load_ps(wk.add(c * 64 + 32));
                    let w3 = _mm512_load_ps(wk.add(c * 64 + 48));
                    let x0 = _mm512_set1_ps(*ip.add(c));
                    let x1 = _mm512_set1_ps(*ip.add(px + c));
                    a00 = _mm512_fmadd_ps(x0, w0, a00); a01 = _mm512_fmadd_ps(x0, w1, a01);
                    a02 = _mm512_fmadd_ps(x0, w2, a02); a03 = _mm512_fmadd_ps(x0, w3, a03);
                    a10 = _mm512_fmadd_ps(x1, w0, a10); a11 = _mm512_fmadd_ps(x1, w1, a11);
                    a12 = _mm512_fmadd_ps(x1, w2, a12); a13 = _mm512_fmadd_ps(x1, w3, a13);

                    let w0 = _mm512_load_ps(wk.add((c + 1) * 64 + 0));
                    let w1 = _mm512_load_ps(wk.add((c + 1) * 64 + 16));
                    let w2 = _mm512_load_ps(wk.add((c + 1) * 64 + 32));
                    let w3 = _mm512_load_ps(wk.add((c + 1) * 64 + 48));
                    let x0 = _mm512_set1_ps(*ip.add(c + 1));
                    let x1 = _mm512_set1_ps(*ip.add(px + c + 1));
                    b00 = _mm512_fmadd_ps(x0, w0, b00); b01 = _mm512_fmadd_ps(x0, w1, b01);
                    b02 = _mm512_fmadd_ps(x0, w2, b02); b03 = _mm512_fmadd_ps(x0, w3, b03);
                    b10 = _mm512_fmadd_ps(x1, w0, b10); b11 = _mm512_fmadd_ps(x1, w1, b11);
                    b12 = _mm512_fmadd_ps(x1, w2, b12); b13 = _mm512_fmadd_ps(x1, w3, b13);
                    c += 2;
                }
            }
        }
    }
    _mm512_store_ps(out.add(0 * out_plane + 0), _mm512_add_ps(a00, b00));
    _mm512_store_ps(out.add(1 * out_plane + 0), _mm512_add_ps(a01, b01));
    _mm512_store_ps(out.add(2 * out_plane + 0), _mm512_add_ps(a02, b02));
    _mm512_store_ps(out.add(3 * out_plane + 0), _mm512_add_ps(a03, b03));
    _mm512_store_ps(out.add(0 * out_plane + 16), _mm512_add_ps(a10, b10));
    _mm512_store_ps(out.add(1 * out_plane + 16), _mm512_add_ps(a11, b11));
    _mm512_store_ps(out.add(2 * out_plane + 16), _mm512_add_ps(a12, b12));
    _mm512_store_ps(out.add(3 * out_plane + 16), _mm512_add_ps(a13, b13));
}

/// Fast 1-pixel x 4-OC16 border/remainder kernel (16 ZMM accs via 4x c-split to hide 4-cycle FMA latency!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn generic_3x3_px(
    input: *const f32,
    w_ptr: *const f32, // stride `nr * 16` per k_idx
    bias: *const f32,
    out: *mut f32,
    res: *const f32,
    out_plane: usize,
    in_plane: usize,
    ic_blks: usize,
    h: usize,
    w: usize,
    ih_b: isize,
    iw_b: isize,
    nr: usize,
    apply_silu: bool,
) {
    if nr == 4 {
        let mut a0 = _mm512_load_ps(bias);      let mut a1 = _mm512_load_ps(bias.add(16));
        let mut a2 = _mm512_load_ps(bias.add(32)); let mut a3 = _mm512_load_ps(bias.add(48));
        let z = _mm512_setzero_ps();
        let mut b0 = z; let mut b1 = z; let mut b2 = z; let mut b3 = z;
        let mut c0 = z; let mut c1 = z; let mut c2 = z; let mut c3 = z;
        let mut d0 = z; let mut d1 = z; let mut d2 = z; let mut d3 = z;
        let kh0 = if ih_b < 0 { (-ih_b) as usize } else { 0 };
        let kh1 = (h as isize - ih_b).clamp(0, 3) as usize;
        let kw0 = if iw_b < 0 { (-iw_b) as usize } else { 0 };
        let kw1 = (w as isize - iw_b).clamp(0, 3) as usize;
        for icb in 0..ic_blks {
            let in_c = input.add(icb * in_plane);
            let wb = w_ptr.add(icb * 9 * 1024);
            for kh in kh0..kh1 {
                let r_base = in_c.add(((ih_b + kh as isize) as usize) * w * 16);
                for kw in kw0..kw1 {
                    let ip = r_base.add(((iw_b + kw as isize) as usize) * 16);
                    let wk = wb.add((kh * 3 + kw) * 1024);
                    let mut c = 0;
                    while c < 16 {
                        let x0 = _mm512_set1_ps(*ip.add(c + 0));
                        a0 = _mm512_fmadd_ps(x0, _mm512_load_ps(wk.add((c + 0) * 64 + 0)), a0);
                        a1 = _mm512_fmadd_ps(x0, _mm512_load_ps(wk.add((c + 0) * 64 + 16)), a1);
                        a2 = _mm512_fmadd_ps(x0, _mm512_load_ps(wk.add((c + 0) * 64 + 32)), a2);
                        a3 = _mm512_fmadd_ps(x0, _mm512_load_ps(wk.add((c + 0) * 64 + 48)), a3);
                        let x1 = _mm512_set1_ps(*ip.add(c + 1));
                        b0 = _mm512_fmadd_ps(x1, _mm512_load_ps(wk.add((c + 1) * 64 + 0)), b0);
                        b1 = _mm512_fmadd_ps(x1, _mm512_load_ps(wk.add((c + 1) * 64 + 16)), b1);
                        b2 = _mm512_fmadd_ps(x1, _mm512_load_ps(wk.add((c + 1) * 64 + 32)), b2);
                        b3 = _mm512_fmadd_ps(x1, _mm512_load_ps(wk.add((c + 1) * 64 + 48)), b3);
                        let x2 = _mm512_set1_ps(*ip.add(c + 2));
                        c0 = _mm512_fmadd_ps(x2, _mm512_load_ps(wk.add((c + 2) * 64 + 0)), c0);
                        c1 = _mm512_fmadd_ps(x2, _mm512_load_ps(wk.add((c + 2) * 64 + 16)), c1);
                        c2 = _mm512_fmadd_ps(x2, _mm512_load_ps(wk.add((c + 2) * 64 + 32)), c2);
                        c3 = _mm512_fmadd_ps(x2, _mm512_load_ps(wk.add((c + 2) * 64 + 48)), c3);
                        let x3 = _mm512_set1_ps(*ip.add(c + 3));
                        d0 = _mm512_fmadd_ps(x3, _mm512_load_ps(wk.add((c + 3) * 64 + 0)), d0);
                        d1 = _mm512_fmadd_ps(x3, _mm512_load_ps(wk.add((c + 3) * 64 + 16)), d1);
                        d2 = _mm512_fmadd_ps(x3, _mm512_load_ps(wk.add((c + 3) * 64 + 32)), d2);
                        d3 = _mm512_fmadd_ps(x3, _mm512_load_ps(wk.add((c + 3) * 64 + 48)), d3);
                        c += 4;
                    }
                }
            }
        }
    // Fast 4-way interleaved SiLU in generic_3x3_px too!
        let mut acc = [
            _mm512_add_ps(_mm512_add_ps(a0, b0), _mm512_add_ps(c0, d0)),
            _mm512_add_ps(_mm512_add_ps(a1, b1), _mm512_add_ps(c1, d1)),
            _mm512_add_ps(_mm512_add_ps(a2, b2), _mm512_add_ps(c2, d2)),
            _mm512_add_ps(_mm512_add_ps(a3, b3), _mm512_add_ps(c3, d3)),
        ];
        if apply_silu {
            acc = silu_4x_512(acc[0], acc[1], acc[2], acc[3]);
        }
        for r in 0..4 {
            let mut v = acc[r];
            if !res.is_null() { v = _mm512_add_ps(v, _mm512_load_ps(res.add(r * out_plane))); }
            _mm512_store_ps(out.add(r * out_plane), v);
        }
        return;
    }

    let w_step = nr * 16;
    if nr == 4 {
        // 4-way c-split = 16 independent ZMM accumulators (eliminates 4-cycle FMA latency stall on ALL border pixels!)
        let mut a0 = _mm512_load_ps(bias);
        let mut a1 = _mm512_load_ps(bias.add(16));
        let mut a2 = _mm512_load_ps(bias.add(32));
        let mut a3 = _mm512_load_ps(bias.add(48));
        let z = _mm512_setzero_ps();
        let mut b0 = z; let mut b1 = z; let mut b2 = z; let mut b3 = z;
        let mut c0 = z; let mut c1 = z; let mut c2 = z; let mut c3 = z;
        let mut d0 = z; let mut d1 = z; let mut d2 = z; let mut d3 = z;
        let kh0 = if ih_b < 0 { (-ih_b) as usize } else { 0 };
        let kh1 = (h as isize - ih_b).clamp(0, 3) as usize;
        let kw0 = if iw_b < 0 { (-iw_b) as usize } else { 0 };
        let kw1 = (w as isize - iw_b).clamp(0, 3) as usize;
        for icb in 0..ic_blks {
            let in_c = input.add(icb * in_plane);
            let wb = w_ptr.add(icb * 9 * 16 * 64);
            for kh in kh0..kh1 {
                let ih = (ih_b + kh as isize) as usize;
                let row_p = in_c.add(ih * w * 16);
                let w_kh = wb.add(kh * 3 * 16 * 64);
                for kw in kw0..kw1 {
                    let iw = (iw_b + kw as isize) as usize;
                    let ip = row_p.add(iw * 16);
                    let wk = w_kh.add(kw * 16 * 64);
                    let mut c = 0;
                    while c < 16 {
                        let x0 = _mm512_set1_ps(*ip.add(c + 0));
                        a0 = _mm512_fmadd_ps(x0, _mm512_load_ps(wk.add((c + 0) * 64 + 0)), a0);
                        a1 = _mm512_fmadd_ps(x0, _mm512_load_ps(wk.add((c + 0) * 64 + 16)), a1);
                        a2 = _mm512_fmadd_ps(x0, _mm512_load_ps(wk.add((c + 0) * 64 + 32)), a2);
                        a3 = _mm512_fmadd_ps(x0, _mm512_load_ps(wk.add((c + 0) * 64 + 48)), a3);
                        let x1 = _mm512_set1_ps(*ip.add(c + 1));
                        b0 = _mm512_fmadd_ps(x1, _mm512_load_ps(wk.add((c + 1) * 64 + 0)), b0);
                        b1 = _mm512_fmadd_ps(x1, _mm512_load_ps(wk.add((c + 1) * 64 + 16)), b1);
                        b2 = _mm512_fmadd_ps(x1, _mm512_load_ps(wk.add((c + 1) * 64 + 32)), b2);
                        b3 = _mm512_fmadd_ps(x1, _mm512_load_ps(wk.add((c + 1) * 64 + 48)), b3);
                        let x2 = _mm512_set1_ps(*ip.add(c + 2));
                        c0 = _mm512_fmadd_ps(x2, _mm512_load_ps(wk.add((c + 2) * 64 + 0)), c0);
                        c1 = _mm512_fmadd_ps(x2, _mm512_load_ps(wk.add((c + 2) * 64 + 16)), c1);
                        c2 = _mm512_fmadd_ps(x2, _mm512_load_ps(wk.add((c + 2) * 64 + 32)), c2);
                        c3 = _mm512_fmadd_ps(x2, _mm512_load_ps(wk.add((c + 2) * 64 + 48)), c3);
                        let x3 = _mm512_set1_ps(*ip.add(c + 3));
                        d0 = _mm512_fmadd_ps(x3, _mm512_load_ps(wk.add((c + 3) * 64 + 0)), d0);
                        d1 = _mm512_fmadd_ps(x3, _mm512_load_ps(wk.add((c + 3) * 64 + 16)), d1);
                        d2 = _mm512_fmadd_ps(x3, _mm512_load_ps(wk.add((c + 3) * 64 + 32)), d2);
                        d3 = _mm512_fmadd_ps(x3, _mm512_load_ps(wk.add((c + 3) * 64 + 48)), d3);
                        c += 4;
                    }
                }
            }
        }
        let mut v0 = _mm512_add_ps(_mm512_add_ps(a0, b0), _mm512_add_ps(c0, d0));
        let mut v1 = _mm512_add_ps(_mm512_add_ps(a1, b1), _mm512_add_ps(c1, d1));
        let mut v2 = _mm512_add_ps(_mm512_add_ps(a2, b2), _mm512_add_ps(c2, d2));
        let mut v3 = _mm512_add_ps(_mm512_add_ps(a3, b3), _mm512_add_ps(c3, d3));
        if apply_silu {
            let s = silu_4x_512(v0, v1, v2, v3);
            v0 = s[0]; v1 = s[1]; v2 = s[2]; v3 = s[3];
        }
        if !res.is_null() {
            v0 = _mm512_add_ps(v0, _mm512_load_ps(res.add(0 * out_plane)));
            v1 = _mm512_add_ps(v1, _mm512_load_ps(res.add(1 * out_plane)));
            v2 = _mm512_add_ps(v2, _mm512_load_ps(res.add(2 * out_plane)));
            v3 = _mm512_add_ps(v3, _mm512_load_ps(res.add(3 * out_plane)));
        }
        _mm512_store_ps(out.add(0 * out_plane), v0);
        _mm512_store_ps(out.add(1 * out_plane), v1);
        _mm512_store_ps(out.add(2 * out_plane), v2);
        _mm512_store_ps(out.add(3 * out_plane), v3);
        return;
    }
    let mut acc = [_mm512_setzero_ps(); 4];
    for r in 0..nr { acc[r] = _mm512_load_ps(bias.add(r * 16)); }
    for icb in 0..ic_blks {
        let in_c = input.add(icb * in_plane);
        let wb = w_ptr.add(icb * 9 * 16 * w_step);
        for kh in 0..3 {
            let ih = ih_b + kh as isize;
            if ih < 0 || ih >= h as isize { continue; }
            for kw in 0..3 {
                let iw = iw_b + kw as isize;
                if iw < 0 || iw >= w as isize { continue; }
                let ip = in_c.add(((ih as usize) * w + (iw as usize)) * 16);
                let wk = wb.add((kh * 3 + kw) * 16 * w_step);
                for c in 0..16 {
                    let x = _mm512_set1_ps(*ip.add(c));
                    for r in 0..nr {
                        acc[r] = _mm512_fmadd_ps(x, _mm512_load_ps(wk.add(c * w_step + r * 16)), acc[r]);
                    }
                }
            }
        }
    }
    for r in 0..nr {
        let mut v = if apply_silu { silu_ps_512(acc[r]) } else { acc[r] };
        if !res.is_null() { v = _mm512_add_ps(v, _mm512_load_ps(res.add(r * out_plane))); }
        _mm512_store_ps(out.add(r * out_plane), v);
    }
}

/// Dispatch one row of `nr=4` 3x3 conv using 95%-peak `6x4`/`6x4_kh2` + fast `4x4`/`3x4`/`2x4`/`1x4` tails!
/// Supports arbitrary `ih_b` (used by fused L0+L1 strip buffer!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
pub(super) unsafe fn run_3x3_row_q4_ext(
    input: *const f32,
    bg: *const f32,
    bp: *const f32,
    op: *mut f32,
    rp: *const f32,
    ic_blks: usize,
    h: usize,
    w: usize,
    stride: usize,
    oh: usize,
    ow_total: usize,
    ow_int_start: usize,
    ow_int_end: usize,
    in_plane: usize,
    in_plane_bytes: usize,
    row_f32: usize,
    row_bytes: usize,
    out_plane: usize,
    out_plane_bytes: usize,
    ih_b: isize,
    apply_silu: bool,
) {
    let rp_at = |off: usize| if rp.is_null() { core::ptr::null() } else { rp.add(off) };
    let row_ok = ih_b >= 0 && ih_b + 2 < h as isize;
    let kh0 = if ih_b < 0 { (-ih_b) as usize } else { 0 };
    let kh1 = (h as isize - ih_b).clamp(0, 3) as usize;
    let row_off = oh * ow_total * 16;

    if (row_ok || (kh1 - kh0) == 2) && ow_int_end >= ow_int_start + 2 {
        for ow in 0..ow_int_start {
            let iw_b = (ow * stride) as isize - 1;
            generic_3x3_px(input, bg, bp, op.add(row_off + ow * 16), rp_at(row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, iw_b, 4, apply_silu);
        }
        let ih_first = (ih_b + kh0 as isize) as usize;
        let bg_kh = bg.add(kh0 * 3 * 1024);
        let fused_silu = apply_silu && rp.is_null();
        let mut ow = ow_int_start;
        if row_ok {
            if stride == 1 {
                if fused_silu {
                    while ow + 6 <= ow_int_end {
                        let in_b = input.add((ih_first * w + (ow - 1)) * 16);
                        direct_3x3_s1_6x4_silu(in_b, bg, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                        ow += 6;
                    }
                } else {
                    while ow + 6 <= ow_int_end {
                        let in_b = input.add((ih_first * w + (ow - 1)) * 16);
                        direct_3x3_s1_6x4(in_b, bg, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                        ow += 6;
                    }
                }
            } else {
                if fused_silu {
                    while ow + 6 <= ow_int_end {
                        let in_b = input.add((ih_first * w + (ow * 2 - 1)) * 16);
                        direct_3x3_s2_6x4_silu(in_b, bg, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                        ow += 6;
                    }
                } else {
                    while ow + 6 <= ow_int_end {
                        let in_b = input.add((ih_first * w + (ow * 2 - 1)) * 16);
                        direct_3x3_s2_6x4(in_b, bg, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                        ow += 6;
                    }
                }
            }
        } else {
            // Top or bottom border row with kh_cnt == 2 -> 95%-peak ASM `kh2` kernel!
            if stride == 1 {
                if fused_silu {
                    while ow + 6 <= ow_int_end {
                        let in_b = input.add((ih_first * w + (ow - 1)) * 16);
                        direct_3x3_s1_6x4_kh2_silu(in_b, bg_kh, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                        ow += 6;
                    }
                } else {
                    while ow + 6 <= ow_int_end {
                        let in_b = input.add((ih_first * w + (ow - 1)) * 16);
                        direct_3x3_s1_6x4_kh2(in_b, bg_kh, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                        ow += 6;
                    }
                }
            } else {
                if fused_silu {
                    while ow + 6 <= ow_int_end {
                        let in_b = input.add((ih_first * w + (ow * 2 - 1)) * 16);
                        direct_3x3_s2_6x4_kh2_silu(in_b, bg_kh, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                        ow += 6;
                    }
                } else {
                    while ow + 6 <= ow_int_end {
                        let in_b = input.add((ih_first * w + (ow * 2 - 1)) * 16);
                        direct_3x3_s2_6x4_kh2(in_b, bg_kh, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                        ow += 6;
                    }
                }
            }
        }
        let ow_after_6 = ow;
        // Fast vectorized interior remainder (1..5 pixels: 4x4, 3x4, 2x4, then 1x4)!
        if ow + 4 <= ow_int_end {
            let iw_b = (ow * stride - 1) as usize;
            let in_b = input.add((ih_first * w + iw_b) * 16);
            fast_3x3_4x4(in_b, bg, bp, op.add(row_off + ow * 16), out_plane, ic_blks, in_plane, row_f32, stride, kh0, kh1);
            ow += 4;
        } else if ow + 3 == ow_int_end {
            let iw_b = (ow * stride - 1) as usize;
            let in_b = input.add((ih_first * w + iw_b) * 16);
            fast_3x3_3x4(in_b, bg, bp, op.add(row_off + ow * 16), rp_at(row_off + ow * 16), out_plane, ic_blks, in_plane, row_f32, stride, kh0, kh1, apply_silu);
            ow += 3;
            while ow < ow_total {
                let iw_b = (ow * stride) as isize - 1;
                generic_3x3_px(input, bg, bp, op.add(row_off + ow * 16), rp_at(row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, iw_b, 4, apply_silu);
                ow += 1;
            }
            if !fused_silu && ow_after_6 > ow_int_start && (apply_silu || !rp.is_null()) {
                for r in 0..4 {
                    epilogue_span(op.add(r * out_plane + row_off + ow_int_start * 16), rp_at(r * out_plane + row_off + ow_int_start * 16), ow_after_6 - ow_int_start, apply_silu);
                }
            }
            return;
        }
        if ow + 2 <= ow_int_end {
            let iw_b = (ow * stride - 1) as usize;
            let in_b = input.add((ih_first * w + iw_b) * 16);
            fast_3x3_2x4(in_b, bg, bp, op.add(row_off + ow * 16), out_plane, ic_blks, in_plane, row_f32, stride, kh0, kh1);
            ow += 2;
        }
        let ep_start = if fused_silu { ow_after_6 } else { ow_int_start };
        let done = ow - ep_start;
        if done > 0 && (apply_silu || !rp.is_null()) {
            for r in 0..4 {
                epilogue_span(op.add(r * out_plane + row_off + ep_start * 16), rp_at(r * out_plane + row_off + ep_start * 16), done, apply_silu);
            }
        }
        while ow < ow_total {
            let iw_b = (ow * stride) as isize - 1;
            generic_3x3_px(input, bg, bp, op.add(row_off + ow * 16), rp_at(row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, iw_b, 4, apply_silu);
            ow += 1;
        }
    } else {
        for ow in 0..ow_total {
            let iw_b = (ow * stride) as isize - 1;
            generic_3x3_px(input, bg, bp, op.add(row_off + ow * 16), rp_at(row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, iw_b, 4, apply_silu);
        }
    }
}

#[inline]
unsafe fn run_3x3_row_q4(
    input: *const f32,
    bg: *const f32,
    bp: *const f32,
    op: *mut f32,
    rp: *const f32,
    ic_blks: usize,
    h: usize,
    w: usize,
    stride: usize,
    oh: usize,
    ow_total: usize,
    ow_int_start: usize,
    ow_int_end: usize,
    in_plane: usize,
    in_plane_bytes: usize,
    row_f32: usize,
    row_bytes: usize,
    out_plane: usize,
    out_plane_bytes: usize,
    apply_silu: bool,
) {
    run_3x3_row_q4_ext(
        input, bg, bp, op, rp, ic_blks, h, w, stride, oh, ow_total, ow_int_start, ow_int_end,
        in_plane, in_plane_bytes, row_f32, row_bytes, out_plane, out_plane_bytes,
        (oh * stride) as isize - 1, apply_silu,
    );
}

/// Direct `nChw16c` **3x3** Conv tile driver (ZERO `pack_a`, ZERO `im2col`, ZERO `c_panel`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn direct_conv3x3_tile(
    input: *const f32,
    b_packed: *const f32,
    bias: *const f32,
    output: *mut f32,
    residual: *const f32,
    ic_blks: usize,
    oc_blks: usize,
    h: usize,
    w: usize,
    stride: usize,
    oc_grp_start: usize,
    oc_grp_end: usize,
    oh_start: usize,
    oh_end: usize,
    apply_silu: bool,
) {
    let oh_total = if stride == 1 { h } else { (h + 1) / 2 };
    let ow_total = if stride == 1 { w } else { (w + 1) / 2 };
    let in_plane = h * w * 16;
    let in_plane_bytes = in_plane * 4;
    let row_bytes = w * 16 * 4;
    let out_plane = oh_total * ow_total * 16;
    let out_plane_bytes = out_plane * 4;
    let k_total = ic_blks * 9 * 16;
    let ow_int_start = 1usize;
    let ow_int_end = if stride == 1 {
        ow_total.saturating_sub(1)
    } else if w >= 2 {
        ((w - 2) / 2 + 1).min(ow_total)
    } else {
        0
    };

    let n_q4 = oc_blks / 4;
    let grp_end_4 = oc_grp_end.min(n_q4);
    let rp_at = |p: *const f32, off: usize| if p.is_null() { core::ptr::null() } else { p.add(off) };

    // Smart cache-blocking heuristic for Skylake-SP (L2 = 1 MiB/core):
    // - If total weights fit inside ~900 KB L2 (e.g. L1, L3, L17), keep `oh` OUTER -> `g` INNER (reuses input rows in L2!).
    // - If total weights > 900 KB (e.g. L5=2.4MB, L7=4.7MB, L20=2.4MB), put `g` OUTER -> `oh` INNER
    //   so each 590 KB weight panel is streamed ONCE instead of 20-40x!
    let row_f32 = w * 16;
    let total_w_bytes = (grp_end_4.saturating_sub(oc_grp_start)) * k_total * 64 * 4;
    if total_w_bytes > 900_000 {
        for g in oc_grp_start..grp_end_4 {
            let ocb = g * 4;
            let bg = b_packed.add(ocb * k_total * 16);
            let bp = bias.add(ocb * 16);
            let op = output.add(ocb * out_plane);
            let rp = if residual.is_null() { core::ptr::null() } else { residual.add(ocb * out_plane) };
            for oh in oh_start..oh_end {
                run_3x3_row_q4(
                    input, bg, bp, op, rp, ic_blks, h, w, stride, oh, ow_total,
                    ow_int_start, ow_int_end, in_plane, in_plane_bytes, row_f32, row_bytes,
                    out_plane, out_plane_bytes, apply_silu,
                );
            }
        }
    } else {
        for oh in oh_start..oh_end {
            for g in oc_grp_start..grp_end_4 {
                let ocb = g * 4;
                let bg = b_packed.add(ocb * k_total * 16);
                let bp = bias.add(ocb * 16);
                let op = output.add(ocb * out_plane);
                let rp = if residual.is_null() { core::ptr::null() } else { residual.add(ocb * out_plane) };
                run_3x3_row_q4(
                    input, bg, bp, op, rp, ic_blks, h, w, stride, oh, ow_total,
                    ow_int_start, ow_int_end, in_plane, in_plane_bytes, row_f32, row_bytes,
                    out_plane, out_plane_bytes, apply_silu,
                );
            }
        }
    }

    let tail_start = n_q4 * 4;
    if oc_grp_end > n_q4 && tail_start < oc_blks {
        let rem = oc_blks - tail_start;
        let bg = b_packed.add(tail_start * k_total * 16);
        let bp = bias.add(tail_start * 16);
        let op = output.add(tail_start * out_plane);
        let rp = if residual.is_null() { core::ptr::null() } else { residual.add(tail_start * out_plane) };

        if rem >= 2 {
            for oh in oh_start..oh_end {
                let ih_b = (oh * stride) as isize - 1;
                let row_ok = ih_b >= 0 && ih_b + 2 < h as isize;
                let row_off = oh * ow_total * 16;
                if row_ok && ow_int_end >= ow_int_start + 12 {
                    for ow in 0..ow_int_start {
                        let iw_b = (ow * stride) as isize - 1;
                        generic_3x3_px(input, bg, bp, op.add(row_off + ow * 16), rp_at(rp, row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, iw_b, 2, apply_silu);
                    }
                    let mut ow = ow_int_start;
                    if stride == 1 {
                        while ow + 12 <= ow_int_end {
                            let in_b = input.add(((ih_b as usize) * w + (ow - 1)) * 16);
                            direct_3x3_s1_12x2(in_b, bg, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                            ow += 12;
                        }
                    } else {
                        while ow + 12 <= ow_int_end {
                            let in_b = input.add(((ih_b as usize) * w + (ow * 2 - 1)) * 16);
                            direct_3x3_s2_12x2(in_b, bg, bp, op.add(row_off + ow * 16), out_plane_bytes, ic_blks, in_plane_bytes, row_bytes);
                            ow += 12;
                        }
                    }
                    let done = ow - ow_int_start;
                    if done > 0 {
                        for r in 0..2 {
                            epilogue_span(op.add(r * out_plane + row_off + ow_int_start * 16), rp_at(rp, r * out_plane + row_off + ow_int_start * 16), done, apply_silu);
                        }
                    }
                    while ow < ow_total {
                        let iw_b = (ow * stride) as isize - 1;
                        generic_3x3_px(input, bg, bp, op.add(row_off + ow * 16), rp_at(rp, row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, iw_b, 2, apply_silu);
                        ow += 1;
                    }
                } else {
                    for ow in 0..ow_total {
                        let iw_b = (ow * stride) as isize - 1;
                        generic_3x3_px(input, bg, bp, op.add(row_off + ow * 16), rp_at(rp, row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, iw_b, 2, apply_silu);
                    }
                }
            }
        }
        if rem == 1 || rem == 3 {
            let off = if rem == 3 { 2 } else { 0 };
            let wb = bg.add(off * k_total * 16);
            let b0 = _mm512_load_ps(bp.add(off * 16));
            let op0 = op.add(off * out_plane);
            let rp0 = if rp.is_null() { core::ptr::null() } else { rp.add(off * out_plane) };
            for oh in oh_start..oh_end {
                let ih_b = (oh * stride) as isize - 1;
                let row_ok = ih_b >= 0 && ih_b + 2 < h as isize;
                let row_off = oh * ow_total * 16;
                if stride == 1 && row_ok && ow_int_end >= ow_int_start + 8 {
                    for ow in 0..ow_int_start {
                        generic_3x3_px(input, wb, bp.add(off * 16), op0.add(row_off + ow * 16), rp_at(rp0, row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, ow as isize - 1, 1, apply_silu);
                    }
                    let mut ow = ow_int_start;
                    while ow + 8 <= ow_int_end {
                        let in_b = input.add(((ih_b as usize) * w + (ow - 1)) * 16);
                        direct_3x3_s1_8x1(in_b, wb, b0, op0.add(row_off + ow * 16), rp_at(rp0, row_off + ow * 16), ic_blks, in_plane, w * 16, apply_silu);
                        ow += 8;
                    }
                    while ow < ow_total {
                        generic_3x3_px(input, wb, bp.add(off * 16), op0.add(row_off + ow * 16), rp_at(rp0, row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, ow as isize - 1, 1, apply_silu);
                        ow += 1;
                    }
                } else {
                    for ow in 0..ow_total {
                        let iw_b = (ow * stride) as isize - 1;
                        generic_3x3_px(input, wb, bp.add(off * 16), op0.add(row_off + ow * 16), rp_at(rp0, row_off + ow * 16), out_plane, in_plane, ic_blks, h, w, ih_b, iw_b, 1, apply_silu);
                    }
                }
            }
        }
    }
}

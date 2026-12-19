//! Direct `nChw16c` 1x1 AVX-512F microkernels and cache-blocked tile drivers.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::super::math::{silu_4x_512, SILU_CONSTS};
#[cfg(target_arch = "x86_64")]
use super::macros::{epilogue_span, Direct3x3Args, ZERO_BIAS};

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
    unsafe {
    core::arch::asm!(
        bias_init_6x4!("{bias}"),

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
    unsafe {
    let sc = &SILU_CONSTS as *const _ as *const f32;
    core::arch::asm!(
        bias_init_6x4!("{bias}"),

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
    unsafe {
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
}

pub unsafe fn direct_1x1_12x1(
    inp: *const f32,
    b_packed: *const f32, // [ic_blks * 16, 16]
    bias: *const f32,     // [16]
    out0: *mut f32,
    ic_blks: usize,
    in_plane_bytes: usize,
) {
    unsafe {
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
}

/// `1x1 6x4` Conv with epilogue **in-register `Up2(tmp)` residual add + fused `SiLU`**!
/// Computes `out[ox..ox+6] = SiLU(B[ox..ox+6] @ W_b + bias + repeat2(up_res[ix..ix+3]))`
/// reading each `up_res` pixel only ONCE per `oc_blk` from the 5–10 KiB L1d row buffer!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline(never)]
pub unsafe fn direct_1x1_6x4_up2_res_silu(
    inp: *const f32,
    b_packed: *const f32,
    bias: *const f32,
    up_res: *const f32,
    up_res_plane_bytes: usize,
    out0: *mut f32,
    out_plane_bytes: usize,
    ic_blks: usize,
    in_plane_bytes: usize,
) {
    unsafe {
    let sc = &SILU_CONSTS as *const _ as *const f32;
    let args = Direct3x3Args {
        bias,
        out0,
        out_plane_bytes,
        in_plane_bytes: up_res as usize,
        row_bytes: up_res_plane_bytes,
    };
    core::arch::asm!(
        "mov {ip}, [{args} + 0]",
        bias_init_6x4!("{ip}"),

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

        // Add low-res Up2 partial sum (3 loads -> 6 adds per OC plane, all L1d hits!)
        "mov {inp}, [{args} + 24]", // up_res
        "mov {u}, [{args} + 32]",   // up_res_plane_bytes
        "vmovaps zmm24, [{inp} + 0]", "vmovaps zmm25, [{inp} + 64]", "vmovaps zmm26, [{inp} + 128]",
        "vaddps zmm0,  zmm0,  zmm24", "vaddps zmm4,  zmm4,  zmm24",
        "vaddps zmm8,  zmm8,  zmm25", "vaddps zmm12, zmm12, zmm25",
        "vaddps zmm16, zmm16, zmm26", "vaddps zmm20, zmm20, zmm26",
        "add {inp}, {u}",
        "vmovaps zmm24, [{inp} + 0]", "vmovaps zmm25, [{inp} + 64]", "vmovaps zmm26, [{inp} + 128]",
        "vaddps zmm1,  zmm1,  zmm24", "vaddps zmm5,  zmm5,  zmm24",
        "vaddps zmm9,  zmm9,  zmm25", "vaddps zmm13, zmm13, zmm25",
        "vaddps zmm17, zmm17, zmm26", "vaddps zmm21, zmm21, zmm26",
        "add {inp}, {u}",
        "vmovaps zmm24, [{inp} + 0]", "vmovaps zmm25, [{inp} + 64]", "vmovaps zmm26, [{inp} + 128]",
        "vaddps zmm2,  zmm2,  zmm24", "vaddps zmm6,  zmm6,  zmm24",
        "vaddps zmm10, zmm10, zmm25", "vaddps zmm14, zmm14, zmm25",
        "vaddps zmm18, zmm18, zmm26", "vaddps zmm22, zmm22, zmm26",
        "add {inp}, {u}",
        "vmovaps zmm24, [{inp} + 0]", "vmovaps zmm25, [{inp} + 64]", "vmovaps zmm26, [{inp} + 128]",
        "vaddps zmm3,  zmm3,  zmm24", "vaddps zmm7,  zmm7,  zmm24",
        "vaddps zmm11, zmm11, zmm25", "vaddps zmm15, zmm15, zmm25",
        "vaddps zmm19, zmm19, zmm26", "vaddps zmm23, zmm23, zmm26",

        "mov {inp}, [{args} + 8]",  // out0
        "mov {u}, [{args} + 16]",   // out_plane_bytes
        silu_store_6x4!(inp, u),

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
    }
}

std::thread_local! {
    // 4 * 20 * 40 * 16 f32 = 200 KiB per thread (stays hot inside 1 MiB L2 even under 8x HT!)
    static TL_UP2_TMP: core::cell::RefCell<super::super::AlignedF32> =
        core::cell::RefCell::new(super::super::AlignedF32::zeros(4 * 20 * 40 * 16));
}

/// Algebraically factored **`Up2(A @ W_a) + B @ W_b + bias -> SiLU`** tile driver (`oc_blks % 4 == 0`, `w_up % 2 == 0`).
///
/// Computes `A @ W_a` at **low resolution (`h_up × w_up`)** into a 100–400 KiB L2-resident per-group buffer
/// (`g`-outer so `W_a` and `W_b` each stream **ONCE** instead of 20–40x!),
/// cutting `up`-branch FLOPs by **4.0x** (saves **629.1 MFLOPs/frame = 3.66%** across `L13.cv1` & `L16.cv1`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn direct_conv1x1_up2_split_tile(
    up_a: *const f32,
    ic_a: usize,
    h_up: usize,
    w_up: usize,
    skip_b: *const f32,
    ic_b: usize,
    w_a_packed: *const f32,
    w_b_packed: *const f32,
    bias: *const f32,
    output: *mut f32,
    oc_blks: usize,
    oc_grp_start: usize,
    oc_grp_end: usize,
    iy_start: usize,
    iy_end: usize,
) {
    unsafe {
    debug_assert!(w_up.is_multiple_of(2) && oc_blks.is_multiple_of(4));
    let total_iy = iy_end - iy_start;
    let skip_bytes = ic_b * h_up * 2 * w_up * 2 * 16 * 4;
    let iy_step = if skip_bytes > 2_000_000 { 4 } else { total_iy.min(20).max(1) };
    debug_assert!(iy_step * w_up <= 20 * 40);
    let ow = w_up * 2;
    let oh = h_up * 2;
    let up_plane = h_up * w_up * 16;
    let up_plane_bytes = up_plane * 4;
    let out_plane = oh * ow * 16;
    let out_plane_bytes = out_plane * 4;
    let ka = ic_a * 16;
    let kb = ic_b * 16;
    let grp_end_4 = oc_grp_end.min(oc_blks / 4);
    let zb = ZERO_BIAS.0.as_ptr();

    TL_UP2_TMP.with(|cell| {
        let mut guard = cell.borrow_mut();
        let tmp_ptr = guard.as_mut_slice().as_mut_ptr();

        let mut blk_s = iy_start;
        while blk_s < iy_end {
            let blk_e = (blk_s + iy_step).min(iy_end);
            let n_iy = blk_e - blk_s;
            let tmp_plane = n_iy * w_up * 16;
            let tmp_plane_bytes = tmp_plane * 4;

            for g in oc_grp_start..grp_end_4 {
                let ocb = g * 4;
                let wa_g = w_a_packed.add(ocb * ka * 16);
                let wb_g = w_b_packed.add(ocb * kb * 16);
                let bp = bias.add(ocb * 16);
                let op = output.add(ocb * out_plane);

                // Step 1: low-res `tmp[0..4, 0..n_iy*w_up, 0..16] = A[blk_s..blk_e] @ W_a`
                let sp_up_s = blk_s * w_up;
                let n_up = n_iy * w_up;
                let mut u = 0usize;
                while u + 6 <= n_up {
                    direct_1x1_6x4(
                        up_a.add((sp_up_s + u) * 16), wa_g, zb,
                        tmp_ptr.add(u * 16), tmp_plane_bytes, ic_a, up_plane_bytes,
                    );
                    u += 6;
                }
                while u < n_up {
                    let z = _mm512_setzero_ps();
                    let mut a0 = z; let mut a1 = z; let mut a2 = z; let mut a3 = z;
                    let mut b0 = z; let mut b1 = z; let mut b2 = z; let mut b3 = z;
                    let mut c0 = z; let mut c1 = z; let mut c2 = z; let mut c3 = z;
                    let mut d0 = z; let mut d1 = z; let mut d2 = z; let mut d3 = z;
                    for icb in 0..ic_a {
                        let ip = up_a.add(icb * up_plane + (sp_up_s + u) * 16);
                        let wbg = wa_g.add(icb * 16 * 64);
                        let mut c = 0;
                        while c < 16 {
                            let x0 = _mm512_set1_ps(*ip.add(c));
                            a0 = _mm512_fmadd_ps(x0, _mm512_load_ps(wbg.add(c * 64 + 0)), a0);
                            a1 = _mm512_fmadd_ps(x0, _mm512_load_ps(wbg.add(c * 64 + 16)), a1);
                            a2 = _mm512_fmadd_ps(x0, _mm512_load_ps(wbg.add(c * 64 + 32)), a2);
                            a3 = _mm512_fmadd_ps(x0, _mm512_load_ps(wbg.add(c * 64 + 48)), a3);
                            let x1 = _mm512_set1_ps(*ip.add(c + 1));
                            b0 = _mm512_fmadd_ps(x1, _mm512_load_ps(wbg.add((c + 1) * 64 + 0)), b0);
                            b1 = _mm512_fmadd_ps(x1, _mm512_load_ps(wbg.add((c + 1) * 64 + 16)), b1);
                            b2 = _mm512_fmadd_ps(x1, _mm512_load_ps(wbg.add((c + 1) * 64 + 32)), b2);
                            b3 = _mm512_fmadd_ps(x1, _mm512_load_ps(wbg.add((c + 1) * 64 + 48)), b3);
                            let x2 = _mm512_set1_ps(*ip.add(c + 2));
                            c0 = _mm512_fmadd_ps(x2, _mm512_load_ps(wbg.add((c + 2) * 64 + 0)), c0);
                            c1 = _mm512_fmadd_ps(x2, _mm512_load_ps(wbg.add((c + 2) * 64 + 16)), c1);
                            c2 = _mm512_fmadd_ps(x2, _mm512_load_ps(wbg.add((c + 2) * 64 + 32)), c2);
                            c3 = _mm512_fmadd_ps(x2, _mm512_load_ps(wbg.add((c + 2) * 64 + 48)), c3);
                            let x3 = _mm512_set1_ps(*ip.add(c + 3));
                            d0 = _mm512_fmadd_ps(x3, _mm512_load_ps(wbg.add((c + 3) * 64 + 0)), d0);
                            d1 = _mm512_fmadd_ps(x3, _mm512_load_ps(wbg.add((c + 3) * 64 + 16)), d1);
                            d2 = _mm512_fmadd_ps(x3, _mm512_load_ps(wbg.add((c + 3) * 64 + 32)), d2);
                            d3 = _mm512_fmadd_ps(x3, _mm512_load_ps(wbg.add((c + 3) * 64 + 48)), d3);
                            c += 4;
                        }
                    }
                    _mm512_store_ps(tmp_ptr.add(0 * tmp_plane + u * 16), _mm512_add_ps(_mm512_add_ps(a0, b0), _mm512_add_ps(c0, d0)));
                    _mm512_store_ps(tmp_ptr.add(1 * tmp_plane + u * 16), _mm512_add_ps(_mm512_add_ps(a1, b1), _mm512_add_ps(c1, d1)));
                    _mm512_store_ps(tmp_ptr.add(2 * tmp_plane + u * 16), _mm512_add_ps(_mm512_add_ps(a2, b2), _mm512_add_ps(c2, d2)));
                    _mm512_store_ps(tmp_ptr.add(3 * tmp_plane + u * 16), _mm512_add_ps(_mm512_add_ps(a3, b3), _mm512_add_ps(c3, d3)));
                    u += 1;
                }

                // Step 2: `out = SiLU(B @ W_b + bias + repeat2(tmp))` across `[blk_s..blk_e]`
                for liy in 0..n_iy {
                    let iy = blk_s + liy;
                    let tmp_row_off = liy * w_up * 16;
                    for dy in 0..2 {
                        let oy = iy * 2 + dy;
                        let sk_row_off = oy * ow * 16;
                        let mut ox = 0usize;
                        while ox + 6 <= ow {
                            let ix = ox / 2;
                            direct_1x1_6x4_up2_res_silu(
                                skip_b.add(sk_row_off + ox * 16), wb_g, bp,
                                tmp_ptr.add(tmp_row_off + ix * 16), tmp_plane_bytes,
                                op.add(sk_row_off + ox * 16), out_plane_bytes, ic_b, out_plane_bytes,
                            );
                            ox += 6;
                        }
                        while ox + 2 <= ow {
                            let ix = ox / 2;
                            let u0 = _mm512_load_ps(tmp_ptr.add(0 * tmp_plane + tmp_row_off + ix * 16));
                            let u1 = _mm512_load_ps(tmp_ptr.add(1 * tmp_plane + tmp_row_off + ix * 16));
                            let u2 = _mm512_load_ps(tmp_ptr.add(2 * tmp_plane + tmp_row_off + ix * 16));
                            let u3 = _mm512_load_ps(tmp_ptr.add(3 * tmp_plane + tmp_row_off + ix * 16));
                            let mut a00 = _mm512_add_ps(_mm512_load_ps(bp), u0);
                            let mut a01 = _mm512_add_ps(_mm512_load_ps(bp.add(16)), u1);
                            let mut a02 = _mm512_add_ps(_mm512_load_ps(bp.add(32)), u2);
                            let mut a03 = _mm512_add_ps(_mm512_load_ps(bp.add(48)), u3);
                            let mut a10 = a00; let mut a11 = a01; let mut a12 = a02; let mut a13 = a03;
                            for icb in 0..ic_b {
                                let ip = skip_b.add(icb * out_plane + sk_row_off + ox * 16);
                                let wbg = wb_g.add(icb * 16 * 64);
                                for c in 0..16 {
                                    let x0 = _mm512_set1_ps(*ip.add(c));
                                    let x1 = _mm512_set1_ps(*ip.add(16 + c));
                                    let w0 = _mm512_load_ps(wbg.add(c * 64 + 0));
                                    let w1 = _mm512_load_ps(wbg.add(c * 64 + 16));
                                    let w2 = _mm512_load_ps(wbg.add(c * 64 + 32));
                                    let w3 = _mm512_load_ps(wbg.add(c * 64 + 48));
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
            blk_s = blk_e;
        }
    });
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
    unsafe {
    let sc = &SILU_CONSTS as *const _ as *const f32;
    core::arch::asm!(
        bias_init_6x4!("{bias}"),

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
        b = inout(reg) b_packed => _,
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
    unsafe {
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
}

/// Direct `nChw16c` **1x1 6x4** microkernel with fused **in-register residual add** (+ optional `SiLU`).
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
    unsafe {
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
    unsafe {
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
}


//! Direct `nChw16c` 3x3 (stride 1/2, pad 1) AVX-512F microkernels and cache-blocked tile driver.

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::super::math::{silu_4x_512, silu_ps_512, SILU_CONSTS};
#[cfg(target_arch = "x86_64")]
use super::macros::{epilogue_span, Direct3x3Args};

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
            unsafe { core::arch::asm!(
                "mov {rp}, [{args} + 0]",
                bias_init_6x4!("{rp}"),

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
            ); }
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
            unsafe { core::arch::asm!(
                "mov {rp}, [{args} + 0]",
                bias_init_6x4!("{rp}"),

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
            ); }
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
            unsafe { core::arch::asm!(
                "mov {rp}, [{args} + 0]",
                bias_init_6x4!("{rp}"),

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
            ); }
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
            unsafe { core::arch::asm!(
                "mov {rp}, [{args} + 0]",
                bias_init_6x4!("{rp}"),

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
            ); }
        }
    };
}

define_direct_3x3_6x4_kh2!(direct_3x3_s1_6x4_kh2, "64");
define_direct_3x3_6x4_kh2!(direct_3x3_s2_6x4_kh2, "128");

/// Fast `direct_1x1_12x1` ASM microkernel for `oc_blks % 4 == 1 or 3` (crushes L2.m0.cv1 32->16!).
#[cfg(target_arch = "x86_64")]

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
            unsafe { core::arch::asm!(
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
            ); }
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
    unsafe {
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
    unsafe {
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
    unsafe {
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
    unsafe {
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
    unsafe {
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
}

/// Dispatch one row of `nr=4` 3x3 conv using 95%-peak `6x4`/`6x4_kh2` + fast `4x4`/`3x4`/`2x4`/`1x4` tails!
/// Supports arbitrary `ih_b` (used by fused L0+L1 strip buffer!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
pub unsafe fn run_3x3_row_q4_ext(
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
    unsafe {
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
    unsafe {
    run_3x3_row_q4_ext(
        input, bg, bp, op, rp, ic_blks, h, w, stride, oh, ow_total, ow_int_start, ow_int_end,
        in_plane, in_plane_bytes, row_f32, row_bytes, out_plane, out_plane_bytes,
        (oh * stride) as isize - 1, apply_silu,
    );
    }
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
    unsafe {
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
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::math::{silu_4x_512, silu_ps_512};

/// Compute a single row `oh` of Layer 0 stem (`3 -> 32, k=3 s=2 p=1 SiLU`) into `out_row0`/`out_row1` (each `[OW, 16]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn stem_single_row(
    input: *const f32,
    wp0: *const f32,
    wp1: *const f32,
    b0: __m512,
    b1: __m512,
    out_row0: *mut f32,
    out_row1: *mut f32,
    h: usize,
    w: usize,
    hw: usize,
    ow_total: usize,
    ow_int_end: usize,
    oh: usize,
) {
    unsafe {
    let ih_base = (oh as isize) * 2 - 1;
    let row_ok = ih_base >= 0 && (ih_base + 2) < (h as isize);

    if row_ok && ow_int_end >= 5 {
        stem_border_px(input, wp0, wp1, b0, b1, out_row0, out_row1, h, w, hw, ih_base, -1);

        let ih0 = ih_base as usize;
        let mut ow = 1usize;
        while ow + 8 <= ow_int_end {
            let iw0 = ow * 2 - 1;
            let mut a00 = b0; let mut a01 = b1;
            let mut a10 = b0; let mut a11 = b1;
            let mut a20 = b0; let mut a21 = b1;
            let mut a30 = b0; let mut a31 = b1;
            let mut a40 = b0; let mut a41 = b1;
            let mut a50 = b0; let mut a51 = b1;
            let mut a60 = b0; let mut a61 = b1;
            let mut a70 = b0; let mut a71 = b1;

            for ic in 0..3 {
                let in_c = input.add(ic * hw);
                let w0_c = wp0.add(ic * 9 * 16);
                let w1_c = wp1.add(ic * 9 * 16);
                for kh in 0..3 {
                    let rptr = in_c.add((ih0 + kh) * w + iw0);
                    let kw_off = kh * 3 * 16;
                    for kw in 0..3 {
                        let vw0 = _mm512_load_ps(w0_c.add(kw_off + kw * 16));
                        let vw1 = _mm512_load_ps(w1_c.add(kw_off + kw * 16));
                        let x0 = _mm512_set1_ps(*rptr.add(kw + 0));
                        let x1 = _mm512_set1_ps(*rptr.add(kw + 2));
                        let x2 = _mm512_set1_ps(*rptr.add(kw + 4));
                        let x3 = _mm512_set1_ps(*rptr.add(kw + 6));
                        a00 = _mm512_fmadd_ps(x0, vw0, a00); a01 = _mm512_fmadd_ps(x0, vw1, a01);
                        a10 = _mm512_fmadd_ps(x1, vw0, a10); a11 = _mm512_fmadd_ps(x1, vw1, a11);
                        a20 = _mm512_fmadd_ps(x2, vw0, a20); a21 = _mm512_fmadd_ps(x2, vw1, a21);
                        a30 = _mm512_fmadd_ps(x3, vw0, a30); a31 = _mm512_fmadd_ps(x3, vw1, a31);
                        let x4 = _mm512_set1_ps(*rptr.add(kw + 8));
                        let x5 = _mm512_set1_ps(*rptr.add(kw + 10));
                        let x6 = _mm512_set1_ps(*rptr.add(kw + 12));
                        let x7 = _mm512_set1_ps(*rptr.add(kw + 14));
                        a40 = _mm512_fmadd_ps(x4, vw0, a40); a41 = _mm512_fmadd_ps(x4, vw1, a41);
                        a50 = _mm512_fmadd_ps(x5, vw0, a50); a51 = _mm512_fmadd_ps(x5, vw1, a51);
                        a60 = _mm512_fmadd_ps(x6, vw0, a60); a61 = _mm512_fmadd_ps(x6, vw1, a61);
                        a70 = _mm512_fmadd_ps(x7, vw0, a70); a71 = _mm512_fmadd_ps(x7, vw1, a71);
                    }
                }
            }
            let s0 = silu_4x_512(a00, a10, a20, a30);
            let s1 = silu_4x_512(a01, a11, a21, a31);
            let s2 = silu_4x_512(a40, a50, a60, a70);
            let s3 = silu_4x_512(a41, a51, a61, a71);
            _mm512_store_ps(out_row0.add((ow + 0) * 16), s0[0]);
            _mm512_store_ps(out_row0.add((ow + 1) * 16), s0[1]);
            _mm512_store_ps(out_row0.add((ow + 2) * 16), s0[2]);
            _mm512_store_ps(out_row0.add((ow + 3) * 16), s0[3]);
            _mm512_store_ps(out_row1.add((ow + 0) * 16), s1[0]);
            _mm512_store_ps(out_row1.add((ow + 1) * 16), s1[1]);
            _mm512_store_ps(out_row1.add((ow + 2) * 16), s1[2]);
            _mm512_store_ps(out_row1.add((ow + 3) * 16), s1[3]);
            _mm512_store_ps(out_row0.add((ow + 4) * 16), s2[0]);
            _mm512_store_ps(out_row0.add((ow + 5) * 16), s2[1]);
            _mm512_store_ps(out_row0.add((ow + 6) * 16), s2[2]);
            _mm512_store_ps(out_row0.add((ow + 7) * 16), s2[3]);
            _mm512_store_ps(out_row1.add((ow + 4) * 16), s3[0]);
            _mm512_store_ps(out_row1.add((ow + 5) * 16), s3[1]);
            _mm512_store_ps(out_row1.add((ow + 6) * 16), s3[2]);
            _mm512_store_ps(out_row1.add((ow + 7) * 16), s3[3]);
            ow += 8;
        }
        while ow + 4 <= ow_int_end {
            let iw0 = ow * 2 - 1;
            let mut a00 = b0; let mut a01 = b1;
            let mut a10 = b0; let mut a11 = b1;
            let mut a20 = b0; let mut a21 = b1;
            let mut a30 = b0; let mut a31 = b1;
            for ic in 0..3 {
                let in_c = input.add(ic * hw);
                let w0_c = wp0.add(ic * 9 * 16);
                let w1_c = wp1.add(ic * 9 * 16);
                for kh in 0..3 {
                    let rptr = in_c.add((ih0 + kh) * w + iw0);
                    let kw_off = kh * 3 * 16;
                    for kw in 0..3 {
                        let vw0 = _mm512_load_ps(w0_c.add(kw_off + kw * 16));
                        let vw1 = _mm512_load_ps(w1_c.add(kw_off + kw * 16));
                        let x0 = _mm512_set1_ps(*rptr.add(kw + 0));
                        let x1 = _mm512_set1_ps(*rptr.add(kw + 2));
                        let x2 = _mm512_set1_ps(*rptr.add(kw + 4));
                        let x3 = _mm512_set1_ps(*rptr.add(kw + 6));
                        a00 = _mm512_fmadd_ps(x0, vw0, a00); a01 = _mm512_fmadd_ps(x0, vw1, a01);
                        a10 = _mm512_fmadd_ps(x1, vw0, a10); a11 = _mm512_fmadd_ps(x1, vw1, a11);
                        a20 = _mm512_fmadd_ps(x2, vw0, a20); a21 = _mm512_fmadd_ps(x2, vw1, a21);
                        a30 = _mm512_fmadd_ps(x3, vw0, a30); a31 = _mm512_fmadd_ps(x3, vw1, a31);
                    }
                }
            }
            let s0 = silu_4x_512(a00, a10, a20, a30);
            let s1 = silu_4x_512(a01, a11, a21, a31);
            _mm512_store_ps(out_row0.add((ow + 0) * 16), s0[0]);
            _mm512_store_ps(out_row0.add((ow + 1) * 16), s0[1]);
            _mm512_store_ps(out_row0.add((ow + 2) * 16), s0[2]);
            _mm512_store_ps(out_row0.add((ow + 3) * 16), s0[3]);
            _mm512_store_ps(out_row1.add((ow + 0) * 16), s1[0]);
            _mm512_store_ps(out_row1.add((ow + 1) * 16), s1[1]);
            _mm512_store_ps(out_row1.add((ow + 2) * 16), s1[2]);
            _mm512_store_ps(out_row1.add((ow + 3) * 16), s1[3]);
            ow += 4;
        }
        while ow < ow_total {
            stem_border_px(input, wp0, wp1, b0, b1, out_row0.add(ow * 16), out_row1.add(ow * 16), h, w, hw, ih_base, (ow as isize) * 2 - 1);
            ow += 1;
        }
    } else {
        for ow in 0..ow_total {
            stem_border_px(input, wp0, wp1, b0, b1, out_row0.add(ow * 16), out_row1.add(ow * 16), h, w, hw, ih_base, (ow as isize) * 2 - 1);
        }
    }
    }
}

/// Fused L0 Stem (3->32, 640->320, s2, SiLU) + L1 Conv (32->64, 320->160, s2, SiLU)!
/// Eliminates the entire 13.1 MB `ws.l0` DRAM buffer (52.4 MB across 4 streams!) using a
/// per-thread 350 KB L2-resident strip buffer (`CHUNK_OH = 4` L1 rows -> 9 L0 rows).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn fused_stem_l1_range(
    input: *const f32,
    stem_w: *const f32,
    stem_b: *const f32,
    l1_w: *const f32,
    l1_b: *const f32,
    output: *mut f32,     // [4, 160, 160, 16]
    l0_buf: *mut f32,     // [2, 9, 320, 16] (368 KB -> stays 100% in Skylake-SP 1 MiB L2!)
    h: usize,             // 640
    w: usize,             // 640
    l1_oh_start: usize,
    l1_oh_end: usize,
) {
    unsafe {
    let l0_h = (h + 1) / 2; // 320
    let l0_w = (w + 1) / 2; // 320
    let l1_oh = (l0_h + 1) / 2; // 160
    let l1_ow = (l0_w + 1) / 2; // 160
    let hw = h * w;
    let stem_ow_int_end = if w >= 2 { ((w - 2) / 2 + 1).min(l0_w) } else { 0 };
    let b0 = _mm512_load_ps(stem_b);
    let b1 = _mm512_load_ps(stem_b.add(16));
    let wp0 = stem_w;
    let wp1 = stem_w.add(3 * 9 * 16);

    const CHUNK_L1_ROWS: usize = 4; // 4 L1 rows -> at most 9 L0 rows (368 KB, L2-hot!)
    let buf_rows = CHUNK_L1_ROWS * 2 + 1; // 9
    let buf_row_f32 = l0_w * 16;
    let buf_plane_f32 = buf_rows * buf_row_f32;
    let buf_plane_bytes = buf_plane_f32 * 4;
    let l0_row_bytes = buf_row_f32 * 4;
    let l1_plane = l1_oh * l1_ow * 16;
    let l1_plane_bytes = l1_plane * 4;
    let l1_ow_int_end = if l0_w >= 2 { ((l0_w - 2) / 2 + 1).min(l1_ow) } else { 0 };

    let mut oh_c = l1_oh_start;
    let mut prev_l0_row: isize = -999;

    while oh_c < l1_oh_end {
        let cnt = (l1_oh_end - oh_c).min(CHUNK_L1_ROWS);
        let need_start = (oh_c as isize) * 2 - 1;
        let need_end = ((oh_c + cnt - 1) as isize) * 2 + 1; // inclusive
        let base_row = need_start.max(0) as usize;
        let end_row = (need_end as usize).min(l0_h - 1);
        let n_l0 = end_row - base_row + 1;

        for li in 0..n_l0 {
            let l0_r = base_row + li;
            let dst0 = l0_buf.add(li * buf_row_f32);
            let dst1 = dst0.add(buf_plane_f32);
            if l0_r as isize == prev_l0_row && li == 0 {
                // Reuse last row from previous chunk (already copied to slot 0!)
                continue;
            }
            stem_single_row(input, wp0, wp1, b0, b1, dst0, dst1, h, w, hw, l0_w, stem_ow_int_end, l0_r);
        }

        // Now run L1 (32->64, k=3 s=2 SiLU) directly out of the L2-resident `l0_buf`!
        for k in 0..cnt {
            let oh = oh_c + k;
            let ih_b = (oh as isize) * 2 - 1;
            let local_ih_b = ih_b - base_row as isize;

            super::direct::run_3x3_row_q4_ext(
                l0_buf, l1_w, l1_b, output, core::ptr::null(),
                2, n_l0, l0_w, 2,
                oh, l1_ow, 1, l1_ow_int_end,
                buf_plane_f32, buf_plane_bytes,
                buf_row_f32, l0_row_bytes,
                l1_plane, l1_plane_bytes,
                local_ih_b, true,
            );
        }

        // Preserve the last row of this chunk as slot 0 for the next chunk's overlap!
        let next_need = ((oh_c + cnt) as isize) * 2 - 1;
        if oh_c + cnt < l1_oh_end && next_need == end_row as isize {
            let src0 = l0_buf.add((n_l0 - 1) * buf_row_f32);
            core::ptr::copy_nonoverlapping(src0, l0_buf, buf_row_f32);
            core::ptr::copy_nonoverlapping(src0.add(buf_plane_f32), l0_buf.add(buf_plane_f32), buf_row_f32);
            prev_l0_row = end_row as isize;
        } else {
            prev_l0_row = -999;
        }
        oh_c += cnt;
    }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn stem_border_px(
    input: *const f32,
    wp0: *const f32,
    wp1: *const f32,
    b0: __m512,
    b1: __m512,
    dst0: *mut f32,
    dst1: *mut f32,
    h: usize,
    w: usize,
    hw: usize,
    ih_base: isize,
    iw_base: isize,
) {
    unsafe {
    let mut acc0 = b0;
    let mut acc1 = b1;
    for ic in 0..3 {
        let in_c = input.add(ic * hw);
        let w0_c = wp0.add(ic * 9 * 16);
        let w1_c = wp1.add(ic * 9 * 16);
        for kh in 0..3 {
            let ih = ih_base + kh as isize;
            if ih < 0 || ih >= h as isize { continue; }
            let rptr = in_c.add((ih as usize) * w);
            for kw in 0..3 {
                let iw = iw_base + kw as isize;
                if iw < 0 || iw >= w as isize { continue; }
                let v = _mm512_set1_ps(*rptr.add(iw as usize));
                let off = (kh * 3 + kw) * 16;
                acc0 = _mm512_fmadd_ps(v, _mm512_load_ps(w0_c.add(off)), acc0);
                acc1 = _mm512_fmadd_ps(v, _mm512_load_ps(w1_c.add(off)), acc1);
            }
        }
    }
    _mm512_store_ps(dst0, silu_ps_512(acc0));
    _mm512_store_ps(dst1, silu_ps_512(acc1));
    }
}

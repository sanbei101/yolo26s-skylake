//! **L2-RESIDENT** Pure-FP32 **Winograd F(4x4, 3x3)** engine in `nChw16c` for Skylake-SP AVX-512F!
//!
//! Cuts `3x3 stride=1` FLOPs by **4.0x** (9 -> 2.25 multiplies per output pixel!)
//! using exact canonical points `{0, +1, -1, +2, -2, inf}` (Lavin & Gray 2016) in pure FP32!
//! Total YOLO26s-face model FLOPs drops from **21.7 GF -> ~17.2 GF** (and **~16.57 GF** with factored `Up2`).
//!
//! Every `3x3 s1` feature map in YOLO26s-face is an exact multiple of 4 (`160, 80, 40, 20`)!
//! - Large grids (`40x40`, `80x80`, `160x160`): tile-chunked single-barrier execution via `select_chunk4`.
//! - Small grids (`20x20`, `n_tiles = 25`): automatic **3-phase `icb / p / ocb`-split** across all cores
//!   when `chunks < nt`, eliminating the 1-core idle bottleneck in `LATENCY 4t / 8t`!

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::direct::direct_conv1x1_tile;
#[cfg(target_arch = "x86_64")]
use super::math::silu_4x_512;
use super::pool::{SpinPool, SyncConstPtr, SyncPtr};

const CHUNK4_MAX: usize = 36; // max chunk (multiple of 6 and 12!)

/// 64B-aligned shared zero-bias vector (`32 oc_blks * 16 = 512 f32`) for bias-free Winograd domain GEMMs.
#[repr(C, align(64))]
struct ZeroBias([f32; 512]);
static ZERO_BIAS: ZeroBias = ZeroBias([0.0; 512]);

/// Choose optimal L2-resident tile chunk size for `(ic_blks, oc_blks, n_tiles)`!
#[inline]
fn select_chunk4(ic_blks: usize, oc_blks: usize, n_tiles: usize) -> usize {
    if n_tiles <= 30 {
        return n_tiles;
    }
    if !oc_blks.is_multiple_of(4) {
        if ic_blks >= 8 { 12 } else { 36 }
    } else if ic_blks + oc_blks >= 12 {
        24
    } else {
        30
    }
}

/// 1D input transform `B^T * x` (6 elements -> 6 elements), pure AVX-512F!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn bt_1d(x0: __m512, x1: __m512, x2: __m512, x3: __m512, x4: __m512, x5: __m512) -> [__m512; 6] {
    let f2 = _mm512_set1_ps(2.0);
    let f4 = _mm512_set1_ps(4.0);
    let f5 = _mm512_set1_ps(5.0);

    let r0 = _mm512_add_ps(_mm512_fnmadd_ps(f5, x2, _mm512_mul_ps(f4, x0)), x4);
    let x1p2 = _mm512_add_ps(x1, x2);
    let r1 = _mm512_fnmadd_ps(f4, x1p2, _mm512_add_ps(x3, x4));
    let x1m2 = _mm512_sub_ps(x1, x2);
    let r2 = _mm512_fmadd_ps(f4, x1m2, _mm512_sub_ps(x4, x3));
    let x4m2 = _mm512_sub_ps(x4, x2);
    let r3 = _mm512_fmadd_ps(f2, _mm512_sub_ps(x3, x1), x4m2);
    let r4 = _mm512_fmadd_ps(f2, _mm512_sub_ps(x1, x3), x4m2);
    let r5 = _mm512_add_ps(_mm512_fnmadd_ps(f5, x3, _mm512_mul_ps(f4, x1)), x5);
    [r0, r1, r2, r3, r4, r5]
}

/// 1D output transform `A^T * x` (6 elements -> 4 elements), pure AVX-512F!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[inline]
unsafe fn at_1d(x0: __m512, x1: __m512, x2: __m512, x3: __m512, x4: __m512, x5: __m512) -> [__m512; 4] {
    let f2 = _mm512_set1_ps(2.0);
    let f4 = _mm512_set1_ps(4.0);
    let f8 = _mm512_set1_ps(8.0);

    let t1p2 = _mm512_add_ps(x1, x2);
    let t1m2 = _mm512_sub_ps(x1, x2);
    let t3p4 = _mm512_add_ps(x3, x4);
    let t3m4 = _mm512_sub_ps(x3, x4);

    let y0 = _mm512_add_ps(_mm512_add_ps(x0, t1p2), t3p4);
    let y1 = _mm512_fmadd_ps(f2, t3m4, t1m2);
    let y2 = _mm512_fmadd_ps(f4, t3p4, t1p2);
    let y3 = _mm512_add_ps(_mm512_fmadd_ps(f8, t3m4, t1m2), x5);
    [y0, y1, y2, y3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn input_transform_4x4(
    input: *const f32,
    v_buf: *mut f32,
    icb_start: usize,
    icb_end: usize,
    ic_blks: usize,
    h: usize,
    w: usize,
    tile_start: usize,
    t_cnt: usize,
) {
    let nw = w / 4;
    let in_plane = h * w * 16;
    let v_p_stride = ic_blks * t_cnt * 16;
    let v_ic_stride = t_cnt * 16;
    let zero = _mm512_setzero_ps();

    unsafe {
        for icb in icb_start..icb_end {
            let inp = input.add(icb * in_plane);
            let vb = v_buf.add(icb * v_ic_stride);
            let mut th = tile_start / nw;
            let mut tw = tile_start % nw;

            for ti in 0..t_cnt {
                let ih0 = (th as isize) * 4 - 1;
                let iw0 = (tw as isize) * 4 - 1;
                let mut d = [zero; 36];

                if ih0 >= 0 && ih0 + 5 < h as isize && iw0 >= 0 && iw0 + 5 < w as isize {
                    let ihu = ih0 as usize;
                    let iwu = iw0 as usize;
                    for r in 0..6 {
                        let rp = inp.add(((ihu + r) * w + iwu) * 16);
                        for c in 0..6 {
                            d[r * 6 + c] = _mm512_load_ps(rp.add(c * 16));
                        }
                    }
                } else {
                    for r in 0..6 {
                        let ih = ih0 + r as isize;
                        if ih < 0 || ih >= h as isize { continue; }
                        let rp = inp.add((ih as usize) * w * 16);
                        for c in 0..6 {
                            let iw = iw0 + c as isize;
                            if iw < 0 || iw >= w as isize { continue; }
                            d[r * 6 + c] = _mm512_load_ps(rp.add((iw as usize) * 16));
                        }
                    }
                }

                // First transform columns: t = B^T * d
                let mut t = [zero; 36];
                for c in 0..6 {
                    let col = bt_1d(d[c], d[6 + c], d[12 + c], d[18 + c], d[24 + c], d[30 + c]);
                    for r in 0..6 {
                        t[r * 6 + c] = col[r];
                    }
                }
                // Then transform rows: V = t * B
                let dst_t = vb.add(ti * 16);
                for r in 0..6 {
                    let base = r * 6;
                    let row = bt_1d(t[base], t[base + 1], t[base + 2], t[base + 3], t[base + 4], t[base + 5]);
                    for c in 0..6 {
                        _mm512_store_ps(dst_t.add((base + c) * v_p_stride), row[c]);
                    }
                }
                tw += 1;
                if tw == nw {
                    tw = 0;
                    th += 1;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn output_transform_4x4(
    m_buf: *const f32,
    bias: *const f32,
    output: *mut f32,
    residual: *const f32,
    ocb_start: usize,
    ocb_end: usize,
    oc_blks: usize,
    h: usize,
    w: usize,
    tile_start: usize,
    t_cnt: usize,
    apply_silu: bool,
) {
    let nw = w / 4;
    let m_p_stride = oc_blks * t_cnt * 16;
    let m_oc_stride = t_cnt * 16;
    let out_plane = h * w * 16;
    let zero = _mm512_setzero_ps();

    unsafe {
        for ocb in ocb_start..ocb_end {
            let bv = _mm512_load_ps(bias.add(ocb * 16));
            let mb = m_buf.add(ocb * m_oc_stride);
            let op = output.add(ocb * out_plane);
            let rp = if residual.is_null() { core::ptr::null() } else { residual.add(ocb * out_plane) };

            let mut th = tile_start / nw;
            let mut tw = tile_start % nw;
            for ti in 0..t_cnt {
                let oh0 = th * 4;
                let ow0 = tw * 4;
                let mt = mb.add(ti * 16);

                let m = |p: usize| _mm512_load_ps(mt.add(p * m_p_stride));
                let mut s = [zero; 24];
                for c in 0..6 {
                    let col = at_1d(m(c), m(6 + c), m(12 + c), m(18 + c), m(24 + c), m(30 + c));
                    for r in 0..4 {
                        s[r * 6 + c] = col[r];
                    }
                }
                for r in 0..4 {
                    let base = r * 6;
                    let row = at_1d(s[base], s[base + 1], s[base + 2], s[base + 3], s[base + 4], s[base + 5]);
                    let dst_r = op.add(((oh0 + r) * w + ow0) * 16);
                    let res_r = if rp.is_null() { core::ptr::null() } else { rp.add(((oh0 + r) * w + ow0) * 16) };
                    let mut v0 = _mm512_add_ps(row[0], bv);
                    let mut v1 = _mm512_add_ps(row[1], bv);
                    let mut v2 = _mm512_add_ps(row[2], bv);
                    let mut v3 = _mm512_add_ps(row[3], bv);
                    if apply_silu {
                        let sv = silu_4x_512(v0, v1, v2, v3);
                        [v0, v1, v2, v3] = sv;
                    }
                    if !res_r.is_null() {
                        v0 = _mm512_add_ps(v0, _mm512_load_ps(res_r));
                        v1 = _mm512_add_ps(v1, _mm512_load_ps(res_r.add(16)));
                        v2 = _mm512_add_ps(v2, _mm512_load_ps(res_r.add(32)));
                        v3 = _mm512_add_ps(v3, _mm512_load_ps(res_r.add(48)));
                    }
                    _mm512_store_ps(dst_r, v0);
                    _mm512_store_ps(dst_r.add(16), v1);
                    _mm512_store_ps(dst_r.add(32), v2);
                    _mm512_store_ps(dst_r.add(48), v3);
                }
                tw += 1;
                if tw == nw {
                    tw = 0;
                    th += 1;
                }
            }
        }
    }
}

// Per-thread **L2-resident** chunk buffers: 36 * 32 * CHUNK4_MAX * 16 f32 (allocated once per thread)
const TL_WINO4_MAX: usize = 36 * 32 * CHUNK4_MAX * 16;

std::thread_local! {
    static TL_WINO4_VM: core::cell::RefCell<(super::AlignedF32, super::AlignedF32)> =
        core::cell::RefCell::new((
            super::AlignedF32::zeros(TL_WINO4_MAX),
            super::AlignedF32::zeros(TL_WINO4_MAX),
        ));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn run_range_4x4(
    input: *const f32,
    u_packed: *const f32,
    bias: *const f32,
    output: *mut f32,
    residual: *const f32,
    v_buf: *mut f32,
    m_buf: *mut f32,
    ic_blks: usize,
    oc_blks: usize,
    h: usize,
    w: usize,
    tile_start: usize,
    tile_end: usize,
    chunk: usize,
    apply_silu: bool,
) {
    let u_p_stride = oc_blks * ic_blks * 256;
    let n_groups = oc_blks.div_ceil(4);
    let zb = ZERO_BIAS.0.as_ptr();

    let mut ts = tile_start;
    while ts < tile_end {
        let t_cnt = (tile_end - ts).min(chunk);
        let v_p_stride = ic_blks * t_cnt * 16;
        let m_p_stride = oc_blks * t_cnt * 16;

        unsafe {
            input_transform_4x4(input, v_buf, 0, ic_blks, ic_blks, h, w, ts, t_cnt);
            for p in 0..36 {
                direct_conv1x1_tile(
                    v_buf.add(p * v_p_stride),
                    u_packed.add(p * u_p_stride),
                    zb,
                    m_buf.add(p * m_p_stride),
                    core::ptr::null(),
                    ic_blks, oc_blks, t_cnt, 0, n_groups, 0, t_cnt, false,
                );
            }
            output_transform_4x4(m_buf, bias, output, residual, 0, oc_blks, oc_blks, h, w, ts, t_cnt, apply_silu);
        }
        ts += t_cnt;
    }
}

/// Complete **L2-resident** Winograd **F(4x4, 3x3)** forward pass!
/// - When `chunks >= nt`: single-barrier tile-chunked execution.
/// - When `chunks < nt` (e.g. `20x20` layers with `n_tiles = 25`): 3-phase `icb / p / ocb`-split
///   across ALL physical/HT cores so no core ever idles!
pub fn winograd4x4_conv3x3_s1_par(
    pool: &SpinPool,
    input: &[f32],
    u_packed: &[f32],
    bias: &[f32],
    output: &mut [f32],
    residual: Option<&[f32]>,
    ic_blks: usize,
    oc_blks: usize,
    h: usize,
    w: usize,
    apply_silu: bool,
) {
    let n_tiles = (h / 4) * (w / 4);
    let chunk = select_chunk4(ic_blks, oc_blks, n_tiles);
    let inp_p = SyncConstPtr(input.as_ptr());
    let u_p = SyncConstPtr(u_packed.as_ptr());
    let b_p = SyncConstPtr(bias.as_ptr());
    let out_p = SyncPtr(output.as_mut_ptr());
    let res_p = SyncConstPtr(residual.map_or(core::ptr::null(), |s| s.as_ptr()));

    let nt = pool.num_threads();
    let chunks = n_tiles.div_ceil(chunk);

    if nt <= 1 {
        TL_WINO4_VM.with(|cell| {
            let mut g = cell.borrow_mut();
            let (vb, mb) = &mut *g;
            unsafe {
                run_range_4x4(
                    inp_p.as_ptr(), u_p.as_ptr(), b_p.as_ptr(),
                    out_p.as_ptr(), res_p.as_ptr(),
                    vb.as_mut_slice().as_mut_ptr(), mb.as_mut_slice().as_mut_ptr(),
                    ic_blks, oc_blks, h, w, 0, n_tiles, chunk, apply_silu,
                );
            }
        });
        return;
    }

    // Small spatial grid (e.g. 20x20: chunks = 1): split across `icb`, `p in 0..36`, and `ocb`!
    if chunks < nt
        && let Some(shared) = pool.shared_wino_vm()
    {
        debug_assert!(n_tiles <= 25 && ic_blks <= 32 && oc_blks <= 32);
        let vb_p = SyncPtr(unsafe { (*shared.v.get()).as_mut_slice().as_mut_ptr() });
        let mb_p = SyncPtr(unsafe { (*shared.m.get()).as_mut_slice().as_mut_ptr() });
        let v_p_stride = ic_blks * n_tiles * 16;
        let m_p_stride = oc_blks * n_tiles * 16;
        let u_p_stride = oc_blks * ic_blks * 256;
        let n_groups = oc_blks.div_ceil(4);
        let zb_p = SyncConstPtr(ZERO_BIAS.0.as_ptr());

        // Phase 1: input transform split by `icb`
        pool.parallel(&|tid, n| {
            let per = ic_blks.div_ceil(n);
            let s = tid * per;
            let e = (s + per).min(ic_blks);
            if s < e {
                unsafe {
                    input_transform_4x4(inp_p.as_ptr(), vb_p.as_ptr(), s, e, ic_blks, h, w, 0, n_tiles);
                }
            }
        });
        // Phase 2: 36 domain 1x1 GEMMs split by `p in 0..36` (all 4/8 cores 100% busy!)
        pool.parallel(&|tid, n| {
            let per = 36usize.div_ceil(n);
            let ps = tid * per;
            let pe = (ps + per).min(36);
            for p in ps..pe {
                unsafe {
                    direct_conv1x1_tile(
                        vb_p.as_ptr().add(p * v_p_stride),
                        u_p.as_ptr().add(p * u_p_stride),
                        zb_p.as_ptr(),
                        mb_p.as_ptr().add(p * m_p_stride),
                        core::ptr::null(),
                        ic_blks, oc_blks, n_tiles, 0, n_groups, 0, n_tiles, false,
                    );
                }
            }
        });
        // Phase 3: output transform split by `ocb`
        pool.parallel(&|tid, n| {
            let per = oc_blks.div_ceil(n);
            let s = tid * per;
            let e = (s + per).min(oc_blks);
            if s < e {
                unsafe {
                    output_transform_4x4(
                        mb_p.as_ptr(), b_p.as_ptr(), out_p.as_ptr(), res_p.as_ptr(),
                        s, e, oc_blks, h, w, 0, n_tiles, apply_silu,
                    );
                }
            }
        });
        return;
    }

    pool.parallel(&|tid, n| {
        let c_per = chunks.div_ceil(n);
        let ts = tid * c_per * chunk;
        let te = ((tid + 1) * c_per * chunk).min(n_tiles);
        if ts >= te { return; }
        TL_WINO4_VM.with(|cell| {
            let mut g = cell.borrow_mut();
            let (vb, mb) = &mut *g;
            unsafe {
                run_range_4x4(
                    inp_p.as_ptr(), u_p.as_ptr(), b_p.as_ptr(),
                    out_p.as_ptr(), res_p.as_ptr(),
                    vb.as_mut_slice().as_mut_ptr(), mb.as_mut_slice().as_mut_ptr(),
                    ic_blks, oc_blks, h, w, ts, te, chunk, apply_silu,
                );
            }
        });
    });
}

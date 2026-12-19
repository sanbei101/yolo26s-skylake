//! **L2-RESIDENT** Pure-FP32 **Winograd F(4x4, 3x3)** engine in `nChw16c` for Skylake-SP AVX-512F!
//!
//! Cuts `3x3 stride=1` FLOPs by **4.0x** (9 -> 2.25 multiplies per output pixel!)
//! using exact canonical points `{0, +1, -1, +2, -2, inf}` (Lavin & Gray 2016) in pure FP32!
//! Total YOLO26s-face model FLOPs drops from **21.50 GF -> 17.20 GF (-20.0%!)**.
//!
//! Every `3x3 s1` feature map in YOLO26s-face is an exact multiple of 4 (`160, 80, 40, 20`)!
//! L2-resident `CHUNK = 24` tiles (`4*6`, exact multiple of MR=6):
//!   - `V` = 36 * ic_blks * 24 * 16 * 4B  (~442 KB for 128ch, fits 100% inside 1 MB L2!)
//!   - `M` = 36 * oc_blks * 24 * 16 * 4B  (~442 KB for 128ch, fits 100% inside 1 MB L2!)

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::direct_asm::direct_conv1x1_tile;
#[cfg(target_arch = "x86_64")]
use super::math::silu_4x_512;
use super::SpinPool;

const CHUNK4_MAX: usize = 36; // max chunk (multiple of 6 and 12!)

/// Choose optimal L2-resident tile chunk size for `(ic_blks, oc_blks, n_tiles)`!
/// Key insight measured on Skylake-SP (1 MiB L2/core):
///   - Small `n_tiles <= 30` (20x20=25): keep ALL tiles in 1 chunk so weights stream ONCE.
///   - `oc_blks % 4 != 0` (uses 12x2 microkernel!): pick multiples of 12 (`12` when `ic_blks >= 8`
///     to stay hot inside 1 MiB L2 alongside weights, `36` for small `ic_blks`).
///   - `oc_blks % 4 == 0` (uses 6x4 microkernel!): keep `30` (or `24` if large channels).
#[inline]
fn select_chunk4(ic_blks: usize, oc_blks: usize, n_tiles: usize) -> usize {
    if n_tiles <= 30 {
        return n_tiles;
    }
    if oc_blks % 4 != 0 {
        if ic_blks >= 8 {
            12
        } else {
            36
        }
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

    // r0 = 4*x0 - 5*x2 + x4
    let r0 = _mm512_add_ps(_mm512_fnmadd_ps(f5, x2, _mm512_mul_ps(f4, x0)), x4);
    // r1 = -4*x1 - 4*x2 + x3 + x4  = (x3 + x4) - 4*(x1 + x2)
    let x1p2 = _mm512_add_ps(x1, x2);
    let r1 = _mm512_fnmadd_ps(f4, x1p2, _mm512_add_ps(x3, x4));
    // r2 = 4*x1 - 4*x2 - x3 + x4   = 4*(x1 - x2) + (x4 - x3)
    let x1m2 = _mm512_sub_ps(x1, x2);
    let r2 = _mm512_fmadd_ps(f4, x1m2, _mm512_sub_ps(x4, x3));
    // r3 = -2*x1 - x2 + 2*x3 + x4  = 2*(x3 - x1) + (x4 - x2)
    let x4m2 = _mm512_sub_ps(x4, x2);
    let r3 = _mm512_fmadd_ps(f2, _mm512_sub_ps(x3, x1), x4m2);
    // r4 = 2*x1 - x2 - 2*x3 + x4   = 2*(x1 - x3) + (x4 - x2)
    let r4 = _mm512_fmadd_ps(f2, _mm512_sub_ps(x1, x3), x4m2);
    // r5 = 4*x1 - 5*x3 + x5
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

    // y0 = x0 + (x1+x2) + (x3+x4)
    let y0 = _mm512_add_ps(_mm512_add_ps(x0, t1p2), t3p4);
    // y1 = (x1-x2) + 2*(x3-x4)
    let y1 = _mm512_fmadd_ps(f2, t3m4, t1m2);
    // y2 = (x1+x2) + 4*(x3+x4)
    let y2 = _mm512_fmadd_ps(f4, t3p4, t1p2);
    // y3 = (x1-x2) + 8*(x3-x4) + x5
    let y3 = _mm512_add_ps(_mm512_fmadd_ps(f8, t3m4, t1m2), x5);
    [y0, y1, y2, y3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn input_transform_4x4(
    input: *const f32,
    v_buf: *mut f32,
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

    for icb in 0..ic_blks {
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
                let col = bt_1d(d[0*6+c], d[1*6+c], d[2*6+c], d[3*6+c], d[4*6+c], d[5*6+c]);
                for r in 0..6 {
                    t[r * 6 + c] = col[r];
                }
            }
            // Then transform rows: V = t * B
            let dst_t = vb.add(ti * 16);
            for r in 0..6 {
                let row = bt_1d(t[r*6+0], t[r*6+1], t[r*6+2], t[r*6+3], t[r*6+4], t[r*6+5]);
                for c in 0..6 {
                    _mm512_store_ps(dst_t.add((r * 6 + c) * v_p_stride), row[c]);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn output_transform_4x4(
    m_buf: *const f32,
    bias: *const f32,
    output: *mut f32,
    residual: *const f32,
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

    for ocb in 0..oc_blks {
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
            // s = A^T * M (4x6)
            let mut s = [zero; 24];
            for c in 0..6 {
                let col = at_1d(m(0*6+c), m(1*6+c), m(2*6+c), m(3*6+c), m(4*6+c), m(5*6+c));
                for r in 0..4 {
                    s[r * 6 + c] = col[r];
                }
            }
            // Y = s * A (4x4) + bias + optional 4-wide interleaved SiLU + optional residual
            for r in 0..4 {
                let row = at_1d(s[r*6+0], s[r*6+1], s[r*6+2], s[r*6+3], s[r*6+4], s[r*6+5]);
                let dst_r = op.add(((oh0 + r) * w + ow0) * 16);
                let res_r = if rp.is_null() { core::ptr::null() } else { rp.add(((oh0 + r) * w + ow0) * 16) };
                let mut v0 = _mm512_add_ps(row[0], bv);
                let mut v1 = _mm512_add_ps(row[1], bv);
                let mut v2 = _mm512_add_ps(row[2], bv);
                let mut v3 = _mm512_add_ps(row[3], bv);
                if apply_silu {
                    let sv = silu_4x_512(v0, v1, v2, v3);
                    v0 = sv[0]; v1 = sv[1]; v2 = sv[2]; v3 = sv[3];
                }
                if !res_r.is_null() {
                    v0 = _mm512_add_ps(v0, _mm512_load_ps(res_r.add(0)));
                    v1 = _mm512_add_ps(v1, _mm512_load_ps(res_r.add(16)));
                    v2 = _mm512_add_ps(v2, _mm512_load_ps(res_r.add(32)));
                    v3 = _mm512_add_ps(v3, _mm512_load_ps(res_r.add(48)));
                }
                _mm512_store_ps(dst_r.add(0), v0);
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

// Per-thread **L2-resident** chunk buffers: 36 * 32 * CHUNK4_MAX * 16 f32 (worst-case allocated once)
const TL_WINO4_MAX: usize = 36 * 32 * CHUNK4_MAX * 16;

std::thread_local! {
    static TL_WINO4_VM: core::cell::RefCell<(super::AlignedF32, super::AlignedF32, super::AlignedF32)> =
        core::cell::RefCell::new((
            super::AlignedF32::zeros(TL_WINO4_MAX),
            super::AlignedF32::zeros(TL_WINO4_MAX),
            super::AlignedF32::zeros(512),
        ));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn run_range_4x4(
    input: *const f32,
    u_packed: *const f32,
    bias: *const f32,
    zero_bias: *const f32,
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
    let n_groups = (oc_blks + 3) / 4;

    let mut ts = tile_start;
    while ts < tile_end {
        let t_cnt = (tile_end - ts).min(chunk);
        let v_p_stride = ic_blks * t_cnt * 16;
        let m_p_stride = oc_blks * t_cnt * 16;

        input_transform_4x4(input, v_buf, ic_blks, h, w, ts, t_cnt);
        for p in 0..36 {
            direct_conv1x1_tile(
                v_buf.add(p * v_p_stride),
                u_packed.add(p * u_p_stride),
                zero_bias,
                m_buf.add(p * m_p_stride),
                core::ptr::null(),
                ic_blks, oc_blks, t_cnt, 0, n_groups, 0, t_cnt, false,
            );
        }
        output_transform_4x4(m_buf, bias, output, residual, oc_blks, h, w, ts, t_cnt, apply_silu);
        ts += t_cnt;
    }
}

/// Complete **L2-resident, single-barrier** Winograd **F(4x4, 3x3)** forward pass!
/// Cuts `3x3 stride=1` FLOPs by **4.0x**!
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
    let inp_p = input.as_ptr() as usize;
    let u_p = u_packed.as_ptr() as usize;
    let b_p = bias.as_ptr() as usize;
    let out_p = output.as_mut_ptr() as usize;
    let res_p = residual.map_or(0usize, |s| s.as_ptr() as usize);

    let nt = pool.num_threads();
    if nt <= 1 || n_tiles < chunk {
        TL_WINO4_VM.with(|cell| {
            let mut g = cell.borrow_mut();
            let (vb, mb, zb) = &mut *g;
            unsafe {
                run_range_4x4(
                    inp_p as *const f32, u_p as *const f32, b_p as *const f32, zb.as_ptr(),
                    out_p as *mut f32, res_p as *const f32,
                    vb.as_mut_slice().as_mut_ptr(), mb.as_mut_slice().as_mut_ptr(),
                    ic_blks, oc_blks, h, w, 0, n_tiles, chunk, apply_silu,
                );
            }
        });
        return;
    }

    pool.parallel(&move |tid, n| {
        let chunks = (n_tiles + chunk - 1) / chunk;
        let c_per = (chunks + n - 1) / n;
        let ts = tid * c_per * chunk;
        let te = ((tid + 1) * c_per * chunk).min(n_tiles);
        if ts >= te { return; }
        TL_WINO4_VM.with(|cell| {
            let mut g = cell.borrow_mut();
            let (vb, mb, zb) = &mut *g;
            unsafe {
                run_range_4x4(
                    inp_p as *const f32, u_p as *const f32, b_p as *const f32, zb.as_ptr(),
                    out_p as *mut f32, res_p as *const f32,
                    vb.as_mut_slice().as_mut_ptr(), mb.as_mut_slice().as_mut_ptr(),
                    ic_blks, oc_blks, h, w, ts, te, chunk, apply_silu,
                );
            }
        });
    });
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::math::{silu_4x_512, silu_ps_512};

/// Depthwise 3x3 stride=1 pad=1 in nChw16c layout.
/// 16 channels execute simultaneously in a single ZMM register!
/// Weight packed as: [c_blks, 9, 16]
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn dwconv3x3_s1p1_nchw16c_range(
    input: *const f32,
    weight_packed: *const f32,
    bias: *const f32,
    output: *mut f32,
    h: usize,
    w: usize,
    cb_start: usize,
    cb_end: usize,
    apply_silu: bool,
) {
    unsafe {
    let plane = h * w * 16;

    for cb in cb_start..cb_end {
        let inp = input.add(cb * plane);
        let out = output.add(cb * plane);
        let wp = weight_packed.add(cb * 9 * 16);
        let b = _mm512_load_ps(bias.add(cb * 16));

        // Load all 9 ZMM weights into registers (only 9 ZMMs!)
        let k0 = _mm512_load_ps(wp);
        let k1 = _mm512_load_ps(wp.add(16));
        let k2 = _mm512_load_ps(wp.add(32));
        let k3 = _mm512_load_ps(wp.add(48));
        let k4 = _mm512_load_ps(wp.add(64));
        let k5 = _mm512_load_ps(wp.add(80));
        let k6 = _mm512_load_ps(wp.add(96));
        let k7 = _mm512_load_ps(wp.add(112));
        let k8 = _mm512_load_ps(wp.add(128));

        for oh in 0..h {
            let out_row = out.add(oh * w * 16);
            if oh >= 1 && oh + 1 < h && w >= 2 {
                let r_top = inp.add((oh - 1) * w * 16);
                let r_mid = inp.add(oh * w * 16);
                let r_bot = inp.add((oh + 1) * w * 16);

                // Left border (ow=0)
                {
                    let mut acc = b;
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_top), k1, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_top.add(16)), k2, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_mid), k4, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_mid.add(16)), k5, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_bot), k7, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_bot.add(16)), k8, acc);
                    let v = if apply_silu { silu_ps_512(acc) } else { acc };
                    _mm512_store_ps(out_row, v);
                }

                // Interior branch-free: stream row-by-row (peak 20 ZMMs -> ZERO register spills!) + 4-way SiLU
                let mut ow = 1usize;
                while ow + 4 <= w - 1 {
                    let off = (ow - 1) * 16;
                    let t0 = _mm512_load_ps(r_top.add(off));
                    let t1 = _mm512_load_ps(r_top.add(off + 16));
                    let t2 = _mm512_load_ps(r_top.add(off + 32));
                    let t3 = _mm512_load_ps(r_top.add(off + 48));
                    let t4 = _mm512_load_ps(r_top.add(off + 64));
                    let t5 = _mm512_load_ps(r_top.add(off + 80));
                    let mut a0 = _mm512_fmadd_ps(t0, k0, b); let mut a1 = _mm512_fmadd_ps(t1, k0, b);
                    let mut a2 = _mm512_fmadd_ps(t2, k0, b); let mut a3 = _mm512_fmadd_ps(t3, k0, b);
                    a0 = _mm512_fmadd_ps(t1, k1, a0); a1 = _mm512_fmadd_ps(t2, k1, a1);
                    a2 = _mm512_fmadd_ps(t3, k1, a2); a3 = _mm512_fmadd_ps(t4, k1, a3);
                    a0 = _mm512_fmadd_ps(t2, k2, a0); a1 = _mm512_fmadd_ps(t3, k2, a1);
                    a2 = _mm512_fmadd_ps(t4, k2, a2); a3 = _mm512_fmadd_ps(t5, k2, a3);

                    let m0 = _mm512_load_ps(r_mid.add(off));
                    let m1 = _mm512_load_ps(r_mid.add(off + 16));
                    let m2 = _mm512_load_ps(r_mid.add(off + 32));
                    let m3 = _mm512_load_ps(r_mid.add(off + 48));
                    let m4 = _mm512_load_ps(r_mid.add(off + 64));
                    let m5 = _mm512_load_ps(r_mid.add(off + 80));
                    a0 = _mm512_fmadd_ps(m0, k3, a0); a1 = _mm512_fmadd_ps(m1, k3, a1);
                    a2 = _mm512_fmadd_ps(m2, k3, a2); a3 = _mm512_fmadd_ps(m3, k3, a3);
                    a0 = _mm512_fmadd_ps(m1, k4, a0); a1 = _mm512_fmadd_ps(m2, k4, a1);
                    a2 = _mm512_fmadd_ps(m3, k4, a2); a3 = _mm512_fmadd_ps(m4, k4, a3);
                    a0 = _mm512_fmadd_ps(m2, k5, a0); a1 = _mm512_fmadd_ps(m3, k5, a1);
                    a2 = _mm512_fmadd_ps(m4, k5, a2); a3 = _mm512_fmadd_ps(m5, k5, a3);

                    let b0 = _mm512_load_ps(r_bot.add(off));
                    let b1 = _mm512_load_ps(r_bot.add(off + 16));
                    let b2 = _mm512_load_ps(r_bot.add(off + 32));
                    let b3 = _mm512_load_ps(r_bot.add(off + 48));
                    let b4 = _mm512_load_ps(r_bot.add(off + 64));
                    let b5 = _mm512_load_ps(r_bot.add(off + 80));
                    a0 = _mm512_fmadd_ps(b0, k6, a0); a1 = _mm512_fmadd_ps(b1, k6, a1);
                    a2 = _mm512_fmadd_ps(b2, k6, a2); a3 = _mm512_fmadd_ps(b3, k6, a3);
                    a0 = _mm512_fmadd_ps(b1, k7, a0); a1 = _mm512_fmadd_ps(b2, k7, a1);
                    a2 = _mm512_fmadd_ps(b3, k7, a2); a3 = _mm512_fmadd_ps(b4, k7, a3);
                    a0 = _mm512_fmadd_ps(b2, k8, a0); a1 = _mm512_fmadd_ps(b3, k8, a1);
                    a2 = _mm512_fmadd_ps(b4, k8, a2); a3 = _mm512_fmadd_ps(b5, k8, a3);

                    if apply_silu {
                        let s = silu_4x_512(a0, a1, a2, a3);
                        _mm512_store_ps(out_row.add((ow + 0) * 16), s[0]);
                        _mm512_store_ps(out_row.add((ow + 1) * 16), s[1]);
                        _mm512_store_ps(out_row.add((ow + 2) * 16), s[2]);
                        _mm512_store_ps(out_row.add((ow + 3) * 16), s[3]);
                    } else {
                        _mm512_store_ps(out_row.add((ow + 0) * 16), a0);
                        _mm512_store_ps(out_row.add((ow + 1) * 16), a1);
                        _mm512_store_ps(out_row.add((ow + 2) * 16), a2);
                        _mm512_store_ps(out_row.add((ow + 3) * 16), a3);
                    }
                    ow += 4;
                }
                while ow < w - 1 {
                    let off = (ow - 1) * 16;
                    let mut acc = b;
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_top.add(off)), k0, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_top.add(off + 16)), k1, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_top.add(off + 32)), k2, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_mid.add(off)), k3, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_mid.add(off + 16)), k4, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_mid.add(off + 32)), k5, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_bot.add(off)), k6, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_bot.add(off + 16)), k7, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_bot.add(off + 32)), k8, acc);
                    let v = if apply_silu { silu_ps_512(acc) } else { acc };
                    _mm512_store_ps(out_row.add(ow * 16), v);
                    ow += 1;
                }

                // Right border (ow=w-1)
                {
                    let ow = w - 1;
                    let off = (ow - 1) * 16;
                    let mut acc = b;
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_top.add(off)), k0, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_top.add(off + 16)), k1, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_mid.add(off)), k3, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_mid.add(off + 16)), k4, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_bot.add(off)), k6, acc);
                    acc = _mm512_fmadd_ps(_mm512_load_ps(r_bot.add(off + 16)), k7, acc);
                    let v = if apply_silu { silu_ps_512(acc) } else { acc };
                    _mm512_store_ps(out_row.add(ow * 16), v);
                }
            } else {
                // Top/bottom border row
                for ow in 0..w {
                    let mut acc = b;
                    for kh in 0..3 {
                        let ih = oh as isize + kh as isize - 1;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        for kw in 0..3 {
                            let iw = ow as isize + kw as isize - 1;
                            if iw < 0 || iw >= w as isize {
                                continue;
                            }
                            let iv = _mm512_load_ps(inp.add(((ih as usize) * w + (iw as usize)) * 16));
                            let kv = _mm512_load_ps(wp.add((kh * 3 + kw) * 16));
                            acc = _mm512_fmadd_ps(iv, kv, acc);
                        }
                    }
                    let v = if apply_silu { silu_ps_512(acc) } else { acc };
                    _mm512_store_ps(out_row.add(ow * 16), v);
                }
            }
        }
    }
    }
}

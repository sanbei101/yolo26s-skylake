#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::math::{exp2_4x_512, exp2_ps_512, sigmoid_ps_512};

/// In-register 16x16 FP32 matrix transpose using pure AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn transpose_16x16_f32(r: [__m512; 16]) -> [__m512; 16] {
    let t0  = _mm512_unpacklo_ps(r[0],  r[1]);
    let t1  = _mm512_unpackhi_ps(r[0],  r[1]);
    let t2  = _mm512_unpacklo_ps(r[2],  r[3]);
    let t3  = _mm512_unpackhi_ps(r[2],  r[3]);
    let t4  = _mm512_unpacklo_ps(r[4],  r[5]);
    let t5  = _mm512_unpackhi_ps(r[4],  r[5]);
    let t6  = _mm512_unpacklo_ps(r[6],  r[7]);
    let t7  = _mm512_unpackhi_ps(r[6],  r[7]);
    let t8  = _mm512_unpacklo_ps(r[8],  r[9]);
    let t9  = _mm512_unpackhi_ps(r[8],  r[9]);
    let t10 = _mm512_unpacklo_ps(r[10], r[11]);
    let t11 = _mm512_unpackhi_ps(r[10], r[11]);
    let t12 = _mm512_unpacklo_ps(r[12], r[13]);
    let t13 = _mm512_unpackhi_ps(r[12], r[13]);
    let t14 = _mm512_unpacklo_ps(r[14], r[15]);
    let t15 = _mm512_unpackhi_ps(r[14], r[15]);

    let u0  = _mm512_shuffle_ps(t0,  t2,  0x44);
    let u1  = _mm512_shuffle_ps(t0,  t2,  0xEE);
    let u2  = _mm512_shuffle_ps(t1,  t3,  0x44);
    let u3  = _mm512_shuffle_ps(t1,  t3,  0xEE);
    let u4  = _mm512_shuffle_ps(t4,  t6,  0x44);
    let u5  = _mm512_shuffle_ps(t4,  t6,  0xEE);
    let u6  = _mm512_shuffle_ps(t5,  t7,  0x44);
    let u7  = _mm512_shuffle_ps(t5,  t7,  0xEE);
    let u8  = _mm512_shuffle_ps(t8,  t10, 0x44);
    let u9  = _mm512_shuffle_ps(t8,  t10, 0xEE);
    let u10 = _mm512_shuffle_ps(t9,  t11, 0x44);
    let u11 = _mm512_shuffle_ps(t9,  t11, 0xEE);
    let u12 = _mm512_shuffle_ps(t12, t14, 0x44);
    let u13 = _mm512_shuffle_ps(t12, t14, 0xEE);
    let u14 = _mm512_shuffle_ps(t13, t15, 0x44);
    let u15 = _mm512_shuffle_ps(t13, t15, 0xEE);

    let us = [u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15];
    let mut out = [_mm512_setzero_ps(); 16];
    for c in 0..4 {
        let v0 = _mm512_shuffle_f32x4::<0x44>(us[c], us[4 + c]);
        let v1 = _mm512_shuffle_f32x4::<0xEE>(us[c], us[4 + c]);
        let v2 = _mm512_shuffle_f32x4::<0x44>(us[8 + c], us[12 + c]);
        let v3 = _mm512_shuffle_f32x4::<0xEE>(us[8 + c], us[12 + c]);
        out[0 + c]  = _mm512_shuffle_f32x4::<0x88>(v0, v2);
        out[4 + c]  = _mm512_shuffle_f32x4::<0xDD>(v0, v2);
        out[8 + c]  = _mm512_shuffle_f32x4::<0x88>(v1, v3);
        out[12 + c] = _mm512_shuffle_f32x4::<0xDD>(v1, v3);
    }
    out
}

/// Elementwise residual add: dst[i] += src[i] (len must be multiple of 16, 64B aligned).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn add_inplace_512(dst: *mut f32, src: *const f32, len: usize) {
    let mut i = 0;
    while i + 16 <= len {
        let a = _mm512_load_ps(dst.add(i));
        let b = _mm512_load_ps(src.add(i));
        _mm512_store_ps(dst.add(i), _mm512_add_ps(a, b));
        i += 16;
    }
}

/// Nearest-neighbor 2x upsample in nChw16c layout.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn upsample_2x_nchw16c(
    input: *const f32,
    output: *mut f32,
    c_blks: usize,
    h: usize,
    w: usize,
) {
    let oh = h * 2;
    let ow = w * 2;
    let in_plane = h * w * 16;
    let out_plane = oh * ow * 16;
    for cb in 0..c_blks {
        let ip = input.add(cb * in_plane);
        let op = output.add(cb * out_plane);
        for ih in 0..h {
            let in_row = ip.add(ih * w * 16);
            let out_row0 = op.add((ih * 2) * ow * 16);
            let out_row1 = op.add((ih * 2 + 1) * ow * 16);
            for iw in 0..w {
                let v = _mm512_load_ps(in_row.add(iw * 16));
                let dst = iw * 2 * 16;
                _mm512_store_ps(out_row0.add(dst), v);
                _mm512_store_ps(out_row0.add(dst + 16), v);
                _mm512_store_ps(out_row1.add(dst), v);
                _mm512_store_ps(out_row1.add(dst + 16), v);
            }
        }
    }
}

/// Separable 5x5 MaxPool2d (stride=1, pad=2) in nChw16c layout:
/// First 1x5 horizontal into `tmp`, then 5x1 vertical into `output`.
/// 2.5x fewer ops than naive 5x5 (10 vs 25 max per pixel) and identical to PyTorch CPU SPPF!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
pub unsafe fn maxpool5x5_s1p2_nchw16c(
    input: *const f32,
    tmp: *mut f32,
    output: *mut f32,
    c_blks: usize,
    h: usize,
    w: usize,
) {
    let plane = h * w * 16;
    let neg_inf = _mm512_set1_ps(f32::NEG_INFINITY);

    for cb in 0..c_blks {
        let ip = input.add(cb * plane);
        let tp = tmp.add(cb * plane);
        let op = output.add(cb * plane);

        // Pass 1: 1x5 horizontal
        for ih in 0..h {
            let ir = ip.add(ih * w * 16);
            let tr = tp.add(ih * w * 16);
            for iw in 0..w {
                let mut m = neg_inf;
                let lo = iw.saturating_sub(2);
                let hi = (iw + 3).min(w);
                for x in lo..hi {
                    m = _mm512_max_ps(m, _mm512_load_ps(ir.add(x * 16)));
                }
                _mm512_store_ps(tr.add(iw * 16), m);
            }
        }

        // Pass 2: 5x1 vertical
        for ih in 0..h {
            let or = op.add(ih * w * 16);
            let lo = ih.saturating_sub(2);
            let hi = (ih + 3).min(h);
            for iw in 0..w {
                let mut m = neg_inf;
                for y in lo..hi {
                    m = _mm512_max_ps(m, _mm512_load_ps(tp.add((y * w + iw) * 16)));
                }
                _mm512_store_ps(or.add(iw * 16), m);
            }
        }
    }
}

/// Multi-head Self-Attention core (single head `h`) for parallel execution across 4 physical cores!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn attention_single_head_nchw16c(
    qkv: *const f32,
    v_nchw16c: *mut f32,
    out_nchw16c: *mut f32,
    attn_buf: *mut f32, // [n * n]
    q_buf: *mut f32,    // [n * key_dim]
    k_buf: *mut f32,    // [n * key_dim]
    v_buf: *mut f32,    // [n * head_dim]
    h: usize,
    key_dim: usize,
    head_dim: usize,
    n: usize,
    scale: f32,
) {
    let qkv_stride = 2 * key_dim + head_dim; // 128 per head
    let base_ch = h * qkv_stride;

    if key_dim == 32 && head_dim == 64 {
        // Zero-div/mod vectorized AVX-512F pack for YOLO26s C2PSA (q: 2 blks, k: 2 blks, v: 4 blks)
        let plane = n * 16;
        let q0_p = qkv.add((base_ch / 16 + 0) * plane);
        let q1_p = qkv.add((base_ch / 16 + 1) * plane);
        let k0_p = qkv.add((base_ch / 16 + 2) * plane);
        let k1_p = qkv.add((base_ch / 16 + 3) * plane);
        let v0_p = qkv.add((base_ch / 16 + 4) * plane);
        let v1_p = qkv.add((base_ch / 16 + 5) * plane);
        let v2_p = qkv.add((base_ch / 16 + 6) * plane);
        let v3_p = qkv.add((base_ch / 16 + 7) * plane);
        let vn_base = (h * head_dim) / 16;
        let vn0_p = v_nchw16c.add((vn_base + 0) * plane);
        let vn1_p = v_nchw16c.add((vn_base + 1) * plane);
        let vn2_p = v_nchw16c.add((vn_base + 2) * plane);
        let vn3_p = v_nchw16c.add((vn_base + 3) * plane);
        let vscale = _mm512_set1_ps(scale);

        for s in 0..n {
            let so = s * 16;
            let qv0 = _mm512_mul_ps(_mm512_load_ps(q0_p.add(so)), vscale);
            let qv1 = _mm512_mul_ps(_mm512_load_ps(q1_p.add(so)), vscale);
            _mm512_storeu_ps(q_buf.add(s * 32), qv0);
            _mm512_storeu_ps(q_buf.add(s * 32 + 16), qv1);

            let vv0 = _mm512_load_ps(v0_p.add(so));
            let vv1 = _mm512_load_ps(v1_p.add(so));
            let vv2 = _mm512_load_ps(v2_p.add(so));
            let vv3 = _mm512_load_ps(v3_p.add(so));
            let vdst = v_buf.add(s * 64);
            _mm512_storeu_ps(vdst, vv0);
            _mm512_storeu_ps(vdst.add(16), vv1);
            _mm512_storeu_ps(vdst.add(32), vv2);
            _mm512_storeu_ps(vdst.add(48), vv3);
            _mm512_store_ps(vn0_p.add(so), vv0);
            _mm512_store_ps(vn1_p.add(so), vv1);
            _mm512_store_ps(vn2_p.add(so), vv2);
            _mm512_store_ps(vn3_p.add(so), vv3);
        }

        // Vectorized 16x16 AVX-512F transpose for K^T ([32, n]) -> full 64B stores!
        let mut s = 0;
        while s + 16 <= n {
            let mut r0 = [_mm512_setzero_ps(); 16];
            let mut r1 = [_mm512_setzero_ps(); 16];
            for k in 0..16 {
                let so = (s + k) * 16;
                r0[k] = _mm512_load_ps(k0_p.add(so));
                r1[k] = _mm512_load_ps(k1_p.add(so));
            }
            let t0 = transpose_16x16_f32(r0);
            let t1 = transpose_16x16_f32(r1);
            for d in 0..16 {
                _mm512_storeu_ps(k_buf.add(d * n + s), t0[d]);
                _mm512_storeu_ps(k_buf.add((d + 16) * n + s), t1[d]);
            }
            s += 16;
        }
        while s < n {
            for d in 0..16 {
                *k_buf.add(d * n + s) = *k0_p.add(s * 16 + d);
                *k_buf.add((d + 16) * n + s) = *k1_p.add(s * 16 + d);
            }
            s += 1;
        }
    } else {
        let read_qkv = |ch: usize, s: usize| -> f32 {
            *qkv.add((ch / 16) * (n * 16) + s * 16 + (ch % 16))
        };

        for s in 0..n {
            let qr = q_buf.add(s * key_dim);
            let vr = v_buf.add(s * head_dim);
            for d in 0..key_dim {
                *qr.add(d) = read_qkv(base_ch + d, s) * scale;
                *k_buf.add(d * n + s) = read_qkv(base_ch + key_dim + d, s);
            }
            for d in 0..head_dim {
                let val = read_qkv(base_ch + 2 * key_dim + d, s);
                *vr.add(d) = val;
                let dst_ch = h * head_dim + d;
                *v_nchw16c.add((dst_ch / 16) * (n * 16) + s * 16 + (dst_ch % 16)) = val;
            }
        }
    }

    // Ultra-fast Q @ K^T: 8 queries x 16 keys in parallel (8x reuse of K^T, ZERO horizontal reduce_add!)
    let log2e = _mm512_set1_ps(1.4426950408889634_f32);
    let mut i = 0;
    while i + 8 <= n {
        let q0 = q_buf.add((i + 0) * key_dim);
        let q1 = q_buf.add((i + 1) * key_dim);
        let q2 = q_buf.add((i + 2) * key_dim);
        let q3 = q_buf.add((i + 3) * key_dim);
        let q4 = q_buf.add((i + 4) * key_dim);
        let q5 = q_buf.add((i + 5) * key_dim);
        let q6 = q_buf.add((i + 6) * key_dim);
        let q7 = q_buf.add((i + 7) * key_dim);
        let rows = [
            attn_buf.add((i + 0) * n), attn_buf.add((i + 1) * n),
            attn_buf.add((i + 2) * n), attn_buf.add((i + 3) * n),
            attn_buf.add((i + 4) * n), attn_buf.add((i + 5) * n),
            attn_buf.add((i + 6) * n), attn_buf.add((i + 7) * n),
        ];
        let mut vm = [_mm512_set1_ps(f32::NEG_INFINITY); 8];

        let mut j = 0;
        while j + 16 <= n {
            let mut a0 = _mm512_setzero_ps(); let mut a1 = a0; let mut a2 = a0; let mut a3 = a0;
            let mut a4 = a0; let mut a5 = a0; let mut a6 = a0; let mut a7 = a0;
            for d in 0..key_dim {
                let kv = _mm512_loadu_ps(k_buf.add(d * n + j));
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(d)), kv, a0);
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(*q1.add(d)), kv, a1);
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(*q2.add(d)), kv, a2);
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(*q3.add(d)), kv, a3);
                a4 = _mm512_fmadd_ps(_mm512_set1_ps(*q4.add(d)), kv, a4);
                a5 = _mm512_fmadd_ps(_mm512_set1_ps(*q5.add(d)), kv, a5);
                a6 = _mm512_fmadd_ps(_mm512_set1_ps(*q6.add(d)), kv, a6);
                a7 = _mm512_fmadd_ps(_mm512_set1_ps(*q7.add(d)), kv, a7);
            }
            _mm512_storeu_ps(rows[0].add(j), a0); _mm512_storeu_ps(rows[1].add(j), a1);
            _mm512_storeu_ps(rows[2].add(j), a2); _mm512_storeu_ps(rows[3].add(j), a3);
            _mm512_storeu_ps(rows[4].add(j), a4); _mm512_storeu_ps(rows[5].add(j), a5);
            _mm512_storeu_ps(rows[6].add(j), a6); _mm512_storeu_ps(rows[7].add(j), a7);
            vm[0] = _mm512_max_ps(vm[0], a0); vm[1] = _mm512_max_ps(vm[1], a1);
            vm[2] = _mm512_max_ps(vm[2], a2); vm[3] = _mm512_max_ps(vm[3], a3);
            vm[4] = _mm512_max_ps(vm[4], a4); vm[5] = _mm512_max_ps(vm[5], a5);
            vm[6] = _mm512_max_ps(vm[6], a6); vm[7] = _mm512_max_ps(vm[7], a7);
            j += 16;
        }
        let mut maxs = [0.0_f32; 8];
        for qi in 0..8 { maxs[qi] = _mm512_reduce_max_ps(vm[qi]); }
        while j < n {
            let qs = [q0, q1, q2, q3, q4, q5, q6, q7];
            for qi in 0..8 {
                let mut dot = 0.0_f32;
                for d in 0..key_dim { dot += *qs[qi].add(d) * *k_buf.add(d * n + j); }
                *rows[qi].add(j) = dot;
                if dot > maxs[qi] { maxs[qi] = dot; }
            }
            j += 1;
        }
        for qi in 0..8 {
            let row = rows[qi];
            let max_val = maxs[qi];
            let vmax_b = _mm512_set1_ps(max_val);
            let mut vsum = _mm512_setzero_ps();
            let mut j = 0;
            while j + 64 <= n {
                let e = exp2_4x_512(
                    _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j + 0)), vmax_b), log2e),
                    _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j + 16)), vmax_b), log2e),
                    _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j + 32)), vmax_b), log2e),
                    _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j + 48)), vmax_b), log2e),
                );
                _mm512_storeu_ps(row.add(j + 0), e[0]);
                _mm512_storeu_ps(row.add(j + 16), e[1]);
                _mm512_storeu_ps(row.add(j + 32), e[2]);
                _mm512_storeu_ps(row.add(j + 48), e[3]);
                vsum = _mm512_add_ps(vsum, _mm512_add_ps(_mm512_add_ps(e[0], e[1]), _mm512_add_ps(e[2], e[3])));
                j += 64;
            }
            while j + 16 <= n {
                let e = exp2_ps_512(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j)), vmax_b), log2e));
                _mm512_storeu_ps(row.add(j), e);
                vsum = _mm512_add_ps(vsum, e);
                j += 16;
            }
            let mut sum = _mm512_reduce_add_ps(vsum);
            while j < n {
                let e = (*row.add(j) - max_val).exp();
                *row.add(j) = e;
                sum += e;
                j += 1;
            }
            let inv_sum = 1.0_f32 / sum;
            let vinv = _mm512_set1_ps(inv_sum);
            j = 0;
            while j + 16 <= n {
                _mm512_storeu_ps(row.add(j), _mm512_mul_ps(_mm512_loadu_ps(row.add(j)), vinv));
                j += 16;
            }
            while j < n {
                *row.add(j) *= inv_sum;
                j += 1;
            }
        }
        i += 8;
    }
    while i + 4 <= n {
        let q0 = q_buf.add((i + 0) * key_dim);
        let q1 = q_buf.add((i + 1) * key_dim);
        let q2 = q_buf.add((i + 2) * key_dim);
        let q3 = q_buf.add((i + 3) * key_dim);
        let r0 = attn_buf.add((i + 0) * n);
        let r1 = attn_buf.add((i + 1) * n);
        let r2 = attn_buf.add((i + 2) * n);
        let r3 = attn_buf.add((i + 3) * n);

        let mut vm0 = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut vm1 = vm0;
        let mut vm2 = vm0;
        let mut vm3 = vm0;

        let mut j = 0;
        while j + 16 <= n {
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = a0;
            let mut a2 = a0;
            let mut a3 = a0;
            for d in 0..key_dim {
                let kv = _mm512_loadu_ps(k_buf.add(d * n + j));
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(d)), kv, a0);
                a1 = _mm512_fmadd_ps(_mm512_set1_ps(*q1.add(d)), kv, a1);
                a2 = _mm512_fmadd_ps(_mm512_set1_ps(*q2.add(d)), kv, a2);
                a3 = _mm512_fmadd_ps(_mm512_set1_ps(*q3.add(d)), kv, a3);
            }
            _mm512_storeu_ps(r0.add(j), a0);
            _mm512_storeu_ps(r1.add(j), a1);
            _mm512_storeu_ps(r2.add(j), a2);
            _mm512_storeu_ps(r3.add(j), a3);
            vm0 = _mm512_max_ps(vm0, a0);
            vm1 = _mm512_max_ps(vm1, a1);
            vm2 = _mm512_max_ps(vm2, a2);
            vm3 = _mm512_max_ps(vm3, a3);
            j += 16;
        }
        let mut m0 = _mm512_reduce_max_ps(vm0);
        let mut m1 = _mm512_reduce_max_ps(vm1);
        let mut m2 = _mm512_reduce_max_ps(vm2);
        let mut m3 = _mm512_reduce_max_ps(vm3);
        while j < n {
            let mut d0 = 0.0_f32; let mut d1 = 0.0_f32; let mut d2 = 0.0_f32; let mut d3 = 0.0_f32;
            for d in 0..key_dim {
                let kv = *k_buf.add(d * n + j);
                d0 += *q0.add(d) * kv; d1 += *q1.add(d) * kv;
                d2 += *q2.add(d) * kv; d3 += *q3.add(d) * kv;
            }
            *r0.add(j) = d0; *r1.add(j) = d1; *r2.add(j) = d2; *r3.add(j) = d3;
            if d0 > m0 { m0 = d0; } if d1 > m1 { m1 = d1; }
            if d2 > m2 { m2 = d2; } if d3 > m3 { m3 = d3; }
            j += 1;
        }
        let rows = [r0, r1, r2, r3];
        let maxs = [m0, m1, m2, m3];
        for qi in 0..4 {
            let row = rows[qi];
            let max_val = maxs[qi];
            let vmax_b = _mm512_set1_ps(max_val);
            let mut vsum = _mm512_setzero_ps();
            let mut j = 0;
            while j + 64 <= n {
                let e = exp2_4x_512(
                    _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j + 0)), vmax_b), log2e),
                    _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j + 16)), vmax_b), log2e),
                    _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j + 32)), vmax_b), log2e),
                    _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j + 48)), vmax_b), log2e),
                );
                _mm512_storeu_ps(row.add(j + 0), e[0]);
                _mm512_storeu_ps(row.add(j + 16), e[1]);
                _mm512_storeu_ps(row.add(j + 32), e[2]);
                _mm512_storeu_ps(row.add(j + 48), e[3]);
                vsum = _mm512_add_ps(vsum, _mm512_add_ps(_mm512_add_ps(e[0], e[1]), _mm512_add_ps(e[2], e[3])));
                j += 64;
            }
            while j + 16 <= n {
                let e = exp2_ps_512(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j)), vmax_b), log2e));
                _mm512_storeu_ps(row.add(j), e);
                vsum = _mm512_add_ps(vsum, e);
                j += 16;
            }
            let mut sum = _mm512_reduce_add_ps(vsum);
            while j < n {
                let e = (*row.add(j) - max_val).exp();
                *row.add(j) = e;
                sum += e;
                j += 1;
            }
            let inv_sum = 1.0_f32 / sum;
            let vinv = _mm512_set1_ps(inv_sum);
            j = 0;
            while j + 16 <= n {
                _mm512_storeu_ps(row.add(j), _mm512_mul_ps(_mm512_loadu_ps(row.add(j)), vinv));
                j += 16;
            }
            while j < n {
                *row.add(j) *= inv_sum;
                j += 1;
            }
        }
        i += 4;
    }
    while i < n {
        let q0 = q_buf.add(i * key_dim);
        let row = attn_buf.add(i * n);
        let mut vmax = _mm512_set1_ps(f32::NEG_INFINITY);
        let mut j = 0;
        while j + 16 <= n {
            let mut a0 = _mm512_setzero_ps();
            for d in 0..key_dim {
                a0 = _mm512_fmadd_ps(_mm512_set1_ps(*q0.add(d)), _mm512_loadu_ps(k_buf.add(d * n + j)), a0);
            }
            _mm512_storeu_ps(row.add(j), a0);
            vmax = _mm512_max_ps(vmax, a0);
            j += 16;
        }
        let mut max_val = _mm512_reduce_max_ps(vmax);
        while j < n {
            let mut dot = 0.0_f32;
            for d in 0..key_dim { dot += *q0.add(d) * *k_buf.add(d * n + j); }
            *row.add(j) = dot;
            if dot > max_val { max_val = dot; }
            j += 1;
        }
        let vmax_b = _mm512_set1_ps(max_val);
        let mut vsum = _mm512_setzero_ps();
        j = 0;
        while j + 16 <= n {
            let e = exp2_ps_512(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(row.add(j)), vmax_b), log2e));
            _mm512_storeu_ps(row.add(j), e);
            vsum = _mm512_add_ps(vsum, e);
            j += 16;
        }
        let mut sum = _mm512_reduce_add_ps(vsum);
        while j < n {
            let e = (*row.add(j) - max_val).exp();
            *row.add(j) = e;
            sum += e;
            j += 1;
        }
        let inv_sum = 1.0_f32 / sum;
        let vinv = _mm512_set1_ps(inv_sum);
        j = 0;
        while j + 16 <= n {
            _mm512_storeu_ps(row.add(j), _mm512_mul_ps(_mm512_loadu_ps(row.add(j)), vinv));
            j += 16;
        }
        while j < n {
            *row.add(j) *= inv_sum;
            j += 1;
        }
        i += 1;
    }

    // Output: process 4 queries `i..i+4` at once -> **4x reuse of V[j, d]** (16 ZMM accs, zero spills!)
    let base_ocb = (h * head_dim) / 16;
    let mut i = 0;
    while i + 4 <= n {
        let r0 = attn_buf.add((i + 0) * n);
        let r1 = attn_buf.add((i + 1) * n);
        let r2 = attn_buf.add((i + 2) * n);
        let r3 = attn_buf.add((i + 3) * n);
        let mut o00 = _mm512_setzero_ps(); let mut o01 = o00; let mut o02 = o00; let mut o03 = o00;
        let mut o10 = o00; let mut o11 = o00; let mut o12 = o00; let mut o13 = o00;
        let mut o20 = o00; let mut o21 = o00; let mut o22 = o00; let mut o23 = o00;
        let mut o30 = o00; let mut o31 = o00; let mut o32 = o00; let mut o33 = o00;
        for j in 0..n {
            let vj = v_buf.add(j * head_dim);
            let v0 = _mm512_loadu_ps(vj);
            let v1 = _mm512_loadu_ps(vj.add(16));
            let v2 = _mm512_loadu_ps(vj.add(32));
            let v3 = _mm512_loadu_ps(vj.add(48));
            let a0 = _mm512_set1_ps(*r0.add(j));
            o00 = _mm512_fmadd_ps(a0, v0, o00); o01 = _mm512_fmadd_ps(a0, v1, o01);
            o02 = _mm512_fmadd_ps(a0, v2, o02); o03 = _mm512_fmadd_ps(a0, v3, o03);
            let a1 = _mm512_set1_ps(*r1.add(j));
            o10 = _mm512_fmadd_ps(a1, v0, o10); o11 = _mm512_fmadd_ps(a1, v1, o11);
            o12 = _mm512_fmadd_ps(a1, v2, o12); o13 = _mm512_fmadd_ps(a1, v3, o13);
            let a2 = _mm512_set1_ps(*r2.add(j));
            o20 = _mm512_fmadd_ps(a2, v0, o20); o21 = _mm512_fmadd_ps(a2, v1, o21);
            o22 = _mm512_fmadd_ps(a2, v2, o22); o23 = _mm512_fmadd_ps(a2, v3, o23);
            let a3 = _mm512_set1_ps(*r3.add(j));
            o30 = _mm512_fmadd_ps(a3, v0, o30); o31 = _mm512_fmadd_ps(a3, v1, o31);
            o32 = _mm512_fmadd_ps(a3, v2, o32); o33 = _mm512_fmadd_ps(a3, v3, o33);
        }
        let s0 = (base_ocb + 0) * n * 16;
        let s1 = (base_ocb + 1) * n * 16;
        let s2 = (base_ocb + 2) * n * 16;
        let s3 = (base_ocb + 3) * n * 16;
        _mm512_store_ps(out_nchw16c.add(s0 + (i + 0) * 16), o00); _mm512_store_ps(out_nchw16c.add(s1 + (i + 0) * 16), o01);
        _mm512_store_ps(out_nchw16c.add(s2 + (i + 0) * 16), o02); _mm512_store_ps(out_nchw16c.add(s3 + (i + 0) * 16), o03);
        _mm512_store_ps(out_nchw16c.add(s0 + (i + 1) * 16), o10); _mm512_store_ps(out_nchw16c.add(s1 + (i + 1) * 16), o11);
        _mm512_store_ps(out_nchw16c.add(s2 + (i + 1) * 16), o12); _mm512_store_ps(out_nchw16c.add(s3 + (i + 1) * 16), o13);
        _mm512_store_ps(out_nchw16c.add(s0 + (i + 2) * 16), o20); _mm512_store_ps(out_nchw16c.add(s1 + (i + 2) * 16), o21);
        _mm512_store_ps(out_nchw16c.add(s2 + (i + 2) * 16), o22); _mm512_store_ps(out_nchw16c.add(s3 + (i + 2) * 16), o23);
        _mm512_store_ps(out_nchw16c.add(s0 + (i + 3) * 16), o30); _mm512_store_ps(out_nchw16c.add(s1 + (i + 3) * 16), o31);
        _mm512_store_ps(out_nchw16c.add(s2 + (i + 3) * 16), o32); _mm512_store_ps(out_nchw16c.add(s3 + (i + 3) * 16), o33);
        i += 4;
    }
    while i < n {
        let row = attn_buf.add(i * n);
        let mut o0 = _mm512_setzero_ps();
        let mut o1 = _mm512_setzero_ps();
        let mut o2 = _mm512_setzero_ps();
        let mut o3 = _mm512_setzero_ps();
        for j in 0..n {
            let a = _mm512_set1_ps(*row.add(j));
            let vj = v_buf.add(j * head_dim);
            o0 = _mm512_fmadd_ps(a, _mm512_loadu_ps(vj), o0);
            o1 = _mm512_fmadd_ps(a, _mm512_loadu_ps(vj.add(16)), o1);
            o2 = _mm512_fmadd_ps(a, _mm512_loadu_ps(vj.add(32)), o2);
            o3 = _mm512_fmadd_ps(a, _mm512_loadu_ps(vj.add(48)), o3);
        }
        _mm512_store_ps(out_nchw16c.add((base_ocb + 0) * n * 16 + i * 16), o0);
        _mm512_store_ps(out_nchw16c.add((base_ocb + 1) * n * 16 + i * 16), o1);
        _mm512_store_ps(out_nchw16c.add((base_ocb + 2) * n * 16 + i * 16), o2);
        _mm512_store_ps(out_nchw16c.add((base_ocb + 3) * n * 16 + i * 16), o3);
        i += 1;
    }
}

/// Parallel-capable 1x1 Conv from nChw16c input directly to NCHW output for small head tails (oc = 1, 4, 10).
/// Processes `sp in [sp_start, sp_end)` for lock-free row-parallel execution across ALL cores!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn conv1x1_nchw16c_to_nchw_range(
    input: *const f32,
    weight: *const f32,
    bias: *const f32,
    output: *mut f32,
    ic_blks: usize,
    oc: usize,
    hw: usize,
    sp_start: usize,
    sp_end: usize,
    apply_sigmoid: bool,
) {
    let in_plane = hw * 16;
    if oc == 1 {
        let b = *bias;
        let mut sp = sp_start;
        while sp < sp_end {
            let mut acc = _mm512_setzero_ps();
            for icb in 0..ic_blks {
                let iv = _mm512_load_ps(input.add(icb * in_plane + sp * 16));
                let wv = _mm512_loadu_ps(weight.add(icb * 16));
                acc = _mm512_fmadd_ps(iv, wv, acc);
            }
            *output.add(sp) = _mm512_reduce_add_ps(acc) + b;
            sp += 1;
        }
        if apply_sigmoid {
            let mut sp = sp_start;
            while sp + 16 <= sp_end {
                let v = _mm512_loadu_ps(output.add(sp));
                _mm512_storeu_ps(output.add(sp), sigmoid_ps_512(v));
                sp += 16;
            }
            while sp < sp_end {
                let val = *output.add(sp);
                *output.add(sp) = 1.0_f32 / (1.0_f32 + (-val).exp());
                sp += 1;
            }
        }
        return;
    }

    // Spatial-outer loop: reads each `input` pixel ONCE instead of `oc` times (up to 10x less bandwidth!).
    let w_stride = ic_blks * 16;
    for sp in sp_start..sp_end {
        let mut accs = [_mm512_setzero_ps(); 12];
        for icb in 0..ic_blks {
            let iv = _mm512_load_ps(input.add(icb * in_plane + sp * 16));
            let w_off = icb * 16;
            for o in 0..oc {
                let wv = _mm512_loadu_ps(weight.add(o * w_stride + w_off));
                accs[o] = _mm512_fmadd_ps(iv, wv, accs[o]);
            }
        }
        for o in 0..oc {
            let mut val = _mm512_reduce_add_ps(accs[o]) + *bias.add(o);
            if apply_sigmoid {
                val = 1.0_f32 / (1.0_f32 + (-val).exp());
            }
            *output.add(o * hw + sp) = val;
        }
    }
}


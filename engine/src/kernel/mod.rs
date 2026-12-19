//! ALL `unsafe` code in the entire inference engine is strictly isolated inside `src/kernel/`.
//! Every other module (`weights.rs`, `yolo26s.rs`, `main.rs`) enforces `#![forbid(unsafe_code)]`.

pub mod affinity;
pub mod alloc;
pub mod conv_stem;
pub mod direct_asm;
pub mod dwconv3x3;
pub mod math;
pub mod ops;
pub mod pool;
pub mod winograd4x4;

pub use alloc::AlignedF32;
pub use pool::{Batch4Ctx, SpinBarrier, SpinPool};

std::thread_local! {
    // 2 * 9 * 320 * 16 f32 = 368 KB per thread (stays 100% inside Skylake-SP 1 MiB L2!)
    static TL_L0_STRIP: core::cell::RefCell<AlignedF32> =
        core::cell::RefCell::new(AlignedF32::zeros(2 * 9 * 320 * 16));
}

/// Fused L0 stem (3->32, 640->320, s2, SiLU) + L1 Conv (32->64, 320->160, s2, SiLU).
/// Eliminates the entire 13.1 MB intermediate L0 tensor (52.4 MB across 4 streams!).
#[inline]
pub fn fused_stem_l1_par(
    pool: &SpinPool,
    input: &[f32],
    stem_w: &[f32],
    stem_b: &[f32],
    l1_w: &[f32],
    l1_b: &[f32],
    output: &mut [f32],
    h: usize,
    w: usize,
) {
    let l1_oh = ((h + 1) / 2 + 1) / 2;
    let inp_p = input.as_ptr() as usize;
    let sw_p = stem_w.as_ptr() as usize;
    let sb_p = stem_b.as_ptr() as usize;
    let lw_p = l1_w.as_ptr() as usize;
    let lb_p = l1_b.as_ptr() as usize;
    let out_p = output.as_mut_ptr() as usize;

    let nt = pool.num_threads();
    if nt <= 1 {
        TL_L0_STRIP.with(|cell| {
            let mut buf = cell.borrow_mut();
            unsafe {
                conv_stem::fused_stem_l1_range(
                    inp_p as *const f32,
                    sw_p as *const f32,
                    sb_p as *const f32,
                    lw_p as *const f32,
                    lb_p as *const f32,
                    out_p as *mut f32,
                    buf.as_mut_slice().as_mut_ptr(),
                    h,
                    w,
                    0,
                    l1_oh,
                );
            }
        });
        return;
    }

    pool.parallel(&move |tid, n| {
        let rows_per = (l1_oh + n - 1) / n;
        let rs = tid * rows_per;
        let re = (rs + rows_per).min(l1_oh);
        if rs >= re {
            return;
        }
        TL_L0_STRIP.with(|cell| {
            let mut buf = cell.borrow_mut();
            unsafe {
                conv_stem::fused_stem_l1_range(
                    inp_p as *const f32,
                    sw_p as *const f32,
                    sb_p as *const f32,
                    lw_p as *const f32,
                    lb_p as *const f32,
                    out_p as *mut f32,
                    buf.as_mut_slice().as_mut_ptr(),
                    h,
                    w,
                    rs,
                    re,
                );
            }
        });
    });
}

/// Parallel ZERO-`pack_a` direct-`nChw16c` 1x1 Conv.
#[inline]
pub fn direct_conv1x1_par(
    pool: &SpinPool,
    input: &[f32],
    b_packed: &[f32],
    bias: &[f32],
    output: &mut [f32],
    residual: Option<&[f32]>,
    ic_blks: usize,
    oc_blks: usize,
    hw: usize,
    apply_silu: bool,
) {
    let n_groups = (oc_blks + 3) / 4;
    let nt = pool.num_threads();
    let inp_p = input.as_ptr() as usize;
    let b_p = b_packed.as_ptr() as usize;
    let bi_p = bias.as_ptr() as usize;
    let out_p = output.as_mut_ptr() as usize;
    let res_p = residual.map_or(0usize, |s| s.as_ptr() as usize);

    if nt <= 1 {
        unsafe {
            direct_asm::direct_conv1x1_tile(
                inp_p as *const f32,
                b_p as *const f32,
                bi_p as *const f32,
                out_p as *mut f32,
                res_p as *const f32,
                ic_blks,
                oc_blks,
                hw,
                0,
                n_groups,
                0,
                hw,
                apply_silu,
            );
        }
        return;
    }

    if n_groups < nt {
        let tiles = (hw + 11) / 12;
        pool.parallel(&move |tid, n| {
            let t_per = (tiles + n - 1) / n;
            let sp_s = (tid * t_per) * 12;
            let sp_e = ((tid + 1) * t_per * 12).min(hw);
            if sp_s >= sp_e {
                return;
            }
            unsafe {
                direct_asm::direct_conv1x1_tile(
                    inp_p as *const f32,
                    b_p as *const f32,
                    bi_p as *const f32,
                    out_p as *mut f32,
                    res_p as *const f32,
                    ic_blks,
                    oc_blks,
                    hw,
                    0,
                    n_groups,
                    sp_s,
                    sp_e,
                    apply_silu,
                );
            }
        });
    } else {
        pool.parallel(&move |tid, n| {
            let g_per = (n_groups + n - 1) / n;
            let g_s = tid * g_per;
            let g_e = (g_s + g_per).min(n_groups);
            if g_s >= g_e {
                return;
            }
            unsafe {
                direct_asm::direct_conv1x1_tile(
                    inp_p as *const f32,
                    b_p as *const f32,
                    bi_p as *const f32,
                    out_p as *mut f32,
                    res_p as *const f32,
                    ic_blks,
                    oc_blks,
                    hw,
                    g_s,
                    g_e,
                    0,
                    hw,
                    apply_silu,
                );
            }
        });
    }
}

/// Parallel ZERO-`pack_a` direct-`nChw16c` 3x3 (stride 1 or 2, pad 1) Conv.
#[inline]
pub fn direct_conv3x3_par(
    pool: &SpinPool,
    input: &[f32],
    b_packed: &[f32],
    bias: &[f32],
    output: &mut [f32],
    residual: Option<&[f32]>,
    ic_blks: usize,
    oc_blks: usize,
    h: usize,
    w: usize,
    stride: usize,
    apply_silu: bool,
) {
    let oh_total = if stride == 1 { h } else { (h + 1) / 2 };
    let n_groups = (oc_blks + 3) / 4;
    let nt = pool.num_threads();
    let inp_p = input.as_ptr() as usize;
    let b_p = b_packed.as_ptr() as usize;
    let bi_p = bias.as_ptr() as usize;
    let out_p = output.as_mut_ptr() as usize;
    let res_p = residual.map_or(0usize, |s| s.as_ptr() as usize);

    if nt <= 1 {
        unsafe {
            direct_asm::direct_conv3x3_tile(
                inp_p as *const f32,
                b_p as *const f32,
                bi_p as *const f32,
                out_p as *mut f32,
                res_p as *const f32,
                ic_blks,
                oc_blks,
                h,
                w,
                stride,
                0,
                n_groups,
                0,
                oh_total,
                apply_silu,
            );
        }
        return;
    }

    if n_groups < nt {
        pool.parallel(&move |tid, n| {
            let chunk = (oh_total + n - 1) / n;
            let oh_s = tid * chunk;
            let oh_e = (oh_s + chunk).min(oh_total);
            if oh_s >= oh_e {
                return;
            }
            unsafe {
                direct_asm::direct_conv3x3_tile(
                    inp_p as *const f32,
                    b_p as *const f32,
                    bi_p as *const f32,
                    out_p as *mut f32,
                    res_p as *const f32,
                    ic_blks,
                    oc_blks,
                    h,
                    w,
                    stride,
                    0,
                    n_groups,
                    oh_s,
                    oh_e,
                    apply_silu,
                );
            }
        });
    } else {
        pool.parallel(&move |tid, n| {
            let g_per = (n_groups + n - 1) / n;
            let g_s = tid * g_per;
            let g_e = (g_s + g_per).min(n_groups);
            if g_s >= g_e {
                return;
            }
            unsafe {
                direct_asm::direct_conv3x3_tile(
                    inp_p as *const f32,
                    b_p as *const f32,
                    bi_p as *const f32,
                    out_p as *mut f32,
                    res_p as *const f32,
                    ic_blks,
                    oc_blks,
                    h,
                    w,
                    stride,
                    g_s,
                    g_e,
                    0,
                    oh_total,
                    apply_silu,
                );
            }
        });
    }
}

/// L2-weight-sharing 4-frame `1x1` Conv: when weights >= 950 KB and `n_groups` is divisible by 4,
/// each physical core pins its own weight panel(s) in private 1 MiB L2 and executes all 4 frames on them!
#[inline]
pub fn direct_conv1x1_b4(
    ctx: &Batch4Ctx,
    tid: usize,
    input: &[f32],
    b_packed: &[f32],
    bias: &[f32],
    output: &mut [f32],
    residual: Option<&[f32]>,
    ic_blks: usize,
    oc_blks: usize,
    hw: usize,
    apply_silu: bool,
) {
    let n_groups = (oc_blks + 3) / 4;
    let inp_p = input.as_ptr() as usize;
    let out_p = output.as_mut_ptr() as usize;
    let res_p = residual.map_or(0usize, |s| s.as_ptr() as usize);

    let frames = ctx.publish_and_gather(tid, inp_p, out_p, res_p);
    let n = ctx.num_streams();
    let g_per = n_groups / n;
    let gs = tid * g_per;
    let ge = gs + g_per;
    let b_p = b_packed.as_ptr();
    let bi_p = bias.as_ptr();
    for g in gs..ge {
        for f in 0..4 {
            let (fi, fo, fr) = frames[f];
            unsafe {
                direct_asm::direct_conv1x1_tile(
                    fi as *const f32,
                    b_p,
                    bi_p,
                    fo as *mut f32,
                    fr as *const f32,
                    ic_blks,
                    oc_blks,
                    hw,
                    g,
                    g + 1,
                    0,
                    hw,
                    apply_silu,
                );
            }
        }
    }
    ctx.barrier();
}

/// L2-weight-sharing 4-frame `3x3` Conv: each physical core pins its own 576 KB weight panel in private
/// 1 MiB L2 and runs all 4 frames through it (measured **-10.9%** on `L5`!).
#[inline]
pub fn direct_conv3x3_b4(
    ctx: &Batch4Ctx,
    tid: usize,
    input: &[f32],
    b_packed: &[f32],
    bias: &[f32],
    output: &mut [f32],
    residual: Option<&[f32]>,
    ic_blks: usize,
    oc_blks: usize,
    h: usize,
    w: usize,
    stride: usize,
    apply_silu: bool,
) {
    let n_groups = (oc_blks + 3) / 4;
    let oh_total = if stride == 1 { h } else { (h + 1) / 2 };
    let inp_p = input.as_ptr() as usize;
    let out_p = output.as_mut_ptr() as usize;
    let res_p = residual.map_or(0usize, |s| s.as_ptr() as usize);

    let frames = ctx.publish_and_gather(tid, inp_p, out_p, res_p);
    let n = ctx.num_streams();
    let g_per = n_groups / n;
    let gs = tid * g_per;
    let ge = gs + g_per;
    let b_p = b_packed.as_ptr();
    let bi_p = bias.as_ptr();
    for g in gs..ge {
        for f in 0..4 {
            let (fi, fo, fr) = frames[f];
            unsafe {
                direct_asm::direct_conv3x3_tile(
                    fi as *const f32,
                    b_p,
                    bi_p,
                    fo as *mut f32,
                    fr as *const f32,
                    ic_blks,
                    oc_blks,
                    h,
                    w,
                    stride,
                    g,
                    g + 1,
                    0,
                    oh_total,
                    apply_silu,
                );
            }
        }
    }
    ctx.barrier();
}

/// Parallel safe wrapper: Depthwise 3x3 stride=1 pad=1 in nChw16c.
#[inline]
pub fn dwconv3x3_s1p1_nchw16c_par(
    pool: &SpinPool,
    input: &[f32],
    weight_packed: &[f32],
    bias: &[f32],
    output: &mut [f32],
    h: usize,
    w: usize,
    c_blks: usize,
    apply_silu: bool,
) {
    let nt = pool.num_threads();
    let inp_p = input.as_ptr() as usize;
    let w_p = weight_packed.as_ptr() as usize;
    let b_p = bias.as_ptr() as usize;
    let out_p = output.as_mut_ptr() as usize;
    if nt <= 1 || c_blks <= 1 {
        unsafe {
            dwconv3x3::dwconv3x3_s1p1_nchw16c_range(
                inp_p as *const f32,
                w_p as *const f32,
                b_p as *const f32,
                out_p as *mut f32,
                h,
                w,
                0,
                c_blks,
                apply_silu,
            );
        }
        return;
    }
    pool.parallel(&move |tid, n| {
        let chunk = (c_blks + n - 1) / n;
        let cs = tid * chunk;
        let ce = (cs + chunk).min(c_blks);
        if cs >= ce {
            return;
        }
        unsafe {
            dwconv3x3::dwconv3x3_s1p1_nchw16c_range(
                inp_p as *const f32,
                w_p as *const f32,
                b_p as *const f32,
                out_p as *mut f32,
                h,
                w,
                cs,
                ce,
                apply_silu,
            );
        }
    });
}

/// Safe wrapper: elementwise residual add in-place.
#[inline]
pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
    let len = dst.len().min(src.len());
    unsafe {
        ops::add_inplace_512(dst.as_mut_ptr(), src.as_ptr(), len);
    }
}

/// Safe wrapper: 2x nearest upsample in nChw16c.
#[inline]
pub fn upsample_2x_nchw16c(input: &[f32], output: &mut [f32], c_blks: usize, h: usize, w: usize) {
    unsafe {
        ops::upsample_2x_nchw16c(input.as_ptr(), output.as_mut_ptr(), c_blks, h, w);
    }
}

/// Safe wrapper: separable 5x5 maxpool stride=1 pad=2 in nChw16c.
#[inline]
pub fn maxpool5x5_s1p2_nchw16c(
    input: &[f32],
    tmp: &mut [f32],
    output: &mut [f32],
    c_blks: usize,
    h: usize,
    w: usize,
) {
    unsafe {
        ops::maxpool5x5_s1p2_nchw16c(
            input.as_ptr(),
            tmp.as_mut_ptr(),
            output.as_mut_ptr(),
            c_blks,
            h,
            w,
        );
    }
}

/// Parallel multi-head self-attention core across heads (`num_heads = 4`).
#[inline]
pub fn attention_core_nchw16c_par(
    pool: &SpinPool,
    qkv: &[f32],
    v_nchw16c: &mut [f32],
    out_nchw16c: &mut [f32],
    attn_buf: &mut [f32], // [num_heads * n * n]
    q_buf: &mut [f32],    // [num_heads * n * key_dim]
    k_buf: &mut [f32],    // [num_heads * n * key_dim]
    v_buf: &mut [f32],    // [num_heads * n * head_dim]
    num_heads: usize,
    key_dim: usize,
    head_dim: usize,
    n: usize,
    scale: f32,
) {
    let qkv_p = qkv.as_ptr() as usize;
    let vn_p = v_nchw16c.as_mut_ptr() as usize;
    let out_p = out_nchw16c.as_mut_ptr() as usize;
    let a_p = attn_buf.as_mut_ptr() as usize;
    let q_p = q_buf.as_mut_ptr() as usize;
    let k_p = k_buf.as_mut_ptr() as usize;
    let v_p = v_buf.as_mut_ptr() as usize;
    let a_stride = n * n;
    let qk_stride = n * key_dim;
    let v_stride = n * head_dim;

    pool.parallel(&move |tid, nt| {
        let mut h = tid;
        while h < num_heads {
            unsafe {
                ops::attention_single_head_nchw16c(
                    qkv_p as *const f32,
                    vn_p as *mut f32,
                    out_p as *mut f32,
                    (a_p as *mut f32).add(h * a_stride),
                    (q_p as *mut f32).add(h * qk_stride),
                    (k_p as *mut f32).add(h * qk_stride),
                    (v_p as *mut f32).add(h * v_stride),
                    h,
                    key_dim,
                    head_dim,
                    n,
                    scale,
                );
            }
            h += nt;
        }
    });
}

/// Parallel safe wrapper: 1x1 head tail conv from nChw16c to plain NCHW.
#[inline]
pub fn conv1x1_nchw16c_to_nchw_par(
    pool: &SpinPool,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    output: &mut [f32],
    ic_blks: usize,
    oc: usize,
    hw: usize,
    apply_sigmoid: bool,
) {
    let nt = pool.num_threads();
    let inp_p = input.as_ptr() as usize;
    let w_p = weight.as_ptr() as usize;
    let b_p = bias.as_ptr() as usize;
    let out_p = output.as_mut_ptr() as usize;
    if nt <= 1 || hw < 1024 {
        unsafe {
            ops::conv1x1_nchw16c_to_nchw_range(
                inp_p as *const f32,
                w_p as *const f32,
                b_p as *const f32,
                out_p as *mut f32,
                ic_blks,
                oc,
                hw,
                0,
                hw,
                apply_sigmoid,
            );
        }
        return;
    }
    pool.parallel(&move |tid, n| {
        let chunk = (hw + n - 1) / n;
        let sp_s = tid * chunk;
        let sp_e = (sp_s + chunk).min(hw);
        if sp_s >= sp_e {
            return;
        }
        unsafe {
            ops::conv1x1_nchw16c_to_nchw_range(
                inp_p as *const f32,
                w_p as *const f32,
                b_p as *const f32,
                out_p as *mut f32,
                ic_blks,
                oc,
                hw,
                sp_s,
                sp_e,
                apply_sigmoid,
            );
        }
    });
}

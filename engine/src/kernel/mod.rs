//! ALL `unsafe` code in the entire inference engine is strictly isolated inside `src/kernel/`.
//! Every other module (`weights.rs`, `yolo26s.rs`, `main.rs`) enforces `#![forbid(unsafe_code)]`.

pub mod affinity;
pub mod alloc;
pub mod conv_stem;
pub mod direct;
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

/// Zero-overhead parallel scheduler: splits along `oc_grp` when there are enough groups for all
/// threads, otherwise splits spatially in multiples of `sp_align` so NO core ever idles.
#[inline]
fn par_groups_or_spatial<F: Fn(usize, usize, usize, usize) + Sync>(
    pool: &SpinPool,
    n_groups: usize,
    sp_total: usize,
    sp_align: usize,
    f: F,
) {
    let nt = pool.num_threads();
    if nt <= 1 {
        f(0, n_groups, 0, sp_total);
        return;
    }
    if n_groups < nt {
        let units = (sp_total + sp_align - 1) / sp_align;
        pool.parallel(&|tid, n| {
            let per = (units + n - 1) / n;
            let s = tid * per * sp_align;
            let e = ((tid + 1) * per * sp_align).min(sp_total);
            if s < e {
                f(0, n_groups, s, e);
            }
        });
    } else {
        pool.parallel(&|tid, n| {
            let per = (n_groups + n - 1) / n;
            let gs = tid * per;
            let ge = (gs + per).min(n_groups);
            if gs < ge {
                f(gs, ge, 0, sp_total);
            }
        });
    }
}

/// Zero-overhead 4-stream L2-weight-sharing scheduler: each physical core pins its own
/// output-channel group panel(s) in private 1 MiB L2 and executes all 4 frames through them.
#[inline]
fn b4_groups<F: Fn(usize, (usize, usize, usize))>(
    ctx: &Batch4Ctx,
    tid: usize,
    n_groups: usize,
    inp: usize,
    out: usize,
    aux: usize,
    f: F,
) {
    let frames = ctx.publish_and_gather(tid, inp, out, aux);
    let g_per = n_groups / ctx.num_streams();
    let gs = tid * g_per;
    let ge = gs + g_per;
    for g in gs..ge {
        for &frame in &frames {
            f(g, frame);
        }
    }
    ctx.barrier();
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
    let (inp_p, sw_p, sb_p) = (input.as_ptr() as usize, stem_w.as_ptr() as usize, stem_b.as_ptr() as usize);
    let (lw_p, lb_p, out_p) = (l1_w.as_ptr() as usize, l1_b.as_ptr() as usize, output.as_mut_ptr() as usize);

    let run = |rs: usize, re: usize| {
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
    };

    if pool.num_threads() <= 1 {
        run(0, l1_oh);
        return;
    }
    pool.parallel(&|tid, n| {
        let per = (l1_oh + n - 1) / n;
        let rs = tid * per;
        let re = (rs + per).min(l1_oh);
        if rs < re {
            run(rs, re);
        }
    });
}

/// Parallel algebraically factored **`Up2(A @ W_a) + B @ W_b + bias -> SiLU`** (`oc_blks % 4 == 0`).
/// Cuts `up`-branch FLOPs by **4.0x** (saves **629.1 MFLOPs/frame** across `L13.cv1` & `L16.cv1`!)
/// and splits along `iy` rows so ALL physical/HT cores stay 100% busy.
#[inline]
pub fn direct_conv1x1_up2_split_par(
    pool: &SpinPool,
    up_a: &[f32],
    ic_a: usize,
    h_up: usize,
    w_up: usize,
    skip_b: &[f32],
    ic_b: usize,
    w_a_packed: &[f32],
    w_b_packed: &[f32],
    bias: &[f32],
    output: &mut [f32],
    oc_blks: usize,
) {
    let n_groups = oc_blks / 4;
    let (ua_p, sb_p) = (up_a.as_ptr() as usize, skip_b.as_ptr() as usize);
    let (wa_p, wb_p, bi_p) = (w_a_packed.as_ptr() as usize, w_b_packed.as_ptr() as usize, bias.as_ptr() as usize);
    let out_p = output.as_mut_ptr() as usize;

    let run = |rs: usize, re: usize| unsafe {
        direct::direct_conv1x1_up2_split_tile(
            ua_p as *const f32,
            ic_a,
            h_up,
            w_up,
            sb_p as *const f32,
            ic_b,
            wa_p as *const f32,
            wb_p as *const f32,
            bi_p as *const f32,
            out_p as *mut f32,
            oc_blks,
            0,
            n_groups,
            rs,
            re,
        );
    };

    if pool.num_threads() <= 1 {
        run(0, h_up);
        return;
    }
    pool.parallel(&|tid, n| {
        let per = (h_up + n - 1) / n;
        let rs = tid * per;
        let re = (rs + per).min(h_up);
        if rs < re {
            run(rs, re);
        }
    });
}

/// Parallel ZERO-copy `Concat(inp_a, inp_b) + 1x1 Conv + SiLU` (`oc_blks % 4 == 0`).
#[inline]
pub fn direct_conv1x1_concat_par(
    pool: &SpinPool,
    inp_a: &[f32],
    ic_a: usize,
    inp_b: &[f32],
    ic_b: usize,
    b_packed: &[f32],
    bias: &[f32],
    output: &mut [f32],
    oc_blks: usize,
    hw: usize,
) {
    let (ia_p, ib_p) = (inp_a.as_ptr() as usize, inp_b.as_ptr() as usize);
    let (b_p, bi_p, out_p) = (b_packed.as_ptr() as usize, bias.as_ptr() as usize, output.as_mut_ptr() as usize);
    par_groups_or_spatial(pool, oc_blks / 4, hw, 6, |gs, ge, sp_s, sp_e| unsafe {
        direct::direct_conv1x1_concat_tile(
            ia_p as *const f32,
            ic_a,
            ib_p as *const f32,
            ic_b,
            b_p as *const f32,
            bi_p as *const f32,
            out_p as *mut f32,
            oc_blks,
            hw,
            gs,
            ge,
            sp_s,
            sp_e,
        );
    });
}

/// Parallel ZERO-`pack_a` direct-`nChw16c` **IN-PLACE residual** 1x1 Conv (`x = x + conv1x1(inp)`).
/// Safe & race-free because `direct_1x1_6x4_res` finishes reading `inp` before touching `x`!
#[inline]
pub fn direct_conv1x1_add_inplace_par(
    pool: &SpinPool,
    input: &[f32],
    b_packed: &[f32],
    bias: &[f32],
    x_inplace: &mut [f32],
    ic_blks: usize,
    oc_blks: usize,
    hw: usize,
    apply_silu: bool,
) {
    let (inp_p, b_p, bi_p) = (input.as_ptr() as usize, b_packed.as_ptr() as usize, bias.as_ptr() as usize);
    let x_p = x_inplace.as_mut_ptr() as usize;
    par_groups_or_spatial(pool, (oc_blks + 3) / 4, hw, 6, |gs, ge, sp_s, sp_e| unsafe {
        direct::direct_conv1x1_tile(
            inp_p as *const f32,
            b_p as *const f32,
            bi_p as *const f32,
            x_p as *mut f32,
            x_p as *const f32,
            ic_blks,
            oc_blks,
            hw,
            gs,
            ge,
            sp_s,
            sp_e,
            apply_silu,
        );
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
    let (inp_p, b_p, bi_p) = (input.as_ptr() as usize, b_packed.as_ptr() as usize, bias.as_ptr() as usize);
    let out_p = output.as_mut_ptr() as usize;
    let res_p = residual.map_or(0usize, |s| s.as_ptr() as usize);
    par_groups_or_spatial(pool, (oc_blks + 3) / 4, hw, 12, |gs, ge, sp_s, sp_e| unsafe {
        direct::direct_conv1x1_tile(
            inp_p as *const f32,
            b_p as *const f32,
            bi_p as *const f32,
            out_p as *mut f32,
            res_p as *const f32,
            ic_blks,
            oc_blks,
            hw,
            gs,
            ge,
            sp_s,
            sp_e,
            apply_silu,
        );
    });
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
    let (inp_p, b_p, bi_p) = (input.as_ptr() as usize, b_packed.as_ptr() as usize, bias.as_ptr() as usize);
    let out_p = output.as_mut_ptr() as usize;
    let res_p = residual.map_or(0usize, |s| s.as_ptr() as usize);
    par_groups_or_spatial(pool, (oc_blks + 3) / 4, oh_total, 1, |gs, ge, oh_s, oh_e| unsafe {
        direct::direct_conv3x3_tile(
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
            gs,
            ge,
            oh_s,
            oh_e,
            apply_silu,
        );
    });
}

/// L2-weight-sharing 4-frame ZERO-copy `Concat(inp_a, inp_b) + 1x1 Conv + SiLU` (for `L21+L22.cv1`).
#[inline]
pub fn direct_conv1x1_concat_b4(
    ctx: &Batch4Ctx,
    tid: usize,
    inp_a: &[f32],
    ic_a: usize,
    inp_b: &[f32],
    ic_b: usize,
    b_packed: &[f32],
    bias: &[f32],
    output: &mut [f32],
    oc_blks: usize,
    hw: usize,
) {
    let (b_p, bi_p) = (b_packed.as_ptr(), bias.as_ptr());
    b4_groups(
        ctx,
        tid,
        oc_blks / 4,
        inp_a.as_ptr() as usize,
        output.as_mut_ptr() as usize,
        inp_b.as_ptr() as usize,
        |g, (fia, fo, fib)| unsafe {
            direct::direct_conv1x1_concat_tile(
                fia as *const f32,
                ic_a,
                fib as *const f32,
                ic_b,
                b_p,
                bi_p,
                fo as *mut f32,
                oc_blks,
                hw,
                g,
                g + 1,
                0,
                hw,
            );
        },
    );
}

/// L2-weight-sharing 4-frame `1x1` Conv.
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
    let (b_p, bi_p) = (b_packed.as_ptr(), bias.as_ptr());
    let res_p = residual.map_or(0usize, |s| s.as_ptr() as usize);
    b4_groups(
        ctx,
        tid,
        (oc_blks + 3) / 4,
        input.as_ptr() as usize,
        output.as_mut_ptr() as usize,
        res_p,
        |g, (fi, fo, fr)| unsafe {
            direct::direct_conv1x1_tile(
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
        },
    );
}

/// L2-weight-sharing 4-frame `3x3` Conv.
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
    let oh_total = if stride == 1 { h } else { (h + 1) / 2 };
    let (b_p, bi_p) = (b_packed.as_ptr(), bias.as_ptr());
    let res_p = residual.map_or(0usize, |s| s.as_ptr() as usize);
    b4_groups(
        ctx,
        tid,
        (oc_blks + 3) / 4,
        input.as_ptr() as usize,
        output.as_mut_ptr() as usize,
        res_p,
        |g, (fi, fo, fr)| unsafe {
            direct::direct_conv3x3_tile(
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
        },
    );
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
    let (inp_p, w_p, b_p) = (input.as_ptr() as usize, weight_packed.as_ptr() as usize, bias.as_ptr() as usize);
    let out_p = output.as_mut_ptr() as usize;
    let run = |cs: usize, ce: usize| unsafe {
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
    };
    if pool.num_threads() <= 1 || c_blks <= 1 {
        run(0, c_blks);
        return;
    }
    pool.parallel(&|tid, n| {
        let per = (c_blks + n - 1) / n;
        let cs = tid * per;
        let ce = (cs + per).min(c_blks);
        if cs < ce {
            run(cs, ce);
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
    attn_buf: &mut [f32],
    q_buf: &mut [f32],
    k_buf: &mut [f32],
    v_buf: &mut [f32],
    num_heads: usize,
    key_dim: usize,
    head_dim: usize,
    n: usize,
    scale: f32,
) {
    let (qkv_p, vn_p, out_p) = (qkv.as_ptr() as usize, v_nchw16c.as_mut_ptr() as usize, out_nchw16c.as_mut_ptr() as usize);
    let (a_p, q_p, k_p, v_p) = (attn_buf.as_mut_ptr() as usize, q_buf.as_mut_ptr() as usize, k_buf.as_mut_ptr() as usize, v_buf.as_mut_ptr() as usize);
    let (a_stride, qk_stride, v_stride) = (n * n, n * key_dim, n * head_dim);

    pool.parallel(&|tid, nt| {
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
    let (inp_p, w_p, b_p) = (input.as_ptr() as usize, weight.as_ptr() as usize, bias.as_ptr() as usize);
    let out_p = output.as_mut_ptr() as usize;
    let run = |sp_s: usize, sp_e: usize| unsafe {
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
    };
    if pool.num_threads() <= 1 || hw < 1024 {
        run(0, hw);
        return;
    }
    pool.parallel(&|tid, n| {
        let per = (hw + n - 1) / n;
        let sp_s = tid * per;
        let sp_e = (sp_s + per).min(hw);
        if sp_s < sp_e {
            run(sp_s, sp_e);
        }
    });
}

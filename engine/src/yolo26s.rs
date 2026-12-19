#![forbid(unsafe_code)]

use crate::kernel::{
    self, add_inplace, maxpool5x5_s1p2_nchw16c, AlignedF32, Batch4Ctx, SpinPool,
};
use crate::weights::RawWeights;

/// Minimum packed weight sizes (bytes) to engage 4-frame L2 weight sharing (`BATCH4-L2`).
const B4_MIN_C3X3_BYTES: usize = 1_500_000;
const B4_MIN_C1X1_BYTES: usize = 950_000;
/// `1 / sqrt(key_dim)` for `key_dim = 32` in C2PSA multi-head self-attention.
const ATTN_SCALE: f32 = 0.1767766952966369_f32;

#[derive(Clone, Copy)]
enum ConvKind {
    C1x1,
    C3x3(usize), // stride
    Wino4x4,     // Winograd F(4x4, 3x3) stride=1 pad=1 (4.0x fewer FLOPs!)
}

struct ConvLayer {
    kind: ConvKind,
    ic_blks: usize,
    oc_blks: usize,
    w: AlignedF32,
    b: AlignedF32,
}

impl ConvLayer {
    fn load_1x1(rw: &RawWeights, prefix: &str) -> Self {
        let (ic_blks, oc_blks, w) = rw.pack_conv1x1_sgemm(&format!("{}.conv.weight", prefix));
        let b = rw.pack_bias(&format!("{}.conv.bias", prefix));
        Self {
            kind: ConvKind::C1x1,
            ic_blks,
            oc_blks,
            w,
            b,
        }
    }

    fn load_3x3(rw: &RawWeights, prefix: &str, stride: usize) -> Self {
        if stride == 1 {
            let (ic_blks, oc_blks, w) = rw.pack_conv3x3_winograd4x4(&format!("{}.conv.weight", prefix));
            let b = rw.pack_bias(&format!("{}.conv.bias", prefix));
            return Self {
                kind: ConvKind::Wino4x4,
                ic_blks,
                oc_blks,
                w,
                b,
            };
        }
        let (ic_blks, oc_blks, w) = rw.pack_conv3x3_sgemm(&format!("{}.conv.weight", prefix));
        let b = rw.pack_bias(&format!("{}.conv.bias", prefix));
        Self {
            kind: ConvKind::C3x3(stride),
            ic_blks,
            oc_blks,
            w,
            b,
        }
    }
}

struct Up2SplitConv1x1 {
    oc_blks: usize,
    w_up: AlignedF32,
    w_skip: AlignedF32,
    b: AlignedF32,
}

impl Up2SplitConv1x1 {
    fn load(rw: &RawWeights, prefix: &str, ic_up_blks: usize, ic_skip_blks: usize) -> Self {
        let (oc_blks, w_up, w_skip) =
            rw.pack_conv1x1_split_sgemm(&format!("{}.conv.weight", prefix), ic_up_blks, ic_skip_blks);
        let b = rw.pack_bias(&format!("{}.conv.bias", prefix));
        Self { oc_blks, w_up, w_skip, b }
    }
}

struct DWConvLayer {
    c_blks: usize,
    w: AlignedF32,
    b: AlignedF32,
}

impl DWConvLayer {
    fn load(rw: &RawWeights, prefix: &str) -> Self {
        let (c_blks, w) = rw.pack_dwconv3x3(&format!("{}.conv.weight", prefix));
        let b = rw.pack_bias(&format!("{}.conv.bias", prefix));
        Self { c_blks, w, b }
    }
}

struct PlainConv1x1 {
    ic_blks: usize,
    w: AlignedF32,
    b: AlignedF32,
}

impl PlainConv1x1 {
    fn load(rw: &RawWeights, prefix: &str) -> Self {
        let (shape, _) = rw.get_f32(&format!("{}.weight", prefix));
        let ic_blks = shape[1] / 16;
        let w = rw.pack_plain(&format!("{}.weight", prefix));
        let b = rw.pack_bias(&format!("{}.bias", prefix));
        Self { ic_blks, w, b }
    }
}

struct Bottleneck {
    cv1: ConvLayer, // 3x3 s1
    cv2: ConvLayer, // 3x3 s1
    add: bool,
}

impl Bottleneck {
    fn load(rw: &RawWeights, prefix: &str, add: bool) -> Self {
        Self {
            cv1: ConvLayer::load_3x3(rw, &format!("{}.cv1", prefix), 1),
            cv2: ConvLayer::load_3x3(rw, &format!("{}.cv2", prefix), 1),
            add,
        }
    }
}

struct C3k {
    cv1: ConvLayer, // 1x1
    cv2: ConvLayer, // 1x1
    cv3: ConvLayer, // 1x1
    m0: Bottleneck,
    m1: Bottleneck,
}

impl C3k {
    fn load(rw: &RawWeights, prefix: &str) -> Self {
        Self {
            cv1: ConvLayer::load_1x1(rw, &format!("{}.cv1", prefix)),
            cv2: ConvLayer::load_1x1(rw, &format!("{}.cv2", prefix)),
            cv3: ConvLayer::load_1x1(rw, &format!("{}.cv3", prefix)),
            m0: Bottleneck::load(rw, &format!("{}.m.0", prefix), true),
            m1: Bottleneck::load(rw, &format!("{}.m.1", prefix), true),
        }
    }
}

struct PSABlock {
    qkv: ConvLayer,  // 1x1: 256 -> 512, no act
    proj: ConvLayer, // 1x1: 256 -> 256, no act
    pe: DWConvLayer, // dw 3x3: 256 -> 256, no act
    ffn0: ConvLayer, // 1x1: 256 -> 512, SiLU
    ffn1: ConvLayer, // 1x1: 512 -> 256, no act
}

impl PSABlock {
    fn load(rw: &RawWeights, prefix: &str) -> Self {
        Self {
            qkv: ConvLayer::load_1x1(rw, &format!("{}.attn.qkv", prefix)),
            proj: ConvLayer::load_1x1(rw, &format!("{}.attn.proj", prefix)),
            pe: DWConvLayer::load(rw, &format!("{}.attn.pe", prefix)),
            ffn0: ConvLayer::load_1x1(rw, &format!("{}.ffn.0", prefix)),
            ffn1: ConvLayer::load_1x1(rw, &format!("{}.ffn.1", prefix)),
        }
    }
}

struct HeadBranch {
    cv2_0: ConvLayer,
    cv2_1: ConvLayer,
    cv2_2: PlainConv1x1,
    cv3_0_dw: DWConvLayer,
    cv3_0_pw: ConvLayer,
    cv3_1_dw: DWConvLayer,
    cv3_1_pw: ConvLayer,
    cv3_2: PlainConv1x1,
    cv4_0: ConvLayer,
    cv4_1: ConvLayer,
    cv4_kpts: PlainConv1x1,
}

pub struct Yolo26sWeights {
    stem_w: AlignedF32,
    stem_b: AlignedF32,
    l1: ConvLayer,
    // L2: C3k2 (Bottleneck)
    l2_cv1: ConvLayer,
    l2_m0: Bottleneck,
    l2_cv2: ConvLayer,
    l3: ConvLayer,
    // L4: C3k2 (Bottleneck)
    l4_cv1: ConvLayer,
    l4_m0: Bottleneck,
    l4_cv2: ConvLayer,
    l5: ConvLayer,
    // L6: C3k2 (C3k)
    l6_cv1: ConvLayer,
    l6_m0: C3k,
    l6_cv2: ConvLayer,
    l7: ConvLayer,
    // L8: C3k2 (C3k)
    l8_cv1: ConvLayer,
    l8_m0: C3k,
    l8_cv2: ConvLayer,
    // L9: SPPF
    l9_cv1: ConvLayer,
    l9_cv2: ConvLayer,
    // L10: C2PSA
    l10_cv1: ConvLayer,
    l10_m0: PSABlock,
    l10_cv2: ConvLayer,
    // L13: C3k2 (C3k)
    l13_cv1: Up2SplitConv1x1,
    l13_m0: C3k,
    l13_cv2: ConvLayer,
    // L16: C3k2 (C3k)
    l16_cv1: Up2SplitConv1x1,
    l16_m0: C3k,
    l16_cv2: ConvLayer,
    // L17: Conv 3x3 s2
    l17: ConvLayer,
    // L19: C3k2 (C3k)
    l19_cv1: ConvLayer,
    l19_m0: C3k,
    l19_cv2: ConvLayer,
    // L20: Conv 3x3 s2
    l20: ConvLayer,
    // L22: C3k2 (Bottleneck + PSABlock)
    l22_cv1: ConvLayer,
    l22_b0: Bottleneck,
    l22_psa: PSABlock,
    l22_cv2: ConvLayer,
    // L23: Pose26 head (3 scales: 80x80, 40x40, 20x20)
    head: [HeadBranch; 3],
}

impl Yolo26sWeights {
    pub fn load(rw: &RawWeights) -> Self {
        let load_head = |i: usize| {
            HeadBranch {
                cv2_0: ConvLayer::load_3x3(rw, &format!("model.23.cv2.{}.0", i), 1),
                cv2_1: ConvLayer::load_3x3(rw, &format!("model.23.cv2.{}.1", i), 1),
                cv2_2: PlainConv1x1::load(rw, &format!("model.23.cv2.{}.2", i)),
                cv3_0_dw: DWConvLayer::load(rw, &format!("model.23.cv3.{}.0.0", i)),
                cv3_0_pw: ConvLayer::load_1x1(rw, &format!("model.23.cv3.{}.0.1", i)),
                cv3_1_dw: DWConvLayer::load(rw, &format!("model.23.cv3.{}.1.0", i)),
                cv3_1_pw: ConvLayer::load_1x1(rw, &format!("model.23.cv3.{}.1.1", i)),
                cv3_2: PlainConv1x1::load(rw, &format!("model.23.cv3.{}.2", i)),
                cv4_0: ConvLayer::load_3x3(rw, &format!("model.23.cv4.{}.0", i), 1),
                cv4_1: ConvLayer::load_3x3(rw, &format!("model.23.cv4.{}.1", i), 1),
                cv4_kpts: PlainConv1x1::load(rw, &format!("model.23.cv4_kpts.{}", i)),
            }
        };

        Self {
            stem_w: rw.pack_stem_3to32("model.0.conv.weight"),
            stem_b: rw.pack_bias("model.0.conv.bias"),
            l1: ConvLayer::load_3x3(rw, "model.1", 2),
            l2_cv1: ConvLayer::load_1x1(rw, "model.2.cv1"),
            l2_m0: Bottleneck::load(rw, "model.2.m.0", true),
            l2_cv2: ConvLayer::load_1x1(rw, "model.2.cv2"),
            l3: ConvLayer::load_3x3(rw, "model.3", 2),
            l4_cv1: ConvLayer::load_1x1(rw, "model.4.cv1"),
            l4_m0: Bottleneck::load(rw, "model.4.m.0", true),
            l4_cv2: ConvLayer::load_1x1(rw, "model.4.cv2"),
            l5: ConvLayer::load_3x3(rw, "model.5", 2),
            l6_cv1: ConvLayer::load_1x1(rw, "model.6.cv1"),
            l6_m0: C3k::load(rw, "model.6.m.0"),
            l6_cv2: ConvLayer::load_1x1(rw, "model.6.cv2"),
            l7: ConvLayer::load_3x3(rw, "model.7", 2),
            l8_cv1: ConvLayer::load_1x1(rw, "model.8.cv1"),
            l8_m0: C3k::load(rw, "model.8.m.0"),
            l8_cv2: ConvLayer::load_1x1(rw, "model.8.cv2"),
            l9_cv1: ConvLayer::load_1x1(rw, "model.9.cv1"),
            l9_cv2: ConvLayer::load_1x1(rw, "model.9.cv2"),
            l10_cv1: ConvLayer::load_1x1(rw, "model.10.cv1"),
            l10_m0: PSABlock::load(rw, "model.10.m.0"),
            l10_cv2: ConvLayer::load_1x1(rw, "model.10.cv2"),
            l13_cv1: Up2SplitConv1x1::load(rw, "model.13.cv1", 32, 16),
            l13_m0: C3k::load(rw, "model.13.m.0"),
            l13_cv2: ConvLayer::load_1x1(rw, "model.13.cv2"),
            l16_cv1: Up2SplitConv1x1::load(rw, "model.16.cv1", 16, 16),
            l16_m0: C3k::load(rw, "model.16.m.0"),
            l16_cv2: ConvLayer::load_1x1(rw, "model.16.cv2"),
            l17: ConvLayer::load_3x3(rw, "model.17", 2),
            l19_cv1: ConvLayer::load_1x1(rw, "model.19.cv1"),
            l19_m0: C3k::load(rw, "model.19.m.0"),
            l19_cv2: ConvLayer::load_1x1(rw, "model.19.cv2"),
            l20: ConvLayer::load_3x3(rw, "model.20", 2),
            l22_cv1: ConvLayer::load_1x1(rw, "model.22.cv1"),
            l22_b0: Bottleneck::load(rw, "model.22.m.0.0", true),
            l22_psa: PSABlock::load(rw, "model.22.m.0.1"),
            l22_cv2: ConvLayer::load_1x1(rw, "model.22.cv2"),
            head: [load_head(0), load_head(1), load_head(2)],
        }
    }
}

/// Pre-allocated 64B-aligned activation workspace for zero per-frame allocations!
/// Note: L0 (13.1 MB) is eliminated completely via L2-resident L0+L1 fusion!
pub struct Workspace {
    // Backbone saved tensors for skip connections
    pub l1: AlignedF32,  // 64 x 160 x 160
    pub l4: AlignedF32,  // 256 x 80 x 80  (skip -> L15)
    pub l6: AlignedF32,  // 256 x 40 x 40  (skip -> L12)
    pub l10: AlignedF32, // 512 x 20 x 20  (skip -> L21)
    pub l13: AlignedF32, // 256 x 40 x 40  (skip -> L18)
    pub p3: AlignedF32,  // 128 x 80 x 80  (L16 -> head 0)
    pub p4: AlignedF32,  // 256 x 40 x 40  (L19 -> head 1)
    pub p5: AlignedF32,  // 512 x 20 x 20  (L22 -> head 2)

    // Reusable scratch buffers (sized for max stage)
    pub a: AlignedF32,
    pub b: AlignedF32,
    pub c: AlignedF32,
    pub d: AlignedF32,
    pub e: AlignedF32,
    pub f: AlignedF32,
    pub g: AlignedF32,
    pub h_buf: AlignedF32,

    // Attention scratch (20x20, N=400)
    pub attn_mat: AlignedF32, // 400 x 400
    pub q_buf: AlignedF32,    // 400 x 32
    pub k_buf: AlignedF32,    // 400 x 32
    pub v_buf: AlignedF32,    // 400 x 64

    // Head output scratch (NCHW)
    pub head_box: AlignedF32, // 4 x 6400
    pub head_cls: AlignedF32, // 1 x 6400
    pub head_kpt: AlignedF32, // 10 x 6400

    // Final output [15, 8400]
    pub output: AlignedF32,
}

impl Workspace {
    pub fn new() -> Self {
        let max_buf = 512 * 80 * 80; // 3.27M floats (13 MB) -- covers largest tensor (l2 cv2 out: 128x160x160)
        Self {
            l1: AlignedF32::zeros(64 * 160 * 160),
            l4: AlignedF32::zeros(256 * 80 * 80),
            l6: AlignedF32::zeros(256 * 40 * 40),
            l10: AlignedF32::zeros(512 * 20 * 20),
            l13: AlignedF32::zeros(256 * 40 * 40),
            p3: AlignedF32::zeros(128 * 80 * 80),
            p4: AlignedF32::zeros(256 * 40 * 40),
            p5: AlignedF32::zeros(512 * 20 * 20),

            a: AlignedF32::zeros(max_buf),
            b: AlignedF32::zeros(max_buf),
            c: AlignedF32::zeros(max_buf),
            d: AlignedF32::zeros(max_buf),
            e: AlignedF32::zeros(max_buf),
            f: AlignedF32::zeros(max_buf),
            g: AlignedF32::zeros(max_buf),
            h_buf: AlignedF32::zeros(max_buf),

            attn_mat: AlignedF32::zeros(4 * 400 * 400),
            q_buf: AlignedF32::zeros(4 * 400 * 32),
            k_buf: AlignedF32::zeros(4 * 400 * 32),
            v_buf: AlignedF32::zeros(4 * 400 * 64),

            head_box: AlignedF32::zeros(4 * 6400),
            head_cls: AlignedF32::zeros(1 * 6400),
            head_kpt: AlignedF32::zeros(10 * 6400),

            output: AlignedF32::zeros(15 * 8400),
        }
    }
}

#[inline]
fn run_conv(
    pool: &SpinPool,
    conv: &ConvLayer,
    input: &[f32],
    output: &mut [f32],
    residual: Option<&[f32]>,
    h: usize,
    w: usize,
    apply_silu: bool,
) {
    let oc_blks = conv.oc_blks;
    let ic_blks = conv.ic_blks;
    let hw = h * w;
    let weight = conv.w.as_slice();
    let bias = conv.b.as_slice();

    match conv.kind {
        ConvKind::C1x1 => {
            kernel::direct_conv1x1_par(
                pool, input, weight, bias, output, residual, ic_blks, oc_blks, hw, apply_silu,
            );
        }
        ConvKind::C3x3(s) => {
            kernel::direct_conv3x3_par(
                pool, input, weight, bias, output, residual, ic_blks, oc_blks, h, w, s, apply_silu,
            );
        }
        ConvKind::Wino4x4 => {
            kernel::winograd4x4::winograd4x4_conv3x3_s1_par(
                pool, input, weight, bias, output, residual,
                ic_blks, oc_blks, h, w, apply_silu,
            );
        }
    }
}

#[inline]
fn run_dw(
    pool: &SpinPool,
    dw: &DWConvLayer,
    input: &[f32],
    output: &mut [f32],
    h: usize,
    w: usize,
    apply_silu: bool,
) {
    kernel::dwconv3x3_s1p1_nchw16c_par(
        pool,
        input,
        dw.w.as_slice(),
        dw.b.as_slice(),
        output,
        h,
        w,
        dw.c_blks,
        apply_silu,
    );
}

#[inline]
fn run_conv_sync<S: Fn()>(
    pool: &SpinPool,
    conv: &ConvLayer,
    input: &[f32],
    output: &mut [f32],
    residual: Option<&[f32]>,
    h: usize,
    w: usize,
    apply_silu: bool,
    sync: &S,
    b4: Option<(&Batch4Ctx, usize)>,
) {
    if let Some((ctx, tid)) = b4 {
        let oc_blks = conv.oc_blks;
        let ic_blks = conv.ic_blks;
        let n_groups = oc_blks / 4;
        if oc_blks.is_multiple_of(4) && n_groups >= 4 && n_groups.is_multiple_of(4) {
            match conv.kind {
                ConvKind::C3x3(s) => {
                    let w_bytes = oc_blks * ic_blks * 9 * 256 * 4;
                    if w_bytes >= B4_MIN_C3X3_BYTES {
                        kernel::direct_conv3x3_b4(
                            ctx, tid, input, conv.w.as_slice(), conv.b.as_slice(),
                            output, residual, ic_blks, oc_blks, h, w, s, apply_silu,
                        );
                        return;
                    }
                }
                ConvKind::C1x1 => {
                    let w_bytes = oc_blks * ic_blks * 256 * 4;
                    if w_bytes >= B4_MIN_C1X1_BYTES {
                        kernel::direct_conv1x1_b4(
                            ctx, tid, input, conv.w.as_slice(), conv.b.as_slice(),
                            output, residual, ic_blks, oc_blks, h * w, apply_silu,
                        );
                        return;
                    }
                }
                ConvKind::Wino4x4 => {}
            }
        }
    }
    sync();
    run_conv(pool, conv, input, output, residual, h, w, apply_silu);
}

#[inline]
fn run_bottleneck_s<S: Fn()>(
    pool: &SpinPool,
    bn: &Bottleneck,
    input: &[f32],
    tmp: &mut [f32],
    out: &mut [f32],
    h: usize,
    w: usize,
    sync: &S,
    b4: Option<(&Batch4Ctx, usize)>,
) {
    run_conv_sync(pool, &bn.cv1, input, tmp, None, h, w, true, sync, b4);
    let res = if bn.add { Some(input) } else { None };
    run_conv_sync(pool, &bn.cv2, tmp, out, res, h, w, true, sync, b4);
}

#[inline]
fn run_c3k_s<S: Fn()>(
    pool: &SpinPool,
    c3k: &C3k,
    input: &[f32],
    cat_buf: &mut [f32], // holds [y1 (c), y2 (c)] contiguously -> input to cv3
    t1: &mut [f32],
    t2: &mut [f32],
    out: &mut [f32],
    h: usize,
    w: usize,
    sync: &S,
    b4: Option<(&Batch4Ctx, usize)>,
) {
    let half_len = c3k.cv1.oc_blks * h * w * 16;
    let (cat0, cat1) = cat_buf[..half_len * 2].split_at_mut(half_len);
    run_conv_sync(pool, &c3k.cv1, input, t1, None, h, w, true, sync, b4);
    run_conv_sync(pool, &c3k.cv2, input, cat1, None, h, w, true, sync, b4);
    // m0: t1 -> t2 (uses cat0 as tmp), m1: t2 -> cat0 (uses t1 as tmp) => ZERO copy_from_slice!
    run_bottleneck_s(pool, &c3k.m0, &t1[..half_len], cat0, t2, h, w, sync, b4);
    run_bottleneck_s(pool, &c3k.m1, &t2[..half_len], t1, cat0, h, w, sync, b4);
    run_conv_sync(pool, &c3k.cv3, &cat_buf[..half_len * 2], out, None, h, w, true, sync, b4);
}

#[inline]
fn run_psa_block_s<S: Fn()>(
    pool: &SpinPool,
    psa: &PSABlock,
    x: &mut [f32], // in-place updated (residual add)
    qkv: &mut [f32],
    v_nchw16c: &mut [f32],
    attn_out: &mut [f32],
    pe_out: &mut [f32],
    ffn_mid: &mut [f32],
    attn_mat: &mut [f32],
    q_buf: &mut [f32],
    k_buf: &mut [f32],
    v_buf: &mut [f32],
    h: usize,
    w: usize,
    sync: &S,
    b4: Option<(&Batch4Ctx, usize)>,
) {
    let n = h * w;
    let c_len = psa.proj.oc_blks * n * 16;
    let x_slice = &mut x[..c_len];

    // Attention
    run_conv_sync(pool, &psa.qkv, x_slice, qkv, None, h, w, false, sync, b4);
    kernel::attention_core_nchw16c_par(
        pool,
        qkv,
        v_nchw16c,
        attn_out,
        attn_mat,
        q_buf,
        k_buf,
        v_buf,
        4,
        32,
        64,
        n,
        ATTN_SCALE,
    );
    run_dw(pool, &psa.pe, v_nchw16c, pe_out, h, w, false);
    add_inplace(&mut attn_out[..c_len], &pe_out[..c_len]);
    // proj(attn_out) + x -> IN-PLACE into x (ZERO copy_from_slice, ZERO L1d roundtrip!)
    sync();
    kernel::direct_conv1x1_add_inplace_par(
        pool, &attn_out[..c_len], psa.proj.w.as_slice(), psa.proj.b.as_slice(),
        x_slice, psa.proj.ic_blks, psa.proj.oc_blks, n, false,
    );

    // FFN: x = x + ffn1(silu(ffn0(x))) -> IN-PLACE into x!
    run_conv_sync(pool, &psa.ffn0, x_slice, ffn_mid, None, h, w, true, sync, b4);
    sync();
    kernel::direct_conv1x1_add_inplace_par(
        pool, ffn_mid, psa.ffn1.w.as_slice(), psa.ffn1.b.as_slice(),
        x_slice, psa.ffn1.ic_blks, psa.ffn1.oc_blks, n, false,
    );
}

/// Full forward pass: input NCHW FP32 [3, 640, 640] -> ws.output [15, 8400] FP32.
#[inline]
pub fn forward(pool: &SpinPool, w: &Yolo26sWeights, input: &[f32], ws: &mut Workspace) {
    forward_inner(pool, w, input, ws, &|| {}, None);
}

/// Lockstep-capable forward pass: calls `sync()` before every conv layer so multiple
/// independent streams running on separate physical cores share the exact same weight tensor in L3!
#[inline]
pub fn forward_sync<S: Fn()>(pool: &SpinPool, w: &Yolo26sWeights, input: &[f32], ws: &mut Workspace, sync: &S) {
    forward_inner(pool, w, input, ws, sync, None);
}

/// Hybrid L2-weight-sharing Batch-4 lane: 4 threads share heavy weight panels (e.g. L5, L7, L10, L22)
/// in their private 1 MiB L2 caches across 4 independent frames simultaneously, while keeping all 4 cores
/// busy running independent frames on smaller layers!
#[inline]
pub fn forward_batch4_lane(
    pool: &SpinPool,
    w: &Yolo26sWeights,
    input: &[f32],
    ws: &mut Workspace,
    ctx: &Batch4Ctx,
    tid: usize,
) {
    // Non-B4 layers run asynchronously per lane (zero unnecessary barriers);
    // B4 layers synchronize cleanly via `publish_and_gather` + trailing `ctx.barrier()`.
    let sync = || {};
    forward_inner(pool, w, input, ws, &sync, Some((ctx, tid)));
}

fn forward_inner<S: Fn()>(
    pool: &SpinPool,
    w: &Yolo26sWeights,
    input: &[f32],
    ws: &mut Workspace,
    sync: &S,
    b4: Option<(&Batch4Ctx, usize)>,
) {
    // [0+1] FUSED L0 Stem (3->32, 640->320) + L1 Conv (32->64, 320->160) in L2 strip buffer!
    // Eliminates the entire 13.1 MB intermediate L0 tensor (52.4 MB across 4 streams!).
    sync();
    kernel::fused_stem_l1_par(
        pool, input, &w.stem_w, &w.stem_b,
        w.l1.w.as_slice(), w.l1.b.as_slice(),
        &mut ws.l1, 640, 640,
    );

    // [2] C3k2 (64 -> 128, 160x160): cv1(64->64), split 32+32, Bottleneck(32->16->32), cat(96), cv2(96->128)
    {
        let hw = 160 * 160;
        let len64 = 4 * hw * 16;
        let len32 = 2 * hw * 16;
        let len96 = 6 * hw * 16;
        run_conv_sync(pool, &w.l2_cv1, &ws.l1, &mut ws.b[..len64], None, 160, 160, true, sync, b4);
        {
            let (b_head, b_tail) = ws.b.split_at_mut(len64);
            run_bottleneck_s(pool, &w.l2_m0, &b_head[len32..len64], &mut ws.c, &mut b_tail[..len32], 160, 160, sync, b4);
        }
        run_conv_sync(pool, &w.l2_cv2, &ws.b[..len96], &mut ws.a, None, 160, 160, true, sync, b4);
    }

    // [3] Conv 128 -> 128, 160 -> 80, k=3 s=2 p=1 SiLU
    run_conv_sync(pool, &w.l3, &ws.a, &mut ws.b, None, 160, 160, true, sync, b4);

    // [4] C3k2 (128 -> 256, 80x80): cv1 directly into ws.c[..len128] -> ZERO copy!
    {
        let hw = 80 * 80;
        let len128 = 8 * hw * 16;
        let len64 = 4 * hw * 16;
        let len192 = 12 * hw * 16;
        run_conv_sync(pool, &w.l4_cv1, &ws.b, &mut ws.c[..len128], None, 80, 80, true, sync, b4);
        {
            let (c_head, c_tail) = ws.c.split_at_mut(len128);
            run_bottleneck_s(pool, &w.l4_m0, &c_head[len64..len128], &mut ws.d, &mut c_tail[..len64], 80, 80, sync, b4);
        }
        run_conv_sync(pool, &w.l4_cv2, &ws.c[..len192], &mut ws.l4, None, 80, 80, true, sync, b4);
    }

    // [5] Conv 256 -> 256, 80 -> 40, k=3 s=2 p=1 SiLU
    run_conv_sync(pool, &w.l5, &ws.l4, &mut ws.a, None, 80, 80, true, sync, b4);

    // [6] C3k2 (256 -> 256, 40x40): cv1 directly into ws.c[..len256] -> ZERO copy!
    {
        let hw = 40 * 40;
        let len256 = 16 * hw * 16;
        let len128 = 8 * hw * 16;
        let len384 = 24 * hw * 16;
        run_conv_sync(pool, &w.l6_cv1, &ws.a, &mut ws.c[..len256], None, 40, 40, true, sync, b4);
        {
            let (c_head, c_tail) = ws.c.split_at_mut(len256);
            run_c3k_s(pool, &w.l6_m0, &c_head[len128..len256], &mut ws.d, &mut ws.e, &mut ws.f, &mut c_tail[..len128], 40, 40, sync, b4);
        }
        run_conv_sync(pool, &w.l6_cv2, &ws.c[..len384], &mut ws.l6, None, 40, 40, true, sync, b4);
    }

    // [7] Conv 256 -> 512, 40 -> 20, k=3 s=2 p=1 SiLU
    run_conv_sync(pool, &w.l7, &ws.l6, &mut ws.a, None, 40, 40, true, sync, b4);

    // [8] C3k2 (512 -> 512, 20x20): cv1 directly into ws.c[..len512] -> ZERO copy!
    {
        let hw = 20 * 20;
        let len512 = 32 * hw * 16;
        let len256 = 16 * hw * 16;
        let len768 = 48 * hw * 16;
        run_conv_sync(pool, &w.l8_cv1, &ws.a, &mut ws.c[..len512], None, 20, 20, true, sync, b4);
        {
            let (c_head, c_tail) = ws.c.split_at_mut(len512);
            run_c3k_s(pool, &w.l8_m0, &c_head[len256..len512], &mut ws.d, &mut ws.e, &mut ws.f, &mut c_tail[..len256], 20, 20, sync, b4);
        }
        run_conv_sync(pool, &w.l8_cv2, &ws.c[..len768], &mut ws.a, None, 20, 20, true, sync, b4);
    }

    // [9] SPPF (512 -> 512, 20x20, add=true, cv1.act=Identity, cv2.act=SiLU)
    {
        let hw = 20 * 20;
        let len256 = 16 * hw * 16;
        run_conv_sync(pool, &w.l9_cv1, &ws.a, &mut ws.b[..len256], None, 20, 20, false, sync, b4);
        {
            let (b0, rest) = ws.b.split_at_mut(len256);
            let (b1, rest) = rest.split_at_mut(len256);
            let (b2, rest) = rest.split_at_mut(len256);
            let b3 = &mut rest[..len256];
            maxpool5x5_s1p2_nchw16c(b0, &mut ws.d, b1, 16, 20, 20);
            maxpool5x5_s1p2_nchw16c(b1, &mut ws.d, b2, 16, 20, 20);
            maxpool5x5_s1p2_nchw16c(b2, &mut ws.d, b3, 16, 20, 20);
        }
        run_conv_sync(pool, &w.l9_cv2, &ws.b[..len256 * 4], &mut ws.c, Some(&ws.a[..len256 * 2]), 20, 20, true, sync, b4);
    }

    // [10] C2PSA (512 -> 512, 20x20) -> saved ws.l10
    {
        let hw = 20 * 20;
        let len256 = 16 * hw * 16;
        let len512 = 32 * hw * 16;
        run_conv_sync(pool, &w.l10_cv1, &ws.c, &mut ws.a[..len512], None, 20, 20, true, sync, b4);
        run_psa_block_s(
            pool, &w.l10_m0, &mut ws.a[len256..len512],
            &mut ws.b, &mut ws.d, &mut ws.e, &mut ws.f, &mut ws.g,
            &mut ws.attn_mat, &mut ws.q_buf, &mut ws.k_buf, &mut ws.v_buf,
            20, 20, sync, b4,
        );
        run_conv_sync(pool, &w.l10_cv2, &ws.a[..len512], &mut ws.l10, None, 20, 20, true, sync, b4);
    }

    // [11+12+13] FACTORED `Up2(L10 @ W_a) + L6[256] @ W_b + bias -> SiLU` (saves 314.6 MFLOPs!)
    {
        let hw = 40 * 40;
        let len256 = 16 * hw * 16;
        let len128 = 8 * hw * 16;
        let len384 = 24 * hw * 16;
        sync();
        kernel::direct_conv1x1_up2_split_par(
            pool, &ws.l10, 32, 20, 20, &ws.l6[..len256], 16,
            w.l13_cv1.w_up.as_slice(), w.l13_cv1.w_skip.as_slice(), w.l13_cv1.b.as_slice(),
            &mut ws.c[..len256], w.l13_cv1.oc_blks,
        );
        {
            let (c_head, c_tail) = ws.c.split_at_mut(len256);
            run_c3k_s(pool, &w.l13_m0, &c_head[len128..len256], &mut ws.d, &mut ws.e, &mut ws.f, &mut c_tail[..len128], 40, 40, sync, b4);
        }
        run_conv_sync(pool, &w.l13_cv2, &ws.c[..len384], &mut ws.l13, None, 40, 40, true, sync, b4);
    }

    // [14+15+16] FACTORED `Up2(L13 @ W_a) + L4[256] @ W_b + bias -> SiLU` (saves 314.6 MFLOPs!)
    {
        let hw = 80 * 80;
        let len256 = 16 * hw * 16;
        let len128 = 8 * hw * 16;
        let len64 = 4 * hw * 16;
        let len192 = 12 * hw * 16;
        sync();
        kernel::direct_conv1x1_up2_split_par(
            pool, &ws.l13, 16, 40, 40, &ws.l4[..len256], 16,
            w.l16_cv1.w_up.as_slice(), w.l16_cv1.w_skip.as_slice(), w.l16_cv1.b.as_slice(),
            &mut ws.c[..len128], w.l16_cv1.oc_blks,
        );
        {
            let (c_head, c_tail) = ws.c.split_at_mut(len128);
            run_c3k_s(pool, &w.l16_m0, &c_head[len64..len128], &mut ws.d, &mut ws.e, &mut ws.f, &mut c_tail[..len64], 80, 80, sync, b4);
        }
        run_conv_sync(pool, &w.l16_cv2, &ws.c[..len192], &mut ws.p3, None, 80, 80, true, sync, b4);
    }

    // [17] Conv 128 -> 128, 80 -> 40, k=3 s=2 + [18+19] ZERO-COPY Concat(L17, L13[256]) + C3k2 (384 -> 256)
    {
        let hw = 40 * 40;
        let len128 = 8 * hw * 16;
        let len256 = 16 * hw * 16;
        let len384 = 24 * hw * 16;
        run_conv_sync(pool, &w.l17, &ws.p3, &mut ws.a[..len128], None, 80, 80, true, sync, b4);

        sync();
        kernel::direct_conv1x1_concat_par(
            pool, &ws.a[..len128], 8, &ws.l13[..len256], 16,
            w.l19_cv1.w.as_slice(), w.l19_cv1.b.as_slice(),
            &mut ws.c[..len256], w.l19_cv1.oc_blks, hw,
        );
        {
            let (c_head, c_tail) = ws.c.split_at_mut(len256);
            run_c3k_s(pool, &w.l19_m0, &c_head[len128..len256], &mut ws.d, &mut ws.e, &mut ws.f, &mut c_tail[..len128], 40, 40, sync, b4);
        }
        run_conv_sync(pool, &w.l19_cv2, &ws.c[..len384], &mut ws.p4, None, 40, 40, true, sync, b4);
    }

    // [20] Conv 256 -> 256, 40 -> 20, k=3 s=2 + [21+22] ZERO-COPY Concat(L20, L10[512]) + C3k2.cv1 (768 -> 512)
    // **ZERO `copy_from_slice` remaining anywhere in the entire 129-layer forward pass!**
    {
        let hw = 20 * 20;
        let len256 = 16 * hw * 16;
        let len512 = 32 * hw * 16;
        let len768 = 48 * hw * 16;
        run_conv_sync(pool, &w.l20, &ws.p4, &mut ws.a[..len256], None, 40, 40, true, sync, b4);

        if let Some((ctx, tid)) = b4 {
            kernel::direct_conv1x1_concat_b4(
                ctx, tid, &ws.a[..len256], 16, &ws.l10[..len512], 32,
                w.l22_cv1.w.as_slice(), w.l22_cv1.b.as_slice(),
                &mut ws.c[..len512], w.l22_cv1.oc_blks, hw,
            );
        } else {
            sync();
            kernel::direct_conv1x1_concat_par(
                pool, &ws.a[..len256], 16, &ws.l10[..len512], 32,
                w.l22_cv1.w.as_slice(), w.l22_cv1.b.as_slice(),
                &mut ws.c[..len512], w.l22_cv1.oc_blks, hw,
            );
        }
        {
            let (c_head, c_tail) = ws.c.split_at_mut(len512);
            run_bottleneck_s(pool, &w.l22_b0, &c_head[len256..len512], &mut ws.d, &mut c_tail[..len256], 20, 20, sync, b4);
        }
        run_psa_block_s(
            pool, &w.l22_psa, &mut ws.c[len512..len768],
            &mut ws.d, &mut ws.e, &mut ws.f, &mut ws.g, &mut ws.h_buf,
            &mut ws.attn_mat, &mut ws.q_buf, &mut ws.k_buf, &mut ws.v_buf,
            20, 20, sync, b4,
        );
        run_conv_sync(pool, &w.l22_cv2, &ws.c[..len768], &mut ws.p5, None, 20, 20, true, sync, b4);
    }

    // [23] Pose26 head: 3 scales (80x80 stride 8, 40x40 stride 16, 20x20 stride 32)
    let scales: [(usize, usize, f32, usize); 3] = [
        (80, 80, 8.0, 0),
        (40, 40, 16.0, 6400),
        (20, 20, 32.0, 8000),
    ];

    for (si, &(sh, sw, stride, anchor_offset)) in scales.iter().enumerate() {
        let feat = match si {
            0 => ws.p3.as_slice(),
            1 => ws.p4.as_slice(),
            _ => ws.p5.as_slice(),
        };
        let hb = &w.head[si];
        let hw = sh * sw;

        // cv2: bbox (reg_max=1 -> 4 channels: l, t, r, b distances)
        run_conv_sync(pool, &hb.cv2_0, feat, &mut ws.a, None, sh, sw, true, sync, b4);
        run_conv_sync(pool, &hb.cv2_1, &ws.a, &mut ws.b, None, sh, sw, true, sync, b4);
        kernel::conv1x1_nchw16c_to_nchw_par(
            pool, &ws.b, &hb.cv2_2.w, &hb.cv2_2.b, &mut ws.head_box[..4 * hw],
            hb.cv2_2.ic_blks, 4, hw, false,
        );

        // cv3: class score (1 channel, sigmoid)
        run_dw(pool, &hb.cv3_0_dw, feat, &mut ws.a, sh, sw, true);
        run_conv_sync(pool, &hb.cv3_0_pw, &ws.a, &mut ws.b, None, sh, sw, true, sync, b4);
        run_dw(pool, &hb.cv3_1_dw, &ws.b, &mut ws.a, sh, sw, true);
        run_conv_sync(pool, &hb.cv3_1_pw, &ws.a, &mut ws.b, None, sh, sw, true, sync, b4);
        kernel::conv1x1_nchw16c_to_nchw_par(
            pool, &ws.b, &hb.cv3_2.w, &hb.cv3_2.b, &mut ws.head_cls[..hw],
            hb.cv3_2.ic_blks, 1, hw, true,
        );

        // cv4 + cv4_kpts: 5 keypoints x 2 coords = 10 channels
        run_conv_sync(pool, &hb.cv4_0, feat, &mut ws.a, None, sh, sw, true, sync, b4);
        run_conv_sync(pool, &hb.cv4_1, &ws.a, &mut ws.b, None, sh, sw, true, sync, b4);
        kernel::conv1x1_nchw16c_to_nchw_par(
            pool, &ws.b, &hb.cv4_kpts.w, &hb.cv4_kpts.b, &mut ws.head_kpt[..10 * hw],
            hb.cv4_kpts.ic_blks, 10, hw, false,
        );

        // Decode bbox + cls + kpts directly into output [15, 8400]
        for y in 0..sh {
            let ay = y as f32 + 0.5;
            for x in 0..sw {
                let ax = x as f32 + 0.5;
                let sp = y * sw + x;
                let out_idx = anchor_offset + sp;

                // dist2bbox (xywh): x1 = ax - l, y1 = ay - t, x2 = ax + r, y2 = ay + b
                let l = ws.head_box[0 * hw + sp];
                let t = ws.head_box[1 * hw + sp];
                let r = ws.head_box[2 * hw + sp];
                let b = ws.head_box[3 * hw + sp];
                let cx = (ax - l + ax + r) * 0.5 * stride;
                let cy = (ay - t + ay + b) * 0.5 * stride;
                let bw = (r + l) * stride;
                let bh = (b + t) * stride;

                ws.output[0 * 8400 + out_idx] = cx;
                ws.output[1 * 8400 + out_idx] = cy;
                ws.output[2 * 8400 + out_idx] = bw;
                ws.output[3 * 8400 + out_idx] = bh;
                ws.output[4 * 8400 + out_idx] = ws.head_cls[sp];

                // kpts_decode: (kpt + anchor) * stride
                for kp in 0..5 {
                    let kx = ws.head_kpt[(kp * 2) * hw + sp];
                    let ky = ws.head_kpt[(kp * 2 + 1) * hw + sp];
                    ws.output[(5 + kp * 2) * 8400 + out_idx] = (kx + ax) * stride;
                    ws.output[(5 + kp * 2 + 1) * 8400 + out_idx] = (ky + ay) * stride;
                }
            }
        }
    }
}

# YOLO26s-face 纯 FP32 Rust 推理引擎优化记录与避坑指南

> 本文件完整记录在阿里云 `ecs.u1-c1m1.2xlarge`(Skylake-SP AVX-512F)上,从零构建零依赖纯 FP32 Rust 推理引擎时**已经尝试过的所有路线、实测数据、踩坑根因、失败/放弃路线(防止重复尝试)以及尚存的硬骨头路线**。

---

## 1. 硬件、模型与评测口径

- **云主机规格**:阿里云北京 `cn-beijing-e`,`ecs.u1-c1m1.2xlarge`
- **CPU 微架构**:Intel Xeon Platinum (Skylake-SP, `family 6, model 85, stepping 4`)
  - **4 物理核 / 8 HT 逻辑线程**(物理核配对:`0-1, 2-3, 4-5, 6-7`)
  - 缓存层级:L1d `32 KiB`/核,L2 **`1 MiB`/核**,L3 **`33 MiB` 共享**
  - AVX-512F 持续睿频:**`2.27 GHz`**(TSC `2.50 GHz`)
  - Linux THP 状态:`always [madvise] never`
- **真实持续硅片算力(`true_peak.c`)**:
  - 单核:`145.3 GFLOP/s`
  - 4 物理核:`580.0 GFLOP/s`
  - 8 HT 线程:**`582.9 GFLOP/s`**
  - > **避坑提醒**:早期 `peak2.c` 测出的 `1,361.8 GFLOP/s` 是 `gcc -O3` 对常量循环优化后的假数字,**绝不能用作算力分母**。
- **目标模型**:`yolo26s-face.pt`(fused `YOLO26s-pose`,129 层,9,752,445 参数,39.01 MB raw FP32,输入 `640×640`,输出 `[1, 15, 8400]`)
  - 名义直卷计算量:**`21.7 GFLOPs/帧`**
  - Winograd `F(4×4, 3×3)` 后计算量:`~17.2 GFLOPs/帧`
  - Winograd + **`Up2(A @ W_a) + B @ W_b` 代数拆分**后真实计算量:**`~16.57 GFLOPs/帧`**(再省 `629.1 MFLOPs = 3.66%`)
- **评测口径(重要)**:
  - **非真实视频解码**:基准测试循环喂入固定 `seed=42` 的 PyTorch 导出张量 `export/test_input.bin`(`[1, 3, 640, 640]` 纯 FP32),仅测**纯推理吞吐与延迟**,不包含视频解码、YUV→RGB、resize/letterbox 与 NMS。
  - **硬约束**:严格纯 FP32(禁量化/BF16/FP16)、零外部 Rust 依赖、所有 `unsafe` 严格隔离在 `engine/src/kernel/`、`cargo build --release` 零警告。
- **OpenVINO 2026.5.1 FP32 基线**(`INFERENCE_PRECISION_HINT=f32`):
  - `LATENCY (auto)`: `62.19 ms` (`16.08 FPS`), `max_err = 2.14e-4`
  - `LATENCY (4t no-HT)`: `62.54 ms` (`15.99 FPS`)
  - `LATENCY (8t HT)`: **`61.09 ms` (`16.37 FPS`)**,等价直卷 `355.2 GFLOP/s` (`60.9%`)
  - `THROUGHPUT (nreq=4)`: **`15.66 FPS`**(`63.85 ms/帧`),等价直卷 `340.0 GFLOP/s` (`58.3%`)

---

## 2. 版本演进总表

| 版本 | 核心改动 | `LAT 4t` (med / min) | `LAT 8t` (med) | `STREAM 4x` | `LOCKSTEP 4x` | `BATCH4-L2` | `STREAM 8x HT` | `max_abs` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| OpenVINO | `2026.5.1` FP32 官方基线 | 62.54 ms | 61.09 ms | 15.66 FPS | - | - | - | `2.14e-4` |
| v19 | `FTZ+DAZ`、`kh2` | 65.91 ms | - | 18.79 FPS | - | - | 18.13 FPS | `3.052e-4` |
| v20 | `SpinBarrier` + 单块 `asm!` MXCSR | 64.54 ms | - | 18.54 FPS | 18.63 FPS | - | 18.35 FPS | `3.052e-4` |
| v21 | 融合寄存器内 `SiLU` + `exp2` + `Kᵀ 4×16` + `sp`外层 Head + 4-wide `dwconv`/`stem` | 60.46 ms | - | 20.52 FPS | 20.25 FPS | - | 19.02 FPS | `8.068e-4` |
| v22 | 精确 `deg=5` `exp2` 系数 + `Wino4×4` `silu_4x_512` + `1×1` 4路尾块 + `3×3 3×4` + Attn `8×16` | 60.19 ms | - | 20.77 FPS | 20.43 FPS | - | 19.27 FPS | `2.899e-4` |
| v23 | `L0+L1` L2 strip 融合 + `generic_3x3_px` `in_plane` 修复 | 59.88 ms | - | 20.49 FPS | 20.40 FPS | - | 18.97 FPS | `2.899e-4` |
| v24 | `direct_1x1_6x4(_silu)` 增加 `next ic_blk` `prefetcht0` | 58.53 ms | - | 21.23 FPS | 20.94 FPS | - | 20.26 FPS | `2.899e-4` |
| v25 + 清理 | `3×3 6×4(_silu)` / `1×1 12×2` / `1×1 12×1` 预取 + 死代码清理 | 58.11 / 57.55 ms | 63.10 ms | 21.28 FPS | 20.94 FPS | - | 20.71 FPS | `2.899e-4` |
| 本轮基线 | 重测同机基准(`task-658`) | 58.10 / 57.71 ms | 63.25 ms | 20.71 FPS | 20.97 FPS | - | 20.22 FPS | `2.899e-4` |
| #1 | Winograd 动态 `select_chunk4` + `12×2` 补 `6×2`/`4×2`/4路`c-split` 尾块 | 57.80 / 57.10 ms | 63.23 ms | 21.55 FPS | 21.21 FPS | - | 20.35 FPS | `2.899e-4` |
| #2 | **`alloc → madvise(MADV_HUGEPAGE) → write_bytes(0)` 首次缺页直上 2 MiB THP** | 56.11 / 55.28 ms | 61.48 ms | 21.83 FPS | 21.37 FPS | - | 20.84 FPS | `2.899e-4` |
| #3 | Attention 向量化 `Q/K/V` + `16×16` 寄存器转置 `Kᵀ` + `exp2_4x_512` | 55.99 / 55.33 ms | 61.94 ms | 21.84 FPS | 21.45 FPS | - | 20.71 FPS | **`2.537e-4`** |
| #4 | `generic_3x3_px` 4路 `c-split`(16 accs 消除边界 FMA 延迟停顿) | 56.06 / 55.45 ms | **60.85 ms** | 21.86 FPS | 21.48 FPS | - | 20.92 FPS | **`2.537e-4`** |
| #5 第一轮终版 | Hybrid `BATCH4-L2` 权重面板共享(非 B4 层去屏障) | 55.83 / 55.24 ms | 60.78 ms | 21.83 FPS | 21.39 FPS | 21.90 FPS | 21.25 FPS | `2.537e-4` |
| Wave 2 基线 | 新竞价实例同型号重测基线 | 56.17 / 55.53 ms | 61.35 ms | 21.13 FPS | 21.26 FPS | 21.29 FPS | 20.27 FPS | `2.537e-4` |
| W2 | `dwconv3x3` 逐行流式(32→20 ZMM)+ `Wino` 去 `tile / nw` 整除取模 | 57.31 / 55.95 ms | 62.22 ms | 21.11 FPS | 21.30 FPS | 21.34 FPS | 20.46 FPS | `3.662e-4` |
| W3 | 回退 `input_transform` 列优先 + 零拷贝 `Concat + 1×1`(`L12/L15/L18`)+ 空间切分 | 54.36 / 53.80 ms | 59.84 ms | 22.08 FPS | 21.67 FPS | 22.08 FPS | 20.79 FPS | `2.537e-4` |
| W4 | **三合一融合 `Upsample 2× + Concat + 1×1 + SiLU`**(删 `upsample_2x_nchw16c`) | 52.59 / 52.06 ms | 58.78 ms | 22.38 FPS | 21.94 FPS | 22.47 FPS | 20.86 FPS | `2.537e-4` |
| W5 | **`direct_1x1_6x4_res` 原地残差**(消除 `C2PSA` 4 次 `copy_from_slice`) | 52.60 / 51.79 ms | 58.80 ms | 22.39 FPS | 22.00 FPS | 22.47 FPS | 21.24 FPS | `2.537e-4` |
| W6 | `L21` `direct_conv1x1_concat_b4`(全网 0 `copy_from_slice`、0 独立 `Upsample`) | 52.28 / 51.48 ms | 57.84 / 56.92 ms | 22.43 FPS | 21.97 FPS | 22.47 FPS | 21.11 FPS | `2.537e-4` |
| Wave 3 基线 | 新竞价实例同型号重测 `820d61e`(本地 `rustc 1.100.1` 编译) | 53.08 / 51.10 ms | 57.16 / 56.12 ms | 22.55 FPS | 21.65 FPS | 21.93 FPS | 20.56 FPS | `2.537e-4` |
| W7a | **`Up2(A @ W_a) + B @ W_b` 代数拆分**(`iy`-outer,净省 `629.1 MFLOPs/帧`) | 51.79 / 50.42 ms | **55.80 / 54.96 ms** | 22.53 FPS | 22.44 FPS | 22.45 FPS | 22.05 FPS | `3.052e-4` |
| W7b | 同上改为全量 `g`-outer(`L13` 受益但 `L16` 的 `L4` 6.55 MiB 打爆 8x HT) | 50.83 / **50.22 ms** | 56.40 / 55.58 ms | 22.47 FPS | 22.64 FPS | 23.09 FPS | 19.86 FPS | `3.052e-4` |
| W7 | 自适应 `IY_BLK`(`L13` 全量 `g`-outer、`L16` `iy_step=4`)+ 全模块零开销重构 | 50.60 / 50.27 ms | 55.74 / 55.19 ms | 23.13 FPS | 22.72 FPS | 23.13 FPS | 22.11 FPS | `3.052e-4` |
| W8a *(已回退)* | Head `cv3 (DW+PW)` `STRIP_ROWS=3` 行带融合(双路径:`1t` 融合 / `nt>1` 分离) | 45.71 / 45.42 ms | 49.56 / 48.94 ms | 23.04 / 22.39 FPS | 22.64 / 22.70 FPS | 23.18 / 23.18 FPS | 21.84 / 21.81 FPS | `3.052e-4` |
| **W8 最终版** | **`edition = "2024"` 全量现代范式 + `20×20` Winograd `icb/p/ocb`-split(回退 `cv3` 融合保最简洁)** | **46.11 / 45.80 ms** | **49.66 / 49.05 ms** | **22.93 FPS** | **22.59 FPS** | **23.08 FPS** | **22.17 FPS** | **`3.052e-4`** |

**最终算力利用率(以 `BATCH4-L2 = 23.08 FPS`、真实硅片峰值 `582.9 GFLOP/s` 计)**:
- **真实有效算力**(Winograd + 代数拆分 `Up2` 后 `16.57 GF/帧`):**`382.4 GFLOP/s`(`65.6%`)**
- **等价直卷算力**(名义 `21.7 GF/帧`):**`500.8 GFLOP/s`(`85.9%`)**
- 相对 OpenVINO `THROUGHPUT (15.66 FPS)`:**`+47.4%`**
- 相对 OpenVINO `LATENCY 8t (61.09 ms)`:**快 `11.43 ms`(`49.66 ms`)**,`LATENCY 4t phys` 快 **`16.43 ms`(`46.11 ms`)**
- 精度:`max_abs = 3.052e-4`、`mean_abs = 8.478e-6 ~ 8.526e-6`、`cls_max_abs = 2.161e-7 ~ 2.608e-7`
- 代码规模与体积:全库 **`7,299` 行**(`edition = "2024"` 零警告,`strip` 后 **`649 KiB` / `664,800 bytes`**)

---

## 3. 已验证有效的路线(保留在当前代码中)

1. **零 `pack_a` / 零 `im2col` 的直接 `nChw16c` 内联汇编微内核**(`src/kernel/direct_asm.rs`)
   - 24 个 ZMM 累加器(`6×4` / `12×2`),4 个轮转广播,4 个临时寄存器,32/32 满载零栈溢出。
2. **寄存器内融合 `SiLU`**(`silu_2_asm!` / `silu_4_asm!` + `{1to16}` 内存操作数广播)
   - `L5 6×4_silu`(`13.122 ms`)不慢于 raw `6×4`(`13.230 ms`),几乎零开销。
3. **`next ic_blk` `prefetcht0`**(`direct_1x1_6x4(_silu)`、`3×3 6×4(_silu)`、`1×1 12×2/12×1`)
   - `L16.cv1` 从 `7.24 → 6.71 ms`,端到端净涨 `+0.74+ FPS`。
4. **Winograd `F(4×4, 3×3)` + 动态 `select_chunk4` + `12×2` 尾块向量化**(`src/kernel/winograd4x4.rs`, `src/kernel/direct_asm.rs`)
   - 关键发现:`oc_blks=2` 走 `12×2` 时 `CHUNK4=30` 会让 20% 的 tile 落进 2-acc 标量尾块!
   - 修复后 `cv2.0.0`:`2.185 → 1.727 ms`(`-21.0%`);`cv2.1.0`:`1.261 → 0.974 ms`(`-22.8%`)。
5. **Linux 2 MiB 透明大页首次缺页直通**(`src/kernel/alloc.rs`)
   - `alloc → madvise(MADV_HUGEPAGE) → write_bytes(0)`,实测 `AnonHugePages: 65536 kB / 65536 kB`(100% 命中)。
   - `LATENCY 4t` 降 **`~1.7 ms`**,`STREAM 8x HT` 涨 **`+1.0 FPS`**,是本轮最大单项收益。
6. **精确 5 次最小二乘 `exp2(f)` 多项式 + `exp2_4x_512`**(`src/kernel/math.rs`)
   - `[-0.5, 0.5]` 最大相对误差 `2.288e-7`;`max_abs` 稳定在 `2.537e-4`、`cls_max_abs = 2.757e-7`。
7. **Attention 向量化打包 + `16×16` 寄存器转置 `Kᵀ` + `8×16` 全向量 `Q @ Kᵀ`**(`src/kernel/ops.rs`)
   - 彻底消除标量 `div/mod` 和 `_mm512_reduce_add_ps`,单头耗时减半以上。
8. **`L0+L1` L2 strip 融合**(`src/kernel/conv_stem.rs`)
   - `CHUNK_L1_ROWS=4`(368 KB L2-resident),消除每流 13.1 MB `ws.l0`(4 流共省 52.4 MB)。
9. **`generic_3x3_px` 4路 `c-split`**(`src/kernel/direct_asm.rs`)
   - 16 个独立累加器覆盖所有 `top/bottom/left/right` 边界像素。
10. **Hybrid `BATCH4-L2` 权重面板共享**(`src/kernel/pool.rs`, `src/kernel/mod.rs`, `src/yolo26s.rs`)
    - 微基准实测:`L5 3×3 s2` 单层 **`17.90 → 15.95 ms`(`-10.9%`)**,`L10.cv1` `-3.8%`,`L22.cv1` `-3.2%`。
    - 端到端去掉非 B4 层多余自旋屏障后,稳定达到 **`21.90 FPS`**,连续两轮压过同台 `STREAM 4x`(`21.83`)与 `LOCKSTEP 4x`(`21.39`)。
11. **单块 `asm!` 开启 `FTZ+DAZ`(`MXCSR |= 0x8040`)+ `SpinPool` + `SpinBarrier`**(`src/kernel/pool.rs`)
12. **Head 端空间外层 `conv1x1_nchw16c_to_nchw_range` + 向量化 `sigmoid`**(`src/kernel/ops.rs`)
13. **代数拆分 `Up2(A @ W_a) + B @ W_b + bias -> SiLU` + 自适应 L2 分带**(`src/kernel/direct/conv1x1.rs`, `src/weights.rs`)
    - 利用 `1×1` 卷积线性性,把 `L13.cv1` (`40×40 → 20×20`) 与 `L16.cv1` (`80×80 → 40×40`) 的 `up` 分支降到低分辨率计算,**净省 `629.1 MFLOPs/帧`(`3.66%`)**。
    - `direct_1x1_6x4_up2_res_silu` 在 epilogue 直接读取 L2/L1d 缓冲并 2× 复用(零额外 `Workspace`)。
    - 自适应 `iy_step`:`L13`(`L6=1.64 MiB`)全量 `g`-outer 让权重只扫 1 遍;`L16`(`L4=6.55 MiB`)切 `iy_step=4` 防止 8x HT 击穿 L3。
14. **零开销模块化重构**(`7,307 → 7,109` 行,`strip` 体积 `654 → 643 KiB`)
    - `direct_asm.rs` 拆分为 `kernel/direct/{mod,macros,conv1x1,conv3x3}.rs`,抽 `bias_init_6x4!` 宏;
    - `kernel/mod.rs` 抽泛型调度 `par_groups_or_spatial` / `b4_groups`(`895 → 636` 行);
    - `ops.rs` 抽 `softmax_row_512`(消除 3 份重复 Softmax);`math.rs` 统一 `exp2` 多项式 `const`;
    - `yolo26s.rs` 命名常量 + 去冗余 `load_mode`;`main.rs` 支持 CLI `<export_dir>` 参数并双口径输出算力占比。
15. **Rust Edition 2024 现代范式升级 + `20×20` Winograd `icb/p/ocb`-split**(`Cargo.toml`, `pool.rs`, `winograd4x4.rs`, `mod.rs`)
    - 全库启用 `edition = "2024"` + `.div_ceil()` / `.is_multiple_of()` / `as_chunks::<4>()` / `let` chains / `core::array::from_fn` / `offset_of!` 编译期断言 / Strict Provenance `SyncPtr`、`SyncConstPtr` / `unsafe extern "C"` / 显式 `unsafe {}` 块,**0 error / 0 warning**。
    - 修复 `20×20`(`n_tiles=25, chunks=1`)在 `4t/8t` 下 3/4 核空转 Bug:`LAT 4t` **`50.60 → 46.11 ms` (`-8.9%`)**,`LAT 8t` **`55.74 → 49.66 ms` (`-10.9%`)**,`STREAM 8x HT` 创 **`22.17 FPS`** 新高。

---

## 4. 已失败 / 负收益 / 已放弃路线(**请勿重复尝试**)

| 路线 | 实测结果 / 失败原因 |
|---|---|
| `icb`-outer `conv3x3` | 缓存局部性差、输出反复写回,已被 `oc_grp` / `oh` 策略替代 |
| `5×4` / `8×2` 微内核 | 算力/访存比和累加器利用率不如 `6×4` 和 `12×2` |
| `pack_a` SGEMM | 标量 `pack_a` 开销高达 `~15.86 ms`,被零 `pack_a` 直卷完爆 |
| `stream_ps` stem | 非临时存储反而损害后续 L1 对 L0 的 L2 命中 |
| `direct_1x1` 的 `sp384` / `g-out` | `xray7` 实测双双输给 `sp96`(L2 常驻分块) |
| `Winograd F(2×2, 3×3)` | 算力节省和吞吐被 `F(4×4, 3×3)` 全面碾压 |
| **`Winograd u_packed` `prefetcht0`(`pf24`)** | **全面变慢**:`L6 0.419→0.469 ms`、`L8 0.467→0.482 ms`、`L22.cv1 0.912→0.925 ms`、`cv2.0.0 1.821→2.142 ms`(污染 L1d 与 Port 2/3) |
| **对 `20×20` Winograd 层强行缩 `CHUNK4=12`** | **慢 32%–35%**:`L8 0.383→0.519 ms`、`L22.cv1 0.773→1.023 ms`、`L22.cv2 0.753→1.014 ms`(原本 1 个 chunk 覆盖 25 tiles 权重只扫 1 遍,拆成 `c12` 权重多扫 3 遍) |
| **`CHUNK_L1_ROWS = 2` 或 `8`** | 实测端到端均为 `21.82 FPS`,均略低于 `CHUNK_L1_ROWS = 4`(`21.86 FPS`) |
| **在 `n_groups < 4` 的层用 `oc_grp` 切分的 `BATCH-4`** | **惨败**:`L16.cv1` `+181.5%`、`L3` `+79.8%`、`L17` `+94.6%`(2 个物理核直接空转) |
| **`L13.cv1` 做 `BATCH-4`** | `5.209 → 5.520 ms`(`+6.0%`,权重已小、同步开销抵消收益) |
| **`L7` / `L20` 做 `BATCH-4` 的高预期** | 微基准 `L7` `+0.6%`、`L20` `0.0%`(收益主要集中在大空间高权重比层 `L5` 和 `1×1` 大权重层 `L10/L22`) |
| **自定义 Rust `Allocator` trait / `#[global_allocator]`** | 推理热路径 **100% 零动态分配**(`Workspace` 初始化一次性预分配),自定义分配器收益 ≈ `0%` |
| **把 `direct_asm.rs` 退回 `_mm512_*` intrinsics 或 `std::simd`** | 32/32 ZMM 满载场景下 LLVM 易插栈溢出并拆分 `{1to16}` 内存广播,可移植 SIMD 无法表达 `vrcp14ps` / `{1to16}` / 精确 `prefetcht0` |
| **强行追求纯 `LOCKSTEP 4x` 全层屏障** | `LOCKSTEP 4x`(`21.97 FPS`)稳定慢于异步 `STREAM 4x`(`22.43 FPS`)与 `BATCH4-L2`(`22.47 FPS`) |
| **移除 `direct_1x1`/`3×3` 里的 `prefetcht0 [{b}+1024]`** | **明显变慢**:`STREAM 4x 22.21 → 21.74 FPS`(`-0.47 FPS`)、`BATCH4-L2 22.47 → 22.36 FPS` |
| **更改 `direct_conv1x1` 的 `SP_BLK` 为 `48`/`144`/`192`** | `SP_BLK=96`(`22.47 FPS`)全面持平或领先(`48: 22.47`、`144: 22.42`、`192: 22.36`) |
| **`input_transform_4x4` 改为行优先消除 `d[36]`** | `max_abs` 因浮点求和序微变从 `2.537e-4` 升至 `3.662e-4` 且延迟略抖,已回退保持列优先(保留去 `tile / nw` 整除取模) |
| **`direct_conv1x1_concat_par` 只按 `oc_grp` 切分** | `L16.cv1` 仅 `n_groups=2` 导致 `4t/8t` 核大量空转(`LAT 8t` 崩至 `67.91 ms`);增加 `n_groups < nt` 空间切分后立刻压到 **`57.84 ms`** |
| **对 `L16.cv1` `Up2-split` 强行全量 `g`-outer** | `L4` (`6.55 MiB`) 重读 2 遍 + `tmp_g` (`400 KB`) × 8 线程打爆 L3,`STREAM 8x HT` 从 `22.05` 暴跌至 `19.86 FPS`;改为自适应 `iy_step=4` 后立刻回到 **`22.11 FPS`** 且 `STREAM 4x`/`BATCH4-L2` 同创 **`23.13 FPS`** |
| **对 `L13.cv1`/`L16.cv1` `Up2-split` 用纯 `iy`-outer** | 每行重扫完整 `W_a+W_b`,`LAT 4t` 只到 `51.79 ms`;`L13` 改 `g`-outer 后压至 **`50.60 ms`**(min `50.22 ms`),`BATCH4-L2` 涨 **`+0.68 FPS`** |
| **Head `cv3 (DW+PW)` `STRIP_ROWS=3` 行带融合** *(已回退)* | `1t` 微基准虽省 `0.395 ms/帧`(`s0: 5.218→4.884`、`s1: 1.864→1.815`、`s2: 0.792→0.780`),但端到端吞吐仅 `BATCH4-L2 +0.05~0.10 FPS`、`STREAM 4x` 持平、且 `STREAM 8x HT` 跌 `-0.33 FPS`(`22.17→21.84`),同时增加 ~250 行代码;**以代码最简洁为先已回退** |

---

## 5. 踩过的关键 Bug 与根因记录

1. **两块独立 `asm!` 写 `stmxcsr` / `ldmxcsr` 破坏 `MXCSR`(v20)**
   - 症状:`LAT 4t` 崩至 `85.36 ms`,`LAT 8t` 崩至 `295.95 ms`。
   - 根因:LLVM `options(nostack)` 未建立内存依赖,破坏了异常掩码位 `0x1F80`。
   - 修复:合并为**单个 `asm!` 块**(`stmxcsr` → `or 0x8040` → `ldmxcsr`)。
2. **`exp2` `c5` 系数写错(v21)**
   - 症状:`max_abs` 从 `3.052e-4` 退化到 `8.068e-4`。
   - 修复:重新做 5 次最小二乘拟合(`c5 = 1.3395341e-3`),精度反超至 `2.537e-4`。
3. **`generic_3x3_px` 硬算 `in_plane = h * w * 16`(v23)**
   - 症状:融合 `L0+L1` 的首尾 chunk `n_l0 < 9`,`icb=1` 偏移越界导致 `max_abs = 6.35~7.28`。
   - 修复:显式传入 `in_plane` 参数。
4. **`alloc_zeroed` 在 `madvise(MADV_HUGEPAGE)` 前已用 4 KiB 页缺页清零**
   - 症状:若先 `alloc_zeroed` 再 `madvise`,首次缺页仍走 4 KiB 页,只能等内核 `khugepaged` 后台合并。
   - 修复:改为 **`alloc` → `madvise(MADV_HUGEPAGE)` → `write_bytes(0)`**,首次缺页直接拿到 2 MiB 大页。
5. **二进制名混淆**:实际 Cargo target 名为 `yolo26s-skylake`(非 `yolo26s_engine`)。
6. **Winograd 共享 `ZERO_BIAS` 误缩为 `64 f32`(W8)**
   - 症状:输出 `max_abs = 7.241e35`(`anc=8062` 越界读 `.rodata`)。
   - 根因:`direct_conv1x1_tile` 会按 `g * 64` 读取最多 `oc_blks = 32` 对应的 `512` 个零。
   - 修复:恢复 `ZeroBias([f32; 512])`(`2 KiB` `.rodata`),精度立刻完全回归 `3.052e-4`。

---

## 6. 剩余路线实测结案(**纯 FP32 已彻底摸顶,勿再折腾**)

以下 4 条此前保留的"硬骨头"已在同型号 `ecs.u1-c1m1.2xlarge` 竞价实例上逐一实测完毕:

1. **硬件性能计数器(`perf stat`)**:**不可用**
   - 实测阿里云虚拟化屏蔽了全部 PMU 事件(`cycles` / `instructions` / `cache-misses` / `L1-dcache-load-misses` / `dTLB-load-misses` 均返回 `<not supported>`)。
2. **Winograd `p`-split 版 `BATCH-4` 权重共享(`L8`、`L22.b0`、`Head[2]`)**:**收益过薄,放弃**
   - 实测纯 GEMM 乐观上限(未计 `input/output transform` 额外同步屏障):
     - `L8` (`128→128, 20×20, 4 层`, `W=2.36 MB`): `0.270 → 0.254 ms`(`-6.1%`,仅 `-0.004 ms/帧`)
     - `L22.b0` (`256→256, 20×20, 2 层`, `W=9.44 MB`): `1.085 → 1.008 ms`(`-7.1%`,仅 `-0.019 ms/帧`)
     - `Head[2]` (`512→64, 20×20, 2 层`, `W=4.72 MB`): `0.574 → 0.523 ms`(`-8.9%`,仅 `-0.013 ms/帧`)
   - 全部 8 层理论总上限仅省 **`~0.08 ms/帧`(`+0.04 FPS`)**,加上同步开销几乎为零。
3. **`3×3 s2` 边界专用微内核(`L3`/`L5`/`L7`/`L17`/`L20`)**:**收益过薄,放弃**
   - 实测 `top+bot` 2 行相对理想均摊耗时:`L3 +0.061 ms`、`L5 +0.165 ms`、`L7 -0.151 ms`、`L17 -0.009 ms`、`L20 -0.088 ms`(因 `kh=2` 本身算力减 1/3 甚至快于内陆行),几乎没有可压榨的额外开销。
4. **单一 2 MiB 大页 Arena(`MAP_HUGETLB`)**:**空间极小**
   - 系统 `HugePages_Total: 0`(`THP = [madvise]`);所有 ≥ 2 MiB 缓冲已通过 `alloc → madvise → write_bytes(0)` 首次缺页直上 2 MiB 透明大页。`STREAM 4x` 扩展效率已达 **`99.7%`**(`1t/4 = 42.98 ms` vs `4x = 43.11 ms`),基本不存在 dTLB/跨缓冲瓶颈。
5. **纯 FP32 物理结论**
   - 4 物理核 `582.9 GFLOP/s / 16.57 GF = 35.2 FPS` 是零访存纯 FMA 物理上限;端到端纯 FP32 吞吐已稳稳摸顶 **`~23.1–23.2 FPS`**(等价直卷 **`501–503 GF/s = 86%`**,真实算力 **`382–384 GF/s = 65.6%–65.9%`**)。
   - 若业务需要 `30+ / 60+ FPS`,唯一有效路径是 **BF16/INT8 量化**、**更小模型(如 `yolo26n-face`)** 或 **带 AMX/AVX-512 VNNI 的新一代 CPU / GPU**。

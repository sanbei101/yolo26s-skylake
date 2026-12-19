# yolo26s-skylake

从零编写的**零外部依赖、纯 FP32（零量化）** Rust 推理引擎，专门针对 **Intel Xeon Skylake-SP（AVX-512F，1 MiB L2/核，33 MiB 共享 L3）** 微架构深度优化 `yolo26s-face`（`640×640` 输入，输出 `[1, 15, 8400]`）。

所有 `unsafe` 代码严格隔离在 [`engine/src/kernel/`](engine/src/kernel/) 内；业务与模型定义模块（[`weights.rs`](engine/src/weights.rs)、[`yolo26s.rs`](engine/src/yolo26s.rs)）均强制 `#![forbid(unsafe_code)]`。

> 完整优化演进、失败/负收益路线（避坑清单）及踩坑根因详见 **[OPTIMIZATION_LOG.md](OPTIMIZATION_LOG.md)**。

---

## 核心特性

- **零外部 Crate 依赖**：仅使用 Rust 标准库 + `core::arch::x86_64` / `core::arch::asm!`
- **严格纯 FP32**：无 INT8 / BF16 / FP16 量化，数值精度对齐 PyTorch FP32（`max_abs = 2.537e-4`、`mean_abs = 8.374e-6`、`cls_max_abs = 2.757e-7`）
- **零 `pack_a` / 零 `im2col` 直卷微内核**（`engine/src/kernel/direct_asm.rs`）：24 个 ZMM 累加器（`6×4` / `12×2`），32/32 ZMM 满载零栈溢出，寄存器内融合 `SiLU` 与残差（`{1to16}` 内存操作数广播）+ `next ic_blk` `prefetcht0`
- **全网零 `copy_from_slice`、零独立 `Upsample 2×` 层**（`direct_asm.rs`, `yolo26s.rs`）：
  - **三合一融合 `Upsample 2× + Concat + 1×1 Conv + SiLU`**（`L11+L12+L13.cv1`、`L14+L15+L16.cv1`），消除 `19.66 MB/帧`（4 流 `78.6 MB`）搬运并让 `up` 分支广播指令减半、缓存足迹缩小 4×
  - **零拷贝 `Concat + 1×1 Conv`**（`L18+L19.cv1`、`L21+L22.cv1`，后者兼容 `BATCH4-L2`）
  - **原地残差 `direct_1x1_6x4_res`** 消除 `C2PSA`（`L10`/`L22`）内全部 4 次 `copy_from_slice`（`1.64 MB/帧`）
- **Winograd `F(4×4, 3×3)` + 动态 L2 分块**（`engine/src/kernel/winograd4x4.rs`）：名义算力从 `21.7 GF` 降至 `~17.2 GF`，按 `(ic_blks, oc_blks, n_tiles)` 动态选择 `select_chunk4` 并向量化 `12×2` 尾块
- **融合 `L0+L1` Stem**（`engine/src/kernel/conv_stem.rs`）：`CHUNK_L1_ROWS=4`（368 KB L2 常驻 strip buffer），消除每流 `13.1 MB` 中间张量（4 流省 `52.4 MB`）
- **AVX-512 向量化 Attention & 逐行流式 `DWConv`**（`ops.rs`, `dwconv3x3.rs`）：零 `div/mod` 的 `Q/K/V` 打包 + `16×16` 寄存器转置 `Kᵀ` + `8×16` 全向量 `Q @ Kᵀ` + 4 路交错 `exp2_4x_512` Softmax；`DWConv` 峰值 ZMM 由 32 降至 20
- **Linux 2 MiB 透明大页首次缺页直通**（`engine/src/kernel/alloc.rs`）：`alloc → madvise(MADV_HUGEPAGE) → write_bytes(0)`，实测大页命中率 100%（`AnonHugePages: 65536 kB / 65536 kB`）
- **Hybrid `BATCH4-L2` 权重面板共享**（`engine/src/kernel/pool.rs`, `mod.rs`, `yolo26s.rs`）：重权重层（如 `L5 3×3 s2` 单层快 `-10.9%`）在 4 物理核私有 L2 中复用 4 帧，其余层无屏障异步执行
- **极致体积**：`strip` 后可执行文件仅 **`654 KiB`（`669,520 bytes`）**，推理热路径 100% 零动态内存分配

---

## 基准成绩（阿里云 `ecs.u1-c1m1.2xlarge`，4 物理核 / 8 HT）

- 真实持续 AVX-512F FP32 硅片峰值（`true_peak.c`，2.27 GHz）：**`582.9 GFLOP/s`**（4 核 `580.0 GFLOP/s`）
- 评测口径：循环输入固定 `seed=42` 的 PyTorch FP32 测试张量（`[1, 3, 640, 640]`），**不含视频解码、YUV→RGB、resize 与 NMS**

| 引擎 / 模式 | 单帧延迟 (`LAT 4t`) | 单帧延迟 (`LAT 8t`) | 多流吞吐 | 真实算力 (`17.2 GF`) | 等价直卷 (`21.7 GF`) | `max_abs` |
|---|---:|---:|---:|---:|---:|---:|
| OpenVINO `2026.5.1` FP32 | 62.54 ms | 61.09 ms | 15.66 FPS (`nreq=4`) | — | 340.0 GFLOP/s (58.3%) | `2.14e-4` |
| **`yolo26s-skylake`** (`BATCH4-L2 4x`) | **52.28 ms** (min **51.48 ms**) | **57.84 ms** (min **56.92 ms**) | **22.47 FPS** (`44.51 ms/帧`) | **386.5 GFLOP/s (66.3%)** | **487.5 GFLOP/s (83.6%)** | **`2.537e-4`** |
| `yolo26s-skylake` (`STREAM 4x`) | — | — | **22.43 FPS** (`44.58 ms/帧`) | 385.8 GFLOP/s (66.2%) | 486.7 GFLOP/s (83.5%) | `2.537e-4` |
| `yolo26s-skylake` (`STREAM 8x HT`) | — | — | **21.11 FPS** (`47.37 ms/帧`) | 363.1 GFLOP/s (62.3%) | 458.1 GFLOP/s (78.6%) | `2.537e-4` |

对比 OpenVINO `2026.5.1` FP32：`THROUGHPUT` 提升 **`+43.5%`**，`LATENCY 4t` 降低 **`10.26 ms`（`-16.4%`）**，`LATENCY 8t` 降低 **`3.25 ms`（`-5.3%`）**。精度：`mean_abs = 8.359e-6`、`cls_max_abs = 2.310e-7`。

---

## 目录结构

```text
.
├── OPTIMIZATION_LOG.md            # 完整优化演进、失败路线与避坑记录
├── README.md
├── engine/
│   ├── Cargo.toml                 # opt-level=3, lto="fat", codegen-units=1, panic="abort"
│   ├── .cargo/config.toml         # target-cpu=skylake-avx512 + rsproxy 镜像源
│   └── src/
│       ├── main.rs                # 精度校验 + LATENCY / STREAM / LOCKSTEP / BATCH4-L2 基准
│       ├── weights.rs             # #![forbid(unsafe_code)] 权重加载与 nChw16c 打包
│       ├── yolo26s.rs             # #![forbid(unsafe_code)] 网络图与零分配 Workspace
│       └── kernel/                # 全部 unsafe 代码严格隔离在此目录
│           ├── affinity.rs        # 线程绑核 (sched_setaffinity)
│           ├── alloc.rs           # 64B / 2 MiB THP 对齐缓冲 (AlignedF32)
│           ├── conv_stem.rs       # 融合 L0+L1 Stem
│           ├── direct_asm.rs      # AVX-512F 内联汇编微内核 (6x4/12x2/12x1/3x3/边界4路)
│           ├── dwconv3x3.rs       # 深度可分离 3x3 卷积
│           ├── math.rs            # 精确 deg=5 exp2 / silu / sigmoid
│           ├── mod.rs             # 安全并行封装 & Batch4 调度接口
│           ├── ops.rs             # Attention / Upsample / MaxPool / Head Conv
│           ├── pool.rs            # SpinPool / SpinBarrier / Batch4Ctx / FTZ+DAZ
│           └── winograd4x4.rs     # Winograd F(4x4, 3x3) + 动态 L2 分块
└── export/
    └── yolo26s_face_manifest.json # 导出的 222 个张量清单（大权重二进制未入库）
```

---

## 构建与运行

> 模型权重源：`https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolo26s-face.pt`

### 1. 准备导出文件
本仓库不提交大型 `.pt` / `.onnx` / `.bin` 权重文件。将导出的以下文件放到 `/root/yolo-bench/export/`（或修改 [`engine/src/main.rs`](engine/src/main.rs#L210) 中的 `export_dir`）：
- `yolo26s_face_weights.bin`（FP32 权重二进制，39.01 MB）
- `yolo26s_face_manifest.json`（已包含在 `export/`）
- `test_input.bin`（`[1, 3, 640, 640]` FP32 测试输入）
- `ref_output.bin`（`[1, 15, 8400]` PyTorch FP32 参考输出）

### 2. 编译与执行（需支持 AVX-512F 的 x86_64 Linux CPU）

```bash
cd engine
cargo build --release --bin yolo26s-skylake
./target/release/yolo26s-skylake
```

> 说明：`engine/.cargo/config.toml` 配置了 `rsproxy-sparse` 国内镜像源与 `target-cpu=skylake-avx512`；如在海外网络或非 Skylake-SP CPU 上编译，请按需调整该文件。

---

## `unsafe` 隔离验证

```bash
grep -rn "unsafe" engine/src/ --exclude-dir=kernel
```

仅会输出 `weights.rs:1` 与 `yolo26s.rs:1` 中的 `#![forbid(unsafe_code)]`。

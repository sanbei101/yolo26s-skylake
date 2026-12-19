mod kernel;
mod weights;
mod yolo26s;

use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use kernel::{AlignedF32, Batch4Ctx, SpinBarrier, SpinPool};
use weights::RawWeights;
use yolo26s::{forward, forward_batch4_lane, forward_sync, Workspace, Yolo26sWeights};

const SILICON_PEAK_GFLOPS: f64 = 582.9;
const NOMINAL_GF_PER_FRAME: f64 = 21.7;
/// Actual MACs after Winograd `F(4x4,3x3)` (~17.2 GF) and factored `Up2(A @ W_a)` (-0.629 GF).
const REAL_GF_PER_FRAME: f64 = 16.57;

fn read_f32_bin(path: &Path) -> AlignedF32 {
    let bytes = fs::read(path).expect("failed to read binary tensor");
    let mut vals = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    AlignedF32::from_vec(&vals)
}

fn verify(output: &[f32], ref_out: &[f32]) {
    assert_eq!(output.len(), ref_out.len());
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f64;
    let mut max_idx = 0usize;
    let mut max_cls_abs = 0.0_f32;

    for i in 0..output.len() {
        let d = (output[i] - ref_out[i]).abs();
        sum_abs += d as f64;
        if d > max_abs {
            max_abs = d;
            max_idx = i;
        }
        if i >= 4 * 8400 && i < 5 * 8400 && d > max_cls_abs {
            max_cls_abs = d;
        }
    }
    let ch = max_idx / 8400;
    let anc = max_idx % 8400;
    println!(
        "VERIFY vs PyTorch FP32: max_abs={:.3e} (ch={} anc={} got={:.5} ref={:.5}) mean_abs={:.3e} cls_max_abs={:.3e}",
        max_abs, ch, anc, output[max_idx], ref_out[max_idx], sum_abs / output.len() as f64, max_cls_abs
    );
}

fn print_throughput(name: &str, label: &str, n_streams: usize, frames_per_stream: usize, wall: f64) {
    let total_frames = (n_streams * frames_per_stream) as f64;
    let fps = total_frames / wall;
    let real_gf = REAL_GF_PER_FRAME * fps;
    let eq_gf = NOMINAL_GF_PER_FRAME * fps;
    println!(
        "[{}] {} {} x {} frames = {} total | wall={:.2}s | {:.2} FPS | {:.2} ms/frame avg | real {:.1} GF/s ({:.1}%) | eq {:.1} GF/s ({:.1}%)",
        name,
        n_streams,
        label,
        frames_per_stream,
        total_frames as usize,
        wall,
        fps,
        1000.0 / fps,
        real_gf,
        100.0 * real_gf / SILICON_PEAK_GFLOPS,
        eq_gf,
        100.0 * eq_gf / SILICON_PEAK_GFLOPS,
    );
}

fn bench_latency(
    name: &str,
    cpus: &[usize],
    weights: &Yolo26sWeights,
    input: &[f32],
    ref_out: &[f32],
    warmup: usize,
    iters: usize,
) {
    let pool = SpinPool::new(cpus);
    let mut ws = Workspace::new();

    for _ in 0..warmup {
        forward(&pool, weights, input, &mut ws);
    }
    print!("[{}] ", name);
    verify(&ws.output, ref_out);

    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        forward(&pool, weights, input, &mut ws);
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = times[times.len() / 2];
    let avg: f64 = times.iter().sum::<f64>() / times.len() as f64;
    let min = times[0];
    let eq_gf = NOMINAL_GF_PER_FRAME / (med / 1000.0);
    let real_gf = REAL_GF_PER_FRAME / (med / 1000.0);
    println!(
        "  -> median={:.2} ms ({:.2} FPS) | min={:.2} ms ({:.2} FPS) | avg={:.2} ms ({:.2} FPS) | real {:.1} GF/s | eq {:.1} GF/s",
        med, 1000.0 / med, min, 1000.0 / min, avg, 1000.0 / avg, real_gf, eq_gf
    );
}

fn bench_multistream(
    name: &str,
    cpus: &[usize],
    weights: Arc<Yolo26sWeights>,
    input: Arc<AlignedF32>,
    frames_per_stream: usize,
) {
    let handles: Vec<_> = cpus
        .iter()
        .map(|&cpu| {
            let w = Arc::clone(&weights);
            let inp = Arc::clone(&input);
            thread::spawn(move || {
                let pool = SpinPool::new(&[cpu]);
                let mut ws = Workspace::new();
                forward(&pool, &w, &inp, &mut ws);
                forward(&pool, &w, &inp, &mut ws);
                let s0 = Instant::now();
                for _ in 0..frames_per_stream {
                    forward(&pool, &w, &inp, &mut ws);
                }
                s0.elapsed().as_secs_f64()
            })
        })
        .collect();
    let max_dt = handles.into_iter().map(|h| h.join().unwrap()).fold(0.0_f64, f64::max);
    print_throughput(name, "streams", cpus.len(), frames_per_stream, max_dt);
}

fn bench_lockstep(
    name: &str,
    cpus: &[usize],
    weights: Arc<Yolo26sWeights>,
    input: Arc<AlignedF32>,
    ref_out: &[f32],
    frames_per_stream: usize,
) {
    let n_streams = cpus.len();
    let barrier = Arc::new(SpinBarrier::new(n_streams));
    let start_barrier = Arc::new(SpinBarrier::new(n_streams));
    let handles: Vec<_> = cpus
        .iter()
        .map(|&cpu| {
            let w = Arc::clone(&weights);
            let inp = Arc::clone(&input);
            let bar = Arc::clone(&barrier);
            let sbar = Arc::clone(&start_barrier);
            thread::spawn(move || {
                let pool = SpinPool::new(&[cpu]);
                let mut ws = Workspace::new();
                let sync = || bar.wait();
                forward_sync(&pool, &w, &inp, &mut ws, &sync);
                forward_sync(&pool, &w, &inp, &mut ws, &sync);
                sbar.wait();
                let s0 = Instant::now();
                for _ in 0..frames_per_stream {
                    forward_sync(&pool, &w, &inp, &mut ws, &sync);
                }
                (s0.elapsed().as_secs_f64(), ws.output)
            })
        })
        .collect();
    let mut max_dt = 0.0_f64;
    let mut first_out = None;
    for h in handles {
        let (dt, out) = h.join().unwrap();
        max_dt = max_dt.max(dt);
        if first_out.is_none() {
            first_out = Some(out);
        }
    }
    print_throughput(name, "streams", n_streams, frames_per_stream, max_dt);
    if let Some(out) = first_out {
        print!("  ");
        verify(&out, ref_out);
    }
}

fn bench_batch4(
    name: &str,
    cpus: &[usize; 4],
    weights: Arc<Yolo26sWeights>,
    input: Arc<AlignedF32>,
    ref_out: &[f32],
    frames_per_stream: usize,
) {
    let ctx = Arc::new(Batch4Ctx::new());
    let start_barrier = Arc::new(SpinBarrier::new(4));
    let handles: Vec<_> = (0..4)
        .map(|tid| {
            let cpu = cpus[tid];
            let w = Arc::clone(&weights);
            let inp = Arc::clone(&input);
            let c = Arc::clone(&ctx);
            let sbar = Arc::clone(&start_barrier);
            thread::spawn(move || {
                let pool = SpinPool::new(&[cpu]);
                let mut ws = Workspace::new();
                forward_batch4_lane(&pool, &w, &inp, &mut ws, &c, tid);
                forward_batch4_lane(&pool, &w, &inp, &mut ws, &c, tid);
                sbar.wait();
                let s0 = Instant::now();
                for _ in 0..frames_per_stream {
                    forward_batch4_lane(&pool, &w, &inp, &mut ws, &c, tid);
                }
                (s0.elapsed().as_secs_f64(), ws.output)
            })
        })
        .collect();
    let mut max_dt = 0.0_f64;
    let mut first_out = None;
    for h in handles {
        let (dt, out) = h.join().unwrap();
        max_dt = max_dt.max(dt);
        if first_out.is_none() {
            first_out = Some(out);
        }
    }
    print_throughput(name, "lanes", 4, frames_per_stream, max_dt);
    if let Some(out) = first_out {
        print!("  ");
        verify(&out, ref_out);
    }
}

fn main() {
    let export_arg = env::args()
        .nth(1)
        .unwrap_or_else(|| "/root/yolo-bench/export".to_string());
    let export_dir = Path::new(&export_arg);
    let t_load = Instant::now();
    let rw = RawWeights::load(
        &export_dir.join("yolo26s_face_weights.bin"),
        &export_dir.join("yolo26s_face_manifest.json"),
    );
    let weights = Arc::new(Yolo26sWeights::load(&rw));
    let input = Arc::new(read_f32_bin(&export_dir.join("test_input.bin")));
    let ref_out = read_f32_bin(&export_dir.join("ref_output.bin"));
    println!(
        "Loaded & packed weights into nChw16c in {:.1} ms (export: {})",
        t_load.elapsed().as_secs_f64() * 1000.0,
        export_dir.display()
    );

    bench_latency("LATENCY 4t phys [0,2,4,6]", &[0, 2, 4, 6], &weights, &input, &ref_out, 5, 25);
    bench_latency("LATENCY 8t HT   [0..8]   ", &[0, 1, 2, 3, 4, 5, 6, 7], &weights, &input, &ref_out, 5, 25);

    bench_multistream("STREAM 4x phys [0,2,4,6]", &[0, 2, 4, 6], Arc::clone(&weights), Arc::clone(&input), 20);
    bench_lockstep("LOCKSTEP 4x    [0,2,4,6]", &[0, 2, 4, 6], Arc::clone(&weights), Arc::clone(&input), &ref_out, 20);
    bench_batch4("BATCH4-L2 4x   [0,2,4,6]", &[0, 2, 4, 6], Arc::clone(&weights), Arc::clone(&input), &ref_out, 20);
    bench_multistream("STREAM 8x HT   [0..8]   ", &[0, 1, 2, 3, 4, 5, 6, 7], Arc::clone(&weights), Arc::clone(&input), 12);

    println!("\nNOTE: Sustained AVX-512F FP32 silicon peak = {:.1} GFLOP/s (4 phys cores @ 2.27 GHz).", SILICON_PEAK_GFLOPS);
    println!("      real = post-Winograd + factored-Up2 ({:.2} GF/frame) | eq = nominal direct-conv ({:.1} GF/frame).", REAL_GF_PER_FRAME, NOMINAL_GF_PER_FRAME);
    println!("      OpenVINO 2026.5.1 FP32 baseline = 15.66 FPS (THROUGHPUT) / 16.37 FPS (LATENCY 8t).");
}

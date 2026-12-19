use std::cell::UnsafeCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};

use super::AlignedF32;
use super::affinity::pin_current_thread;

/// Provenance-preserving wrapper for sharing immutable raw pointers across `SpinPool` workers.
#[derive(Clone, Copy)]
pub struct SyncConstPtr<T>(pub *const T);
unsafe impl<T> Send for SyncConstPtr<T> {}
unsafe impl<T> Sync for SyncConstPtr<T> {}

impl<T> SyncConstPtr<T> {
    #[inline]
    pub fn as_ptr(self) -> *const T {
        self.0
    }
}

/// Provenance-preserving wrapper for sharing disjoint mutable raw pointers across `SpinPool` workers.
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(pub *mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    #[inline]
    pub fn as_ptr(self) -> *mut T {
        self.0
    }
}

/// Shared scratch space for multi-threaded Winograd `p`-split on small spatial grids (e.g. `20x20`).
pub struct SharedWinoVM {
    pub v: UnsafeCell<AlignedF32>,
    pub m: UnsafeCell<AlignedF32>,
}
unsafe impl Sync for SharedWinoVM {}

struct Shared {
    n_threads: usize,
    epoch: AtomicUsize,
    done: AtomicUsize,
    stop: AtomicBool,
    job_fn: AtomicPtr<()>,
    job_ctx: AtomicPtr<()>,
}

/// Ultra-low-latency persistent spin-wait thread pool for Skylake-SP.
/// Uses generation counters + `core::hint::spin_loop()` so inter-layer barrier
/// latency is ~100-300 nanoseconds (vs ~10-30 microseconds for OS mutex/condvar).
pub struct SpinPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    /// Allocated only when `n_threads > 1` so `STREAM 4x/8x` pay zero memory overhead.
    wino_vm: Option<SharedWinoVM>,
}

#[inline]
fn enable_ftz_daz() {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let mut csr: u32 = 0;
        core::arch::asm!(
            "stmxcsr [{p}]",
            "or dword ptr [{p}], 0x8040",
            "ldmxcsr [{p}]",
            p = in(reg) &mut csr,
            options(nostack, preserves_flags),
        );
    }
}

/// Cache-line-padded sense-reversing generation spin barrier for lockstep multi-frame execution.
/// Keeps all physical cores synchronized on the exact same layer so packed weights stay hot in L3!
#[repr(align(64))]
pub struct SpinBarrier {
    n: usize,
    count: AtomicUsize,
    generation: AtomicUsize,
}

impl SpinBarrier {
    pub fn new(n: usize) -> Self {
        Self {
            n: n.max(1),
            count: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn wait(&self) {
        if self.n <= 1 {
            return;
        }
        let my_gen = self.generation.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.store(0, Ordering::Release);
            self.generation.store(my_gen.wrapping_add(1), Ordering::Release);
        } else {
            while self.generation.load(Ordering::Acquire) == my_gen {
                core::hint::spin_loop();
            }
        }
    }
}

#[repr(align(64))]
struct FrameMailboxSlot {
    inp: AtomicUsize,
    out: AtomicUsize,
    res: AtomicUsize,
}

/// 4-stream L2 weight-sharing coordinator: lets 4 physical cores share a single layer's
/// weight panels in their private 1 MiB L2 caches across 4 independent frames simultaneously!
pub struct Batch4Ctx {
    n: usize,
    bar: SpinBarrier,
    slots: [FrameMailboxSlot; 4],
}

impl Batch4Ctx {
    pub fn new() -> Self {
        Self {
            n: 4,
            bar: SpinBarrier::new(4),
            slots: core::array::from_fn(|_| FrameMailboxSlot {
                inp: AtomicUsize::new(0),
                out: AtomicUsize::new(0),
                res: AtomicUsize::new(0),
            }),
        }
    }

    #[inline]
    pub fn num_streams(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn barrier(&self) {
        self.bar.wait();
    }

    #[inline]
    pub(super) fn publish_and_gather(&self, tid: usize, inp: usize, out: usize, res: usize) -> [(usize, usize, usize); 4] {
        self.slots[tid].inp.store(inp, Ordering::Relaxed);
        self.slots[tid].out.store(out, Ordering::Relaxed);
        self.slots[tid].res.store(res, Ordering::Relaxed);
        self.bar.wait();
        core::array::from_fn(|i| {
            (
                self.slots[i].inp.load(Ordering::Relaxed),
                self.slots[i].out.load(Ordering::Relaxed),
                self.slots[i].res.load(Ordering::Relaxed),
            )
        })
    }
}

impl SpinPool {
    /// Create a pool with `cpus.len()` threads.
    /// Thread 0 runs on the calling thread (pinned to `cpus[0]`).
    /// Worker threads `1..cpus.len()` are pinned to `cpus[1..]`.
    pub fn new(cpus: &[usize]) -> Self {
        let n_threads = cpus.len().max(1);
        pin_current_thread(cpus[0]);
        enable_ftz_daz();

        let shared = Arc::new(Shared {
            n_threads,
            epoch: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            job_fn: AtomicPtr::new(core::ptr::null_mut()),
            job_ctx: AtomicPtr::new(core::ptr::null_mut()),
        });

        let mut handles = Vec::with_capacity(n_threads.saturating_sub(1));
        for tid in 1..n_threads {
            let sh = Arc::clone(&shared);
            let cpu = cpus[tid];
            let h = thread::spawn(move || {
                pin_current_thread(cpu);
                enable_ftz_daz();
                let mut seen_epoch = 0usize;
                loop {
                    let cur = sh.epoch.load(Ordering::Acquire);
                    if cur == seen_epoch {
                        if sh.stop.load(Ordering::Relaxed) {
                            break;
                        }
                        core::hint::spin_loop();
                        continue;
                    }
                    seen_epoch = cur;
                    if sh.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let f_ptr = sh.job_fn.load(Ordering::Acquire);
                    let ctx_ptr = sh.job_ctx.load(Ordering::Acquire);
                    let func: fn(*const (), usize, usize) = unsafe { core::mem::transmute(f_ptr) };
                    func(ctx_ptr, tid, sh.n_threads);
                    sh.done.fetch_add(1, Ordering::Release);
                }
            });
            handles.push(h);
        }

        // Max 20x20 Winograd F(4x4) grid: 36 matrices * 32 blks * 25 tiles * 16 f32 (1.84 MiB each)
        let wino_vm = (n_threads > 1).then(|| SharedWinoVM {
            v: UnsafeCell::new(AlignedF32::zeros(36 * 32 * 25 * 16)),
            m: UnsafeCell::new(AlignedF32::zeros(36 * 32 * 25 * 16)),
        });

        Self { shared, handles, wino_vm }
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.shared.n_threads
    }

    #[inline]
    pub fn shared_wino_vm(&self) -> Option<&SharedWinoVM> {
        self.wino_vm.as_ref()
    }

    /// Execute `f(tid, n_threads)` concurrently across all threads, blocking until all finish.
    #[inline]
    pub fn parallel<F: Fn(usize, usize) + Sync>(&self, f: &F) {
        let n = self.shared.n_threads;
        if n <= 1 {
            f(0, 1);
            return;
        }

        fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, n_threads: usize) {
            let func = unsafe { &*(ctx as *const F) };
            func(tid, n_threads);
        }

        let fn_ptr = trampoline::<F> as *mut ();
        let ctx_ptr = (f as *const F).cast_mut().cast();
        self.shared.done.store(0, Ordering::Release);
        self.shared.job_fn.store(fn_ptr, Ordering::Release);
        self.shared.job_ctx.store(ctx_ptr, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);

        // Execute tid=0 on calling thread
        f(0, n);

        // Spin-wait for all workers (tid 1..n)
        let target = n - 1;
        while self.shared.done.load(Ordering::Acquire) < target {
            core::hint::spin_loop();
        }
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.shared.epoch.fetch_add(1, Ordering::Release);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

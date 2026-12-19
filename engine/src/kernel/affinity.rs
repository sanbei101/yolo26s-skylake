#[cfg(target_os = "linux")]
#[repr(C)]
struct CpuSet {
    bits: [u64; 16], // 1024 CPUs
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
}

/// Pin the current OS thread to a specific logical CPU id.
pub fn pin_current_thread(cpu_id: usize) {
    #[cfg(target_os = "linux")]
    {
        if cpu_id >= 1024 {
            return;
        }
        let mut set = CpuSet { bits: [0u64; 16] };
        set.bits[cpu_id / 64] |= 1u64 << (cpu_id % 64);
        unsafe {
            let _ = sched_setaffinity(0, core::mem::size_of::<CpuSet>(), &set);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu_id;
    }
}

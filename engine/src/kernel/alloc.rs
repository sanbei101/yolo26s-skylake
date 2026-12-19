use std::alloc::{alloc, alloc_zeroed, dealloc, Layout};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

/// 64-byte cache-line aligned FP32 buffer for AVX-512F aligned loads/stores.
pub struct AlignedF32 {
    ptr: NonNull<f32>,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedF32 {}
unsafe impl Sync for AlignedF32 {}

#[cfg(target_os = "linux")]
extern "C" {
    fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
}

#[cfg(target_os = "linux")]
const MADV_HUGEPAGE: i32 = 14;
const HUGE_PAGE_SIZE: usize = 2 * 1024 * 1024;

impl AlignedF32 {
    #[inline]
    pub fn zeros(len: usize) -> Self {
        // Clamp to at least 16 floats (64B) to avoid zero-sized allocations.
        let actual_len = len.max(16);
        let bytes = actual_len.checked_mul(4).expect("AlignedF32 size overflow");
        if bytes >= HUGE_PAGE_SIZE {
            // Allocate unzeroed, hint MADV_HUGEPAGE *before* first touch so pages fault directly as 2 MiB THP!
            let aligned_bytes = (bytes + HUGE_PAGE_SIZE - 1) & !(HUGE_PAGE_SIZE - 1);
            let layout = Layout::from_size_align(aligned_bytes, HUGE_PAGE_SIZE).expect("invalid layout");
            let raw = unsafe { alloc(layout) as *mut f32 };
            let ptr = NonNull::new(raw).expect("OOM in AlignedF32::zeros");
            #[cfg(target_os = "linux")]
            unsafe {
                let _ = madvise(raw as *mut core::ffi::c_void, aligned_bytes, MADV_HUGEPAGE);
            }
            unsafe {
                core::ptr::write_bytes(raw as *mut u8, 0, aligned_bytes);
            }
            return Self { ptr, len, layout };
        }
        let aligned_bytes = (bytes + 63) & !63;
        let layout = Layout::from_size_align(aligned_bytes, 64).expect("invalid layout");
        let raw = unsafe { alloc_zeroed(layout) as *mut f32 };
        let ptr = NonNull::new(raw).expect("OOM in AlignedF32::zeros");
        Self { ptr, len, layout }
    }

    #[inline]
    pub fn from_vec(src: &[f32]) -> Self {
        let mut buf = Self::zeros(src.len());
        buf.as_mut_slice().copy_from_slice(src);
        buf
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Deref for AlignedF32 {
    type Target = [f32];
    #[inline]
    fn deref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl DerefMut for AlignedF32 {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        self.as_mut_slice()
    }
}

impl Drop for AlignedF32 {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.ptr.as_ptr() as *mut u8, self.layout);
        }
    }
}

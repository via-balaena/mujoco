//! Lock-free [`GlobalAlloc`] wrapper over [`std::alloc::System`] for test-only heap-allocation
//! counting and peak-footprint verification.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

static ALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static DEALLOC_COUNT: AtomicU64 = AtomicU64::new(0);
static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);
static LIVE_BYTES: AtomicI64 = AtomicI64::new(0);
static PEAK_LIVE_BYTES: AtomicI64 = AtomicI64::new(0);

/// Snapshot of cumulative and live heap allocation metrics recorded by [`CountingAlloc`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocSnapshot {
    /// Total calls to `alloc`, `alloc_zeroed`, and `realloc`.
    pub alloc_count: u64,
    /// Total calls to `dealloc`.
    pub dealloc_count: u64,
    /// Cumulative allocated bytes across `alloc`, `alloc_zeroed`, and `realloc` growth.
    pub alloc_bytes: u64,
    /// Net currently live bytes (`alloc - dealloc`).
    pub live_bytes: i64,
    /// High-water mark of `live_bytes` since the last [`CountingAlloc::reset_peak`].
    pub peak_live_bytes: i64,
}

/// Delta of heap allocation activity measured across a closure via [`CountingAlloc::measure`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AllocDelta {
    /// Number of allocations performed during the measured closure.
    pub alloc_count: u64,
    /// Number of deallocations performed during the measured closure.
    pub dealloc_count: u64,
    /// Total bytes allocated during the measured closure.
    pub alloc_bytes: u64,
    /// Net change in live heap bytes (`after.live_bytes - before.live_bytes`).
    pub net_live_bytes: i64,
    /// Peak increase in live heap bytes above `before.live_bytes` during the closure.
    pub peak_live_delta: i64,
}

/// Global allocator wrapper around [`std::alloc::System`] that records allocation counts and bytes.
///
/// Install in a test or benchmark binary with:
/// ```ignore
/// #[global_allocator]
/// static ALLOC: mujoco_sys_oracle::CountingAlloc = mujoco_sys_oracle::CountingAlloc;
/// ```
pub struct CountingAlloc;

#[inline]
fn record_live_delta(delta: i64) {
    let cur = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
    if delta > 0 {
        let mut peak = PEAK_LIVE_BYTES.load(Ordering::Relaxed);
        while cur > peak {
            match PEAK_LIVE_BYTES.compare_exchange_weak(
                peak,
                cur,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
    }
}

impl CountingAlloc {
    /// Read the current global allocation counters.
    #[must_use]
    pub fn snapshot() -> AllocSnapshot {
        AllocSnapshot {
            alloc_count: ALLOC_COUNT.load(Ordering::SeqCst),
            dealloc_count: DEALLOC_COUNT.load(Ordering::SeqCst),
            alloc_bytes: ALLOC_BYTES.load(Ordering::SeqCst),
            live_bytes: LIVE_BYTES.load(Ordering::SeqCst),
            peak_live_bytes: PEAK_LIVE_BYTES.load(Ordering::SeqCst),
        }
    }

    /// Reset `peak_live_bytes` to the current `live_bytes` baseline.
    pub fn reset_peak() {
        let cur = LIVE_BYTES.load(Ordering::SeqCst);
        PEAK_LIVE_BYTES.store(cur, Ordering::SeqCst);
    }

    /// Measure heap allocations performed while executing `f`.
    pub fn measure<T>(f: impl FnOnce() -> T) -> (T, AllocDelta) {
        Self::reset_peak();
        let before = Self::snapshot();
        let out = f();
        let after = Self::snapshot();
        let delta = AllocDelta {
            alloc_count: after.alloc_count.saturating_sub(before.alloc_count),
            dealloc_count: after.dealloc_count.saturating_sub(before.dealloc_count),
            alloc_bytes: after.alloc_bytes.saturating_sub(before.alloc_bytes),
            net_live_bytes: after.live_bytes - before.live_bytes,
            peak_live_delta: (after.peak_live_bytes - before.live_bytes).max(0),
        };
        (out, delta)
    }
}

#[allow(clippy::cast_possible_wrap)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let sz = layout.size();
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(sz as u64, Ordering::Relaxed);
            record_live_delta(sz as i64);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        record_live_delta(-(layout.size() as i64));
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            let sz = layout.size();
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(sz as u64, Ordering::Relaxed);
            record_live_delta(sz as i64);
        }
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            let old_sz = layout.size();
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size as u64, Ordering::Relaxed);
            record_live_delta(new_size as i64 - old_sz as i64);
        }
        new_ptr
    }
}

// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Zero-allocation steady-state scratch buffer helpers backed by [`mujoco_types::MjDataScratch`].

use mujoco_types::MjData;

pub(crate) const SLOT_SOLVER: usize = 0;
pub(crate) const SLOT_COLLISION: usize = 1;
pub(crate) const SLOT_GJK: usize = 2;
pub(crate) const SLOT_CONSTRAINT: usize = 3;
pub(crate) const SLOT_ISLAND: usize = 4;
pub(crate) const SLOT_SMOOTH: usize = 5;
pub(crate) const SLOT_PASSIVE: usize = 6;
pub(crate) const SLOT_FORWARD: usize = 7;
pub(crate) const SLOT_METRIC: usize = 8;
pub(crate) const SLOT_IPC: usize = 9;
pub(crate) const SLOT_CONTINUOUS: usize = 10;
pub(crate) const SLOT_MISC: usize = 11;
pub(crate) const SLOT_DERIV: usize = 12;

/// Resize `v` to `n` elements initialized to `T::default()` without allocating if `v.capacity() >= n`.
#[inline]
pub(crate) fn reuse_zero<T: Copy + Default>(v: &mut Vec<T>, n: usize) {
    v.clear();
    v.resize(n, T::default());
}

/// Resize `v` to `n` elements initialized to `val` without allocating if `v.capacity() >= n`.
#[inline]
pub(crate) fn reuse_fill<T: Copy>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

/// Copy `src` into `v` without allocating if `v.capacity() >= src.len()`.
#[inline]
pub(crate) fn reuse_slice<T: Copy>(v: &mut Vec<T>, src: &[T]) {
    v.clear();
    v.extend_from_slice(src);
}

/// Clear `v` and ensure at least `cap` capacity without allocating if `v.capacity() >= cap`.
#[inline]
pub(crate) fn reuse_cap<T>(v: &mut Vec<T>, cap: usize) {
    v.clear();
    if v.capacity() < cap {
        v.reserve(cap - v.capacity());
    }
}

/// Borrow the subsystem scratch struct in `slot` alongside `&mut MjData` with zero steady-state
/// heap allocations.
#[inline]
pub(crate) fn with_slot<T: Default + Send + Sync + 'static, R>(
    data: &mut MjData,
    slot: usize,
    f: impl FnOnce(&mut MjData, &mut T) -> R,
) -> R {
    let mut sc = data.scratch.take_slot::<T>(slot);
    let out = f(data, &mut sc);
    data.scratch.put_slot(slot, sc);
    out
}

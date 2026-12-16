// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Safe dual-ended bump and scratch-stack [`Arena`] matching MuJoCo 4.1.1's `engine_memory.c`.
//!
//! Persistent per-step constraint/contact/island allocations grow **upward** from byte `0`
//! (`parena`), while temporary solver/collision scratch frames grow **downward** from `narena`
//! (`pstack`). Splitting at `parena` allows safe Rust callers to hold disjoint mutable slices
//! into both regions simultaneously with zero `unsafe` code.

use core::fmt;

/// Errors raised by [`Arena`] operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    /// Requested alignment is zero or not a power of two.
    InvalidAlignment {
        /// The rejected alignment value.
        alignment: usize,
    },
    /// Upward arena and downward stack met (`parena + padding + requested > narena - pstack`).
    OutOfMemory {
        /// Bytes requested.
        requested: usize,
        /// Bytes available between `parena` and `narena - pstack`.
        available: usize,
        /// Total arena capacity in bytes.
        capacity: usize,
    },
    /// Attempted to reset the persistent arena while temporary stack frames are still active.
    ResetWithActiveStack {
        /// Bytes still allocated on the downward stack (`pstack`).
        active_stack_bytes: usize,
    },
    /// Attempted to pop a [`StackMark`] that does not match the current stack frame base.
    MismatchedStackMark,
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidAlignment { alignment } => {
                write!(
                    f,
                    "arena alignment must be a power of two (got {alignment})"
                )
            }
            Self::OutOfMemory {
                requested,
                available,
                capacity,
            } => write!(
                f,
                "arena out of memory: requested {requested} B, available {available} B, capacity {capacity} B"
            ),
            Self::ResetWithActiveStack { active_stack_bytes } => write!(
                f,
                "cannot reset arena while {active_stack_bytes} B remain on the scratch stack"
            ),
            Self::MismatchedStackMark => {
                write!(f, "stack mark restored out of LIFO order")
            }
        }
    }
}

impl std::error::Error for ArenaError {}

/// Byte range handle within an [`Arena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaSpan {
    offset: usize,
    len: usize,
}

impl ArenaSpan {
    /// Byte offset from the beginning of the arena buffer.
    pub const fn offset(self) -> usize {
        self.offset
    }

    /// Length of the allocation in bytes.
    pub const fn len(self) -> usize {
        self.len
    }

    /// Return `true` when `len == 0`.
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

/// Saved downward-stack watermark returned by [`Arena::mark_stack`] and consumed by [`Arena::free_stack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackMark {
    prev_pbase: usize,
    prev_pstack: usize,
    frame_base: usize,
}

/// Dual-ended contiguous arena + LIFO scratch stack matching MuJoCo 4.1.1's `mjData` memory model.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Debug)]
pub struct Arena {
    buf: Vec<u8>,
    parena: usize,
    pstack: usize,
    pbase: usize,
    maxuse_arena: usize,
    maxuse_stack: usize,
}

#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
struct ArenaSerde {
    capacity: usize,
    parena: usize,
    pstack: usize,
    pbase: usize,
    maxuse_arena: usize,
    maxuse_stack: usize,
}

#[cfg(feature = "serde")]
impl serde::Serialize for Arena {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        ArenaSerde {
            capacity: self.buf.len(),
            parena: self.parena,
            pstack: self.pstack,
            pbase: self.pbase,
            maxuse_arena: self.maxuse_arena,
            maxuse_stack: self.maxuse_stack,
        }
        .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Arena {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = ArenaSerde::deserialize(deserializer)?;
        if raw.parena.saturating_add(raw.pstack) > raw.capacity || raw.pbase > raw.pstack {
            return Err(serde::de::Error::custom(
                "invalid Arena watermarks: parena + pstack exceeds capacity or pbase > pstack",
            ));
        }
        Ok(Self {
            buf: vec![0_u8; raw.capacity],
            parena: raw.parena,
            pstack: raw.pstack,
            pbase: raw.pbase,
            maxuse_arena: raw.maxuse_arena.min(raw.capacity),
            maxuse_stack: raw.maxuse_stack.min(raw.capacity),
        })
    }
}

impl Arena {
    /// Construct a zero-initialized arena with capacity `narena` bytes.
    pub fn new(narena: usize) -> Self {
        Self {
            buf: vec![0_u8; narena],
            parena: 0,
            pstack: 0,
            pbase: 0,
            maxuse_arena: 0,
            maxuse_stack: 0,
        }
    }

    /// Total capacity (`narena`) in bytes.
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Current upward persistent arena offset (`parena`) in bytes.
    pub const fn parena(&self) -> usize {
        self.parena
    }

    /// Current downward scratch stack usage (`pstack`) in bytes.
    pub const fn pstack(&self) -> usize {
        self.pstack
    }

    /// Peak combined arena + stack usage (`maxuse_arena`) in bytes.
    pub const fn maxuse_arena(&self) -> usize {
        self.maxuse_arena
    }

    /// Peak scratch stack usage (`maxuse_stack`) in bytes.
    pub const fn maxuse_stack(&self) -> usize {
        self.maxuse_stack
    }

    /// Unallocated bytes remaining between upward `parena` and downward `pstack`.
    ///
    /// Uses saturating subtraction so concurrent or boundary queries cannot underflow
    /// (matching upstream `ed6d7d3f2`'s `mj_stackBytesAvailable` invariant).
    pub fn bytes_available(&self) -> usize {
        self.buf
            .len()
            .saturating_sub(self.parena.saturating_add(self.pstack))
    }

    /// Reset persistent upward allocations (`parena = 0`) at the start of a constraint pass.
    ///
    /// # Errors
    /// Returns [`ArenaError::ResetWithActiveStack`] if any scratch stack frame is still live.
    pub fn reset_arena(&mut self) -> Result<(), ArenaError> {
        if self.pstack != 0 {
            return Err(ArenaError::ResetWithActiveStack {
                active_stack_bytes: self.pstack,
            });
        }
        self.parena = 0;
        Ok(())
    }

    /// Infallibly clear arena cursors and peak utilization statistics (`mj_resetData`).
    pub fn reset_all(&mut self) {
        self.parena = 0;
        self.pstack = 0;
        self.pbase = 0;
        self.maxuse_arena = 0;
        self.maxuse_stack = 0;
    }

    /// Rewind the upward persistent arena cursor back to `new_parena` (clamped to `<= self.parena`),
    /// reclaiming transient candidate buffers while active stack frames remain live (`d->parena = ...`).
    pub fn truncate_arena(&mut self, new_parena: usize) {
        if new_parena < self.parena {
            self.parena = new_parena;
        }
    }

    /// Align the upward persistent arena cursor to `alignment` (`alignArena`), returning the aligned offset.
    ///
    /// # Errors
    /// Returns [`ArenaError::InvalidAlignment`] if `alignment` is not a power of two, or
    /// [`ArenaError::OutOfMemory`] if alignment padding would collide with the scratch stack.
    pub fn align_arena(&mut self, alignment: usize) -> Result<usize, ArenaError> {
        let span = self.alloc_arena(0, alignment)?;
        Ok(span.offset)
    }

    /// Allocate `bytes` with `alignment` from the upward persistent arena.
    ///
    /// # Errors
    /// Returns [`ArenaError::InvalidAlignment`] if `alignment` is not a power of two, or
    /// [`ArenaError::OutOfMemory`] if insufficient free space remains below the scratch stack.
    pub fn alloc_arena(&mut self, bytes: usize, alignment: usize) -> Result<ArenaSpan, ArenaError> {
        validate_alignment(alignment)?;
        let rem = self.parena & (alignment - 1);
        let padding = if rem == 0 { 0 } else { alignment - rem };
        let needed = padding.checked_add(bytes).ok_or(ArenaError::OutOfMemory {
            requested: bytes,
            available: self.bytes_available(),
            capacity: self.buf.len(),
        })?;
        let avail = self.bytes_available();
        if needed > avail {
            return Err(ArenaError::OutOfMemory {
                requested: bytes,
                available: avail,
                capacity: self.buf.len(),
            });
        }
        let offset = self.parena + padding;
        self.buf[offset..offset + bytes].fill(0);
        self.parena = offset + bytes;
        self.maxuse_arena = self.maxuse_arena.max(self.parena + self.pstack);
        Ok(ArenaSpan { offset, len: bytes })
    }

    /// Begin a new LIFO scratch stack frame (`mj_markStack`).
    pub fn mark_stack(&mut self) -> StackMark {
        let prev_pbase = self.pbase;
        let prev_pstack = self.pstack;
        self.pbase = self.pstack.max(1);
        let frame_base = self.pbase;
        StackMark {
            prev_pbase,
            prev_pstack,
            frame_base,
        }
    }

    /// Allocate `bytes` with `alignment` from the downward scratch stack (`mj_stackAllocByte`).
    ///
    /// # Errors
    /// Returns [`ArenaError::InvalidAlignment`] if `alignment` is not a power of two, or
    /// [`ArenaError::OutOfMemory`] if the allocation would collide with `parena`.
    pub fn alloc_stack(&mut self, bytes: usize, alignment: usize) -> Result<ArenaSpan, ArenaError> {
        validate_alignment(alignment)?;
        let cap = self.buf.len();
        let current_top = cap - self.pstack;
        if bytes > current_top.saturating_sub(self.parena) {
            return Err(ArenaError::OutOfMemory {
                requested: bytes,
                available: self.bytes_available(),
                capacity: cap,
            });
        }
        let unaligned_top = current_top - bytes;
        let aligned_top = unaligned_top & !(alignment - 1);
        if aligned_top < self.parena {
            return Err(ArenaError::OutOfMemory {
                requested: bytes,
                available: self.bytes_available(),
                capacity: cap,
            });
        }
        self.buf[aligned_top..aligned_top + bytes].fill(0);
        self.pstack = cap - aligned_top;
        self.maxuse_stack = self.maxuse_stack.max(self.pstack);
        self.maxuse_arena = self.maxuse_arena.max(self.parena + self.pstack);
        Ok(ArenaSpan {
            offset: aligned_top,
            len: bytes,
        })
    }

    /// Pop a LIFO scratch stack frame back to `mark` (`mj_freeStack`).
    ///
    /// # Errors
    /// Returns [`ArenaError::MismatchedStackMark`] if `mark` is not the innermost active frame.
    pub fn free_stack(&mut self, mark: StackMark) -> Result<(), ArenaError> {
        if self.pbase != mark.frame_base {
            return Err(ArenaError::MismatchedStackMark);
        }
        self.pbase = mark.prev_pbase;
        self.pstack = mark.prev_pstack;
        Ok(())
    }

    /// Borrow an immutable byte slice for `span`.
    pub fn slice(&self, span: ArenaSpan) -> &[u8] {
        &self.buf[span.offset..span.offset + span.len]
    }

    /// Borrow a mutable byte slice for `span`.
    pub fn slice_mut(&mut self, span: ArenaSpan) -> &mut [u8] {
        &mut self.buf[span.offset..span.offset + span.len]
    }

    /// Split the underlying buffer into disjoint `(persistent_arena, active_stack)` mutable slices.
    ///
    /// Enables simultaneous safe mutation of constraint data in `[0..parena]` and solver scratch
    /// data in `[capacity - pstack..capacity]`.
    pub fn split_arena_and_stack_mut(&mut self) -> (&mut [u8], &mut [u8]) {
        let parena = self.parena;
        let free_gap = self.buf.len() - parena - self.pstack;
        let (arena_half, rest) = self.buf.split_at_mut(parena);
        let (_unused_gap, stack_half) = rest.split_at_mut(free_gap);
        (arena_half, stack_half)
    }
}

const fn validate_alignment(alignment: usize) -> Result<(), ArenaError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        Err(ArenaError::InvalidAlignment { alignment })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dual_ended_arena_and_stack_respect_alignment_and_bounds() {
        let mut arena = Arena::new(256);
        assert_eq!(arena.bytes_available(), 256);

        let a1 = arena.alloc_arena(13, 8).expect("first arena alloc");
        assert_eq!(a1.offset(), 0);
        assert_eq!(arena.parena(), 13);

        let a2 = arena.alloc_arena(24, 16).expect("aligned arena alloc");
        assert_eq!(a2.offset(), 16, "must align up from 13 to 16");
        assert_eq!(arena.parena(), 40);

        let m1 = arena.mark_stack();
        let s1 = arena.alloc_stack(32, 16).expect("outer stack alloc");
        assert_eq!(s1.offset() % 16, 0);

        let m2 = arena.mark_stack();
        let s2 = arena.alloc_stack(64, 32).expect("inner stack alloc");
        assert_eq!(s2.offset() % 32, 0);

        // Cannot reset persistent arena while stack frames are live.
        assert_eq!(
            arena.reset_arena(),
            Err(ArenaError::ResetWithActiveStack {
                active_stack_bytes: arena.pstack()
            })
        );

        // Out-of-order stack free must be rejected.
        assert_eq!(arena.free_stack(m1), Err(ArenaError::MismatchedStackMark));

        // Simultaneous safe mutation across persistent arena and active stack.
        {
            let (arena_bytes, stack_bytes) = arena.split_arena_and_stack_mut();
            arena_bytes[0] = 0xAA;
            stack_bytes[0] = 0x55;
        }
        assert_eq!(arena.slice(a1)[0], 0xAA);
        assert_eq!(arena.slice(s2)[0], 0x55);

        // Overflow when requesting more than remaining gap.
        let avail = arena.bytes_available();
        assert!(matches!(
            arena.alloc_stack(avail + 1, 1),
            Err(ArenaError::OutOfMemory { .. })
        ));

        arena.free_stack(m2).expect("pop inner frame");
        arena.free_stack(m1).expect("pop outer frame");
        assert_eq!(arena.pstack(), 0);
        assert!(arena.maxuse_stack() >= 96);
        assert!(arena.maxuse_arena() >= 136);

        arena.reset_arena().expect("reset once stack is empty");
        assert_eq!(arena.parena(), 0);
        assert_eq!(arena.bytes_available(), 256);
    }

    #[test]
    fn rejects_non_power_of_two_alignments() {
        let mut arena = Arena::new(64);
        assert_eq!(
            arena.alloc_arena(8, 0),
            Err(ArenaError::InvalidAlignment { alignment: 0 })
        );
        assert_eq!(
            arena.alloc_stack(8, 3),
            Err(ArenaError::InvalidAlignment { alignment: 3 })
        );
    }
}

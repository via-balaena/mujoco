// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Safe typed field reflection and `mj_setConst` dependency metadata for [`MjModel`] and
//! [`MjData`] (`src/batch/batch.cc` `FieldTable`, `MJSETCONST_ARRAYS`, `MJSETCONST_SCALARS`).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    // Under `single-precision`, `Real` aliases `f32`, making `Real`/`F32` match arms share types.
    clippy::match_same_arms,
    clippy::too_many_lines
)]

use std::collections::HashMap;
use std::mem::size_of;

use mujoco_engine::setconst::{
    SCGROUP_ALL, SCGROUP_FIXED, SCGROUP_INERT0, SCGROUP_KIN0, SCGROUP_SPRING,
};
use mujoco_types::{
    MJ_NIMP, MJ_NISLAND, MJ_NREF, MjData, MjModel, MjSize, Real, mjdata_pointers, mjmodel_pointers,
    mjmodel_sizes,
};

/// Element scalar type of a reflected [`MjModel`] or [`MjData`] field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    /// Simulation scalar [`Real`] (`f64` default, `f32` under `single-precision`).
    Real,
    /// 32-bit float (`f32`).
    F32,
    /// 32-bit signed integer (`i32`).
    I32,
    /// 64-bit signed size integer (`MjSize` = `i64`).
    I64,
    /// Byte / character (`u8`).
    U8,
    /// Boolean (`bool`).
    Bool,
    /// Pointer-sized integer (`usize`).
    Usize,
}

impl FieldKind {
    /// Byte size of one scalar element.
    #[must_use]
    pub const fn elem_size(self) -> usize {
        match self {
            Self::Real => size_of::<Real>(),
            Self::F32 => size_of::<f32>(),
            Self::I32 => size_of::<i32>(),
            Self::I64 => size_of::<i64>(),
            Self::U8 => size_of::<u8>(),
            Self::Bool => size_of::<bool>(),
            Self::Usize => size_of::<usize>(),
        }
    }
}

/// Owned typed contiguous buffer storing `(nrow, row_len)` elements of a reflected field.
#[derive(Clone, Debug, PartialEq)]
pub enum FieldData {
    /// Flat [`Real`] storage.
    Real(Vec<Real>),
    /// Flat `f32` storage.
    F32(Vec<f32>),
    /// Flat `i32` storage.
    I32(Vec<i32>),
    /// Flat `i64` (`MjSize`) storage.
    I64(Vec<i64>),
    /// Flat `u8` storage.
    U8(Vec<u8>),
    /// Flat `bool` storage.
    Bool(Vec<bool>),
    /// Flat `usize` storage.
    Usize(Vec<usize>),
}

impl FieldData {
    /// Allocate a zero-initialized buffer of `kind` with `total_len` scalar elements.
    #[must_use]
    pub fn zeros(kind: FieldKind, total_len: usize) -> Self {
        match kind {
            FieldKind::Real => Self::Real(vec![0.0 as Real; total_len]),
            FieldKind::F32 => Self::F32(vec![0.0_f32; total_len]),
            FieldKind::I32 => Self::I32(vec![0_i32; total_len]),
            FieldKind::I64 => Self::I64(vec![0_i64; total_len]),
            FieldKind::U8 => Self::U8(vec![0_u8; total_len]),
            FieldKind::Bool => Self::Bool(vec![false; total_len]),
            FieldKind::Usize => Self::Usize(vec![0_usize; total_len]),
        }
    }

    /// Element scalar type of this buffer.
    #[must_use]
    pub const fn kind(&self) -> FieldKind {
        match self {
            Self::Real(_) => FieldKind::Real,
            Self::F32(_) => FieldKind::F32,
            Self::I32(_) => FieldKind::I32,
            Self::I64(_) => FieldKind::I64,
            Self::U8(_) => FieldKind::U8,
            Self::Bool(_) => FieldKind::Bool,
            Self::Usize(_) => FieldKind::Usize,
        }
    }

    /// Total number of scalar elements stored across all rows.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Real(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Usize(v) => v.len(),
        }
    }

    /// Returns `true` if `len() == 0`.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Byte size of one scalar element.
    #[must_use]
    pub const fn elem_size(&self) -> usize {
        self.kind().elem_size()
    }

    /// Borrow as `&[Real]` if this buffer holds [`Real`].
    #[must_use]
    pub fn as_real(&self) -> Option<&[Real]> {
        match self {
            Self::Real(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow mutably as `&mut [Real]` if this buffer holds [`Real`].
    #[must_use]
    pub fn as_real_mut(&mut self) -> Option<&mut [Real]> {
        match self {
            Self::Real(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow as `&[f32]` if this buffer holds `f32`.
    #[must_use]
    pub fn as_f32(&self) -> Option<&[f32]> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow mutably as `&mut [f32]` if this buffer holds `f32`.
    #[must_use]
    pub fn as_f32_mut(&mut self) -> Option<&mut [f32]> {
        match self {
            Self::F32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow as `&[i32]` if this buffer holds `i32`.
    #[must_use]
    pub fn as_i32(&self) -> Option<&[i32]> {
        match self {
            Self::I32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow mutably as `&mut [i32]` if this buffer holds `i32`.
    #[must_use]
    pub fn as_i32_mut(&mut self) -> Option<&mut [i32]> {
        match self {
            Self::I32(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow as `&[i64]` if this buffer holds `i64`.
    #[must_use]
    pub fn as_i64(&self) -> Option<&[i64]> {
        match self {
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow mutably as `&mut [i64]` if this buffer holds `i64`.
    #[must_use]
    pub fn as_i64_mut(&mut self) -> Option<&mut [i64]> {
        match self {
            Self::I64(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow as `&[u8]` if this buffer holds `u8`.
    #[must_use]
    pub fn as_u8(&self) -> Option<&[u8]> {
        match self {
            Self::U8(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow mutably as `&mut [u8]` if this buffer holds `u8`.
    #[must_use]
    pub fn as_u8_mut(&mut self) -> Option<&mut [u8]> {
        match self {
            Self::U8(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow as `&[bool]` if this buffer holds `bool`.
    #[must_use]
    pub fn as_bool(&self) -> Option<&[bool]> {
        match self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow mutably as `&mut [bool]` if this buffer holds `bool`.
    #[must_use]
    pub fn as_bool_mut(&mut self) -> Option<&mut [bool]> {
        match self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow as `&[usize]` if this buffer holds `usize`.
    #[must_use]
    pub fn as_usize(&self) -> Option<&[usize]> {
        match self {
            Self::Usize(v) => Some(v),
            _ => None,
        }
    }

    /// Borrow mutably as `&mut [usize]` if this buffer holds `usize`.
    #[must_use]
    pub fn as_usize_mut(&mut self) -> Option<&mut [usize]> {
        match self {
            Self::Usize(v) => Some(v),
            _ => None,
        }
    }

    /// Ensure this buffer contains at least `needed` elements, growing with zeros only when needed.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn ensure_len(&mut self, needed: usize) {
        match self {
            Self::Real(v) if v.len() < needed => v.resize(needed, 0.0 as Real),
            Self::F32(v) if v.len() < needed => v.resize(needed, 0.0_f32),
            Self::I32(v) if v.len() < needed => v.resize(needed, 0_i32),
            Self::I64(v) if v.len() < needed => v.resize(needed, 0_i64),
            Self::U8(v) if v.len() < needed => v.resize(needed, 0_u8),
            Self::Bool(v) if v.len() < needed => v.resize(needed, false),
            Self::Usize(v) if v.len() < needed => v.resize(needed, 0_usize),
            _ => {}
        }
    }

    /// Copy `count` scalar elements from `src[src_off..src_off + count]` into
    /// `self[dst_off..dst_off + count]` without heap allocation.
    pub(crate) fn copy_range_from(
        &mut self,
        dst_off: usize,
        src: &Self,
        src_off: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        match (self, src) {
            (Self::Real(d), Self::Real(s)) => {
                d[dst_off..dst_off + count].copy_from_slice(&s[src_off..src_off + count]);
            }
            (Self::F32(d), Self::F32(s)) => {
                d[dst_off..dst_off + count].copy_from_slice(&s[src_off..src_off + count]);
            }
            (Self::I32(d), Self::I32(s)) => {
                d[dst_off..dst_off + count].copy_from_slice(&s[src_off..src_off + count]);
            }
            (Self::I64(d), Self::I64(s)) => {
                d[dst_off..dst_off + count].copy_from_slice(&s[src_off..src_off + count]);
            }
            (Self::U8(d), Self::U8(s)) => {
                d[dst_off..dst_off + count].copy_from_slice(&s[src_off..src_off + count]);
            }
            (Self::Bool(d), Self::Bool(s)) => {
                d[dst_off..dst_off + count].copy_from_slice(&s[src_off..src_off + count]);
            }
            (Self::Usize(d), Self::Usize(s)) => {
                d[dst_off..dst_off + count].copy_from_slice(&s[src_off..src_off + count]);
            }
            _ => unreachable!("mismatched FieldData kinds"),
        }
    }

    /// Compare row `row_idx` (length `row_len`) against row `row_idx` of `other` bitwise.
    pub(crate) fn row_differs_from(&self, other: &Self, row_idx: usize, row_len: usize) -> bool {
        let lo = row_idx * row_len;
        let hi = lo + row_len;
        match (self, other) {
            (Self::Real(a), Self::Real(b)) => a[lo..hi]
                .iter()
                .zip(&b[lo..hi])
                .any(|(x, y)| x.to_bits() != y.to_bits()),
            (Self::F32(a), Self::F32(b)) => a[lo..hi]
                .iter()
                .zip(&b[lo..hi])
                .any(|(x, y)| x.to_bits() != y.to_bits()),
            (Self::I32(a), Self::I32(b)) => a[lo..hi] != b[lo..hi],
            (Self::I64(a), Self::I64(b)) => a[lo..hi] != b[lo..hi],
            (Self::U8(a), Self::U8(b)) => a[lo..hi] != b[lo..hi],
            (Self::Bool(a), Self::Bool(b)) => a[lo..hi] != b[lo..hi],
            (Self::Usize(a), Self::Usize(b)) => a[lo..hi] != b[lo..hi],
            _ => true,
        }
    }

    /// Borrow as a mutable typed slice view.
    pub(crate) fn as_slice_mut(&mut self) -> FieldSliceMut<'_> {
        match self {
            Self::Real(v) => FieldSliceMut::Real(v.as_mut_slice()),
            Self::F32(v) => FieldSliceMut::F32(v.as_mut_slice()),
            Self::I32(v) => FieldSliceMut::I32(v.as_mut_slice()),
            Self::I64(v) => FieldSliceMut::I64(v.as_mut_slice()),
            Self::U8(v) => FieldSliceMut::U8(v.as_mut_slice()),
            Self::Bool(v) => FieldSliceMut::Bool(v.as_mut_slice()),
            Self::Usize(v) => FieldSliceMut::Usize(v.as_mut_slice()),
        }
    }

    /// Borrow as an immutable typed slice view.
    pub(crate) fn as_slice(&self) -> FieldSlice<'_> {
        match self {
            Self::Real(v) => FieldSlice::Real(v.as_slice()),
            Self::F32(v) => FieldSlice::F32(v.as_slice()),
            Self::I32(v) => FieldSlice::I32(v.as_slice()),
            Self::I64(v) => FieldSlice::I64(v.as_slice()),
            Self::U8(v) => FieldSlice::U8(v.as_slice()),
            Self::Bool(v) => FieldSlice::Bool(v.as_slice()),
            Self::Usize(v) => FieldSlice::Usize(v.as_slice()),
        }
    }

    /// Partition a flat buffer into disjoint mutable row slices according to `ranges` (`(lo, hi)`).
    pub(crate) fn split_ranges_mut(
        &mut self,
        row_len: usize,
        ranges: &[(usize, usize)],
    ) -> Vec<FieldSliceMut<'_>> {
        match self {
            Self::Real(v) => split_slice_ranges(v, row_len, ranges)
                .into_iter()
                .map(FieldSliceMut::Real)
                .collect(),
            Self::F32(v) => split_slice_ranges(v, row_len, ranges)
                .into_iter()
                .map(FieldSliceMut::F32)
                .collect(),
            Self::I32(v) => split_slice_ranges(v, row_len, ranges)
                .into_iter()
                .map(FieldSliceMut::I32)
                .collect(),
            Self::I64(v) => split_slice_ranges(v, row_len, ranges)
                .into_iter()
                .map(FieldSliceMut::I64)
                .collect(),
            Self::U8(v) => split_slice_ranges(v, row_len, ranges)
                .into_iter()
                .map(FieldSliceMut::U8)
                .collect(),
            Self::Bool(v) => split_slice_ranges(v, row_len, ranges)
                .into_iter()
                .map(FieldSliceMut::Bool)
                .collect(),
            Self::Usize(v) => split_slice_ranges(v, row_len, ranges)
                .into_iter()
                .map(FieldSliceMut::Usize)
                .collect(),
        }
    }
}

/// Immutable borrowed slice into a [`FieldData`].
#[derive(Clone, Copy)]
pub(crate) enum FieldSlice<'a> {
    Real(&'a [Real]),
    F32(&'a [f32]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U8(&'a [u8]),
    Bool(&'a [bool]),
    #[allow(dead_code)]
    Usize(&'a [usize]),
}

/// Mutable borrowed slice into a [`FieldData`] or rollout output buffer.
pub(crate) enum FieldSliceMut<'a> {
    Real(&'a mut [Real]),
    F32(&'a mut [f32]),
    I32(&'a mut [i32]),
    I64(&'a mut [i64]),
    U8(&'a mut [u8]),
    Bool(&'a mut [bool]),
    Usize(&'a mut [usize]),
}

impl FieldSliceMut<'_> {
    pub(crate) fn copy_row_from_prev(&mut self, dst_row: usize, src_row: usize, row_len: usize) {
        if row_len == 0 {
            return;
        }
        let s_lo = src_row * row_len;
        let s_hi = s_lo + row_len;
        let d_lo = dst_row * row_len;
        match self {
            Self::Real(v) => v.copy_within(s_lo..s_hi, d_lo),
            Self::F32(v) => v.copy_within(s_lo..s_hi, d_lo),
            Self::I32(v) => v.copy_within(s_lo..s_hi, d_lo),
            Self::I64(v) => v.copy_within(s_lo..s_hi, d_lo),
            Self::U8(v) => v.copy_within(s_lo..s_hi, d_lo),
            Self::Bool(v) => v.copy_within(s_lo..s_hi, d_lo),
            Self::Usize(v) => v.copy_within(s_lo..s_hi, d_lo),
        }
    }
}

/// Partition `slice` (storing `nsim * row_len` items) into disjoint `&mut [T]` chunks matching
/// contiguous `ranges = &[(lo_0, hi_0), (lo_1, hi_1), ...]` covering `0..nsim`.
pub(crate) fn split_slice_ranges<'a, T>(
    mut slice: &'a mut [T],
    row_len: usize,
    ranges: &[(usize, usize)],
) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(ranges.len());
    let mut cursor = 0_usize;
    for &(lo, hi) in ranges {
        debug_assert_eq!(lo, cursor);
        let take = (hi - lo) * row_len;
        let (head, tail) = slice.split_at_mut(take);
        out.push(head);
        slice = tail;
        cursor = hi;
    }
    out
}

// ------------------------------------ MJSETCONST_SCALARS -----------------------------------------

/// Per-simulation [`MjModel`] scalars written by `mj_setConst` (`MJSETCONST_SCALARS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SetConstScalars {
    pub ngravcomp: MjSize,
    pub npolygonmax: MjSize,
    pub nmeshdegmax: MjSize,
    pub flg_gravcomp: bool,
    pub flg_surfacevel: bool,
    pub flg_adhesion: bool,
}

impl SetConstScalars {
    pub(crate) fn of(m: &MjModel) -> Self {
        Self {
            ngravcomp: m.ngravcomp,
            npolygonmax: m.npolygonmax,
            nmeshdegmax: m.nmeshdegmax,
            flg_gravcomp: m.flg_gravcomp,
            flg_surfacevel: m.flg_surfacevel,
            flg_adhesion: m.flg_adhesion,
        }
    }

    pub(crate) fn apply(self, m: &mut MjModel) {
        m.ngravcomp = self.ngravcomp;
        m.npolygonmax = self.npolygonmax;
        m.nmeshdegmax = self.nmeshdegmax;
        m.flg_gravcomp = self.flg_gravcomp;
        m.flg_surfacevel = self.flg_surfacevel;
        m.flg_adhesion = self.flg_adhesion;
    }
}

// ------------------------------------ Data Field Reflection --------------------------------------

/// Identifier of an [`MjData`] field accessible as a batch output or rollout record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum DataFieldId {
    Ptr(usize),
    SolverNiter,
    SolverNnz,
    SolverFwdinv,
    Energy,
    Ncon,
    Ne,
    Nf,
    Nl,
    Nefc,
    NJ,
    NA,
    Nisland,
    Nidof,
}

/// Metadata for one reflected [`MjData`] field.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DataFieldMeta {
    pub id: DataFieldId,
    pub kind: FieldKind,
    pub size: usize,
    pub in_state: bool,
}

const STATE_DATA_FIELDS: &[&str] = &[
    "qpos",
    "qvel",
    "act",
    "history",
    "qacc_warmstart",
    "ctrl",
    "qfrc_applied",
    "xfrc_applied",
    "eq_active",
    "mocap_pos",
    "mocap_quat",
    "userdata",
    "plugin_state",
    "plastic",
];

fn is_state_data_field(name: &str) -> bool {
    STATE_DATA_FIELDS.contains(&name)
}

macro_rules! tag_to_kind {
    (real) => {
        FieldKind::Real
    };
    (f32) => {
        FieldKind::F32
    };
    (i32) => {
        FieldKind::I32
    };
    (mjsize) => {
        FieldKind::I64
    };
    (u8) => {
        FieldKind::U8
    };
    (char) => {
        FieldKind::U8
    };
    (bool) => {
        FieldKind::Bool
    };
    (usize) => {
        FieldKind::Usize
    };
}

macro_rules! copy_vec_to_field_slice {
    (real, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSliceMut::Real(buf) = $dst {
            buf[$lo..$hi].copy_from_slice($src);
        }
    };
    (f32, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSliceMut::F32(buf) = $dst {
            buf[$lo..$hi].copy_from_slice($src);
        }
    };
    (i32, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSliceMut::I32(buf) = $dst {
            buf[$lo..$hi].copy_from_slice($src);
        }
    };
    (mjsize, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSliceMut::I64(buf) = $dst {
            buf[$lo..$hi].copy_from_slice($src);
        }
    };
    (u8, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSliceMut::U8(buf) = $dst {
            buf[$lo..$hi].copy_from_slice($src);
        }
    };
    (char, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSliceMut::U8(buf) = $dst {
            buf[$lo..$hi].copy_from_slice($src);
        }
    };
    (bool, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSliceMut::Bool(buf) = $dst {
            buf[$lo..$hi].copy_from_slice($src);
        }
    };
    (usize, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSliceMut::Usize(buf) = $dst {
            buf[$lo..$hi].copy_from_slice($src);
        }
    };
}

macro_rules! copy_field_slice_to_vec {
    (real, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSlice::Real(buf) = $src {
            $dst.copy_from_slice(&buf[$lo..$hi]);
        }
    };
    (f32, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSlice::F32(buf) = $src {
            $dst.copy_from_slice(&buf[$lo..$hi]);
        }
    };
    (i32, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSlice::I32(buf) = $src {
            $dst.copy_from_slice(&buf[$lo..$hi]);
        }
    };
    (mjsize, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSlice::I64(buf) = $src {
            $dst.copy_from_slice(&buf[$lo..$hi]);
        }
    };
    (u8, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSlice::U8(buf) = $src {
            $dst.copy_from_slice(&buf[$lo..$hi]);
        }
    };
    (char, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSlice::U8(buf) = $src {
            $dst.copy_from_slice(&buf[$lo..$hi]);
        }
    };
    (bool, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSlice::Bool(buf) = $src {
            $dst.copy_from_slice(&buf[$lo..$hi]);
        }
    };
    (usize, $src:expr, $dst:expr, $lo:expr, $hi:expr) => {
        if let FieldSlice::Usize(buf) = $src {
            $dst.copy_from_slice(&buf[$lo..$hi]);
        }
    };
}

macro_rules! slice_differs_bitwise {
    (real, $a:expr, $b:expr) => {
        $a.iter()
            .zip($b.iter())
            .any(|(x, y)| x.to_bits() != y.to_bits())
    };
    (f32, $a:expr, $b:expr) => {
        $a.iter()
            .zip($b.iter())
            .any(|(x, y)| x.to_bits() != y.to_bits())
    };
    ($other:ident, $a:expr, $b:expr) => {
        $a != $b
    };
}

macro_rules! build_data_fields_impl {
    ( $( $(#[$doc:meta])* ($rty:ty, $tag:ident, $field:ident, $nr:ident, $nc:expr), )+ ) => {
        pub(crate) fn build_data_field_table(m: &MjModel) -> HashMap<&'static str, DataFieldMeta> {
            let mut map = HashMap::new();
            let mut idx = 0_usize;
            $(
                {
                    let size = usize::try_from(m.$nr).unwrap_or(0) * ($nc);
                    map.insert(
                        stringify!($field),
                        DataFieldMeta {
                            id: DataFieldId::Ptr(idx),
                            kind: tag_to_kind!($tag),
                            size,
                            in_state: is_state_data_field(stringify!($field)),
                        },
                    );
                    idx += 1;
                }
            )+
            let _ = idx;
            // Fixed-size arithmetic vectors (`MJDATA_VECTOR`).
            map.insert(
                "solver_niter",
                DataFieldMeta {
                    id: DataFieldId::SolverNiter,
                    kind: FieldKind::I32,
                    size: MJ_NISLAND,
                    in_state: false,
                },
            );
            map.insert(
                "solver_nnz",
                DataFieldMeta {
                    id: DataFieldId::SolverNnz,
                    kind: FieldKind::I32,
                    size: MJ_NISLAND,
                    in_state: false,
                },
            );
            map.insert(
                "solver_fwdinv",
                DataFieldMeta {
                    id: DataFieldId::SolverFwdinv,
                    kind: FieldKind::Real,
                    size: 2,
                    in_state: false,
                },
            );
            map.insert(
                "energy",
                DataFieldMeta {
                    id: DataFieldId::Energy,
                    kind: FieldKind::Real,
                    size: 2,
                    in_state: false,
                },
            );
            // Output count scalars (`kCounts` in `src/batch/batch.cc`).
            for (name, id) in [
                ("ncon", DataFieldId::Ncon),
                ("ne", DataFieldId::Ne),
                ("nf", DataFieldId::Nf),
                ("nl", DataFieldId::Nl),
                ("nefc", DataFieldId::Nefc),
                ("nJ", DataFieldId::NJ),
                ("nA", DataFieldId::NA),
                ("nisland", DataFieldId::Nisland),
                ("nidof", DataFieldId::Nidof),
            ] {
                map.insert(
                    name,
                    DataFieldMeta {
                        id,
                        kind: FieldKind::I32,
                        size: 1,
                        in_state: false,
                    },
                );
            }
            map
        }

        pub(crate) fn copy_data_field_out(
            data: &MjData,
            meta: DataFieldMeta,
            dst: &mut FieldSliceMut<'_>,
            row_idx: usize,
        ) {
            if meta.size == 0 {
                return;
            }
            let lo = row_idx * meta.size;
            let hi = lo + meta.size;
            match meta.id {
                DataFieldId::Ptr(target) => {
                    let mut idx = 0_usize;
                    $(
                        if idx == target {
                            copy_vec_to_field_slice!($tag, &data.$field[..meta.size], dst, lo, hi);
                            return;
                        }
                        idx += 1;
                    )+
                    let _ = idx;
                }
                DataFieldId::SolverNiter => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo..hi].copy_from_slice(&data.solver_niter);
                    }
                }
                DataFieldId::SolverNnz => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo..hi].copy_from_slice(&data.solver_nnz);
                    }
                }
                DataFieldId::SolverFwdinv => {
                    if let FieldSliceMut::Real(buf) = dst {
                        buf[lo..hi].copy_from_slice(&data.solver_fwdinv);
                    }
                }
                DataFieldId::Energy => {
                    if let FieldSliceMut::Real(buf) = dst {
                        buf[lo..hi].copy_from_slice(&data.energy);
                    }
                }
                DataFieldId::Ncon => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo] = data.ncon;
                    }
                }
                DataFieldId::Ne => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo] = data.ne;
                    }
                }
                DataFieldId::Nf => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo] = data.nf;
                    }
                }
                DataFieldId::Nl => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo] = data.nl;
                    }
                }
                DataFieldId::Nefc => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo] = data.nefc;
                    }
                }
                DataFieldId::NJ => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo] = data.nJ;
                    }
                }
                DataFieldId::NA => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo] = data.nA;
                    }
                }
                DataFieldId::Nisland => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo] = data.nisland;
                    }
                }
                DataFieldId::Nidof => {
                    if let FieldSliceMut::I32(buf) = dst {
                        buf[lo] = data.nidof;
                    }
                }
            }
        }

        /// Return `true` if `a` and `b` produce identical [`MjData`] layouts (`SameDataLayout`).
        pub(crate) fn same_data_layout(a: &MjModel, b: &MjModel) -> bool {
            if a.narena != b.narena {
                return false;
            }
            $(
                if a.$nr != b.$nr {
                    return false;
                }
            )+
            true
        }
    };
}

mjdata_pointers!(build_data_fields_impl);

// ------------------------------------ Model Field Reflection -------------------------------------

/// Identifier of an [`MjModel`] array or [`MjOption`](mujoco_types::MjOption) field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum ModelFieldId {
    Ptr(usize),
    OptTimestep,
    OptImpratio,
    OptTolerance,
    OptLsTolerance,
    OptNoslipTolerance,
    OptCcdTolerance,
    OptSleepTolerance,
    OptGravity,
    OptWind,
    OptMagnetic,
    OptDensity,
    OptViscosity,
    OptOMargin,
    OptOSolref,
    OptOSolimp,
    OptOFriction,
    OptIntegrator,
    OptCone,
    OptJacobian,
    OptSolver,
    OptIterations,
    OptLsIterations,
    OptNoslipIterations,
    OptCcdIterations,
    OptDisableflags,
    OptEnableflags,
    OptDisableactuator,
    OptSdfInitpoints,
    OptSdfIterations,
    OptFricmix,
    OptSolmix,
}

/// Metadata for one reflected [`MjModel`] or `opt.*` field (`Field` in `src/batch/batch.cc`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ModelFieldMeta {
    pub id: ModelFieldId,
    pub name: &'static str,
    pub kind: FieldKind,
    pub size: usize,
    pub is_asset: bool,
    pub reads: u32,
    pub writes: u32,
    pub input: bool,
}

const SC_GROUPS: [u32; 4] = [SCGROUP_FIXED, SCGROUP_KIN0, SCGROUP_INERT0, SCGROUP_SPRING];

const SC_IN: u8 = 1;
const SC_OUT: u8 = 2;
const SC_INOUT: u8 = SC_IN | SC_OUT;

/// Exact `MJSETCONST_ARRAYS` dependency table (`include/mujoco/mjxmacro.h:894-1077`).
/// Columns: `(name, fixed, kin0, inert0, spring)`.
const SETCONST_ARRAYS: &[(&str, u8, u8, u8, u8)] = &[
    ("qpos0", 0, SC_IN, SC_IN, SC_IN),
    ("qpos_spring", 0, 0, 0, SC_IN),
    ("body_parentid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_rootid", 0, SC_IN, SC_IN, SC_IN),
    ("body_weldid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_mocapid", 0, SC_IN, SC_IN, SC_IN),
    ("body_jntnum", 0, SC_IN, SC_IN, SC_IN),
    ("body_jntadr", 0, SC_IN, SC_IN, SC_IN),
    ("body_dofnum", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_dofadr", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_treeid", SC_OUT, SC_IN, SC_IN, SC_IN),
    ("body_geomnum", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_geomadr", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_simple", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_sameframe", SC_OUT, SC_IN, SC_IN, SC_IN),
    ("body_pos", 0, SC_IN, SC_IN, SC_IN),
    ("body_quat", 0, SC_IN, SC_IN, SC_IN),
    ("body_ipos", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_iquat", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_mass", SC_IN, SC_IN, SC_IN, SC_IN),
    ("body_subtreemass", SC_OUT, SC_IN, SC_IN, SC_IN),
    ("body_inertia", 0, SC_IN, SC_IN, SC_IN),
    ("body_invweight0", 0, 0, SC_OUT, 0),
    ("body_gravcomp", SC_IN, 0, 0, 0),
    ("body_margin", SC_OUT, 0, 0, 0),
    ("body_contype", SC_OUT, 0, 0, 0),
    ("body_conaffinity", SC_OUT, 0, 0, 0),
    ("body_bvhadr", SC_IN, 0, 0, 0),
    ("body_bvhnum", SC_IN, 0, 0, 0),
    ("bvh_child", SC_IN, 0, 0, 0),
    ("bvh_nodeid", SC_IN, SC_IN, SC_IN, 0),
    ("bvh_aabb", SC_OUT, 0, 0, 0),
    ("jnt_type", 0, SC_IN, SC_IN, SC_IN),
    ("jnt_qposadr", 0, SC_IN, SC_IN, SC_IN),
    ("jnt_dofadr", SC_IN, SC_IN, SC_IN, SC_IN),
    ("jnt_bodyid", SC_IN, SC_IN, SC_IN, 0),
    ("jnt_actuatorid", SC_OUT, 0, SC_IN, 0),
    ("jnt_pos", 0, SC_IN, SC_IN, SC_IN),
    ("jnt_axis", 0, SC_IN, SC_IN, SC_IN),
    ("dof_bodyid", 0, SC_IN, SC_IN, SC_IN),
    ("dof_jntid", 0, SC_IN, SC_IN, 0),
    ("dof_parentid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("dof_treeid", SC_IN, 0, 0, 0),
    ("dof_simplenum", 0, 0, SC_IN, 0),
    ("dof_armature", 0, 0, SC_IN, 0),
    ("dof_invweight0", 0, 0, SC_OUT, 0),
    ("dof_M0", 0, 0, SC_OUT, SC_IN),
    ("dof_length", 0, SC_OUT, 0, 0),
    ("tree_bodyadr", SC_OUT, 0, 0, 0),
    ("tree_bodynum", SC_OUT, 0, 0, 0),
    ("tree_dofadr", SC_OUT, 0, 0, 0),
    ("tree_dofnum", SC_OUT, 0, 0, 0),
    ("tree_sleep_policy", SC_INOUT, 0, 0, 0),
    ("geom_type", SC_IN, 0, 0, 0),
    ("geom_contype", SC_IN, 0, 0, 0),
    ("geom_conaffinity", SC_IN, 0, 0, 0),
    ("geom_bodyid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("geom_dataid", SC_IN, 0, 0, 0),
    ("geom_sameframe", SC_OUT, SC_IN, SC_IN, SC_IN),
    ("geom_size", SC_INOUT, SC_IN, SC_IN, SC_IN),
    ("geom_aabb", SC_INOUT, 0, 0, 0),
    ("geom_rbound", SC_OUT, SC_IN, 0, 0),
    ("geom_pos", SC_IN, SC_IN, SC_IN, SC_IN),
    ("geom_quat", SC_IN, SC_IN, SC_IN, SC_IN),
    ("geom_margin", SC_IN, 0, 0, 0),
    ("geom_gap", SC_IN, 0, 0, 0),
    ("geom_surfacevel", SC_IN, 0, 0, 0),
    ("geom_adhesion", SC_IN, 0, 0, 0),
    ("geom_fluid", SC_INOUT, 0, 0, 0),
    ("site_bodyid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("site_sameframe", SC_OUT, SC_IN, SC_IN, SC_IN),
    ("site_pos", SC_IN, SC_IN, SC_IN, SC_IN),
    ("site_quat", SC_IN, SC_IN, SC_IN, SC_IN),
    ("cam_bodyid", 0, SC_IN, 0, 0),
    ("cam_targetbodyid", 0, SC_IN, 0, 0),
    ("cam_pos", 0, SC_IN, 0, 0),
    ("cam_quat", 0, SC_IN, 0, 0),
    ("cam_poscom0", 0, SC_OUT, 0, 0),
    ("cam_pos0", 0, SC_OUT, 0, 0),
    ("cam_mat0", 0, SC_OUT, 0, 0),
    ("light_bodyid", 0, SC_IN, 0, 0),
    ("light_targetbodyid", 0, SC_IN, 0, 0),
    ("light_pos", 0, SC_IN, 0, 0),
    ("light_dir", 0, SC_IN, 0, 0),
    ("light_poscom0", 0, SC_OUT, 0, 0),
    ("light_pos0", 0, SC_OUT, 0, 0),
    ("light_dir0", 0, SC_OUT, 0, 0),
    ("flex_passive", SC_IN, 0, 0, SC_IN),
    ("flex_dim", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_interp", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_cellnum", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_celladr", 0, 0, 0, SC_IN),
    ("flex_cagevertadr", 0, SC_IN, SC_IN, 0),
    ("flex_nodeadr", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_nodenum", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_vertadr", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_vertnum", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_edgeadr", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_edgenum", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_elemadr", 0, SC_IN, SC_IN, 0),
    ("flex_elemnum", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_elemdataadr", 0, SC_IN, SC_IN, SC_IN),
    ("flex_stiffnessadr", SC_IN, 0, 0, SC_IN),
    ("flex_elemedgeadr", 0, 0, 0, SC_IN),
    ("flex_bendingadr", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_shellnum", 0, SC_IN, 0, 0),
    ("flex_shelldataadr", 0, SC_IN, 0, 0),
    ("flex_nodebodyid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_vertbodyid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_vertcell", 0, SC_IN, SC_IN, 0),
    ("flex_cagediag", 0, 0, 0, SC_IN),
    ("flex_vertnode", 0, SC_IN, SC_IN, 0),
    ("flex_vertweight", 0, SC_IN, SC_IN, 0),
    ("flex_edge", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_edgeflap", 0, 0, 0, SC_IN),
    ("flex_elem", 0, SC_IN, SC_IN, SC_IN),
    ("flex_elemedge", 0, 0, 0, SC_IN),
    ("flex_shell", 0, SC_IN, 0, 0),
    ("flex_vert", 0, SC_IN, SC_IN, 0),
    ("flex_vert0", 0, SC_IN, SC_IN, 0),
    ("flex_node", 0, SC_IN, SC_IN, 0),
    ("flex_node0", 0, 0, 0, SC_IN),
    ("flexedge_length0", 0, SC_OUT, 0, SC_IN),
    ("flexedge_invweight0", 0, 0, SC_OUT, 0),
    ("flexvert_weight0", 0, SC_OUT, 0, 0),
    ("flexelem_weight0", 0, SC_OUT, 0, 0),
    ("flex_radius", 0, SC_IN, SC_IN, 0),
    ("flex_stiffness", SC_IN, 0, 0, SC_IN),
    ("flex_bending", SC_IN, SC_IN, SC_IN, SC_IN),
    ("efmC_perm", 0, 0, 0, SC_OUT),
    ("flex_damping", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_edgestiffness", SC_IN, SC_IN, SC_IN, 0),
    ("flex_edgedamping", SC_IN, SC_IN, SC_IN, 0),
    ("flex_edgeequality", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flex_rigid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("flexedge_rigid", 0, 0, SC_IN, 0),
    ("flex_centered", 0, SC_IN, SC_IN, 0),
    ("flex_bvhadr", 0, SC_IN, SC_IN, 0),
    ("flex_bvhnum", 0, SC_IN, SC_IN, 0),
    ("flexedge_J_rownnz", SC_OUT, SC_IN, SC_IN, 0),
    ("flexedge_J_rowadr", SC_OUT, SC_IN, SC_IN, 0),
    ("flexedge_J_colind", SC_OUT, 0, SC_IN, 0),
    ("mesh_polyvertnum", SC_IN, 0, 0, 0),
    ("mesh_polymapnum", SC_IN, 0, 0, 0),
    ("hfield_size", SC_IN, 0, 0, 0),
    ("pair_adhesion", SC_IN, 0, 0, 0),
    ("eq_type", 0, SC_IN, 0, 0),
    ("eq_obj1id", 0, SC_IN, 0, 0),
    ("eq_obj2id", 0, SC_IN, 0, 0),
    ("eq_objtype", 0, SC_IN, 0, 0),
    ("eq_data", 0, SC_INOUT, 0, 0),
    ("tendon_type", SC_IN, SC_IN, SC_IN, SC_IN),
    ("tendon_adr", SC_IN, SC_IN, SC_IN, SC_IN),
    ("tendon_num", SC_IN, SC_IN, SC_IN, SC_IN),
    ("tendon_actuatorid", SC_OUT, 0, SC_IN, 0),
    ("tendon_treenum", SC_OUT, 0, 0, 0),
    ("tendon_treeid", SC_OUT, 0, 0, 0),
    ("ten_J_rownnz", SC_OUT, SC_IN, SC_IN, SC_IN),
    ("ten_J_rowadr", SC_OUT, SC_IN, SC_IN, SC_IN),
    ("ten_J_colind", SC_OUT, SC_IN, SC_IN, SC_IN),
    ("tendon_stiffness", SC_IN, 0, 0, 0),
    ("tendon_stiffnesspoly", SC_IN, 0, 0, 0),
    ("tendon_damping", SC_IN, 0, 0, 0),
    ("tendon_dampingpoly", SC_IN, 0, 0, 0),
    ("tendon_armature", 0, 0, SC_IN, 0),
    ("tendon_length0", 0, SC_OUT, 0, 0),
    ("tendon_invweight0", 0, 0, SC_OUT, 0),
    ("wrap_type", SC_IN, SC_IN, SC_IN, SC_IN),
    ("wrap_objid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("wrap_prm", 0, SC_INOUT, SC_IN, SC_IN),
    ("actuator_trntype", SC_IN, SC_IN, SC_IN, SC_IN),
    ("actuator_outadr", 0, SC_IN, SC_IN, SC_IN),
    ("actuator_trnid", SC_IN, SC_IN, SC_IN, SC_IN),
    ("actuator_cranklength", 0, SC_IN, SC_IN, SC_IN),
    ("actuator_damping", SC_IN, 0, 0, 0),
    ("actuator_dampingpoly", SC_IN, 0, 0, 0),
    ("actuator_armature", SC_IN, 0, SC_IN, 0),
    ("actuator_gear", 0, SC_IN, SC_IN, SC_IN),
    ("actuator_acc0", 0, 0, SC_OUT, 0),
    ("actuator_length0", 0, SC_OUT, 0, 0),
    ("M_rownnz", 0, 0, SC_IN, 0),
    ("M_rowadr", 0, 0, SC_IN, 0),
    ("M_colind", 0, 0, SC_IN, 0),
];

fn is_asset_model_field(name: &str) -> bool {
    name.starts_with("mesh_")
        || name.starts_with("hfield_")
        || name.starts_with("tex_")
        || name.starts_with("skin_")
        || name.starts_with("bvh_")
        || name.starts_with("oct_")
}

fn body_bvh_count(m: &MjModel) -> usize {
    let nbody = usize::try_from(m.nbody).unwrap_or(0);
    let mut nbvh = 0_usize;
    for i in 0..nbody {
        if m.body_bvhadr[i] >= 0 {
            let end = (m.body_bvhadr[i] + m.body_bvhnum[i]) as usize;
            nbvh = nbvh.max(end);
        }
    }
    nbvh
}

macro_rules! build_model_fields_impl {
    ( $( $(#[$doc:meta])* ($rty:ty, $tag:ident, $field:ident, $nr:ident, $nc:tt), )+ ) => {
        pub(crate) fn build_model_field_table(m: &MjModel) -> HashMap<&'static str, ModelFieldMeta> {
            let mut map = HashMap::new();
            let mut idx = 0_usize;
            $(
                {
                    let name = stringify!($field);
                    let mut size = m.$field.len();
                    let mut is_asset = is_asset_model_field(name);
                    if name == "bvh_aabb" {
                        // Body-only bounding volumes (`src/batch/batch.cc:256-263`).
                        size = 6 * body_bvh_count(m);
                        is_asset = false;
                    }
                    map.insert(
                        name,
                        ModelFieldMeta {
                            id: ModelFieldId::Ptr(idx),
                            name,
                            kind: tag_to_kind!($tag),
                            size,
                            is_asset,
                            reads: 0,
                            writes: 0,
                            input: false,
                        },
                    );
                    idx += 1;
                }
            )+
            let _ = idx;

            // `MjOption` fields named `"opt.<field>"`.
            let opt_specs: &[(&'static str, ModelFieldId, FieldKind, usize)] = &[
                ("opt.timestep", ModelFieldId::OptTimestep, FieldKind::Real, 1),
                ("opt.impratio", ModelFieldId::OptImpratio, FieldKind::Real, 1),
                ("opt.tolerance", ModelFieldId::OptTolerance, FieldKind::Real, 1),
                ("opt.ls_tolerance", ModelFieldId::OptLsTolerance, FieldKind::Real, 1),
                ("opt.noslip_tolerance", ModelFieldId::OptNoslipTolerance, FieldKind::Real, 1),
                ("opt.ccd_tolerance", ModelFieldId::OptCcdTolerance, FieldKind::Real, 1),
                ("opt.sleep_tolerance", ModelFieldId::OptSleepTolerance, FieldKind::Real, 1),
                ("opt.gravity", ModelFieldId::OptGravity, FieldKind::Real, 3),
                ("opt.wind", ModelFieldId::OptWind, FieldKind::Real, 3),
                ("opt.magnetic", ModelFieldId::OptMagnetic, FieldKind::Real, 3),
                ("opt.density", ModelFieldId::OptDensity, FieldKind::Real, 1),
                ("opt.viscosity", ModelFieldId::OptViscosity, FieldKind::Real, 1),
                ("opt.o_margin", ModelFieldId::OptOMargin, FieldKind::Real, 1),
                ("opt.o_solref", ModelFieldId::OptOSolref, FieldKind::Real, MJ_NREF),
                ("opt.o_solimp", ModelFieldId::OptOSolimp, FieldKind::Real, MJ_NIMP),
                ("opt.o_friction", ModelFieldId::OptOFriction, FieldKind::Real, 5),
                ("opt.integrator", ModelFieldId::OptIntegrator, FieldKind::I32, 1),
                ("opt.cone", ModelFieldId::OptCone, FieldKind::I32, 1),
                ("opt.jacobian", ModelFieldId::OptJacobian, FieldKind::I32, 1),
                ("opt.solver", ModelFieldId::OptSolver, FieldKind::I32, 1),
                ("opt.iterations", ModelFieldId::OptIterations, FieldKind::I32, 1),
                ("opt.ls_iterations", ModelFieldId::OptLsIterations, FieldKind::I32, 1),
                ("opt.noslip_iterations", ModelFieldId::OptNoslipIterations, FieldKind::I32, 1),
                ("opt.ccd_iterations", ModelFieldId::OptCcdIterations, FieldKind::I32, 1),
                ("opt.disableflags", ModelFieldId::OptDisableflags, FieldKind::I32, 1),
                ("opt.enableflags", ModelFieldId::OptEnableflags, FieldKind::I32, 1),
                ("opt.disableactuator", ModelFieldId::OptDisableactuator, FieldKind::I32, 1),
                ("opt.sdf_initpoints", ModelFieldId::OptSdfInitpoints, FieldKind::I32, 1),
                ("opt.sdf_iterations", ModelFieldId::OptSdfIterations, FieldKind::I32, 1),
                ("opt.fricmix", ModelFieldId::OptFricmix, FieldKind::I32, 1),
                ("opt.solmix", ModelFieldId::OptSolmix, FieldKind::I32, 1),
            ];
            for &(name, id, kind, size) in opt_specs {
                map.insert(
                    name,
                    ModelFieldMeta {
                        id,
                        name,
                        kind,
                        size,
                        is_asset: false,
                        reads: SCGROUP_ALL,
                        writes: 0,
                        input: true,
                    },
                );
            }

            // Populate `MJSETCONST_ARRAYS` group read/write/input metadata.
            for &(name, fixed, kin0, inert0, spring) in SETCONST_ARRAYS {
                if let Some(meta) = map.get_mut(name) {
                    let access = [fixed, kin0, inert0, spring];
                    for g in (0..4).rev() {
                        if (access[g] & SC_IN) != 0 {
                            meta.reads |= SC_GROUPS[g];
                        }
                        if (access[g] & SC_OUT) != 0 {
                            meta.writes |= SC_GROUPS[g];
                        }
                        if access[g] != 0 {
                            meta.input = (access[g] & SC_IN) != 0;
                        }
                    }
                }
            }
            map
        }

        pub(crate) fn copy_model_field_out(
            model: &MjModel,
            meta: ModelFieldMeta,
            dst: &mut FieldSliceMut<'_>,
            row_idx: usize,
        ) {
            if meta.size == 0 {
                return;
            }
            let lo = row_idx * meta.size;
            let hi = lo + meta.size;
            match meta.id {
                ModelFieldId::Ptr(target) => {
                    let mut idx = 0_usize;
                    $(
                        if idx == target {
                            copy_vec_to_field_slice!($tag, &model.$field[..meta.size], dst, lo, hi);
                            return;
                        }
                        idx += 1;
                    )+
                    let _ = idx;
                }
                ModelFieldId::OptTimestep => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.timestep; },
                ModelFieldId::OptImpratio => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.impratio; },
                ModelFieldId::OptTolerance => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.tolerance; },
                ModelFieldId::OptLsTolerance => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.ls_tolerance; },
                ModelFieldId::OptNoslipTolerance => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.noslip_tolerance; },
                ModelFieldId::OptCcdTolerance => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.ccd_tolerance; },
                ModelFieldId::OptSleepTolerance => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.sleep_tolerance; },
                ModelFieldId::OptGravity => if let FieldSliceMut::Real(b) = dst { b[lo..hi].copy_from_slice(&model.opt.gravity); },
                ModelFieldId::OptWind => if let FieldSliceMut::Real(b) = dst { b[lo..hi].copy_from_slice(&model.opt.wind); },
                ModelFieldId::OptMagnetic => if let FieldSliceMut::Real(b) = dst { b[lo..hi].copy_from_slice(&model.opt.magnetic); },
                ModelFieldId::OptDensity => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.density; },
                ModelFieldId::OptViscosity => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.viscosity; },
                ModelFieldId::OptOMargin => if let FieldSliceMut::Real(b) = dst { b[lo] = model.opt.o_margin; },
                ModelFieldId::OptOSolref => if let FieldSliceMut::Real(b) = dst { b[lo..hi].copy_from_slice(&model.opt.o_solref); },
                ModelFieldId::OptOSolimp => if let FieldSliceMut::Real(b) = dst { b[lo..hi].copy_from_slice(&model.opt.o_solimp); },
                ModelFieldId::OptOFriction => if let FieldSliceMut::Real(b) = dst { b[lo..hi].copy_from_slice(&model.opt.o_friction); },
                ModelFieldId::OptIntegrator => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.integrator; },
                ModelFieldId::OptCone => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.cone; },
                ModelFieldId::OptJacobian => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.jacobian; },
                ModelFieldId::OptSolver => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.solver; },
                ModelFieldId::OptIterations => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.iterations; },
                ModelFieldId::OptLsIterations => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.ls_iterations; },
                ModelFieldId::OptNoslipIterations => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.noslip_iterations; },
                ModelFieldId::OptCcdIterations => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.ccd_iterations; },
                ModelFieldId::OptDisableflags => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.disableflags; },
                ModelFieldId::OptEnableflags => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.enableflags; },
                ModelFieldId::OptDisableactuator => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.disableactuator; },
                ModelFieldId::OptSdfInitpoints => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.sdf_initpoints; },
                ModelFieldId::OptSdfIterations => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.sdf_iterations; },
                ModelFieldId::OptFricmix => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.fricmix; },
                ModelFieldId::OptSolmix => if let FieldSliceMut::I32(b) = dst { b[lo] = model.opt.solmix; },
            }
        }

        pub(crate) fn copy_model_field_in(
            model: &mut MjModel,
            meta: ModelFieldMeta,
            src: FieldSlice<'_>,
            row_idx: usize,
        ) {
            if meta.size == 0 {
                return;
            }
            let lo = row_idx * meta.size;
            let hi = lo + meta.size;
            match meta.id {
                ModelFieldId::Ptr(target) => {
                    let mut idx = 0_usize;
                    $(
                        if idx == target {
                            copy_field_slice_to_vec!($tag, src, &mut model.$field[..meta.size], lo, hi);
                            return;
                        }
                        idx += 1;
                    )+
                    let _ = idx;
                }
                ModelFieldId::OptTimestep => if let FieldSlice::Real(b) = src { model.opt.timestep = b[lo]; },
                ModelFieldId::OptImpratio => if let FieldSlice::Real(b) = src { model.opt.impratio = b[lo]; },
                ModelFieldId::OptTolerance => if let FieldSlice::Real(b) = src { model.opt.tolerance = b[lo]; },
                ModelFieldId::OptLsTolerance => if let FieldSlice::Real(b) = src { model.opt.ls_tolerance = b[lo]; },
                ModelFieldId::OptNoslipTolerance => if let FieldSlice::Real(b) = src { model.opt.noslip_tolerance = b[lo]; },
                ModelFieldId::OptCcdTolerance => if let FieldSlice::Real(b) = src { model.opt.ccd_tolerance = b[lo]; },
                ModelFieldId::OptSleepTolerance => if let FieldSlice::Real(b) = src { model.opt.sleep_tolerance = b[lo]; },
                ModelFieldId::OptGravity => if let FieldSlice::Real(b) = src { model.opt.gravity.copy_from_slice(&b[lo..hi]); },
                ModelFieldId::OptWind => if let FieldSlice::Real(b) = src { model.opt.wind.copy_from_slice(&b[lo..hi]); },
                ModelFieldId::OptMagnetic => if let FieldSlice::Real(b) = src { model.opt.magnetic.copy_from_slice(&b[lo..hi]); },
                ModelFieldId::OptDensity => if let FieldSlice::Real(b) = src { model.opt.density = b[lo]; },
                ModelFieldId::OptViscosity => if let FieldSlice::Real(b) = src { model.opt.viscosity = b[lo]; },
                ModelFieldId::OptOMargin => if let FieldSlice::Real(b) = src { model.opt.o_margin = b[lo]; },
                ModelFieldId::OptOSolref => if let FieldSlice::Real(b) = src { model.opt.o_solref.copy_from_slice(&b[lo..hi]); },
                ModelFieldId::OptOSolimp => if let FieldSlice::Real(b) = src { model.opt.o_solimp.copy_from_slice(&b[lo..hi]); },
                ModelFieldId::OptOFriction => if let FieldSlice::Real(b) = src { model.opt.o_friction.copy_from_slice(&b[lo..hi]); },
                ModelFieldId::OptIntegrator => if let FieldSlice::I32(b) = src { model.opt.integrator = b[lo]; },
                ModelFieldId::OptCone => if let FieldSlice::I32(b) = src { model.opt.cone = b[lo]; },
                ModelFieldId::OptJacobian => if let FieldSlice::I32(b) = src { model.opt.jacobian = b[lo]; },
                ModelFieldId::OptSolver => if let FieldSlice::I32(b) = src { model.opt.solver = b[lo]; },
                ModelFieldId::OptIterations => if let FieldSlice::I32(b) = src { model.opt.iterations = b[lo]; },
                ModelFieldId::OptLsIterations => if let FieldSlice::I32(b) = src { model.opt.ls_iterations = b[lo]; },
                ModelFieldId::OptNoslipIterations => if let FieldSlice::I32(b) = src { model.opt.noslip_iterations = b[lo]; },
                ModelFieldId::OptCcdIterations => if let FieldSlice::I32(b) = src { model.opt.ccd_iterations = b[lo]; },
                ModelFieldId::OptDisableflags => if let FieldSlice::I32(b) = src { model.opt.disableflags = b[lo]; },
                ModelFieldId::OptEnableflags => if let FieldSlice::I32(b) = src { model.opt.enableflags = b[lo]; },
                ModelFieldId::OptDisableactuator => if let FieldSlice::I32(b) = src { model.opt.disableactuator = b[lo]; },
                ModelFieldId::OptSdfInitpoints => if let FieldSlice::I32(b) = src { model.opt.sdf_initpoints = b[lo]; },
                ModelFieldId::OptSdfIterations => if let FieldSlice::I32(b) = src { model.opt.sdf_iterations = b[lo]; },
                ModelFieldId::OptFricmix => if let FieldSlice::I32(b) = src { model.opt.fricmix = b[lo]; },
                ModelFieldId::OptSolmix => if let FieldSlice::I32(b) = src { model.opt.solmix = b[lo]; },
            }
        }

        pub(crate) fn copy_model_field_between(
            dst: &mut MjModel,
            src: &MjModel,
            meta: ModelFieldMeta,
        ) {
            if meta.size == 0 {
                return;
            }
            match meta.id {
                ModelFieldId::Ptr(target) => {
                    let mut idx = 0_usize;
                    $(
                        if idx == target {
                            dst.$field[..meta.size].copy_from_slice(&src.$field[..meta.size]);
                            return;
                        }
                        idx += 1;
                    )+
                    let _ = idx;
                }
                _ => dst.opt = src.opt,
            }
        }

        pub(crate) fn model_field_differs(
            a: &MjModel,
            b: &MjModel,
            meta: ModelFieldMeta,
        ) -> bool {
            if meta.size == 0 {
                return false;
            }
            match meta.id {
                ModelFieldId::Ptr(target) => {
                    let mut idx = 0_usize;
                    $(
                        if idx == target {
                            return slice_differs_bitwise!(
                                $tag,
                                &a.$field[..meta.size],
                                &b.$field[..meta.size]
                            );
                        }
                        idx += 1;
                    )+
                    let _ = idx;
                    false
                }
                _ => a.opt != b.opt,
            }
        }
    };
}

mjmodel_pointers!(build_model_fields_impl);

macro_rules! same_model_sizes_impl {
    ( $( $(#[$doc:meta])* $field:ident, )+ ) => {
        /// Return `true` if `a` and `b` have identical `MJMODEL_SIZES` (`mjb_getModel` check).
        pub(crate) fn same_model_sizes(a: &MjModel, b: &MjModel) -> bool {
            if a.nbuffer != b.nbuffer {
                return false;
            }
            $(
                if a.$field != b.$field {
                    return false;
                }
            )+
            true
        }
    };
}

mjmodel_sizes!(same_model_sizes_impl);

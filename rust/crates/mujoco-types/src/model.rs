// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! MuJoCo 4.1.1 flat SoA [`MjModel`] representation, 64-byte buffer layout sizing, and O(1) name lookup.

use core::fmt;
use std::sync::Arc;

use crate::enums::{ConeType, CtrlChart, GainType, JacobianType, ObjType, SolverType, ctrl_input};
use crate::flags::EnableFlags;
use crate::options::{MjOption, MjStatistic, MjVisual};
use crate::plugin::{ActuatorPlugin, ModelCallbacks, SdfPlugin};
use crate::scalar::{MjSize, Real};

/// Internal open-addressing hash map load-factor multiplier (`mjLOAD_MULTIPLE = 2`, load factor 0.5).
pub const MJ_LOAD_MULTIPLE: MjSize = 2;

/// Alignment of sub-arrays inside C `mjModel::buffer` and `mjData::buffer` (`BUFFER_ALIGN = 64`).
pub const MJ_BUFFER_ALIGN: usize = 64;

/// Upper bound (`INT_MAX`) enforced by `engine_io.c:validSize` on non-byte `mjModel` dimensions.
const MAX_ARRAY_SIZE: MjSize = i32::MAX as MjSize;

/// Error returned when constructing or validating [`MjModel`] dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelLayoutError {
    /// A size field fell outside its permitted `[min, max)` range.
    SizeOutOfRange {
        /// Name of the out-of-range size field.
        field: &'static str,
        /// Observed value.
        value: MjSize,
    },
    /// Every valid model must contain at least the world body (`nbody >= 1`).
    ZeroBodies,
    /// `nnames_map` or an array byte length overflowed 64-bit / `i32` bounds.
    BufferOverflow {
        /// Name of the overflowing field.
        field: &'static str,
    },
    /// Computed size (`nnames_map` or `nbuffer`) did not match the serialized `.mjb` header value.
    ComputedSizeMismatch {
        /// `"nnames_map"` or `"nbuffer"`.
        field: &'static str,
        /// Expected value computed from layout dimensions.
        expected: MjSize,
        /// Value recorded in the input size table.
        actual: MjSize,
    },
}

impl fmt::Display for ModelLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::SizeOutOfRange { field, value } => {
                write!(f, "invalid model: `{field}` is out of range ({value})")
            }
            Self::ZeroBodies => f.write_str("invalid model: `nbody == 0`"),
            Self::BufferOverflow { field } => {
                write!(f, "invalid model: `{field}` overflows buffer capacity")
            }
            Self::ComputedSizeMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "corrupted model: `{field}` mismatch (expected {expected}, got {actual})"
            ),
        }
    }
}

impl std::error::Error for ModelLayoutError {}

/// Number of padding bytes required to advance `offset` to a 64-byte aligned boundary (`SKIP`).
#[inline]
#[must_use]
pub const fn buffer_align_skip(offset: usize) -> usize {
    (MJ_BUFFER_ALIGN - (offset % MJ_BUFFER_ALIGN)) % MJ_BUFFER_ALIGN
}

/// Checked step matching `engine_io.c:safeAddToBufferSize`.
#[inline]
pub(crate) fn checked_add_to_buffer_size(
    offset: &mut usize,
    nbuffer: &mut MjSize,
    elem_bytes: usize,
    nr: MjSize,
    nc: MjSize,
    field: &'static str,
) -> Result<usize, ModelLayoutError> {
    if nr < 0 || nc < 0 {
        return Err(ModelLayoutError::BufferOverflow { field });
    }
    let rows_usize = usize::try_from(nr).map_err(|_| ModelLayoutError::BufferOverflow { field })?;
    let cols_usize = usize::try_from(nc).map_err(|_| ModelLayoutError::BufferOverflow { field })?;
    let elem_count = rows_usize
        .checked_mul(cols_usize)
        .ok_or(ModelLayoutError::BufferOverflow { field })?;
    let array_bytes = elem_count
        .checked_mul(elem_bytes)
        .ok_or(ModelLayoutError::BufferOverflow { field })?;
    let skip = buffer_align_skip(*offset);
    let to_add = array_bytes
        .checked_add(skip)
        .ok_or(ModelLayoutError::BufferOverflow { field })?;
    let to_add_i64 =
        MjSize::try_from(to_add).map_err(|_| ModelLayoutError::BufferOverflow { field })?;
    *nbuffer = nbuffer
        .checked_add(to_add_i64)
        .ok_or(ModelLayoutError::BufferOverflow { field })?;
    *offset = offset
        .checked_add(to_add)
        .ok_or(ModelLayoutError::BufferOverflow { field })?;
    Ok(elem_count)
}

#[inline]
fn valid_size_field(field: &'static str, value: MjSize) -> bool {
    match field {
        "njmax" | "nconmax" => (-1..MAX_ARRAY_SIZE).contains(&value),
        "ntexdata" | "ntextdata" | "narena" => value >= 0,
        _ => (0..MAX_ARRAY_SIZE).contains(&value),
    }
}

macro_rules! define_mjmodel_sizes_struct {
    (
        $(
            $(#[$doc:meta])*
            $field:ident,
        )+
    ) => {
        /// Standalone table of all 100 `MJMODEL_SIZES` fields used for allocation and `.mjb` headers.
        #[allow(non_snake_case)]
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub struct MjModelSizes {
            $(
                $(#[$doc])*
                pub $field: MjSize,
            )+
        }

        impl MjModelSizes {
            /// Decode all 100 `MjSize` fields in canonical `MJMODEL_SIZES` order.
            #[must_use]
            pub fn from_raw_array(raw: &[MjSize; crate::xmacro::MJMODEL_NSIZE]) -> Self {
                let mut iter = raw.iter().copied();
                Self {
                    $(
                        $field: iter.next().expect("MJMODEL_NSIZE elements"),
                    )+
                }
            }

            /// Encode all 100 `MjSize` fields in canonical `MJMODEL_SIZES` order.
            #[must_use]
            pub fn to_raw_array(&self) -> [MjSize; crate::xmacro::MJMODEL_NSIZE] {
                let _ = self;
                [
                    $( self.$field, )+
                ]
            }
        }
    };
}

crate::mjmodel_sizes!(define_mjmodel_sizes_struct);

macro_rules! impl_validate_layout_sizes {
    ( $( $(#[$doc:meta])* $field:ident, )+ ) => {
        impl MjModelSizes {
            /// Validate all 86 `MJMODEL_SIZES_LAYOUT` fields (`engine_io.c:mj_makeModel`).
            ///
            /// # Errors
            /// Returns [`ModelLayoutError`] if any dimension is out of range or `nbody == 0`.
            pub fn validate_layout_sizes(&self) -> Result<(), ModelLayoutError> {
                $(
                    if !valid_size_field(stringify!($field), self.$field) {
                        return Err(ModelLayoutError::SizeOutOfRange {
                            field: stringify!($field),
                            value: self.$field,
                        });
                    }
                )+
                if self.nbody == 0 {
                    return Err(ModelLayoutError::ZeroBodies);
                }
                Ok(())
            }
        }
    };
}

crate::mjmodel_sizes_layout!(impl_validate_layout_sizes);

macro_rules! impl_validate_runtime_sizes {
    ( $( $(#[$doc:meta])* $field:ident, )+ ) => {
        impl MjModelSizes {
            /// Validate all 12 `MJMODEL_SIZES_RUNTIME` fields (`engine_io.c:setRuntimeSizes`).
            ///
            /// # Errors
            /// Returns [`ModelLayoutError`] if any runtime dimension is out of range.
            pub fn validate_runtime_sizes(&self) -> Result<(), ModelLayoutError> {
                $(
                    if !valid_size_field(stringify!($field), self.$field) {
                        return Err(ModelLayoutError::SizeOutOfRange {
                            field: stringify!($field),
                            value: self.$field,
                        });
                    }
                )+
                Ok(())
            }
        }
    };
}

crate::mjmodel_sizes_runtime!(impl_validate_runtime_sizes);

macro_rules! col_count_expr {
    ($sizes:expr, (const $c:expr)) => {
        MjSize::try_from($c).unwrap_or(0)
    };
    ($sizes:expr, (dyn $field:ident, $mul:literal)) => {
        $sizes
            .$field
            .checked_mul($mul)
            .ok_or(ModelLayoutError::BufferOverflow {
                field: stringify!($field),
            })?
    };
}

/// Byte width of a single element in C's `mjModel` / `.mjb` buffer (`sizeof(type)`).
macro_rules! c_elem_size {
    (real) => {
        core::mem::size_of::<Real>()
    };
    (i32) => {
        core::mem::size_of::<i32>()
    };
    (f32) => {
        core::mem::size_of::<f32>()
    };
    (u8) => {
        1_usize
    };
    (bool) => {
        1_usize
    };
    (char) => {
        1_usize
    };
    (mjsize) => {
        core::mem::size_of::<MjSize>()
    };
    (usize) => {
        core::mem::size_of::<usize>()
    };
}

macro_rules! impl_compute_model_nbuffer {
    (
        $(
            $(#[$doc:meta])*
            ($rty:ty, $tag:ident, $name:ident, $nr:ident, $col_spec:tt),
        )+
    ) => {
        impl MjModelSizes {
            /// Compute `nnames_map` from the 23 named object counts (`mj_makeModel`).
            ///
            /// # Errors
            /// Returns [`ModelLayoutError::BufferOverflow`] if the hash table slot count exceeds `i32::MAX`.
            pub fn compute_nnames_map(&self) -> Result<MjSize, ModelLayoutError> {
                let sum = self.nbody
                    + self.njnt
                    + self.ngeom
                    + self.nsite
                    + self.ncam
                    + self.nlight
                    + self.nflex
                    + self.nmesh
                    + self.nskin
                    + self.nhfield
                    + self.ntex
                    + self.nmat
                    + self.npair
                    + self.nexclude
                    + self.neq
                    + self.ntendon
                    + self.nactuator
                    + self.nsensor
                    + self.nnumeric
                    + self.ntext
                    + self.ntuple
                    + self.nkey
                    + self.nplugin;
                if sum >= MAX_ARRAY_SIZE / MJ_LOAD_MULTIPLE {
                    return Err(ModelLayoutError::BufferOverflow {
                        field: "nnames_map",
                    });
                }
                Ok(MJ_LOAD_MULTIPLE * sum)
            }

            /// Compute the exact 64-byte-aligned C `mjModel::nbuffer` size in bytes (`mj_makeModel`).
            ///
            /// # Errors
            /// Returns [`ModelLayoutError::BufferOverflow`] if any array byte length overflows.
            pub fn compute_nbuffer(&self, nnames_map: MjSize) -> Result<MjSize, ModelLayoutError> {
                let mut s = *self;
                s.nnames_map = nnames_map;
                let mut offset: usize = 0;
                #[allow(clippy::cast_possible_wrap)]
                let mut nbuffer: MjSize = (MJ_BUFFER_ALIGN - 1) as MjSize;
                $(
                    {
                        let cols = col_count_expr!(s, $col_spec);
                        let _ = checked_add_to_buffer_size(
                            &mut offset,
                            &mut nbuffer,
                            c_elem_size!($tag),
                            s.$nr,
                            cols,
                            stringify!($name),
                        )?;
                    }
                )+
                Ok(nbuffer)
            }
        }
    };
}

crate::mjmodel_pointers!(impl_compute_model_nbuffer);

macro_rules! define_mjmodel_struct {
    (
        sizes: [ $( $(#[$sdoc:meta])* $sfield:ident, )+ ],
        ptrs: [ $( $(#[$pdoc:meta])* ($rty:ty, $tag:ident, $pfield:ident, $nr:ident, $col_spec:tt), )+ ]
    ) => {
        /// Compiled MuJoCo 4.1.1 physics model (`mjModel`) stored as safe flat Structure-of-Arrays `Vec`s.
        #[allow(non_snake_case)]
        #[derive(Clone, Debug)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub struct MjModel {
            $(
                $(#[$sdoc])*
                pub $sfield: MjSize,
            )+

            /// Whether any body has nonzero `body_gravcomp` (`flg_gravcomp`).
            pub flg_gravcomp: bool,
            /// Whether any geom has nonzero `geom_surfacevel` (`flg_surfacevel`).
            pub flg_surfacevel: bool,
            /// Whether any geom or pair has nonzero `adhesion` (`flg_adhesion`).
            pub flg_adhesion: bool,

            /// Physics simulation options (`opt`).
            pub opt: MjOption,
            /// Visualization options (`vis`).
            pub vis: MjVisual,
            /// Summary model statistics in `qpos0` (`stat`).
            pub stat: MjStatistic,

            $(
                $(#[$pdoc])*
                pub $pfield: Vec<$rty>,
            )+

            /// Compilation signature shared with `MjSpec` and `MjData` (`signature`).
            pub signature: u64,

            /// Per-model thread-safe extension callbacks (replaces C global `mjcb_*` pointers).
            #[cfg_attr(feature = "serde", serde(skip))]
            pub callbacks: ModelCallbacks,

            /// Registered pure-Rust [`SdfPlugin`] instances indexed by plugin instance id (`0..nplugin`).
            #[cfg_attr(feature = "serde", serde(skip))]
            pub sdf_plugins: Vec<Option<Arc<dyn SdfPlugin>>>,

            /// Registered pure-Rust [`ActuatorPlugin`] instances indexed by plugin instance id (`0..nplugin`).
            #[cfg_attr(feature = "serde", serde(skip))]
            pub actuator_plugins: Vec<Option<Arc<dyn ActuatorPlugin>>>,
        }

        impl MjModel {
            /// Allocate a zero-initialized [`MjModel`] from validated layout sizes (`mj_makeModel`).
            ///
            /// # Errors
            /// Returns [`ModelLayoutError`] if any dimension is invalid or overflows buffer capacity.
            pub fn make_from_sizes(sizes: &MjModelSizes) -> Result<Self, ModelLayoutError> {
                sizes.validate_layout_sizes()?;
                let nnames_map = sizes.compute_nnames_map()?;
                let nbuffer = sizes.compute_nbuffer(nnames_map)?;

                let mut eff = *sizes;
                eff.nnames_map = nnames_map;
                eff.nbuffer = nbuffer;

                let mut offset: usize = 0;
                #[allow(clippy::cast_possible_wrap)]
                let mut check_nbuf: MjSize = (MJ_BUFFER_ALIGN - 1) as MjSize;

                Ok(Self {
                    $( $sfield: eff.$sfield, )+
                    flg_gravcomp: false,
                    flg_surfacevel: false,
                    flg_adhesion: false,
                    opt: MjOption::default(),
                    vis: MjVisual::default(),
                    stat: MjStatistic::default(),
                    $(
                        $pfield: {
                            let cols = col_count_expr!(eff, $col_spec);
                            let count = checked_add_to_buffer_size(
                                &mut offset,
                                &mut check_nbuf,
                                c_elem_size!($tag),
                                eff.$nr,
                                cols,
                                stringify!($pfield),
                            )?;
                            vec![<$rty>::default(); count]
                        },
                    )+
                    signature: 0,
                    callbacks: ModelCallbacks::default(),
                    sdf_plugins: vec![None; usize::try_from(eff.nplugin.max(0)).unwrap_or(0)],
                    actuator_plugins: vec![None; usize::try_from(eff.nplugin.max(0)).unwrap_or(0)],
                })
            }

            /// Extract all 100 `MJMODEL_SIZES` fields into an [`MjModelSizes`] snapshot.
            #[must_use]
            pub fn sizes(&self) -> MjModelSizes {
                MjModelSizes {
                    $( $sfield: self.$sfield, )+
                }
            }

            pub(crate) fn apply_runtime_sizes(
                &mut self,
                file_sizes: &MjModelSizes,
            ) -> Result<(), ModelLayoutError> {
                file_sizes.validate_runtime_sizes()?;
                self.nJmom = file_sizes.nJmom;
                self.ngravcomp = file_sizes.ngravcomp;
                self.nemax = file_sizes.nemax;
                self.njmax = file_sizes.njmax;
                self.nconmax = file_sizes.nconmax;
                self.npolygonmax = file_sizes.npolygonmax;
                self.nmeshdegmax = file_sizes.nmeshdegmax;
                self.nuserdata = file_sizes.nuserdata;
                self.nsensordata = file_sizes.nsensordata;
                self.npluginstate = file_sizes.npluginstate;
                self.nhistory = file_sizes.nhistory;
                self.narena = file_sizes.narena;

                if self.nnames_map != file_sizes.nnames_map {
                    return Err(ModelLayoutError::ComputedSizeMismatch {
                        field: "nnames_map",
                        expected: self.nnames_map,
                        actual: file_sizes.nnames_map,
                    });
                }
                if self.nbuffer != file_sizes.nbuffer {
                    return Err(ModelLayoutError::ComputedSizeMismatch {
                        field: "nbuffer",
                        expected: self.nbuffer,
                        actual: file_sizes.nbuffer,
                    });
                }
                Ok(())
            }
        }
    };
}

crate::mjmodel_sizes_and_pointers!(define_mjmodel_struct);

/// Compute MuJoCo's djb2-XOR string hash modulo `modulus` (`engine_name.c:mj_hashString`).
#[inline]
#[must_use]
pub fn hash_string(bytes: &[u8], modulus: u64) -> u64 {
    debug_assert!(modulus > 0);
    let mut h: u64 = 5381;
    for &b in bytes {
        if b == 0 {
            break;
        }
        // C passes `const char*` (`*s++` widened to signed `int` on platforms where `char` is signed).
        // For ASCII/UTF-8 bytes < 0x80 this equals `u64::from(b)`; casting through `i8 as i32 as u64`
        // preserves exact C `char` sign-extension on macOS/x86_64/arm64 for arbitrary high bytes too.
        #[allow(clippy::cast_possible_wrap, clippy::cast_sign_loss)]
        let c = i32::from(b as i8) as u64;
        h = (h.wrapping_shl(5).wrapping_add(h)) ^ c;
    }
    h % modulus
}

impl MjModel {
    /// True when the friction cone mode is pyramidal (`mj_isPyramidal`).
    #[inline]
    #[must_use]
    pub fn is_pyramidal(&self) -> bool {
        self.opt.cone == (ConeType::Pyramidal as i32)
    }

    /// True when constraint Jacobians use sparse CSR representation (`mj_isSparse`).
    #[inline]
    #[must_use]
    pub fn is_sparse(&self) -> bool {
        self.opt.jacobian == (JacobianType::Sparse as i32)
            || (self.opt.jacobian == (JacobianType::Auto as i32) && self.nv >= 60)
    }

    /// True when the active solver uses the dual formulation (`mj_isDual`).
    #[inline]
    #[must_use]
    pub fn is_dual(&self) -> bool {
        #[allow(clippy::cast_sign_loss)]
        let primal_noslip = EnableFlags::from_bits_retain(self.opt.enableflags as u32)
            .contains(EnableFlags::PRIMALNOSLIP);
        self.opt.solver == (SolverType::Pgs as i32)
            || (self.opt.noslip_iterations > 0 && !primal_noslip)
    }

    /// Register a custom [`SdfPlugin`] on plugin `instance` (auto-growing `sdf_plugins` if needed).
    pub fn set_sdf_plugin(&mut self, instance: usize, plugin: Arc<dyn SdfPlugin>) {
        if self.sdf_plugins.len() <= instance {
            self.sdf_plugins.resize(instance + 1, None);
        }
        self.sdf_plugins[instance] = Some(plugin);
    }

    /// Attach a custom [`SdfPlugin`] directly to geom `geom_id`, allocating a fresh plugin slot,
    /// binding `geom_plugin[geom_id]`, and returning the assigned plugin instance index.
    ///
    /// Returns `None` if `geom_id >= self.geom_plugin.len()`.
    pub fn attach_sdf_plugin(
        &mut self,
        geom_id: usize,
        plugin: Arc<dyn SdfPlugin>,
    ) -> Option<usize> {
        let slot = self.geom_plugin.get_mut(geom_id)?;
        let inst = self.sdf_plugins.len();
        let inst_i32 = i32::try_from(inst).ok()?;
        self.sdf_plugins.push(Some(plugin));
        *slot = inst_i32;
        Some(inst)
    }

    /// Look up the [`SdfPlugin`] registered for plugin `instance`.
    #[inline]
    #[must_use]
    pub fn sdf_plugin(&self, instance: usize) -> Option<&Arc<dyn SdfPlugin>> {
        self.sdf_plugins.get(instance).and_then(Option::as_ref)
    }

    /// Look up the [`SdfPlugin`] attached to `geom_id` via `geom_plugin[geom_id]`, if any.
    #[inline]
    #[must_use]
    pub fn geom_sdf_plugin(&self, geom_id: usize) -> Option<&Arc<dyn SdfPlugin>> {
        let inst = *self.geom_plugin.get(geom_id)?;
        let idx = usize::try_from(inst).ok()?;
        self.sdf_plugin(idx)
    }

    /// Register a custom [`ActuatorPlugin`] on plugin `instance` (auto-growing `actuator_plugins` if needed).
    pub fn set_actuator_plugin(&mut self, instance: usize, plugin: Arc<dyn ActuatorPlugin>) {
        if self.actuator_plugins.len() <= instance {
            self.actuator_plugins.resize(instance + 1, None);
        }
        self.actuator_plugins[instance] = Some(plugin);
    }

    /// Attach a custom [`ActuatorPlugin`] directly to actuator `actuator_id`, allocating a fresh
    /// plugin slot, binding `actuator_plugin[actuator_id]`, and returning the assigned plugin
    /// instance index.
    ///
    /// Returns `None` if `actuator_id >= self.actuator_plugin.len()`.
    pub fn attach_actuator_plugin(
        &mut self,
        actuator_id: usize,
        plugin: Arc<dyn ActuatorPlugin>,
    ) -> Option<usize> {
        let slot = self.actuator_plugin.get_mut(actuator_id)?;
        let inst = self.actuator_plugins.len();
        let inst_i32 = i32::try_from(inst).ok()?;
        self.actuator_plugins.push(Some(plugin));
        *slot = inst_i32;
        Some(inst)
    }

    /// Look up the [`ActuatorPlugin`] registered for plugin `instance`.
    #[inline]
    #[must_use]
    pub fn actuator_plugin(&self, instance: usize) -> Option<&Arc<dyn ActuatorPlugin>> {
        self.actuator_plugins.get(instance).and_then(Option::as_ref)
    }

    /// Look up the [`ActuatorPlugin`] attached to `actuator_id` via `actuator_plugin[actuator_id]`, if any.
    #[inline]
    #[must_use]
    pub fn actuator_plugin_for(&self, actuator_id: usize) -> Option<&Arc<dyn ActuatorPlugin>> {
        let inst = *self.actuator_plugin.get(actuator_id)?;
        let idx = usize::try_from(inst).ok()?;
        self.actuator_plugin(idx)
    }

    /// Local body position `[x, y, z]` relative to parent (`body_pos`).
    ///
    /// # Panics
    /// Panics if `body >= nbody`.
    #[inline]
    #[must_use]
    pub fn body_pos_at(&self, body: usize) -> &[Real; 3] {
        self.body_pos[3 * body..3 * body + 3]
            .try_into()
            .expect("3-element body_pos slice")
    }

    /// Local body quaternion `[w, x, y, z]` relative to parent (`body_quat`).
    ///
    /// # Panics
    /// Panics if `body >= nbody`.
    #[inline]
    #[must_use]
    pub fn body_quat_at(&self, body: usize) -> &[Real; 4] {
        self.body_quat[4 * body..4 * body + 4]
            .try_into()
            .expect("4-element body_quat slice")
    }

    /// Local body center-of-mass offset `[x, y, z]` (`body_ipos`).
    ///
    /// # Panics
    /// Panics if `body >= nbody`.
    #[inline]
    #[must_use]
    pub fn body_ipos_at(&self, body: usize) -> &[Real; 3] {
        self.body_ipos[3 * body..3 * body + 3]
            .try_into()
            .expect("3-element body_ipos slice")
    }

    /// Local body inertia frame quaternion `[w, x, y, z]` (`body_iquat`).
    ///
    /// # Panics
    /// Panics if `body >= nbody`.
    #[inline]
    #[must_use]
    pub fn body_iquat_at(&self, body: usize) -> &[Real; 4] {
        self.body_iquat[4 * body..4 * body + 4]
            .try_into()
            .expect("4-element body_iquat slice")
    }

    /// Principal body inertia `[ixx, iyy, izz]` (`body_inertia`).
    ///
    /// # Panics
    /// Panics if `body >= nbody`.
    #[inline]
    #[must_use]
    pub fn body_inertia_at(&self, body: usize) -> &[Real; 3] {
        self.body_inertia[3 * body..3 * body + 3]
            .try_into()
            .expect("3-element body_inertia slice")
    }

    /// Local geom position `[x, y, z]` (`geom_pos`).
    ///
    /// # Panics
    /// Panics if `geom >= ngeom`.
    #[inline]
    #[must_use]
    pub fn geom_pos_at(&self, geom: usize) -> &[Real; 3] {
        self.geom_pos[3 * geom..3 * geom + 3]
            .try_into()
            .expect("3-element geom_pos slice")
    }

    /// Local geom quaternion `[w, x, y, z]` (`geom_quat`).
    ///
    /// # Panics
    /// Panics if `geom >= ngeom`.
    #[inline]
    #[must_use]
    pub fn geom_quat_at(&self, geom: usize) -> &[Real; 4] {
        self.geom_quat[4 * geom..4 * geom + 4]
            .try_into()
            .expect("4-element geom_quat slice")
    }

    /// Geom half-size / dimension parameters (`geom_size`).
    ///
    /// # Panics
    /// Panics if `geom >= ngeom`.
    #[inline]
    #[must_use]
    pub fn geom_size_at(&self, geom: usize) -> &[Real; 3] {
        self.geom_size[3 * geom..3 * geom + 3]
            .try_into()
            .expect("3-element geom_size slice")
    }

    /// Return `(name_adr_slice, map_start_offset)` for an object category (`engine_name.c:getNumAdr`).
    fn name_table_for(&self, obj_type: ObjType) -> Option<(&[i32], usize)> {
        let ordered: [(ObjType, &[i32]); 23] = [
            (ObjType::XBody, &self.name_bodyadr),
            (ObjType::Joint, &self.name_jntadr),
            (ObjType::Geom, &self.name_geomadr),
            (ObjType::Site, &self.name_siteadr),
            (ObjType::Camera, &self.name_camadr),
            (ObjType::Light, &self.name_lightadr),
            (ObjType::Flex, &self.name_flexadr),
            (ObjType::Mesh, &self.name_meshadr),
            (ObjType::Skin, &self.name_skinadr),
            (ObjType::Hfield, &self.name_hfieldadr),
            (ObjType::Texture, &self.name_texadr),
            (ObjType::Material, &self.name_matadr),
            (ObjType::Pair, &self.name_pairadr),
            (ObjType::Exclude, &self.name_excludeadr),
            (ObjType::Equality, &self.name_eqadr),
            (ObjType::Tendon, &self.name_tendonadr),
            (ObjType::Actuator, &self.name_actuatoradr),
            (ObjType::Sensor, &self.name_sensoradr),
            (ObjType::Numeric, &self.name_numericadr),
            (ObjType::Text, &self.name_textadr),
            (ObjType::Tuple, &self.name_tupleadr),
            (ObjType::Key, &self.name_keyadr),
            (ObjType::Plugin, &self.name_pluginadr),
        ];

        let target = if obj_type == ObjType::Body {
            ObjType::XBody
        } else {
            obj_type
        };

        let mut map_adr: usize = 0;
        for (kind, slice) in ordered {
            if kind == target {
                return Some((slice, map_adr));
            }
            map_adr += 2 * slice.len();
        }
        None
    }

    fn cstr_bytes_at(buf: &[u8], adr: i32) -> Option<&[u8]> {
        let start = usize::try_from(adr).ok()?;
        let tail = buf.get(start..)?;
        let end = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
        Some(&tail[..end])
    }

    /// Look up the name of object `(obj_type, id)` (`mj_id2name`), returning `None` for unnamed or out-of-bounds ids.
    #[must_use]
    pub fn id2name(&self, obj_type: ObjType, id: usize) -> Option<&str> {
        let (adrs, _) = self.name_table_for(obj_type)?;
        let &adr = adrs.get(id)?;
        let raw = Self::cstr_bytes_at(&self.names, adr)?;
        if raw.is_empty() {
            return None;
        }
        core::str::from_utf8(raw).ok()
    }

    /// O(1) hash-map lookup of object id by `(obj_type, name)` (`mj_name2id`).
    #[must_use]
    pub fn name2id(&self, obj_type: ObjType, name: &str) -> Option<usize> {
        if name.is_empty() {
            return None;
        }
        let (adrs, map_adr) = self.name_table_for(obj_type)?;
        let num_slots = 2 * adrs.len();
        if num_slots == 0 || map_adr + num_slots > self.names_map.len() {
            return None;
        }

        let target_bytes = name.as_bytes();
        #[allow(clippy::cast_possible_truncation)]
        let start_slot = hash_string(target_bytes, num_slots as u64) as usize;
        let mut slot = start_slot;
        loop {
            let candidate = self.names_map[map_adr + slot];
            if candidate < 0 {
                return None;
            }
            if let Ok(idx) = usize::try_from(candidate)
                && let Some(&adr) = adrs.get(idx)
                && let Some(found) = Self::cstr_bytes_at(&self.names, adr)
                && found == target_bytes
            {
                return Some(idx);
            }
            slot += 1;
            if slot == num_slots {
                slot = 0;
            }
            if slot == start_slot {
                return None;
            }
        }
    }

    /// Name of the `input`-th control channel of actuator `id` (`mj_actuatorInputName`).
    #[must_use]
    pub fn actuator_input_name(&self, id: usize, mut input: usize) -> Option<&'static str> {
        let ctrl_num = usize::try_from(*self.actuator_ctrlnum.get(id)?).ok()?;
        if input >= ctrl_num {
            return None;
        }
        let gaintype = self.actuator_gaintype[id];
        let spec = self.actuator_ctrlspec[id];

        if gaintype == (GainType::So3 as i32) {
            const EXPMAP: [&str; 3] = ["rx", "ry", "rz"];
            const QUAT: [&str; 4] = ["qw", "qx", "qy", "qz"];
            return if spec == (CtrlChart::Quat as i32) {
                QUAT.get(input).copied()
            } else {
                EXPMAP.get(input).copied()
            };
        }

        if gaintype == (GainType::Pid as i32) || gaintype == (GainType::DcMotor as i32) {
            const SERVO: [(&str, i32); 4] = [
                ("pos", ctrl_input::POS),
                ("vel", ctrl_input::VEL),
                ("ff", ctrl_input::FF),
                ("voltage", ctrl_input::VOLTAGE),
            ];
            for (label, bit) in SERVO {
                if (spec & bit) != 0 {
                    if input == 0 {
                        return Some(label);
                    }
                    input -= 1;
                }
            }
            return None;
        }

        if gaintype == (GainType::Fixed as i32) || gaintype == (GainType::Affine as i32) {
            return match spec {
                ctrl_input::POS => Some("pos"),
                ctrl_input::VEL => Some("vel"),
                ctrl_input::PRESSURE => Some("pressure"),
                _ => None,
            };
        }

        None
    }
}

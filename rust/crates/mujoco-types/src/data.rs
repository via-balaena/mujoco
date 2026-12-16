// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! MuJoCo 4.1.1 flat SoA + [`Arena`] [`MjData`] state, contact/diagnostic structs, and `StateSpec` vectors.

use core::fmt;

use crate::arena::Arena;
use crate::enums::{CtrlChart, GainType, JointType, MJ_NTIMER, MJ_NWARNING, SleepState};
use crate::flags::StateSpec;
use crate::model::{MJ_BUFFER_ALIGN, MjModel, ModelLayoutError, checked_add_to_buffer_size};
use crate::scalar::{MJ_MINAWAKE, MJ_NIMP, MJ_NISLAND, MJ_NREF, MJ_NSOLVER, MjSize, Real};

/// Fully awake `tree_asleep` countdown (`-(1 + mjMINAWAKE) = -11`).
pub const MJ_TREE_AWAKE: i32 = -(1 + MJ_MINAWAKE);

/// Number of independent per-subsystem scratch slots stored on [`MjDataScratch`].
pub const MJ_NSCRATCH_SLOTS: usize = 13;

/// Ephemeral per-subsystem reusable scratch cache carried by [`MjData`].
///
/// Cloning produces an empty cache (transient scratch is never duplicated), `serde` skips it,
/// and [`PartialEq`] ignores it so simulation state semantics are unaffected.
#[derive(Default)]
pub struct MjDataScratch {
    slots: [Option<Box<dyn core::any::Any + Send + Sync>>; MJ_NSCRATCH_SLOTS],
}

impl MjDataScratch {
    /// Take the cached scratch value in `slot`, lazily allocating `T::default()` on first use.
    #[inline]
    pub fn take_slot<T: Default + Send + Sync + 'static>(&mut self, slot: usize) -> Box<T> {
        if let Some(boxed) = self.slots[slot].take()
            && let Ok(typed) = boxed.downcast::<T>()
        {
            return typed;
        }
        Box::new(T::default())
    }

    /// Return a previously taken scratch value to `slot` without heap allocation.
    #[inline]
    pub fn put_slot<T: Send + Sync + 'static>(&mut self, slot: usize, val: Box<T>) {
        self.slots[slot] = Some(val);
    }
}

impl Clone for MjDataScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl fmt::Debug for MjDataScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MjDataScratch(..)")
    }
}

impl PartialEq for MjDataScratch {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

#[inline]
fn mjsize_to_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

/// Narrowphase collision pre-contact record (`mjPreContact`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjPreContact {
    /// Signed distance between nearest points (negative indicates penetration).
    pub dist: Real,
    /// Contact midpoint in world coordinates.
    pub pos: [Real; 3],
    /// Contact normal pointing from `geom[0]` to `geom[1]`.
    pub normal: [Real; 3],
    /// Primary contact tangent direction.
    pub tangent: [Real; 3],
}

/// Complete detected contact record (`mjContact`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjContact {
    /// Signed distance between nearest points (negative indicates penetration).
    pub dist: Real,
    /// Contact midpoint in world coordinates.
    pub pos: [Real; 3],
    /// Orthonormal 3x3 contact frame (`[0..3]` is normal from `geom[0]` to `geom[1]`).
    pub frame: [Real; 9],
    /// Force inclusion margin (`margin - gap`).
    pub includemargin: Real,
    /// 5D friction coefficients `[tangent1, tangent2, spin, roll1, roll2]`.
    pub friction: [Real; 5],
    /// Normal-direction constraint solver reference.
    pub solref: [Real; MJ_NREF],
    /// Friction-direction constraint solver reference.
    pub solreffriction: [Real; MJ_NREF],
    /// Constraint solver impedance parameters.
    pub solimp: [Real; MJ_NIMP],
    /// Contact normal adhesive force coefficient.
    pub adhesion: Real,
    /// Relative surface velocity `[tangent1, tangent2, spin]`.
    pub surfacevel: [Real; 3],
    /// Regularized cone friction set by `mj_makeConstraint`.
    pub mu: Real,
    /// Contact dimensionality (`1`, `3`, `4`, or `6`).
    pub dim: i32,
    /// Legacy geom 1 id (`geom[0]`).
    pub geom1: i32,
    /// Legacy geom 2 id (`geom[1]`).
    pub geom2: i32,
    /// Contact geom ids (`-1` for flex).
    pub geom: [i32; 2],
    /// Contact flex ids (`-1` for geom).
    pub flex: [i32; 2],
    /// Contact flex element ids (`-1` for geom or flex vertex).
    pub elem: [i32; 2],
    /// Contact flex vertex ids (`-1` for geom or flex element).
    pub vert: [i32; 2],
    /// Exclusion code (`0`: active, `1`: in gap, `2`: fused, `3`: no dofs, `4`: passive).
    pub exclude: i32,
    /// Starting row address in `efc_*` (`-1` when excluded).
    pub efc_address: i32,
}

/// Cumulative runtime warning counter (`mjWarningStat`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjWarningStat {
    /// Context index/info associated with the most recent warning.
    pub lastinfo: i32,
    /// Total number of times this warning has fired since reset.
    pub number: i32,
}

/// Cumulative profiling timer counter (`mjTimerStat`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjTimerStat {
    /// Cumulative elapsed duration.
    pub duration: Real,
    /// Number of timed invocations.
    pub number: i32,
}

/// Per-island, per-iteration constraint solver statistics (`mjSolverStat`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MjSolverStat {
    /// Scaled primal/dual cost improvement.
    pub improvement: Real,
    /// Scaled primal gradient norm.
    pub gradient: Real,
    /// Linesearch directional derivative slope.
    pub lineslope: Real,
    /// Number of active constraints.
    pub nactive: i32,
    /// Number of active-set constraint state transitions.
    pub nchange: i32,
    /// Number of cost evaluations during linesearch.
    pub neval: i32,
    /// Number of Cholesky rank-1 updates during linesearch.
    pub nupdate: i32,
}

/// Error returned by [`MjData::set_state`] or [`extract_state`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateError {
    /// `StateSpec` contained bits outside `(1 << StateSpec::COUNT) - 1`.
    InvalidSignature {
        /// Raw bitmask value.
        bits: u32,
    },
    /// Destination `StateSpec` was not a subset of source `StateSpec` in [`extract_state`].
    NotSubset {
        /// Source state bitmask.
        src_bits: u32,
        /// Requested destination state bitmask.
        dst_bits: u32,
    },
    /// Supplied state slice length did not match [`state_size`].
    LengthMismatch {
        /// Expected number of `Real` elements.
        expected: usize,
        /// Actual slice length provided by caller.
        actual: usize,
    },
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidSignature { bits } => {
                write!(f, "invalid state signature bitmask: 0x{bits:x}")
            }
            Self::NotSubset { src_bits, dst_bits } => write!(
                f,
                "destination state 0x{dst_bits:x} is not a subset of source state 0x{src_bits:x}"
            ),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "state vector length mismatch: expected {expected}, got {actual}"
            ),
        }
    }
}

impl std::error::Error for StateError {}

macro_rules! c_data_elem_size {
    (real) => {
        core::mem::size_of::<Real>()
    };
    (i32) => {
        core::mem::size_of::<i32>()
    };
    (bool) => {
        1_usize
    };
    (usize) => {
        core::mem::size_of::<usize>()
    };
}

macro_rules! clear_non_contact_arena_field {
    ($self:ident, contact, $afield:ident) => {};
    ($self:ident, $atag:ident, $afield:ident) => {
        $self.$afield.clear();
    };
}

macro_rules! define_mjdata_struct {
    (
        ptrs: [ $( $(#[$pdoc:meta])* ($pty:ty, $ptag:ident, $pfield:ident, $pnr:ident, $pnc:expr), )+ ],
        arena_ptrs: [ $( $(#[$adoc:meta])* ($aty:ty, $atag:ident, $afield:ident, $asrc:ident, $anr:ident, $anc:expr), )+ ]
    ) => {
        /// Mutable simulation workspace and state (`mjData`) matching MuJoCo 4.1.1 SoA + [`Arena`] layout.
        #[allow(non_snake_case)]
        #[derive(Clone, Debug)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub struct MjData {
            /// Arena capacity in bytes (`narena`, inclusive of stack).
            pub narena: MjSize,
            /// Equivalent 64-byte-aligned C `mjData::nbuffer` size in bytes (`nbuffer`).
            pub nbuffer: MjSize,
            /// Number of active plugin instances (`nplugin`).
            pub nplugin: i32,

            /// Dual-ended RAII bump + stack arena tracking `parena`, `pstack`, `maxuse_arena`, and `maxuse_stack`.
            pub arena: Arena,

            /// High-water mark of detected contacts (`maxuse_con`).
            pub maxuse_con: i32,
            /// High-water mark of scalar constraints (`maxuse_efc`).
            pub maxuse_efc: i32,

            /// Per-island, per-iteration solver diagnostics (`MJ_NISLAND * MJ_NSOLVER` entries).
            pub solver: Vec<MjSolverStat>,
            /// Solver iteration counts per island (`solver_niter`).
            pub solver_niter: [i32; MJ_NISLAND],
            /// Solver matrix non-zero counts per island (`solver_nnz`).
            pub solver_nnz: [i32; MJ_NISLAND],
            /// Forward-inverse discrepancy `[qfrc_err, efc_err]` (`solver_fwdinv`).
            pub solver_fwdinv: [Real; 2],

            /// Runtime warning counters (`warning`).
            pub warning: [MjWarningStat; MJ_NWARNING],
            /// Profiling timer counters (`timer`).
            pub timer: [MjTimerStat; MJ_NTIMER],

            /// Number of detected contacts (`ncon`).
            pub ncon: i32,
            /// Number of equality constraint rows (`ne`).
            pub ne: i32,
            /// Number of frictionloss constraint rows (`nf`).
            pub nf: i32,
            /// Number of limit constraint rows (`nl`).
            pub nl: i32,
            /// Total number of scalar constraint rows (`nefc`).
            pub nefc: i32,
            /// Number of non-zeros in constraint Jacobian (`nJ`).
            pub nJ: i32,

            /// Effective metric `M + K` mode (`0`: off, `1`: diagonal/backbone, `2`: flex CSR).
            pub efm_active: i32,
            /// Non-zeros in effective-stiffness CSR (`nefmK`).
            pub nefmK: i32,
            /// Packed length of contact rank-1 rows (`nefmcon`).
            pub nefmcon: i32,
            /// Packed size of aggregated contact lower-triangle CSR (`nefmconK`).
            pub nefmconK: i32,
            /// Number of tendons contributing to effective metric (`nefmT`).
            pub nefmT: i32,
            /// Number of actuators contributing to effective metric (`nefmA`).
            pub nefmA: i32,
            /// Covered vertex triples in effective metric (`nefmdof`).
            pub nefmdof: i32,
            /// Packed Cholesky factor size for effective metric (`nefmL`).
            pub nefmL: i32,

            /// Non-zeros in whitened Jacobian `efc_Y` (`nY`).
            pub nY: i32,
            /// Non-zeros in dual Delassus matrix `efc_AR` (`nA`).
            pub nA: i32,
            /// Number of constraint islands (`nisland`).
            pub nisland: i32,
            /// Number of island degrees of freedom (`nidof`).
            pub nidof: i32,
            /// Number of awake kinematic trees (`ntree_awake`).
            pub ntree_awake: i32,
            /// Number of awake dynamic + static bodies (`nbody_awake`).
            pub nbody_awake: i32,
            /// Number of bodies with awake/static parents (`nparent_awake`).
            pub nparent_awake: i32,
            /// Number of awake degrees of freedom (`nv_awake`).
            pub nv_awake: i32,

            /// Whether `mj_energyPos` has been evaluated (`flg_energypos`).
            pub flg_energypos: bool,
            /// Whether `mj_energyVel` has been evaluated (`flg_energyvel`).
            pub flg_energyvel: bool,
            /// Whether `mj_subtreeVel` has been evaluated (`flg_subtreevel`).
            pub flg_subtreevel: bool,
            /// Whether `mj_rnePostConstraint` has been evaluated (`flg_rnepost`).
            pub flg_rnepost: bool,

            /// Simulation time in seconds (`time`).
            pub time: Real,
            /// Potential and kinetic energy `[potential, kinetic]` (`energy`).
            pub energy: [Real; 2],

            /// Optional baseline mechanical energy (`extensions` feature).
            #[cfg(feature = "extensions")]
            pub energy_initial: Option<Real>,

            $(
                $(#[$pdoc])*
                pub $pfield: Vec<$pty>,
            )+

            $(
                $(#[$adoc])*
                pub $afield: Vec<$aty>,
            )+

            /// Compilation signature copied from [`MjModel::signature`] (`signature`).
            pub signature: u64,

            /// Ephemeral per-subsystem scratch cache for zero-allocation steady-state stepping.
            #[cfg_attr(feature = "serde", serde(skip))]
            pub scratch: MjDataScratch,
        }

        impl MjData {
            /// Compute the exact 64-byte-aligned C `mjData::nbuffer` size in bytes (`mj_makeRawData`).
            ///
            /// # Errors
            /// Returns [`ModelLayoutError::BufferOverflow`] if any array byte length overflows.
            pub fn compute_nbuffer(model: &MjModel) -> Result<MjSize, ModelLayoutError> {
                let mut offset: usize = 0;
                #[allow(clippy::cast_possible_wrap)]
                let mut nbuffer: MjSize = (MJ_BUFFER_ALIGN - 1) as MjSize;
                $(
                    let _ = checked_add_to_buffer_size(
                        &mut offset,
                        &mut nbuffer,
                        c_data_elem_size!($ptag),
                        model.$pnr,
                        MjSize::try_from($pnc).unwrap_or(0),
                        stringify!($pfield),
                    )?;
                )+
                Ok(nbuffer)
            }

            /// Try to allocate and initialize [`MjData`] for `model` (`mj_makeData`).
            ///
            /// # Errors
            /// Returns [`ModelLayoutError`] if `model.narena` or any `MjData` array overflows address space.
            pub fn try_new(model: &MjModel) -> Result<Self, ModelLayoutError> {
                let mut offset: usize = 0;
                #[allow(clippy::cast_possible_wrap)]
                let mut nbuffer: MjSize = (MJ_BUFFER_ALIGN - 1) as MjSize;
                let arena_cap = usize::try_from(model.narena.max(0))
                    .map_err(|_| ModelLayoutError::BufferOverflow { field: "narena" })?;
                #[allow(clippy::cast_possible_truncation)]
                let nplugin_i32 = model.nplugin as i32;

                let mut data = Self {
                    narena: model.narena,
                    nbuffer: 0,
                    nplugin: nplugin_i32,
                    arena: Arena::new(arena_cap),
                    maxuse_con: 0,
                    maxuse_efc: 0,
                    solver: vec![MjSolverStat::default(); MJ_NISLAND * MJ_NSOLVER],
                    solver_niter: [0; MJ_NISLAND],
                    solver_nnz: [0; MJ_NISLAND],
                    solver_fwdinv: [0.0; 2],
                    warning: [MjWarningStat::default(); MJ_NWARNING],
                    timer: [MjTimerStat::default(); MJ_NTIMER],
                    ncon: 0,
                    ne: 0,
                    nf: 0,
                    nl: 0,
                    nefc: 0,
                    nJ: 0,
                    efm_active: 0,
                    nefmK: 0,
                    nefmcon: 0,
                    nefmconK: 0,
                    nefmT: 0,
                    nefmA: 0,
                    nefmdof: 0,
                    nefmL: 0,
                    nY: 0,
                    nA: 0,
                    nisland: 0,
                    nidof: 0,
                    ntree_awake: 0,
                    nbody_awake: 0,
                    nparent_awake: 0,
                    nv_awake: 0,
                    flg_energypos: false,
                    flg_energyvel: false,
                    flg_subtreevel: false,
                    flg_rnepost: false,
                    time: 0.0,
                    energy: [0.0; 2],
                    #[cfg(feature = "extensions")]
                    energy_initial: None,
                    $(
                        $pfield: {
                            let count = checked_add_to_buffer_size(
                                &mut offset,
                                &mut nbuffer,
                                c_data_elem_size!($ptag),
                                model.$pnr,
                                MjSize::try_from($pnc).unwrap_or(0),
                                stringify!($pfield),
                            )?;
                            vec![<$pty>::default(); count]
                        },
                    )+
                    $(
                        $afield: Vec::new(),
                    )+
                    signature: model.signature,
                    scratch: MjDataScratch::default(),
                };
                data.nbuffer = nbuffer;
                data.plugin.copy_from_slice(&model.plugin);
                data.reset(model);
                Ok(data)
            }

            /// Clear all arena-backed per-step vectors while retaining heap capacity.
            pub fn clear_arena(&mut self) {
                let _ = self.arena.reset_arena();
                $(
                    self.$afield.clear();
                )+
            }

            /// Clear constraint, island, and effective-metric arena vectors while preserving
            /// `contact[0..ncon]` (resetting each contact's `efc_address = -1` and rewinding
            /// `arena.parena` to `ncon * size_of::<MjContact>()`, matching C `mj_clearEfc`).
            pub fn clear_efc(&mut self) {
                $(
                    clear_non_contact_arena_field!(self, $atag, $afield);
                )+
                self.ne = 0;
                self.nf = 0;
                self.nl = 0;
                self.nefc = 0;
                self.nisland = 0;
                self.nidof = 0;
                self.nJ = 0;
                self.nY = 0;
                self.nA = 0;
                self.efm_active = 0;
                self.nefmT = 0;
                self.nefmA = 0;
                self.nefmK = 0;
                self.nefmL = 0;
                self.nefmdof = 0;
                self.nefmcon = 0;
                self.nefmconK = 0;

                let ncon = usize::try_from(self.ncon.max(0)).unwrap_or(0);
                self.contact.truncate(ncon);
                for con in &mut self.contact {
                    con.efc_address = -1;
                }
                self.arena
                    .truncate_arena(ncon.saturating_mul(core::mem::size_of::<MjContact>()));
            }

            fn zero_persistent_buffers(&mut self) {
                $(
                    self.$pfield.fill(<$pty>::default());
                )+
            }
        }
    };
}

crate::mjdata_all_pointers!(define_mjdata_struct);

impl MjData {
    /// Allocate and initialize [`MjData`] for `model` (`mj_makeData`).
    ///
    /// # Panics
    /// Panics if `model` dimensions overflow host address space.
    #[must_use]
    pub fn new(model: &MjModel) -> Self {
        Self::try_new(model).expect("valid MjModel dimensions for MjData::new")
    }

    /// Reset controls to neutral values: `0`, except `SO(3)` quaternion targets which reset to `[1, 0, 0, 0]` (`mj_resetCtrl`).
    pub fn reset_ctrl(&mut self, model: &MjModel) {
        self.ctrl.fill(0.0);
        let nact = mjsize_to_usize(model.nactuator);
        for i in 0..nact {
            if model.actuator_gaintype[i] == (GainType::So3 as i32)
                && model.actuator_ctrlspec[i] == (CtrlChart::Quat as i32)
                && let Ok(adr) = usize::try_from(model.actuator_ctrladr[i])
                && let Some(slot) = self.ctrl.get_mut(adr)
            {
                *slot = 1.0;
            }
        }
    }

    /// Initialize `plastic` state from `qpos_spring` and `tendon_lengthspring` (`mj_resetPlastic`).
    pub fn reset_plastic(&mut self, model: &MjModel) {
        if model.nplastic <= 0 {
            return;
        }
        self.plastic.fill(0.0);

        let njnt = mjsize_to_usize(model.njnt);
        for j in 0..njnt {
            let adr = model.jnt_plasticadr[j];
            if let Ok(dst_adr) = usize::try_from(adr)
                && let Ok(jtype) = JointType::try_from(model.jnt_type[j])
                && let Ok(qadr) = usize::try_from(model.jnt_qposadr[j])
            {
                let width = jtype.nq();
                if dst_adr + width <= self.plastic.len() && qadr + width <= model.qpos_spring.len()
                {
                    self.plastic[dst_adr..dst_adr + width]
                        .copy_from_slice(&model.qpos_spring[qadr..qadr + width]);
                }
            }
        }

        let ntendon = mjsize_to_usize(model.ntendon);
        for i in 0..ntendon {
            let adr = model.tendon_plasticadr[i];
            if let Ok(dst_adr) = usize::try_from(adr)
                && dst_adr + 2 <= self.plastic.len()
                && 2 * i + 2 <= model.tendon_lengthspring.len()
            {
                self.plastic[dst_adr..dst_adr + 2]
                    .copy_from_slice(&model.tendon_lengthspring[2 * i..2 * i + 2]);
            }
        }

        let nflex = mjsize_to_usize(model.nflex);
        for f in 0..nflex {
            if model.flex_plasticadr[f] >= 0
                && let Some(valid) = self.flex_hessian_valid.get_mut(f)
            {
                *valid = false;
            }
        }
    }

    /// Recompute `tree_awake`, `body_awake`, `body_awake_ind`, `parent_awake_ind`, and `dof_awake_ind` (`mj_updateSleepInit`).
    pub fn update_sleep_init(&mut self, model: &MjModel, flg_staticawake: bool) {
        let ntree = mjsize_to_usize(model.ntree);
        let nbody = mjsize_to_usize(model.nbody);
        let nv = mjsize_to_usize(model.nv);

        let mut ntree_awake: i32 = 0;
        for i in 0..ntree {
            let awake = i32::from(self.tree_asleep[i] < 0);
            self.tree_awake[i] = awake;
            ntree_awake += awake;
        }
        self.ntree_awake = ntree_awake;

        let mut nbody_awake: usize = 0;
        let mut nparent_awake: usize = 0;
        for i in 0..nbody {
            let tree_id = model.body_treeid[i];
            let state = if tree_id < 0 {
                let root = usize::try_from(model.body_rootid[i]).unwrap_or(0);
                if model.body_mocapid.get(root).copied().unwrap_or(-1) >= 0 || flg_staticawake {
                    SleepState::Awake
                } else {
                    SleepState::Static
                }
            } else {
                #[allow(clippy::cast_sign_loss)]
                let tid = tree_id as usize;
                if self.tree_awake[tid] != 0 {
                    SleepState::Awake
                } else {
                    SleepState::Asleep
                }
            };
            self.body_awake[i] = state as i32;

            if state != SleepState::Asleep {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                {
                    self.body_awake_ind[nbody_awake] = i as i32;
                }
                nbody_awake += 1;
            }
            if i > 0 {
                let parent = usize::try_from(model.body_parentid[i]).unwrap_or(0);
                if self.body_awake[parent] != (SleepState::Asleep as i32) {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    {
                        self.parent_awake_ind[nparent_awake] = i as i32;
                    }
                    nparent_awake += 1;
                }
            }
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        {
            self.nbody_awake = nbody_awake as i32;
            self.nparent_awake = nparent_awake as i32;
        }

        let mut nv_awake: usize = 0;
        for i in 0..nv {
            let body_id = usize::try_from(model.dof_bodyid[i]).unwrap_or(0);
            if model.body_treeid[body_id] >= 0
                && self.body_awake[body_id] == (SleepState::Awake as i32)
            {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                {
                    self.dof_awake_ind[nv_awake] = i as i32;
                }
                nv_awake += 1;
            }
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        {
            self.nv_awake = nv_awake as i32;
        }
    }

    /// Recompute sleep index lists from `tree_asleep` treating static bodies as [`SleepState::Static`] (`mj_updateSleep`).
    #[inline]
    pub fn update_sleep(&mut self, model: &MjModel) {
        self.update_sleep_init(model, false);
    }

    #[allow(clippy::cast_precision_loss)]
    fn init_history_buffers(&mut self, model: &MjModel) {
        let dt = model.opt.timestep;

        // Actuator control history buffers: timestamps at `[-n*dt, ..., -dt]`
        let nact = mjsize_to_usize(model.nactuator);
        for i in 0..nact {
            let n_i32 = model.actuator_history[2 * i];
            if n_i32 > 0
                && let Ok(n) = usize::try_from(n_i32)
                && let Ok(adr) = usize::try_from(model.actuator_historyadr[i])
                && let Ok(dim) = usize::try_from(model.actuator_ctrlnum[i])
                && adr + 2 + n + n * dim <= self.history.len()
            {
                let buf = &mut self.history[adr..adr + 2 + n + n * dim];
                buf[0] = 0.0;
                buf[1] = (n - 1) as Real;
                for j in 0..n {
                    let steps_back = (n - j) as Real;
                    buf[2 + j] = -steps_back * dt;
                }
                let values = &mut buf[2 + n..];
                values.fill(0.0);
                if model.actuator_gaintype[i] == (GainType::So3 as i32)
                    && model.actuator_ctrlspec[i] == (CtrlChart::Quat as i32)
                {
                    for j in 0..n {
                        values[4 * j] = 1.0;
                    }
                }
            }
        }

        // Sensor history buffers (`engine_io.c:1471-1530`)
        let nsensor = mjsize_to_usize(model.nsensor);
        #[cfg(feature = "single-precision")]
        let reltol: Real = 1e-6;
        #[cfg(not(feature = "single-precision"))]
        let reltol: Real = 1e-12;

        for i in 0..nsensor {
            let n_i32 = model.sensor_history[2 * i];
            if n_i32 > 0
                && let Ok(n) = usize::try_from(n_i32)
                && let Ok(adr) = usize::try_from(model.sensor_historyadr[i])
                && let Ok(dim) = usize::try_from(model.sensor_dim[i])
                && adr + 2 + n + n * dim <= self.history.len()
            {
                let period = model.sensor_interval[2 * i];
                let phase = model.sensor_interval[2 * i + 1];
                let buf = &mut self.history[adr..adr + 2 + n + n * dim];
                let t0 = if phase == 0.0 { -period } else { phase };
                buf[0] = if period > 0.0 { t0 } else { -dt };
                buf[1] = (n - 1) as Real;

                let times = &mut buf[2..2 + n];
                if period > 0.0 {
                    if dt <= 0.0 {
                        for (j, slot) in times.iter_mut().enumerate() {
                            *slot = t0 - ((n - 1 - j) as Real) * period;
                        }
                    } else if period <= dt {
                        let offset = if phase == 0.0 { n } else { n - 1 };
                        for (j, slot) in times.iter_mut().enumerate() {
                            #[allow(clippy::cast_possible_wrap)]
                            let steps_back = (offset as isize - j as isize) as Real;
                            *slot = -steps_back * dt;
                        }
                    } else {
                        let mut next_k: Real = 0.0;
                        for j in (0..n).rev() {
                            let mut r = (t0 - ((n - 1 - j) as Real) * period) / dt;
                            let r_round = (r + 0.5).floor();
                            let scale = if r.abs() > 1.0 { r.abs() } else { 1.0 };
                            if (r - r_round).abs() <= reltol * scale {
                                r = r_round;
                            }
                            let mut k = r.ceil();
                            if j < n - 1 && k >= next_k {
                                k = next_k - 1.0;
                            }
                            times[j] = k * dt;
                            next_k = k;
                        }
                    }
                } else {
                    for (j, slot) in times.iter_mut().enumerate() {
                        *slot = -((n - j) as Real) * dt;
                    }
                }
                buf[2 + n..].fill(0.0);
            }
        }
    }

    /// Reset simulation state to `model.qpos0` and default neutral inputs (`mj_resetData`).
    pub fn reset(&mut self, model: &MjModel) {
        let saved_plugin_state = self.plugin_state.clone();
        let saved_plugin_data = self.plugin_data.clone();

        self.arena.reset_all();
        self.clear_arena();
        self.maxuse_con = 0;
        self.maxuse_efc = 0;

        self.warning.fill(MjWarningStat::default());
        self.timer.fill(MjTimerStat::default());
        self.solver.fill(MjSolverStat::default());
        self.solver_niter.fill(0);
        self.solver_nnz.fill(0);
        self.solver_fwdinv = [0.0; 2];

        self.ncon = 0;
        self.ne = 0;
        self.nf = 0;
        self.nl = 0;
        self.nefc = 0;
        self.nJ = 0;
        self.nY = 0;
        self.nA = 0;
        self.nisland = 0;
        self.nidof = 0;
        self.efm_active = 0;
        self.nefmK = 0;
        self.nefmcon = 0;
        self.nefmconK = 0;
        self.nefmT = 0;
        self.nefmA = 0;
        self.nefmdof = 0;
        self.nefmL = 0;

        self.time = 0.0;
        self.energy = [0.0; 2];
        #[cfg(feature = "extensions")]
        {
            self.energy_initial = None;
        }
        self.flg_energypos = false;
        self.flg_energyvel = false;
        self.flg_subtreevel = false;
        self.flg_rnepost = false;

        self.zero_persistent_buffers();

        self.reset_ctrl(model);
        self.eq_active.copy_from_slice(&model.eq_active0);
        self.init_history_buffers(model);
        self.qpos.copy_from_slice(&model.qpos0);
        self.reset_plastic(model);

        if self.nplugin > 0 {
            self.plugin_state.copy_from_slice(&saved_plugin_state);
            self.plugin_data.copy_from_slice(&saved_plugin_data);
            self.plugin.copy_from_slice(&model.plugin);
        }

        self.tree_asleep.fill(MJ_TREE_AWAKE);
        self.update_sleep(model);

        // Initialize mocap poses from `body_pos` / `body_quat` of mocap bodies (`engine_io.c:1626-1639`)
        let nbody = mjsize_to_usize(model.nbody);
        for i in 0..nbody {
            let mocap_id = model.body_mocapid[i];
            if let Ok(mid) = usize::try_from(mocap_id)
                && 3 * mid + 3 <= self.mocap_pos.len()
                && 4 * mid + 4 <= self.mocap_quat.len()
            {
                self.mocap_pos[3 * mid..3 * mid + 3]
                    .copy_from_slice(&model.body_pos[3 * i..3 * i + 3]);
                self.mocap_quat[4 * mid..4 * mid + 4]
                    .copy_from_slice(&model.body_quat[4 * i..4 * i + 4]);
            }
        }

        self.signature = model.signature;
    }

    /// Reset simulation state and load keyframe `key` when `key < model.nkey` (`mj_resetDataKeyframe`).
    pub fn reset_keyframe(&mut self, model: &MjModel, key: usize) {
        self.reset(model);
        let nkey = mjsize_to_usize(model.nkey);
        if key >= nkey {
            return;
        }

        let (nq, nv, na, nu, nmocap, nplastic) = (
            mjsize_to_usize(model.nq),
            mjsize_to_usize(model.nv),
            mjsize_to_usize(model.na),
            mjsize_to_usize(model.nu),
            mjsize_to_usize(model.nmocap),
            mjsize_to_usize(model.nplastic),
        );

        self.time = model.key_time[key];
        self.qpos
            .copy_from_slice(&model.key_qpos[key * nq..(key + 1) * nq]);
        self.qvel
            .copy_from_slice(&model.key_qvel[key * nv..(key + 1) * nv]);
        self.act
            .copy_from_slice(&model.key_act[key * na..(key + 1) * na]);
        self.mocap_pos
            .copy_from_slice(&model.key_mpos[key * 3 * nmocap..(key + 1) * 3 * nmocap]);
        self.mocap_quat
            .copy_from_slice(&model.key_mquat[key * 4 * nmocap..(key + 1) * 4 * nmocap]);
        self.ctrl
            .copy_from_slice(&model.key_ctrl[key * nu..(key + 1) * nu]);
        self.plastic
            .copy_from_slice(&model.key_plastic[key * nplastic..(key + 1) * nplastic]);
    }

    fn invalidate_plastic_hessian(&mut self, model: &MjModel) {
        let nflex = mjsize_to_usize(model.nflex);
        for f in 0..nflex {
            if model.flex_plasticadr[f] >= 0
                && let Some(valid) = self.flex_hessian_valid.get_mut(f)
            {
                *valid = false;
            }
        }
    }

    /// Gather a flat `Real` state vector according to `spec` (`mj_getState`).
    ///
    /// # Errors
    /// Returns [`StateError::InvalidSignature`] if `spec` contains unknown state bits.
    pub fn get_state(&self, model: &MjModel, spec: StateSpec) -> Result<Vec<Real>, StateError> {
        let total = state_size(model, spec)?;
        let mut out = vec![0.0 as Real; total];
        self.get_state_into(model, &mut out, spec)?;
        Ok(out)
    }

    /// Gather the state components selected by `spec` directly into `dst` without allocating
    /// (`mj_getState`).
    ///
    /// # Errors
    /// Returns [`StateError`] if `spec` is invalid or `dst.len()` differs from [`state_size`].
    pub fn get_state_into(
        &self,
        model: &MjModel,
        dst: &mut [Real],
        spec: StateSpec,
    ) -> Result<(), StateError> {
        let total = state_size(model, spec)?;
        if dst.len() != total {
            return Err(StateError::LengthMismatch {
                expected: total,
                actual: dst.len(),
            });
        }
        let mut adr = 0;
        for bit_idx in 0..StateSpec::COUNT {
            let elem = StateSpec::from_bits_retain(1_u32 << bit_idx);
            if !spec.contains(elem) {
                continue;
            }
            let len = state_elem_size(model, elem);
            let out = &mut dst[adr..adr + len];
            adr += len;
            match elem {
                StateSpec::TIME => out[0] = self.time,
                StateSpec::QPOS => out.copy_from_slice(&self.qpos),
                StateSpec::QVEL => out.copy_from_slice(&self.qvel),
                StateSpec::ACT => out.copy_from_slice(&self.act),
                StateSpec::HISTORY => out.copy_from_slice(&self.history),
                StateSpec::WARMSTART => out.copy_from_slice(&self.qacc_warmstart),
                StateSpec::CTRL => out.copy_from_slice(&self.ctrl),
                StateSpec::QFRC_APPLIED => out.copy_from_slice(&self.qfrc_applied),
                StateSpec::XFRC_APPLIED => out.copy_from_slice(&self.xfrc_applied),
                StateSpec::EQ_ACTIVE => {
                    for (slot, &active) in out.iter_mut().zip(self.eq_active.iter()) {
                        *slot = if active { 1.0 } else { 0.0 };
                    }
                }
                StateSpec::MOCAP_POS => out.copy_from_slice(&self.mocap_pos),
                StateSpec::MOCAP_QUAT => out.copy_from_slice(&self.mocap_quat),
                StateSpec::USERDATA => out.copy_from_slice(&self.userdata),
                StateSpec::PLUGIN => out.copy_from_slice(&self.plugin_state),
                StateSpec::PLASTIC => out.copy_from_slice(&self.plastic),
                _ => unreachable!("single state bit in 0..COUNT"),
            }
        }
        debug_assert_eq!(adr, total);
        Ok(())
    }

    /// Scatter a flat `Real` state slice into `self` according to `spec` (`mj_setState`).
    ///
    /// # Errors
    /// Returns [`StateError`] if `spec` is invalid or `state.len()` differs from [`state_size`].
    pub fn set_state(
        &mut self,
        model: &MjModel,
        state: &[Real],
        spec: StateSpec,
    ) -> Result<(), StateError> {
        let expected = state_size(model, spec)?;
        if state.len() != expected {
            return Err(StateError::LengthMismatch {
                expected,
                actual: state.len(),
            });
        }

        let mut adr = 0;
        for bit_idx in 0..StateSpec::COUNT {
            let elem = StateSpec::from_bits_retain(1_u32 << bit_idx);
            if !spec.contains(elem) {
                continue;
            }
            let len = state_elem_size(model, elem);
            let chunk = &state[adr..adr + len];
            adr += len;

            match elem {
                StateSpec::TIME => self.time = chunk[0],
                StateSpec::QPOS => self.qpos.copy_from_slice(chunk),
                StateSpec::QVEL => self.qvel.copy_from_slice(chunk),
                StateSpec::ACT => self.act.copy_from_slice(chunk),
                StateSpec::HISTORY => self.history.copy_from_slice(chunk),
                StateSpec::WARMSTART => self.qacc_warmstart.copy_from_slice(chunk),
                StateSpec::CTRL => self.ctrl.copy_from_slice(chunk),
                StateSpec::QFRC_APPLIED => self.qfrc_applied.copy_from_slice(chunk),
                StateSpec::XFRC_APPLIED => self.xfrc_applied.copy_from_slice(chunk),
                StateSpec::EQ_ACTIVE => {
                    for (dst, &val) in self.eq_active.iter_mut().zip(chunk.iter()) {
                        *dst = val != 0.0;
                    }
                }
                StateSpec::MOCAP_POS => self.mocap_pos.copy_from_slice(chunk),
                StateSpec::MOCAP_QUAT => self.mocap_quat.copy_from_slice(chunk),
                StateSpec::USERDATA => self.userdata.copy_from_slice(chunk),
                StateSpec::PLUGIN => self.plugin_state.copy_from_slice(chunk),
                StateSpec::PLASTIC => {
                    self.plastic.copy_from_slice(chunk);
                    self.invalidate_plastic_hessian(model);
                }
                _ => unreachable!("single state bit in 0..COUNT"),
            }
        }
        Ok(())
    }
}

#[inline]
fn state_elem_size(model: &MjModel, elem: StateSpec) -> usize {
    match elem {
        StateSpec::TIME => 1,
        StateSpec::QPOS => mjsize_to_usize(model.nq),
        StateSpec::QVEL | StateSpec::WARMSTART | StateSpec::QFRC_APPLIED => {
            mjsize_to_usize(model.nv)
        }
        StateSpec::ACT => mjsize_to_usize(model.na),
        StateSpec::HISTORY => mjsize_to_usize(model.nhistory),
        StateSpec::CTRL => mjsize_to_usize(model.nu),
        StateSpec::XFRC_APPLIED => 6 * mjsize_to_usize(model.nbody),
        StateSpec::EQ_ACTIVE => mjsize_to_usize(model.neq),
        StateSpec::MOCAP_POS => 3 * mjsize_to_usize(model.nmocap),
        StateSpec::MOCAP_QUAT => 4 * mjsize_to_usize(model.nmocap),
        StateSpec::USERDATA => mjsize_to_usize(model.nuserdata),
        StateSpec::PLUGIN => mjsize_to_usize(model.npluginstate),
        StateSpec::PLASTIC => mjsize_to_usize(model.nplastic),
        _ => 0,
    }
}

/// Validate `spec` and return the total scalar length of its packed state vector (`mj_stateSize`).
///
/// # Errors
/// Returns [`StateError::InvalidSignature`] if `spec` contains bits outside `0..StateSpec::COUNT`.
pub fn state_size(model: &MjModel, spec: StateSpec) -> Result<usize, StateError> {
    let max_mask = (1_u32 << StateSpec::COUNT) - 1;
    if (spec.bits() & !max_mask) != 0 {
        return Err(StateError::InvalidSignature { bits: spec.bits() });
    }
    let mut size = 0;
    for bit_idx in 0..StateSpec::COUNT {
        let elem = StateSpec::from_bits_retain(1_u32 << bit_idx);
        if spec.contains(elem) {
            size += state_elem_size(model, elem);
        }
    }
    Ok(size)
}

/// Extract a sub-state `dst_spec` from a packed state vector `src` encoded with `src_spec` (`mj_extractState`).
///
/// # Errors
/// Returns [`StateError`] if either signature is invalid, `dst_spec` is not a subset of `src_spec`,
/// or `src.len()` does not equal `state_size(model, src_spec)`.
pub fn extract_state(
    model: &MjModel,
    src: &[Real],
    src_spec: StateSpec,
    dst_spec: StateSpec,
) -> Result<Vec<Real>, StateError> {
    let expected_src = state_size(model, src_spec)?;
    let dst_len = state_size(model, dst_spec)?;
    if !src_spec.contains(dst_spec) {
        return Err(StateError::NotSubset {
            src_bits: src_spec.bits(),
            dst_bits: dst_spec.bits(),
        });
    }
    if src.len() != expected_src {
        return Err(StateError::LengthMismatch {
            expected: expected_src,
            actual: src.len(),
        });
    }

    let mut dst = Vec::with_capacity(dst_len);
    let mut adr = 0;
    for bit_idx in 0..StateSpec::COUNT {
        let elem = StateSpec::from_bits_retain(1_u32 << bit_idx);
        if src_spec.contains(elem) {
            let len = state_elem_size(model, elem);
            if dst_spec.contains(elem) {
                dst.extend_from_slice(&src[adr..adr + len]);
            }
            adr += len;
        }
    }
    Ok(dst)
}

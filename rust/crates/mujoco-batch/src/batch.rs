//! Core [`MjBatch`] multi-environment parallel simulator, rollout recorder, per-simulation model
//! expander, and `mj_setConst` dependency manager (`src/batch/batch.cc` port).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::cell::Cell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use mujoco_engine::core_util::check_discrete;
use mujoco_engine::forward::{check_pos, check_vel, forward, fwd_position, fwd_velocity};
use mujoco_engine::passive::{energy_pos, energy_vel};
use mujoco_engine::sensor::{sensor_pos, sensor_vel};
use mujoco_engine::setconst::{
    SCGROUP_FIXED, SCGROUP_INERT0, SCGROUP_KIN0, SCGROUP_SPRING, set_const_groups,
};
use mujoco_engine::step::{step, step2};
use mujoco_engine::support::{reset_data, reset_data_keyframe, try_make_data};
use mujoco_types::{
    EnableFlags, Integrator, MJ_NWARNING, MjData, MjModel, MjWarningStat, ModelCallbacks, Real,
    Stage, StateSpec, TimerType, state_size,
};

use crate::fields::{
    DataFieldMeta, FieldData, FieldSlice, FieldSliceMut, ModelFieldId, ModelFieldMeta,
    SetConstScalars, build_data_field_table, build_model_field_table, copy_data_field_out,
    copy_model_field_between, copy_model_field_in, copy_model_field_out, model_field_differs,
    same_data_layout, same_model_sizes, split_slice_ranges,
};

static NEXT_BATCH_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static ACTIVE_BATCH_ID: Cell<u64> = const { Cell::new(0) };
}

struct ActiveBatchGuard {
    prev: u64,
}

impl ActiveBatchGuard {
    fn enter(batch_id: u64) -> Self {
        let prev = ACTIVE_BATCH_ID.with(|cell| {
            let old = cell.get();
            cell.set(batch_id);
            old
        });
        Self { prev }
    }
}

impl Drop for ActiveBatchGuard {
    fn drop(&mut self) {
        ACTIVE_BATCH_ID.with(|cell| cell.set(self.prev));
    }
}

/// Configuration parameters for [`MjBatch`] (`mjBatchConfig`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchConfig {
    /// Worker thread count including the caller (`<= 0` selects one thread per logical CPU).
    pub nthread: i32,
    /// Keep one persistent [`MjData`] per simulation instead of one scratch [`MjData`] per thread.
    pub persistent: bool,
}

/// Errors returned by [`MjBatch`] construction and configuration/validation methods.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BatchError {
    /// Invalid numeric argument, stage, keyframe, buffer length, or simulation selection.
    InvalidArgument(String),
    /// Feature (such as `EnableFlags::SLEEP` or `EnableFlags::IPC`) requires `persistent: true`.
    RequiresPersistent(String),
    /// Unknown or disallowed field name (e.g., state field in `output`, asset field in `expand`).
    InvalidField(String),
    /// Conflicting mode (e.g., calling `expand`/`set_const` while caller models are active, or
    /// calling `set_models` while fields are expanded).
    ModeConflict(String),
    /// Re-entrant call into the same [`MjBatch`] from inside [`MjBatch::apply`].
    ReentrantCall(String),
    /// Underlying [`MjData`] allocation or [`StateSpec`] validation failure.
    AllocationFailed(String),
}

impl fmt::Display for BatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg)
            | Self::RequiresPersistent(msg)
            | Self::InvalidField(msg)
            | Self::ModeConflict(msg)
            | Self::ReentrantCall(msg)
            | Self::AllocationFailed(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for BatchError {}

/// Target specification for one recorded output stream in [`MjBatch::rollout`] (`mjBatchRecord`).
pub enum BatchRecord<'a> {
    /// Record an [`MjData`] output field into `buf` (`n_sel * nstep * field_size` elements).
    Field {
        /// Field name on [`MjData`] (same set as [`MjBatch::register_output`], plus state fields).
        name: &'a str,
        /// Caller-owned typed destination buffer (`n_sel * nstep * field_size`).
        buf: &'a mut FieldData,
    },
    /// Record a packed [`StateSpec`] vector into `buf` (`n_sel * nstep * state_size(m, spec)`).
    State {
        /// Bitmask of state components to record at each substep.
        spec: StateSpec,
        /// Caller-owned [`Real`] destination buffer.
        buf: &'a mut [Real],
    },
}

/// Per-simulation storage for one registered output or expanded model field (`Slot`).
struct OutputSlot {
    name: &'static str,
    meta: DataFieldMeta,
    buf: FieldData,
}

struct ExpandedSlot {
    meta: ModelFieldMeta,
    buf: FieldData,
    derived: bool,
    applied: Option<FieldData>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchOp {
    Step,
    Forward,
    Reset,
}

enum ResolvedRecord<'a> {
    Field {
        meta: DataFieldMeta,
        buf: &'a mut FieldData,
    },
    State {
        spec: StateSpec,
        row_len: usize,
        buf: &'a mut [Real],
    },
}

enum RecordChunk<'a> {
    Field {
        meta: DataFieldMeta,
        buf: FieldSliceMut<'a>,
    },
    State {
        spec: StateSpec,
        row_len: usize,
        buf: &'a mut [Real],
    },
}

type PartitionRanges = (Vec<(usize, usize)>, Vec<(usize, usize)>);

/// Pure-Rust MuJoCo 4.1+ batched multi-environment simulator (`mjBatch`).
///
/// Steps `nsim` independent simulations of a shared [`MjModel`] (or per-simulation expanded
/// fields / caller-supplied [`MjModel`]s with per-environment [`ModelCallbacks`]) in parallel
/// using 100% safe Rust (`#![forbid(unsafe_code)]`).
pub struct MjBatch {
    batch_id: u64,
    nsim: usize,
    nthread: usize,
    nstate: usize,
    persistent: bool,
    model: MjModel,
    data_fields: HashMap<&'static str, DataFieldMeta>,
    model_fields: HashMap<&'static str, ModelFieldMeta>,
    restorable: Vec<ModelFieldMeta>,
    setconst_out: Vec<ModelFieldMeta>,
    state: Vec<Real>,
    warning: Vec<MjWarningStat>,
    scalars: Vec<SetConstScalars>,
    status: Vec<i32>,
    errors: Vec<String>,
    outputs: Vec<OutputSlot>,
    expanded: Vec<ExpandedSlot>,
    expanded_set: HashSet<ModelFieldId>,
    data: Vec<MjData>,
    scratch: Vec<MjData>,
    current: Vec<bool>,
    loaded: Vec<Vec<Real>>,
    input_adr: usize,
    input_end: usize,
    models: Vec<MjModel>,
    ext_models: Vec<Arc<MjModel>>,
}

impl MjBatch {
    /// Allocate a batch of `nsim` simulations of a copy of `model` (`mjb_makeBatch`).
    ///
    /// # Errors
    /// Returns [`BatchError`] if `nsim == 0`, if sleep/IPC is enabled on a non-persistent batch,
    /// or if [`MjData`] allocation fails.
    pub fn new(model: &MjModel, nsim: usize, config: BatchConfig) -> Result<Self, BatchError> {
        if nsim == 0 {
            return Err(BatchError::InvalidArgument(
                "nsim must be positive".to_owned(),
            ));
        }
        let sleep_or_ipc = (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed();
        if !config.persistent && (model.opt.enableflags & sleep_or_ipc) != 0 {
            return Err(BatchError::RequiresPersistent(
                "sleep and IPC require a persistent batch: their bookkeeping is not part of the state"
                    .to_owned(),
            ));
        }

        let model_copy = model.clone();
        let nstate = state_size(&model_copy, StateSpec::INTEGRATION)
            .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;

        #[cfg(target_arch = "wasm32")]
        let nthread = 1_usize;
        #[cfg(not(target_arch = "wasm32"))]
        let nthread = {
            let raw_threads = if config.nthread <= 0 {
                std::thread::available_parallelism().map_or(1, NonZeroUsize::get)
            } else {
                config.nthread as usize
            };
            raw_threads.max(1).min(nsim)
        };

        let data_fields = build_data_field_table(&model_copy);
        let model_fields = build_model_field_table(&model_copy);
        let mut restorable = Vec::new();
        let mut setconst_out = Vec::new();
        for &meta in model_fields.values() {
            if !meta.is_asset {
                restorable.push(meta);
            }
            if meta.writes != 0 {
                setconst_out.push(meta);
            }
        }
        restorable.sort_by_key(|m| m.id);
        setconst_out.sort_by_key(|m| m.id);

        let ndata = if config.persistent { nsim } else { nthread };
        let mut data = Vec::with_capacity(ndata);
        for _ in 0..ndata {
            let mut d = try_make_data(&model_copy)
                .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
            reset_data(&model_copy, &mut d);
            data.push(d);
        }

        let nscratch = if config.persistent { nthread } else { 0 };
        let mut scratch = Vec::with_capacity(nscratch);
        for _ in 0..nscratch {
            let mut d = try_make_data(&model_copy)
                .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
            reset_data(&model_copy, &mut d);
            scratch.push(d);
        }

        let mut state = vec![0.0 as Real; nsim * nstate];
        if nstate > 0 {
            let mut init_row = vec![0.0 as Real; nstate];
            data[0]
                .get_state_into(&model_copy, &mut init_row, StateSpec::INTEGRATION)
                .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
            for i in 0..nsim {
                state[i * nstate..(i + 1) * nstate].copy_from_slice(&init_row);
            }
        }

        let before_ctrl = StateSpec::from_bits_retain(
            StateSpec::INTEGRATION.bits() & (StateSpec::CTRL.bits() - 1),
        );
        let input_adr = state_size(&model_copy, before_ctrl)
            .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
        let input_end = input_adr
            + state_size(
                &model_copy,
                StateSpec::CTRL | StateSpec::QFRC_APPLIED | StateSpec::XFRC_APPLIED,
            )
            .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;

        let scalars = vec![SetConstScalars::of(&model_copy); nsim];
        let current = if config.persistent {
            vec![false; nsim]
        } else {
            Vec::new()
        };
        let loaded = if config.persistent {
            vec![vec![0.0 as Real; nstate]; nthread]
        } else {
            Vec::new()
        };

        Ok(Self {
            batch_id: NEXT_BATCH_ID.fetch_add(1, Ordering::Relaxed),
            nsim,
            nthread,
            nstate,
            persistent: config.persistent,
            model: model_copy,
            data_fields,
            model_fields,
            restorable,
            setconst_out,
            state,
            warning: vec![MjWarningStat::default(); nsim * MJ_NWARNING],
            scalars,
            status: vec![0; nsim],
            errors: vec![String::new(); nsim],
            outputs: Vec::new(),
            expanded: Vec::new(),
            expanded_set: HashSet::new(),
            data,
            scratch,
            current,
            loaded,
            input_adr,
            input_end,
            models: Vec::new(),
            ext_models: Vec::new(),
        })
    }

    /// Convenience constructor for per-environment [`ModelCallbacks`] (`PerEnvStack` pattern).
    ///
    /// Clones `base_model` once per callback set, attaches each environment's [`ModelCallbacks`],
    /// and binds them as caller models via [`Self::set_models`].
    ///
    /// # Errors
    /// Returns [`BatchError`] if `per_env_callbacks` is empty or batch creation fails.
    pub fn new_per_env(
        base_model: &MjModel,
        per_env_callbacks: Vec<ModelCallbacks>,
        config: BatchConfig,
    ) -> Result<Self, BatchError> {
        let nsim = per_env_callbacks.len();
        let mut batch = Self::new(base_model, nsim, config)?;
        let models: Vec<Arc<MjModel>> = per_env_callbacks
            .into_iter()
            .map(|cb| {
                let mut m = base_model.clone();
                m.callbacks = cb;
                Arc::new(m)
            })
            .collect();
        batch.set_models(Some(models))?;
        Ok(batch)
    }

    // ------------------------------ Inspectors ------------------------------

    /// Number of simulations in the batch (`mjb_nsim`).
    #[must_use]
    pub const fn nsim(&self) -> usize {
        self.nsim
    }

    /// Number of threads used by the batch including the caller (`mjb_nthread`).
    #[must_use]
    pub const fn nthread(&self) -> usize {
        self.nthread
    }

    /// Whether each simulation owns a persistent [`MjData`] (`mjb_persistent`).
    #[must_use]
    pub const fn persistent(&self) -> bool {
        self.persistent
    }

    /// The batch's template [`MjModel`] (`mjb_model`).
    #[must_use]
    pub const fn model(&self) -> &MjModel {
        &self.model
    }

    /// Scalar length of one integration state row (`mjb_nstate`).
    #[must_use]
    pub const fn nstate(&self) -> usize {
        self.nstate
    }

    /// Flat `(nsim, nstate)` integration state buffer (`mjb_state`).
    #[must_use]
    pub fn state(&self) -> &[Real] {
        &self.state
    }

    /// Mutable flat `(nsim, nstate)` integration state buffer (`mjb_state`).
    #[must_use]
    pub fn state_mut(&mut self) -> &mut [Real] {
        &mut self.state
    }

    /// Integration state slice for simulation `sim`.
    ///
    /// # Errors
    /// Returns [`BatchError::InvalidArgument`] if `sim >= nsim`.
    pub fn sim_state(&self, sim: usize) -> Result<&[Real], BatchError> {
        if sim >= self.nsim {
            return Err(BatchError::InvalidArgument(format!(
                "sim {sim} out of range [0, {})",
                self.nsim
            )));
        }
        Ok(&self.state[sim * self.nstate..(sim + 1) * self.nstate])
    }

    /// Mutable integration state slice for simulation `sim`.
    ///
    /// # Errors
    /// Returns [`BatchError::InvalidArgument`] if `sim >= nsim`.
    pub fn sim_state_mut(&mut self, sim: usize) -> Result<&mut [Real], BatchError> {
        if sim >= self.nsim {
            return Err(BatchError::InvalidArgument(format!(
                "sim {sim} out of range [0, {})",
                self.nsim
            )));
        }
        Ok(&mut self.state[sim * self.nstate..(sim + 1) * self.nstate])
    }

    /// Return `(offset, size)` within a state row for a single [`StateSpec`] component
    /// (`mjb_stateComponent`).
    ///
    /// # Errors
    /// Returns [`BatchError::InvalidArgument`] if `component` is not a single bit in
    /// [`StateSpec::INTEGRATION`].
    pub fn state_component_range(
        &self,
        component: StateSpec,
    ) -> Result<(usize, usize), BatchError> {
        let bits = component.bits();
        if bits == 0 || (bits & (bits - 1)) != 0 || (bits & !StateSpec::INTEGRATION.bits()) != 0 {
            return Err(BatchError::InvalidArgument(
                "component must be one StateSpec bit inside StateSpec::INTEGRATION".to_owned(),
            ));
        }
        let size = state_size(&self.model, component)
            .map_err(|e| BatchError::InvalidArgument(e.to_string()))?;
        let before = StateSpec::from_bits_retain(StateSpec::INTEGRATION.bits() & (bits - 1));
        let offset = state_size(&self.model, before)
            .map_err(|e| BatchError::InvalidArgument(e.to_string()))?;
        Ok((offset, size))
    }

    /// Flat `(nsim, MJ_NWARNING)` warning counter buffer (`mjb_warning`).
    #[must_use]
    pub fn warning(&self) -> &[MjWarningStat] {
        &self.warning
    }

    /// Mutable flat `(nsim, MJ_NWARNING)` warning counter buffer (`mjb_warning`).
    #[must_use]
    pub fn warning_mut(&mut self) -> &mut [MjWarningStat] {
        &mut self.warning
    }

    /// Warning slice for simulation `sim`.
    ///
    /// # Errors
    /// Returns [`BatchError::InvalidArgument`] if `sim >= nsim`.
    pub fn sim_warning(&self, sim: usize) -> Result<&[MjWarningStat], BatchError> {
        if sim >= self.nsim {
            return Err(BatchError::InvalidArgument(format!(
                "sim {sim} out of range [0, {})",
                self.nsim
            )));
        }
        Ok(&self.warning[sim * MJ_NWARNING..(sim + 1) * MJ_NWARNING])
    }

    /// Per-simulation status from the last call (`0` = ok, `1` = failed; `mjb_status`).
    #[must_use]
    pub fn status(&self) -> &[i32] {
        &self.status
    }

    /// Error message from simulation `sim`'s last call, or `""` if none or out of range (`mjb_error`).
    #[must_use]
    pub fn error(&self, sim: usize) -> &str {
        self.errors.get(sim).map_or("", String::as_str)
    }

    // ------------------------------ Outputs & Model Expansion ------------------------------

    /// Register an [`MjData`] non-state field to be copied out after every `step` / `forward` /
    /// `reset` / `rollout` call (`mjb_output`).
    ///
    /// Returns `(row_len, elem_size)` on success. Calling again for an already-registered field is
    /// idempotent.
    ///
    /// # Errors
    /// Returns [`BatchError::InvalidField`] if `name` is unknown or belongs to
    /// [`StateSpec::INTEGRATION`], or [`BatchError::ReentrantCall`] if invoked inside `apply`.
    pub fn register_output(&mut self, name: &str) -> Result<(usize, usize), BatchError> {
        self.check_not_reentrant("register_output")?;
        let Some((&static_name, &meta)) = self.data_fields.get_key_value(name) else {
            return Err(BatchError::InvalidField(format!(
                "unknown MjData output field '{name}'"
            )));
        };
        if meta.in_state {
            return Err(BatchError::InvalidField(format!(
                "state component '{name}' cannot be registered as an output; use state()"
            )));
        }
        let elem_size = meta.kind.elem_size();
        if self.outputs.iter().any(|s| s.meta.id == meta.id) {
            return Ok((meta.size, elem_size));
        }
        let mut buf = FieldData::zeros(meta.kind, meta.size * self.nsim);
        if self.persistent {
            let mut slice = buf.as_slice_mut();
            for i in 0..self.nsim {
                copy_data_field_out(&self.data[i], meta, &mut slice, i);
            }
        }
        self.outputs.push(OutputSlot {
            name: static_name,
            meta,
            buf,
        });
        Ok((meta.size, elem_size))
    }

    /// Borrow a registered output buffer (`nsim * row_len` elements).
    #[must_use]
    pub fn output(&self, name: &str) -> Option<&FieldData> {
        self.outputs.iter().find(|s| s.name == name).map(|s| &s.buf)
    }

    /// Mutably borrow a registered output buffer (`nsim * row_len` elements).
    #[must_use]
    pub fn output_mut(&mut self, name: &str) -> Option<&mut FieldData> {
        self.outputs
            .iter_mut()
            .find(|s| s.name == name)
            .map(|s| &mut s.buf)
    }

    /// Give an [`MjModel`] (or `"opt.<field>"`) field per-simulation storage seeded from the
    /// batch's template model (`mjb_expand`).
    ///
    /// Returns `(row_len, elem_size)` on success. Calling on a field previously expanded as a
    /// derived `set_const` output marks it as an explicit input of future `set_const` calls.
    ///
    /// # Errors
    /// Returns [`BatchError::ModeConflict`] if caller models are active, [`BatchError::InvalidField`]
    /// if `name` is unknown or an immutable asset array, or [`BatchError::ReentrantCall`] inside `apply`.
    pub fn expand(&mut self, name: &str) -> Result<(usize, usize), BatchError> {
        self.check_not_reentrant("expand")?;
        if !self.ext_models.is_empty() {
            return Err(BatchError::ModeConflict(
                "expand: the batch runs on caller models".to_owned(),
            ));
        }
        let Some(&meta) = self.model_fields.get(name) else {
            return Err(BatchError::InvalidField(format!(
                "unknown MjModel field '{name}'"
            )));
        };
        if meta.is_asset {
            return Err(BatchError::InvalidField(format!(
                "asset field '{name}' cannot be expanded per simulation"
            )));
        }
        let elem_size = meta.kind.elem_size();
        if let Some(slot) = self.expanded.iter_mut().find(|s| s.meta.id == meta.id) {
            slot.derived = false;
            return Ok((meta.size, elem_size));
        }
        self.expand_meta(meta, false);
        Ok((meta.size, elem_size))
    }

    /// Borrow per-simulation values of an expanded [`MjModel`] field without expanding it
    /// (`mjb_expanded`).
    #[must_use]
    pub fn expanded(&self, name: &str) -> Option<&FieldData> {
        self.expanded
            .iter()
            .find(|s| s.meta.name == name)
            .map(|s| &s.buf)
    }

    /// Mutably borrow per-simulation values of an expanded [`MjModel`] field.
    #[must_use]
    pub fn expanded_mut(&mut self, name: &str) -> Option<&mut FieldData> {
        self.expanded
            .iter_mut()
            .find(|s| s.meta.name == name)
            .map(|s| &mut s.buf)
    }

    fn expand_meta(&mut self, meta: ModelFieldMeta, derived: bool) {
        let mut buf = FieldData::zeros(meta.kind, meta.size * self.nsim);
        {
            let mut slice = buf.as_slice_mut();
            for i in 0..self.nsim {
                copy_model_field_out(&self.model, meta, &mut slice, i);
            }
        }
        let applied = if self.persistent {
            Some(buf.clone())
        } else {
            None
        };
        self.expanded.push(ExpandedSlot {
            meta,
            buf,
            derived,
            applied,
        });
        self.expanded_set.insert(meta.id);
        if self.models.is_empty() {
            self.models = (0..self.nthread).map(|_| self.model.clone()).collect();
        }
    }

    /// Bind caller-owned per-simulation [`MjModel`]s (`Some(models)` with `models.len() == nsim`),
    /// or revert to the batch's own model (`None`) (`mjb_setModels`).
    ///
    /// # Errors
    /// Returns [`BatchError`] if `models.len() != nsim`, any model has an incompatible [`MjData`]
    /// layout, any model enables sleep/IPC on a non-persistent batch, or any field is already
    /// expanded.
    pub fn set_models(&mut self, models: Option<Vec<Arc<MjModel>>>) -> Result<(), BatchError> {
        self.check_not_reentrant("set_models")?;
        if let Some(list) = models {
            if !self.expanded.is_empty() {
                return Err(BatchError::ModeConflict(
                    "set_models: the batch has per-simulation expanded model fields".to_owned(),
                ));
            }
            if list.len() != self.nsim {
                return Err(BatchError::InvalidArgument(format!(
                    "set_models: expected {} models, got {}",
                    self.nsim,
                    list.len()
                )));
            }
            let sleep_or_ipc = (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed();
            for (i, m) in list.iter().enumerate() {
                if i > 0 && Arc::ptr_eq(m, &list[i - 1]) {
                    continue;
                }
                if !same_data_layout(m, &self.model) {
                    return Err(BatchError::InvalidArgument(format!(
                        "set_models: model {i} does not give MjData the batch model's layout"
                    )));
                }
                if !self.persistent && (m.opt.enableflags & sleep_or_ipc) != 0 {
                    return Err(BatchError::RequiresPersistent(format!(
                        "set_models: model {i} enables sleep or IPC, which require a persistent batch"
                    )));
                }
            }
            self.ext_models = list;
        } else {
            self.ext_models.clear();
        }
        self.current.fill(false);
        Ok(())
    }

    // ------------------------------ Simulation Operations ------------------------------

    /// Advance selected simulations (or all if `ids` is `None`) by `nstep` calls to `mj_step`,
    /// then compute stages up to `stage` (`mjb_step`).
    ///
    /// Returns the number of failed simulations in the selection.
    ///
    /// # Errors
    /// Returns [`BatchError`] if `nstep == 0`, `ids` is invalid, or called re-entrantly.
    pub fn step(
        &mut self,
        ids: Option<&[usize]>,
        nstep: usize,
        stage: Stage,
    ) -> Result<usize, BatchError> {
        if nstep == 0 {
            return Err(BatchError::InvalidArgument(
                "step: nstep must be positive".to_owned(),
            ));
        }
        self.check_ids("step", ids)?;
        Ok(self.run_op(BatchOp::Step, ids, nstep, stage, None, 0))
    }

    /// Compute forward stages up to `stage` on selected simulations (`mjb_forward`).
    ///
    /// Returns the number of failed simulations in the selection.
    ///
    /// # Errors
    /// Returns [`BatchError`] if `ids` is invalid or called re-entrantly.
    pub fn forward(&mut self, ids: Option<&[usize]>, stage: Stage) -> Result<usize, BatchError> {
        self.check_ids("forward", ids)?;
        Ok(self.run_op(BatchOp::Forward, ids, 0, stage, None, 0))
    }

    /// Reset selected simulations to defaults (`None`) or per-selection keyframes (`Some(keys)`),
    /// then compute stages up to `stage` (`mjb_reset`).
    ///
    /// Returns the number of failed simulations in the selection.
    ///
    /// # Errors
    /// Returns [`BatchError`] if `ids` is invalid, `keys` length mismatches selection length, or
    /// any keyframe index is out of range for its simulation's model.
    pub fn reset(
        &mut self,
        ids: Option<&[usize]>,
        keys: Option<&[Option<usize>]>,
        stage: Stage,
    ) -> Result<usize, BatchError> {
        self.check_ids("reset", ids)?;
        let n = ids.map_or(self.nsim, <[usize]>::len);
        if let Some(kslice) = keys {
            if kslice.len() != n {
                return Err(BatchError::InvalidArgument(format!(
                    "reset: keys length {} != selection length {n}",
                    kslice.len()
                )));
            }
            for (j, &key) in kslice.iter().enumerate() {
                if let Some(k) = key {
                    let sim = ids.map_or(j, |s| s[j]);
                    let nkey = usize::try_from(self.sim_model_ref(sim).nkey).unwrap_or(0);
                    if k >= nkey {
                        return Err(BatchError::InvalidArgument(format!(
                            "reset: keyframe {k} out of range [0, {nkey}) for simulation {sim}"
                        )));
                    }
                }
            }
        }
        Ok(self.run_op(BatchOp::Reset, ids, 0, stage, keys, 0))
    }

    /// Recompute derived model constants (`mj_setConst`) for selected simulations (`mjb_setConst`).
    ///
    /// Automatically computes the minimal `SCGROUP_*` mask from explicitly expanded input fields,
    /// expands any additional `MJSETCONST_ARRAYS` output fields whose values change, and iterates
    /// until fixed-point.
    ///
    /// # Errors
    /// Returns [`BatchError`] if caller models are active, `ids` is invalid, or called re-entrantly.
    pub fn set_const(&mut self, ids: Option<&[usize]>) -> Result<usize, BatchError> {
        self.check_ids("set_const", ids)?;
        if !self.ext_models.is_empty() {
            return Err(BatchError::ModeConflict(
                "set_const: the batch runs on caller models".to_owned(),
            ));
        }

        let groups = self.set_const_groups_mask();
        let n = ids.map_or(self.nsim, <[usize]>::len);
        if groups == 0 {
            for j in 0..n {
                let i = ids.map_or(j, |s| s[j]);
                self.status[i] = 0;
                self.errors[i].clear();
                for slot in &mut self.expanded {
                    if slot.meta.writes != 0 && !Self::is_setconst_input(slot) {
                        let mut dst = slot.buf.as_slice_mut();
                        copy_model_field_out(&self.model, slot.meta, &mut dst, i);
                    }
                }
            }
            return Ok(0);
        }

        loop {
            let (nfail, newly_changed) = self.run_set_const_round(ids, groups);
            if newly_changed.is_empty() {
                return Ok(nfail);
            }
            for field_id in newly_changed {
                if let Some(&meta) = self.setconst_out.iter().find(|m| m.id == field_id)
                    && !self.expanded_set.contains(&meta.id)
                {
                    self.expand_meta(meta, true);
                }
            }
        }
    }

    /// Advance selected simulations for `nstep` substeps with optional per-substep controls and
    /// per-substep recorded outputs (`mjb_rollout`).
    ///
    /// Stops advancing a simulation on substeps following any newly raised MuJoCo warning and
    /// repeats the previous substep's recorded entries (`RolloutStopsAtWarning`).
    ///
    /// # Errors
    /// Returns [`BatchError`] if `nstep == 0`, `ids` is invalid, `control_spec` is not a subset of
    /// [`StateSpec::USER`], control/record buffer lengths mismatch, or a record names an unknown
    /// field.
    ///
    /// # Panics
    /// Per-simulation panics are caught and isolated into [`Self::status`] and [`Self::error`];
    /// this method panics only if an internal worker thread fails to join.
    pub fn rollout(
        &mut self,
        ids: Option<&[usize]>,
        nstep: usize,
        control: Option<(&[Real], StateSpec)>,
        records: &mut [BatchRecord<'_>],
    ) -> Result<usize, BatchError> {
        if nstep == 0 {
            return Err(BatchError::InvalidArgument(
                "rollout: nstep must be positive".to_owned(),
            ));
        }
        self.check_ids("rollout", ids)?;
        let n = ids.map_or(self.nsim, <[usize]>::len);

        let (ctrl_slice, ctrl_spec, ncontrol) = if let Some((buf, spec)) = control {
            if (spec.bits() & !StateSpec::USER.bits()) != 0 {
                return Err(BatchError::InvalidArgument(
                    "rollout: control_spec must be a subset of StateSpec::USER".to_owned(),
                ));
            }
            let nc = state_size(&self.model, spec)
                .map_err(|e| BatchError::InvalidArgument(e.to_string()))?;
            let expected = n * nstep * nc;
            if buf.len() != expected {
                return Err(BatchError::InvalidArgument(format!(
                    "rollout: control buffer length {} != expected {expected}",
                    buf.len()
                )));
            }
            (Some(buf), spec, nc)
        } else {
            (None, StateSpec::from_bits_retain(0), 0)
        };

        // Resolve and validate all records before running.
        let mut resolved = Vec::with_capacity(records.len());
        for (idx, rec) in records.iter_mut().enumerate() {
            match rec {
                BatchRecord::Field { name, buf } => {
                    let Some(&meta) = self.data_fields.get(*name) else {
                        return Err(BatchError::InvalidField(format!(
                            "rollout: unknown MjData field '{name}' in record {idx}"
                        )));
                    };
                    if buf.kind() != meta.kind {
                        return Err(BatchError::InvalidArgument(format!(
                            "rollout: record {idx} ('{name}') expects {:?} buffer, got {:?}",
                            meta.kind,
                            buf.kind()
                        )));
                    }
                    let expected = n * nstep * meta.size;
                    if buf.len() != expected {
                        return Err(BatchError::InvalidArgument(format!(
                            "rollout: record {idx} ('{name}') length {} != expected {expected}",
                            buf.len()
                        )));
                    }
                    resolved.push(ResolvedRecord::Field { meta, buf });
                }
                BatchRecord::State { spec, buf } => {
                    let sz = state_size(&self.model, *spec).map_err(|e| {
                        BatchError::InvalidArgument(format!("rollout: record {idx}: {e}"))
                    })?;
                    let expected = n * nstep * sz;
                    if buf.len() != expected {
                        return Err(BatchError::InvalidArgument(format!(
                            "rollout: record {idx} state buffer length {} != expected {expected}",
                            buf.len()
                        )));
                    }
                    resolved.push(ResolvedRecord::State {
                        spec: *spec,
                        row_len: sz,
                        buf,
                    });
                }
            }
        }

        if n == 0 {
            return Ok(0);
        }

        let (sim_ranges, pos_ranges) = partition_ids(ids, self.nsim, self.nthread);
        let p = sim_ranges.len();

        // Split record buffers into `p` disjoint per-chunk mutable slices.
        let mut per_chunk_records: Vec<Vec<RecordChunk<'_>>> =
            (0..p).map(|_| Vec::with_capacity(resolved.len())).collect();
        for rec in resolved {
            match rec {
                ResolvedRecord::Field { meta, buf } => {
                    let parts = buf.split_ranges_mut(nstep * meta.size, &pos_ranges);
                    for (t, part) in parts.into_iter().enumerate() {
                        per_chunk_records[t].push(RecordChunk::Field { meta, buf: part });
                    }
                }
                ResolvedRecord::State { spec, row_len, buf } => {
                    let parts = split_slice_ranges(buf, nstep * row_len, &pos_ranges);
                    for (t, part) in parts.into_iter().enumerate() {
                        per_chunk_records[t].push(RecordChunk::State {
                            spec,
                            row_len,
                            buf: part,
                        });
                    }
                }
            }
        }

        let template = &self.model;
        let ext_models = &self.ext_models;
        let persistent = self.persistent;
        let nstate = self.nstate;
        let batch_id = self.batch_id;

        let expanded_ro: Vec<(ModelFieldMeta, FieldSlice<'_>)> = self
            .expanded
            .iter()
            .map(|s| (s.meta, s.buf.as_slice()))
            .collect();

        let state_chunks = split_slice_ranges(&mut self.state, nstate, &sim_ranges);
        let warning_chunks = split_slice_ranges(&mut self.warning, MJ_NWARNING, &sim_ranges);
        let status_chunks = split_slice_ranges(&mut self.status, 1, &sim_ranges);
        let error_chunks = split_slice_ranges(&mut self.errors, 1, &sim_ranges);
        let current_chunks: Vec<&mut [bool]> = if persistent {
            split_slice_ranges(&mut self.current, 1, &sim_ranges)
        } else {
            (0..p).map(|_| &mut [][..]).collect()
        };

        let mut output_chunks: Vec<Vec<(DataFieldMeta, FieldSliceMut<'_>)>> = (0..p)
            .map(|_| Vec::with_capacity(self.outputs.len()))
            .collect();
        for out in &mut self.outputs {
            let parts = out.buf.split_ranges_mut(out.meta.size, &sim_ranges);
            for (t, part) in parts.into_iter().enumerate() {
                output_chunks[t].push((out.meta, part));
            }
        }

        let mut data_chunks: Vec<&mut [MjData]> = if persistent {
            split_slice_ranges(&mut self.data, 1, &sim_ranges)
        } else {
            self.data[..p].chunks_mut(1).collect()
        };
        let mut model_chunks: Vec<Option<&mut MjModel>> = if self.models.is_empty() {
            (0..p).map(|_| None).collect()
        } else {
            self.models[..p].iter_mut().map(Some).collect()
        };

        let scalars = &self.scalars;
        let sleep_or_ipc = (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed();

        let run_chunk = |sim_range: (usize, usize),
                         pos_range: (usize, usize),
                         mut own_model: Option<&mut MjModel>,
                         d_slice: &mut [MjData],
                         state_slice: &mut [Real],
                         warn_slice: &mut [MjWarningStat],
                         status_slice: &mut [i32],
                         err_slice: &mut [String],
                         cur_slice: &mut [bool],
                         out_slices: &mut [(DataFieldMeta, FieldSliceMut<'_>)],
                         rec_slices: &mut [RecordChunk<'_>]| {
            let _guard = ActiveBatchGuard::enter(batch_id);
            let sim_lo = sim_range.0;
            let (pos_lo, pos_hi) = pos_range;

            for j in pos_lo..pos_hi {
                let i = ids.map_or(j, |s| s[j]);
                let local_i = i - sim_lo;
                let local_j = j - pos_lo;
                status_slice[local_i] = 0;

                let d = if persistent {
                    &mut d_slice[local_i]
                } else {
                    &mut d_slice[0]
                };

                let res = catch_unwind(AssertUnwindSafe(|| {
                    let m: &MjModel = if !ext_models.is_empty() {
                        &ext_models[i]
                    } else if let Some(ref mut own) = own_model {
                        for &(meta, src) in &expanded_ro {
                            copy_model_field_in(own, meta, src, i);
                        }
                        scalars[i].apply(own);
                        own
                    } else {
                        template
                    };

                    assert_runtime_persistent(persistent, m, sleep_or_ipc);

                    let row = &mut state_slice[local_i * nstate..(local_i + 1) * nstate];
                    d.set_state(m, row, StateSpec::INTEGRATION)
                        .expect("valid integration state");
                    d.warning.copy_from_slice(
                        &warn_slice[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING],
                    );

                    let init_warnings = warning_count(d);
                    let mut stopped = false;
                    for k in 0..nstep {
                        if !stopped {
                            if let Some(cbuf) = ctrl_slice {
                                let crow = j * nstep + k;
                                let csub = &cbuf[crow * ncontrol..(crow + 1) * ncontrol];
                                d.set_state(m, csub, ctrl_spec)
                                    .expect("valid rollout control slice");
                            }
                            step(m, d);
                        }
                        let rec_row = local_j * nstep + k;
                        for rc in rec_slices.iter_mut() {
                            match rc {
                                RecordChunk::Field { meta, buf } => {
                                    if stopped {
                                        buf.copy_row_from_prev(rec_row, rec_row - 1, meta.size);
                                    } else {
                                        copy_data_field_out(d, *meta, buf, rec_row);
                                    }
                                }
                                RecordChunk::State { spec, row_len, buf } => {
                                    let rlen = *row_len;
                                    if rlen > 0 {
                                        if stopped {
                                            let prev_lo = (rec_row - 1) * rlen;
                                            let prev_hi = prev_lo + rlen;
                                            buf.copy_within(prev_lo..prev_hi, rec_row * rlen);
                                        } else {
                                            d.get_state_into(
                                                m,
                                                &mut buf[rec_row * rlen..(rec_row + 1) * rlen],
                                                *spec,
                                            )
                                            .expect("valid rollout state spec");
                                        }
                                    }
                                }
                            }
                        }
                        stopped = stopped || warning_count(d) > init_warnings;
                    }

                    d.get_state_into(m, row, StateSpec::INTEGRATION)
                        .expect("valid integration state");
                    warn_slice[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING]
                        .copy_from_slice(&d.warning);
                    for (meta, obuf) in out_slices.iter_mut() {
                        copy_data_field_out(d, *meta, obuf, local_i);
                    }
                    if persistent {
                        cur_slice[local_i] = false;
                    }
                }));

                match res {
                    Ok(()) => err_slice[local_i].clear(),
                    Err(payload) => {
                        let reset_m: &MjModel = if !ext_models.is_empty() {
                            &ext_models[i]
                        } else if let Some(ref own) = own_model {
                            own
                        } else {
                            template
                        };
                        reset_data(reset_m, d);
                        if persistent {
                            cur_slice[local_i] = false;
                        }
                        status_slice[local_i] = 1;
                        err_slice[local_i] = panic_to_string(&*payload);
                    }
                }
            }
        };

        if cfg!(target_arch = "wasm32") || p == 1 {
            run_chunk(
                sim_ranges[0],
                pos_ranges[0],
                model_chunks.remove(0),
                data_chunks.remove(0),
                state_chunks.into_iter().next().expect("chunk 0"),
                warning_chunks.into_iter().next().expect("chunk 0"),
                status_chunks.into_iter().next().expect("chunk 0"),
                error_chunks.into_iter().next().expect("chunk 0"),
                current_chunks.into_iter().next().expect("chunk 0"),
                &mut output_chunks.remove(0),
                &mut per_chunk_records.remove(0),
            );
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let items: Vec<_> = sim_ranges
                    .into_iter()
                    .zip(pos_ranges)
                    .zip(model_chunks)
                    .zip(data_chunks)
                    .zip(state_chunks)
                    .zip(warning_chunks)
                    .zip(status_chunks)
                    .zip(error_chunks)
                    .zip(current_chunks)
                    .zip(output_chunks)
                    .zip(per_chunk_records)
                    .collect();
                std::thread::scope(|scope| {
                    let mut iter = items.into_iter();
                    let first = iter.next().expect("p >= 2");
                    let mut handles = Vec::with_capacity(p - 1);
                    for ((((((((((sr, pr), om), ds), ss), ws), st), es), cs), mut os), mut rs) in
                        iter
                    {
                        handles.push(scope.spawn(move || {
                            run_chunk(sr, pr, om, ds, ss, ws, st, es, cs, &mut os, &mut rs);
                        }));
                    }
                    let ((((((((((sr, pr), om), ds), ss), ws), st), es), cs), mut os), mut rs) =
                        first;
                    run_chunk(sr, pr, om, ds, ss, ws, st, es, cs, &mut os, &mut rs);
                    for h in handles {
                        h.join().expect("batch worker thread");
                    }
                });
            }
        }

        Ok(self.count_failures(ids))
    }

    /// Run `func(&MjModel, &mut MjData, sim_index)` in parallel on selected simulations
    /// (`mjb_apply`).
    ///
    /// Saves integration state and warnings back to the batch if `save` is `true`, and never
    /// overwrites registered outputs (`ApplyLeavesOutputsAlone`).
    ///
    /// # Errors
    /// Returns [`BatchError`] if `ids` is invalid or called re-entrantly on the same batch.
    ///
    /// # Panics
    /// Per-simulation panics raised by `func` are caught and isolated into [`Self::status`] and
    /// [`Self::error`]; this method panics only if an internal worker thread fails to join.
    pub fn apply<F>(
        &mut self,
        ids: Option<&[usize]>,
        save: bool,
        func: F,
    ) -> Result<usize, BatchError>
    where
        F: Fn(&MjModel, &mut MjData, usize) + Send + Sync,
    {
        self.check_ids("apply", ids)?;
        let n = ids.map_or(self.nsim, <[usize]>::len);
        if n == 0 {
            return Ok(0);
        }

        let (sim_ranges, pos_ranges) = partition_ids(ids, self.nsim, self.nthread);
        let p = sim_ranges.len();

        let template = &self.model;
        let ext_models = &self.ext_models;
        let persistent = self.persistent;
        let nstate = self.nstate;
        let batch_id = self.batch_id;
        let scalars = &self.scalars;
        let sleep_or_ipc = (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed();

        let expanded_ro: Vec<(ModelFieldMeta, FieldSlice<'_>)> = self
            .expanded
            .iter()
            .map(|s| (s.meta, s.buf.as_slice()))
            .collect();

        let state_chunks = split_slice_ranges(&mut self.state, nstate, &sim_ranges);
        let warning_chunks = split_slice_ranges(&mut self.warning, MJ_NWARNING, &sim_ranges);
        let status_chunks = split_slice_ranges(&mut self.status, 1, &sim_ranges);
        let error_chunks = split_slice_ranges(&mut self.errors, 1, &sim_ranges);
        let current_chunks: Vec<&mut [bool]> = if persistent {
            split_slice_ranges(&mut self.current, 1, &sim_ranges)
        } else {
            (0..p).map(|_| &mut [][..]).collect()
        };

        let mut data_chunks: Vec<&mut [MjData]> = if persistent {
            split_slice_ranges(&mut self.data, 1, &sim_ranges)
        } else {
            self.data[..p].chunks_mut(1).collect()
        };
        let mut model_chunks: Vec<Option<&mut MjModel>> = if self.models.is_empty() {
            (0..p).map(|_| None).collect()
        } else {
            self.models[..p].iter_mut().map(Some).collect()
        };

        let run_chunk = |sim_range: (usize, usize),
                         pos_range: (usize, usize),
                         mut own_model: Option<&mut MjModel>,
                         d_slice: &mut [MjData],
                         state_slice: &mut [Real],
                         warn_slice: &mut [MjWarningStat],
                         status_slice: &mut [i32],
                         err_slice: &mut [String],
                         cur_slice: &mut [bool]| {
            let _guard = ActiveBatchGuard::enter(batch_id);
            let sim_lo = sim_range.0;
            let (pos_lo, pos_hi) = pos_range;

            for j in pos_lo..pos_hi {
                let i = ids.map_or(j, |s| s[j]);
                let local_i = i - sim_lo;
                status_slice[local_i] = 0;

                let d = if persistent {
                    &mut d_slice[local_i]
                } else {
                    &mut d_slice[0]
                };

                let res = catch_unwind(AssertUnwindSafe(|| {
                    let m: &MjModel = if !ext_models.is_empty() {
                        &ext_models[i]
                    } else if let Some(ref mut own) = own_model {
                        for &(meta, src) in &expanded_ro {
                            copy_model_field_in(own, meta, src, i);
                        }
                        scalars[i].apply(own);
                        own
                    } else {
                        template
                    };

                    assert_runtime_persistent(persistent, m, sleep_or_ipc);

                    let row = &mut state_slice[local_i * nstate..(local_i + 1) * nstate];
                    d.set_state(m, row, StateSpec::INTEGRATION)
                        .expect("valid integration state");
                    d.warning.copy_from_slice(
                        &warn_slice[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING],
                    );

                    func(m, d, i);

                    if save {
                        d.get_state_into(m, row, StateSpec::INTEGRATION)
                            .expect("valid integration state");
                        warn_slice[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING]
                            .copy_from_slice(&d.warning);
                    }
                    if persistent {
                        cur_slice[local_i] = false;
                    }
                }));

                match res {
                    Ok(()) => err_slice[local_i].clear(),
                    Err(payload) => {
                        let reset_m: &MjModel = if !ext_models.is_empty() {
                            &ext_models[i]
                        } else if let Some(ref own) = own_model {
                            own
                        } else {
                            template
                        };
                        reset_data(reset_m, d);
                        if persistent {
                            cur_slice[local_i] = false;
                        }
                        status_slice[local_i] = 1;
                        err_slice[local_i] = panic_to_string(&*payload);
                    }
                }
            }
        };

        if cfg!(target_arch = "wasm32") || p == 1 {
            run_chunk(
                sim_ranges[0],
                pos_ranges[0],
                model_chunks.remove(0),
                data_chunks.remove(0),
                state_chunks.into_iter().next().expect("chunk 0"),
                warning_chunks.into_iter().next().expect("chunk 0"),
                status_chunks.into_iter().next().expect("chunk 0"),
                error_chunks.into_iter().next().expect("chunk 0"),
                current_chunks.into_iter().next().expect("chunk 0"),
            );
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let items: Vec<_> = sim_ranges
                    .into_iter()
                    .zip(pos_ranges)
                    .zip(model_chunks)
                    .zip(data_chunks)
                    .zip(state_chunks)
                    .zip(warning_chunks)
                    .zip(status_chunks)
                    .zip(error_chunks)
                    .zip(current_chunks)
                    .collect();
                std::thread::scope(|scope| {
                    let mut iter = items.into_iter();
                    let first = iter.next().expect("p >= 2");
                    let mut handles = Vec::with_capacity(p - 1);
                    for ((((((((sr, pr), om), ds), ss), ws), st), es), cs) in iter {
                        handles.push(scope.spawn(move || {
                            run_chunk(sr, pr, om, ds, ss, ws, st, es, cs);
                        }));
                    }
                    let ((((((((sr, pr), om), ds), ss), ws), st), es), cs) = first;
                    run_chunk(sr, pr, om, ds, ss, ws, st, es, cs);
                    for h in handles {
                        h.join().expect("batch worker thread");
                    }
                });
            }
        }

        Ok(self.count_failures(ids))
    }

    /// Materialize simulation `sim`'s [`MjModel`] (template + per-simulation expanded fields and
    /// `set_const` scalars, or caller model if bound) into `dst` (`mjb_getModel`).
    ///
    /// # Errors
    /// Returns [`BatchError`] if `sim >= nsim`, `dst` has different `MJMODEL_SIZES`, or called
    /// re-entrantly.
    pub fn get_model(&self, sim: usize, dst: &mut MjModel) -> Result<(), BatchError> {
        self.check_not_reentrant("get_model")?;
        if sim >= self.nsim {
            return Err(BatchError::InvalidArgument(format!(
                "get_model: sim {sim} out of range [0, {})",
                self.nsim
            )));
        }
        let source = self.sim_model_ref(sim);
        if !same_model_sizes(dst, source) {
            return Err(BatchError::InvalidArgument(
                "get_model: model sizes differ from the simulation's".to_owned(),
            ));
        }
        if !self.ext_models.is_empty() {
            dst.clone_from(source);
            return Ok(());
        }
        for &meta in &self.restorable {
            copy_model_field_between(dst, &self.model, meta);
        }
        for slot in &self.expanded {
            copy_model_field_in(dst, slot.meta, slot.buf.as_slice(), sim);
        }
        self.scalars[sim].apply(dst);
        Ok(())
    }

    /// Materialize simulation `sim`'s state (and full [`MjData`] when `persistent`) into `dst`
    /// (`mjb_getData`).
    ///
    /// # Errors
    /// Returns [`BatchError`] if `sim >= nsim`, `dst` sizes differ from the batch's, or called
    /// re-entrantly.
    pub fn get_data(&self, sim: usize, dst: &mut MjData) -> Result<(), BatchError> {
        self.check_not_reentrant("get_data")?;
        if sim >= self.nsim {
            return Err(BatchError::InvalidArgument(format!(
                "get_data: sim {sim} out of range [0, {})",
                self.nsim
            )));
        }
        if dst.nbuffer != self.data[0].nbuffer || dst.narena != self.data[0].narena {
            return Err(BatchError::InvalidArgument(
                "get_data: data sizes differ from the batch's".to_owned(),
            ));
        }
        if self.persistent {
            dst.clone_from(&self.data[sim]);
        }
        dst.set_state(
            &self.model,
            &self.state[sim * self.nstate..(sim + 1) * self.nstate],
            StateSpec::INTEGRATION,
        )
        .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
        dst.warning
            .copy_from_slice(&self.warning[sim * MJ_NWARNING..(sim + 1) * MJ_NWARNING]);
        Ok(())
    }

    // ------------------------------ Internals ------------------------------

    fn sim_model_ref(&self, sim: usize) -> &MjModel {
        if self.ext_models.is_empty() {
            &self.model
        } else {
            &self.ext_models[sim]
        }
    }

    fn check_not_reentrant(&self, api: &str) -> Result<(), BatchError> {
        let active = ACTIVE_BATCH_ID.with(Cell::get);
        if active == self.batch_id {
            return Err(BatchError::ReentrantCall(format!(
                "{api}: a function run by apply called its own batch"
            )));
        }
        Ok(())
    }

    fn check_ids(&self, api: &str, ids: Option<&[usize]>) -> Result<(), BatchError> {
        self.check_not_reentrant(api)?;
        let Some(sel) = ids else {
            return Ok(());
        };
        for (j, &id) in sel.iter().enumerate() {
            if id >= self.nsim || (j > 0 && id <= sel[j - 1]) {
                return Err(BatchError::InvalidArgument(format!(
                    "{api}: simulation ids must be sorted, unique and in [0, {}); ids[{j}] is {id}",
                    self.nsim
                )));
            }
        }
        Ok(())
    }

    fn count_failures(&self, ids: Option<&[usize]>) -> usize {
        match ids {
            Some(sel) => sel.iter().filter(|&&i| self.status[i] != 0).count(),
            None => self.status.iter().filter(|&&s| s != 0).count(),
        }
    }

    fn is_setconst_input(slot: &ExpandedSlot) -> bool {
        !slot.derived && slot.meta.input
    }

    fn set_const_groups_mask(&self) -> u32 {
        let mut affected: HashSet<ModelFieldId> = HashSet::new();
        for slot in &self.expanded {
            if Self::is_setconst_input(slot) {
                affected.insert(slot.meta.id);
            }
        }
        let mut run = 0_u32;
        for group in [SCGROUP_FIXED, SCGROUP_KIN0, SCGROUP_INERT0, SCGROUP_SPRING] {
            let reads = affected.iter().any(|id| {
                self.model_fields
                    .values()
                    .find(|m| m.id == *id)
                    .is_some_and(|m| (m.reads & group) != 0)
            });
            if !reads {
                continue;
            }
            run |= group;
            for meta in &self.setconst_out {
                if (meta.writes & group) != 0 {
                    affected.insert(meta.id);
                }
            }
        }
        run
    }

    fn run_op(
        &mut self,
        op: BatchOp,
        ids: Option<&[usize]>,
        nstep: usize,
        stage: Stage,
        keys: Option<&[Option<usize>]>,
        _groups: u32,
    ) -> usize {
        let n = ids.map_or(self.nsim, <[usize]>::len);
        if n == 0 {
            return 0;
        }
        let (sim_ranges, pos_ranges) = partition_ids(ids, self.nsim, self.nthread);
        let p = sim_ranges.len();

        let template = &self.model;
        let ext_models = &self.ext_models;
        let persistent = self.persistent;
        let nstate = self.nstate;
        let input_adr = self.input_adr;
        let input_end = self.input_end;
        let batch_id = self.batch_id;
        let scalars = &self.scalars;
        let sleep_or_ipc = (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed();

        // Snapshot whether each simulation's expanded fields match `applied` before launching.
        let mut expanded_matches_applied = if persistent && op == BatchOp::Step {
            let mut flags = vec![true; self.nsim];
            for slot in &self.expanded {
                if let Some(ref app) = slot.applied {
                    for j in 0..n {
                        let i = ids.map_or(j, |s| s[j]);
                        if flags[i] && slot.buf.row_differs_from(app, i, slot.meta.size) {
                            flags[i] = false;
                        }
                    }
                }
            }
            flags
        } else {
            Vec::new()
        };
        let exp_match_ref = &expanded_matches_applied;

        // Split disjoint borrows of `slot.buf` (shared) and `slot.applied` (mutable per-chunk).
        let mut expanded_ro: Vec<(ModelFieldMeta, FieldSlice<'_>)> =
            Vec::with_capacity(self.expanded.len());
        let mut applied_chunks: Vec<Vec<(ModelFieldMeta, FieldSliceMut<'_>)>> =
            (0..p).map(|_| Vec::new()).collect();
        for slot in &mut self.expanded {
            expanded_ro.push((slot.meta, slot.buf.as_slice()));
            if persistent && let Some(ref mut app) = slot.applied {
                let parts = app.split_ranges_mut(slot.meta.size, &sim_ranges);
                for (t, part) in parts.into_iter().enumerate() {
                    applied_chunks[t].push((slot.meta, part));
                }
            }
        }

        let state_chunks = split_slice_ranges(&mut self.state, nstate, &sim_ranges);
        let warning_chunks = split_slice_ranges(&mut self.warning, MJ_NWARNING, &sim_ranges);
        let status_chunks = split_slice_ranges(&mut self.status, 1, &sim_ranges);
        let error_chunks = split_slice_ranges(&mut self.errors, 1, &sim_ranges);
        let current_chunks: Vec<&mut [bool]> = if persistent {
            split_slice_ranges(&mut self.current, 1, &sim_ranges)
        } else {
            (0..p).map(|_| &mut [][..]).collect()
        };
        let mut loaded_chunks: Vec<&mut [Real]> = if persistent {
            self.loaded[..p].iter_mut().map(Vec::as_mut_slice).collect()
        } else {
            (0..p).map(|_| &mut [][..]).collect()
        };

        let mut output_chunks: Vec<Vec<(DataFieldMeta, FieldSliceMut<'_>)>> = (0..p)
            .map(|_| Vec::with_capacity(self.outputs.len()))
            .collect();
        for out in &mut self.outputs {
            let parts = out.buf.split_ranges_mut(out.meta.size, &sim_ranges);
            for (t, part) in parts.into_iter().enumerate() {
                output_chunks[t].push((out.meta, part));
            }
        }

        let mut data_chunks: Vec<&mut [MjData]> = if persistent {
            split_slice_ranges(&mut self.data, 1, &sim_ranges)
        } else {
            self.data[..p].chunks_mut(1).collect()
        };
        let mut model_chunks: Vec<Option<&mut MjModel>> = if self.models.is_empty() {
            (0..p).map(|_| None).collect()
        } else {
            self.models[..p].iter_mut().map(Some).collect()
        };

        let run_chunk =
            |sim_range: (usize, usize),
             pos_range: (usize, usize),
             mut own_model: Option<&mut MjModel>,
             d_slice: &mut [MjData],
             state_slice: &mut [Real],
             warn_slice: &mut [MjWarningStat],
             status_slice: &mut [i32],
             err_slice: &mut [String],
             cur_slice: &mut [bool],
             loaded_row: &mut [Real],
             out_slices: &mut [(DataFieldMeta, FieldSliceMut<'_>)],
             app_slices: &mut [(ModelFieldMeta, FieldSliceMut<'_>)]| {
                let _guard = ActiveBatchGuard::enter(batch_id);
                let sim_lo = sim_range.0;
                let (pos_lo, pos_hi) = pos_range;

                for j in pos_lo..pos_hi {
                    let i = ids.map_or(j, |s| s[j]);
                    let local_i = i - sim_lo;
                    status_slice[local_i] = 0;

                    let d = if persistent {
                        &mut d_slice[local_i]
                    } else {
                        &mut d_slice[0]
                    };

                    let res = catch_unwind(AssertUnwindSafe(|| {
                        let m: &MjModel = if !ext_models.is_empty() {
                            &ext_models[i]
                        } else if let Some(ref mut own) = own_model {
                            for &(meta, src) in &expanded_ro {
                                copy_model_field_in(own, meta, src, i);
                            }
                            scalars[i].apply(own);
                            own
                        } else {
                            template
                        };

                        assert_runtime_persistent(persistent, m, sleep_or_ipc);

                        let row = &mut state_slice[local_i * nstate..(local_i + 1) * nstate];
                        let continues = if op == BatchOp::Step
                            && persistent
                            && cur_slice[local_i]
                            && m.opt.integrator != (Integrator::Rk4 as i32)
                            && m.callbacks.is_empty()
                            && exp_match_ref.get(i).copied().unwrap_or(false)
                        {
                            d.get_state_into(m, loaded_row, StateSpec::INTEGRATION)
                                .expect("valid integration state");
                            let asleep =
                                (m.opt.enableflags & EnableFlags::SLEEP.bits().cast_signed()) != 0
                                    && i64::from(d.ntree_awake) < m.ntree;
                            let end = if asleep {
                                input_adr + usize::try_from(m.nu).unwrap_or(0)
                            } else {
                                input_end
                            };
                            let head_eq = loaded_row[..input_adr]
                                .iter()
                                .zip(&row[..input_adr])
                                .all(|(a, b)| a.to_bits() == b.to_bits());
                            let tail_eq = loaded_row[end..nstate]
                                .iter()
                                .zip(&row[end..nstate])
                                .all(|(a, b)| a.to_bits() == b.to_bits());
                            head_eq && tail_eq
                        } else {
                            false
                        };

                        if op == BatchOp::Reset {
                            if let Some(k) = keys.and_then(|ks| ks[j]) {
                                reset_data_keyframe(m, d, k);
                            } else {
                                reset_data(m, d);
                            }
                        } else {
                            d.set_state(m, row, StateSpec::INTEGRATION)
                                .expect("valid integration state");
                            d.warning.copy_from_slice(
                                &warn_slice[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING],
                            );
                        }

                        match op {
                            BatchOp::Step => {
                                let mut k = 0_usize;
                                if continues {
                                    d.timer[TimerType::Step as usize].number += 1;
                                    step2(m, d);
                                    k = 1;
                                }
                                while k < nstep {
                                    step(m, d);
                                    k += 1;
                                }
                                forward_stage(m, d, stage);
                            }
                            BatchOp::Forward | BatchOp::Reset => {
                                forward_stage(m, d, stage);
                            }
                        }

                        d.get_state_into(m, row, StateSpec::INTEGRATION)
                            .expect("valid integration state");
                        warn_slice[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING]
                            .copy_from_slice(&d.warning);
                        for (meta, obuf) in out_slices.iter_mut() {
                            copy_data_field_out(d, *meta, obuf, local_i);
                        }
                        if persistent {
                            let is_cur = (stage as i32) >= (Stage::Vel as i32);
                            cur_slice[local_i] = is_cur;
                            if is_cur {
                                for (slot_idx, (meta, abuf)) in app_slices.iter_mut().enumerate() {
                                    abuf.copy_row_from_slice(
                                        local_i,
                                        expanded_ro[slot_idx].1,
                                        i,
                                        meta.size,
                                    );
                                }
                            }
                        }
                    }));

                    match res {
                        Ok(()) => err_slice[local_i].clear(),
                        Err(payload) => {
                            let reset_m: &MjModel = if !ext_models.is_empty() {
                                &ext_models[i]
                            } else if let Some(ref own) = own_model {
                                own
                            } else {
                                template
                            };
                            reset_data(reset_m, d);
                            if persistent {
                                cur_slice[local_i] = false;
                            }
                            status_slice[local_i] = 1;
                            err_slice[local_i] = panic_to_string(&*payload);
                        }
                    }
                }
            };

        if cfg!(target_arch = "wasm32") || p == 1 {
            run_chunk(
                sim_ranges[0],
                pos_ranges[0],
                model_chunks.remove(0),
                data_chunks.remove(0),
                state_chunks.into_iter().next().expect("chunk 0"),
                warning_chunks.into_iter().next().expect("chunk 0"),
                status_chunks.into_iter().next().expect("chunk 0"),
                error_chunks.into_iter().next().expect("chunk 0"),
                current_chunks.into_iter().next().expect("chunk 0"),
                loaded_chunks.remove(0),
                &mut output_chunks.remove(0),
                &mut applied_chunks.remove(0),
            );
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let items: Vec<_> = sim_ranges
                    .into_iter()
                    .zip(pos_ranges)
                    .zip(model_chunks)
                    .zip(data_chunks)
                    .zip(state_chunks)
                    .zip(warning_chunks)
                    .zip(status_chunks)
                    .zip(error_chunks)
                    .zip(current_chunks)
                    .zip(loaded_chunks)
                    .zip(output_chunks)
                    .zip(applied_chunks)
                    .collect();
                std::thread::scope(|scope| {
                    let mut iter = items.into_iter();
                    let first = iter.next().expect("p >= 2");
                    let mut handles = Vec::with_capacity(p - 1);
                    for (
                        ((((((((((sr, pr), om), ds), ss), ws), st), es), cs), lr), mut os),
                        mut aps,
                    ) in iter
                    {
                        handles.push(scope.spawn(move || {
                            run_chunk(sr, pr, om, ds, ss, ws, st, es, cs, lr, &mut os, &mut aps);
                        }));
                    }
                    let (
                        ((((((((((sr, pr), om), ds), ss), ws), st), es), cs), lr), mut os),
                        mut aps,
                    ) = first;
                    run_chunk(sr, pr, om, ds, ss, ws, st, es, cs, lr, &mut os, &mut aps);
                    for h in handles {
                        h.join().expect("batch worker thread");
                    }
                });
            }
        }

        expanded_matches_applied.clear();
        self.count_failures(ids)
    }

    fn run_set_const_round(
        &mut self,
        ids: Option<&[usize]>,
        groups: u32,
    ) -> (usize, BTreeSet<ModelFieldId>) {
        let n = ids.map_or(self.nsim, <[usize]>::len);
        if n == 0 {
            return (0, BTreeSet::new());
        }
        if self.models.is_empty() {
            self.models = (0..self.nthread).map(|_| self.model.clone()).collect();
        }
        let (sim_ranges, pos_ranges) = partition_ids(ids, self.nsim, self.nthread);
        let p = sim_ranges.len();

        let template = &self.model;
        let persistent = self.persistent;
        let setconst_out = &self.setconst_out;
        let expanded_set = &self.expanded_set;
        let batch_id = self.batch_id;
        let changed = Mutex::new(BTreeSet::new());

        let expanded_is_input: Vec<bool> =
            self.expanded.iter().map(Self::is_setconst_input).collect();
        let mut expanded_chunks: Vec<Vec<(ModelFieldMeta, bool, FieldSliceMut<'_>)>> = (0..p)
            .map(|_| Vec::with_capacity(self.expanded.len()))
            .collect();
        for (slot, &is_in) in self.expanded.iter_mut().zip(&expanded_is_input) {
            let parts = slot.buf.split_ranges_mut(slot.meta.size, &sim_ranges);
            for (t, part) in parts.into_iter().enumerate() {
                expanded_chunks[t].push((slot.meta, is_in, part));
            }
        }

        let scalar_chunks = split_slice_ranges(&mut self.scalars, 1, &sim_ranges);
        let status_chunks = split_slice_ranges(&mut self.status, 1, &sim_ranges);
        let error_chunks = split_slice_ranges(&mut self.errors, 1, &sim_ranges);
        let current_chunks: Vec<&mut [bool]> = if persistent {
            split_slice_ranges(&mut self.current, 1, &sim_ranges)
        } else {
            (0..p).map(|_| &mut [][..]).collect()
        };

        let mut data_chunks: Vec<&mut MjData> = if persistent {
            self.scratch[..p].iter_mut().collect()
        } else {
            self.data[..p].iter_mut().collect()
        };
        let mut model_chunks: Vec<&mut MjModel> = self.models[..p].iter_mut().collect();

        let run_chunk = |sim_range: (usize, usize),
                         pos_range: (usize, usize),
                         own: &mut MjModel,
                         d: &mut MjData,
                         exp_slices: &mut [(ModelFieldMeta, bool, FieldSliceMut<'_>)],
                         sc_slice: &mut [SetConstScalars],
                         status_slice: &mut [i32],
                         err_slice: &mut [String],
                         cur_slice: &mut [bool]| {
            let _guard = ActiveBatchGuard::enter(batch_id);
            let sim_lo = sim_range.0;
            let (pos_lo, pos_hi) = pos_range;

            for j in pos_lo..pos_hi {
                let i = ids.map_or(j, |s| s[j]);
                let local_i = i - sim_lo;
                status_slice[local_i] = 0;

                let res = catch_unwind(AssertUnwindSafe(|| {
                    restore_model_setconst_outputs(own, template, setconst_out);
                    for (meta, is_input, buf) in exp_slices.iter() {
                        if meta.writes != 0 && !*is_input {
                            continue;
                        }
                        let src = match buf {
                            FieldSliceMut::Real(v) => FieldSlice::Real(v),
                            FieldSliceMut::F32(v) => FieldSlice::F32(v),
                            FieldSliceMut::I32(v) => FieldSlice::I32(v),
                            FieldSliceMut::I64(v) => FieldSlice::I64(v),
                            FieldSliceMut::U8(v) => FieldSlice::U8(v),
                            FieldSliceMut::Bool(v) => FieldSlice::Bool(v),
                            FieldSliceMut::Usize(v) => FieldSlice::Usize(v),
                        };
                        copy_model_field_in(own, *meta, src, local_i);
                    }

                    set_const_groups(own, d, groups);

                    for (meta, _, buf) in exp_slices.iter_mut() {
                        copy_model_field_out(own, *meta, buf, local_i);
                    }
                    sc_slice[local_i] = SetConstScalars::of(own);

                    for &meta in setconst_out {
                        if (meta.writes & groups) != 0
                            && !expanded_set.contains(&meta.id)
                            && model_field_differs(own, template, meta)
                        {
                            changed
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner)
                                .insert(meta.id);
                        }
                    }

                    restore_model_setconst_outputs(own, template, setconst_out);
                    if persistent {
                        cur_slice[local_i] = false;
                    }
                }));

                match res {
                    Ok(()) => err_slice[local_i].clear(),
                    Err(payload) => {
                        restore_model_setconst_outputs(own, template, setconst_out);
                        reset_data(template, d);
                        if persistent {
                            cur_slice[local_i] = false;
                        }
                        status_slice[local_i] = 1;
                        err_slice[local_i] = panic_to_string(&*payload);
                    }
                }
            }
        };

        if cfg!(target_arch = "wasm32") || p == 1 {
            run_chunk(
                sim_ranges[0],
                pos_ranges[0],
                model_chunks.remove(0),
                data_chunks.remove(0),
                &mut expanded_chunks.remove(0),
                scalar_chunks.into_iter().next().expect("chunk 0"),
                status_chunks.into_iter().next().expect("chunk 0"),
                error_chunks.into_iter().next().expect("chunk 0"),
                current_chunks.into_iter().next().expect("chunk 0"),
            );
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let items: Vec<_> = sim_ranges
                    .into_iter()
                    .zip(pos_ranges)
                    .zip(model_chunks)
                    .zip(data_chunks)
                    .zip(expanded_chunks)
                    .zip(scalar_chunks)
                    .zip(status_chunks)
                    .zip(error_chunks)
                    .zip(current_chunks)
                    .collect();
                std::thread::scope(|scope| {
                    let mut iter = items.into_iter();
                    let first = iter.next().expect("p >= 2");
                    let mut handles = Vec::with_capacity(p - 1);
                    for ((((((((sr, pr), om), ds), mut ex), sc), st), es), cs) in iter {
                        handles.push(scope.spawn(move || {
                            run_chunk(sr, pr, om, ds, &mut ex, sc, st, es, cs);
                        }));
                    }
                    let ((((((((sr, pr), om), ds), mut ex), sc), st), es), cs) = first;
                    run_chunk(sr, pr, om, ds, &mut ex, sc, st, es, cs);
                    for h in handles {
                        h.join().expect("batch worker thread");
                    }
                });
            }
        }

        let newly_changed = changed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (self.count_failures(ids), newly_changed)
    }
}

/// Partition `0..n` (call positions) and `0..nsim` (simulation indices) into `p = min(n, nthread)`
/// strictly disjoint contiguous ranges, taking advantage of `ids` being sorted & unique.
fn partition_ids(ids: Option<&[usize]>, nsim: usize, nthread: usize) -> PartitionRanges {
    let n = ids.map_or(nsim, <[usize]>::len);
    let p = if cfg!(target_arch = "wasm32") {
        1
    } else {
        n.min(nthread).max(1)
    };
    let mut sim_ranges = Vec::with_capacity(p);
    let mut pos_ranges = Vec::with_capacity(p);
    for t in 0..p {
        let pos_lo = t * n / p;
        let pos_hi = (t + 1) * n / p;
        let sim_lo = if t == 0 {
            0
        } else {
            ids.map_or(pos_lo, |s| s[pos_lo])
        };
        let sim_hi = if t + 1 == p {
            nsim
        } else {
            ids.map_or(pos_hi, |s| s[pos_hi])
        };
        pos_ranges.push((pos_lo, pos_hi));
        sim_ranges.push((sim_lo, sim_hi));
    }
    (sim_ranges, pos_ranges)
}

fn restore_model_setconst_outputs(
    own: &mut MjModel,
    template: &MjModel,
    setconst_out: &[ModelFieldMeta],
) {
    for &meta in setconst_out {
        copy_model_field_between(own, template, meta);
    }
    SetConstScalars::of(template).apply(own);
    own.opt = template.opt;
}

/// Evaluate `mj_forward` stages up to `stage` (`Forward` in `src/batch/batch.cc:530-557`).
fn forward_stage(m: &MjModel, d: &mut MjData, stage: Stage) {
    match stage {
        Stage::None => {}
        Stage::Acc => {
            check_pos(m, d);
            check_vel(m, d);
            forward(m, d);
        }
        Stage::Pos | Stage::Vel => {
            if let Err(msg) = check_discrete(m) {
                panic!("{msg}");
            }
            check_pos(m, d);
            check_vel(m, d);
            fwd_position(m, d);
            sensor_pos(m, d);
            let energy_enabled =
                (m.opt.enableflags & EnableFlags::ENERGY.bits().cast_signed()) != 0;
            if !d.flg_energypos {
                if energy_enabled {
                    energy_pos(m, d);
                } else {
                    d.energy = [0.0 as Real; 2];
                }
            }
            if stage == Stage::Vel {
                fwd_velocity(m, d);
                sensor_vel(m, d);
                if energy_enabled && !d.flg_energyvel {
                    energy_vel(m, d);
                }
            }
        }
    }
}

fn warning_count(d: &MjData) -> i32 {
    d.warning.iter().map(|w| w.number).sum()
}

fn assert_runtime_persistent(persistent: bool, m: &MjModel, sleep_or_ipc: i32) {
    assert!(
        persistent || (m.opt.enableflags & sleep_or_ipc) == 0,
        "expanded opt.enableflags enables sleep or IPC, which require a persistent batch"
    );
}

fn panic_to_string(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "simulation panicked".to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mujoco_types::MjModelSizes;

    #[test]
    fn reentrant_guard_rejects_self_calls_from_active_batch() {
        let sizes = MjModelSizes {
            nbody: 1,
            ..Default::default()
        };
        let mut m = MjModel::make_from_sizes(&sizes).expect("empty world model");
        m.body_treeid = vec![-1];
        m.body_mocapid = vec![-1];
        let mut b1 = MjBatch::new(
            &m,
            2,
            BatchConfig {
                nthread: 1,
                persistent: false,
            },
        )
        .expect("b1");
        let mut b2 = MjBatch::new(
            &m,
            2,
            BatchConfig {
                nthread: 1,
                persistent: false,
            },
        )
        .expect("b2");

        let mut dst_m = m.clone();
        let mut dst_d = try_make_data(&m).expect("dst_d");
        {
            let _guard = ActiveBatchGuard::enter(b1.batch_id);
            assert!(matches!(
                b1.step(None, 1, Stage::None),
                Err(BatchError::ReentrantCall(_))
            ));
            assert!(matches!(
                b1.forward(None, Stage::Pos),
                Err(BatchError::ReentrantCall(_))
            ));
            assert!(matches!(
                b1.reset(None, None, Stage::None),
                Err(BatchError::ReentrantCall(_))
            ));
            assert!(matches!(
                b1.set_const(None),
                Err(BatchError::ReentrantCall(_))
            ));
            assert!(matches!(
                b1.expand("opt.gravity"),
                Err(BatchError::ReentrantCall(_))
            ));
            assert!(matches!(
                b1.set_models(None),
                Err(BatchError::ReentrantCall(_))
            ));
            assert!(matches!(
                b1.get_model(0, &mut dst_m),
                Err(BatchError::ReentrantCall(_))
            ));
            assert!(matches!(
                b1.get_data(0, &mut dst_d),
                Err(BatchError::ReentrantCall(_))
            ));
            assert!(matches!(
                b1.apply(None, false, |_, _, _| {}),
                Err(BatchError::ReentrantCall(_))
            ));
            // Distinct batch remains callable even while `b1` is active on this thread.
            assert_eq!(b2.step(None, 1, Stage::None).expect("b2 step"), 0);
        }
        // After guard drops, `b1` is usable again.
        assert_eq!(b1.step(None, 1, Stage::None).expect("b1 step"), 0);
    }
}

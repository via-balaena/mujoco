// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Core [`MjBatch`] multi-environment parallel simulator, rollout recorder, per-simulation model
//! expander, and `mj_setConst` dependency manager (`src/batch/batch.cc` port).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use std::cell::Cell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt;
#[cfg(not(target_arch = "wasm32"))]
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Condvar, MutexGuard};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::JoinHandle;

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

/// Per-simulation storage for one registered output field (`Slot`).
struct OutputSlot {
    name: &'static str,
    meta: DataFieldMeta,
    buf: FieldData,
}

/// Per-simulation storage for one expanded [`MjModel`] field.
///
/// `applied` tracks shard 0's last applied values (`0..shard0_hi`) when `persistent` is enabled;
/// worker shards `1..nthread` store their own `applied_bufs` internally.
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

/// Resolved rollout record descriptor stored in a reusable scratch buffer to avoid per-call
/// heap allocations in [`MjBatch::rollout`].
#[derive(Clone, Copy)]
enum RecordDesc {
    Field { meta: DataFieldMeta },
    State { spec: StateSpec, row_len: usize },
}

type PartitionRanges = (Vec<(usize, usize)>, Vec<(usize, usize)>);

#[inline]
const fn shard_bounds(nsim: usize, nthread: usize, shard_idx: usize) -> (usize, usize) {
    (shard_idx * nsim / nthread, (shard_idx + 1) * nsim / nthread)
}

#[cfg(not(target_arch = "wasm32"))]
fn shard_of_sim(nsim: usize, nthread: usize, sim: usize) -> (usize, usize) {
    let mut lo = 0_usize;
    let mut hi = nthread;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if shard_bounds(nsim, nthread, mid).0 <= sim {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let sim_lo = shard_bounds(nsim, nthread, lo).0;
    (lo, sim - sim_lo)
}

#[cfg(not(target_arch = "wasm32"))]
fn lock_unpoison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(not(target_arch = "wasm32"))]
fn wait_unpoison<'a, T>(cond: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cond.wait(guard)
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

// ------------------------------------ Persistent Worker Pool -------------------------------------

#[cfg(not(target_arch = "wasm32"))]
const CMD_HAS_IDS: u8 = 1 << 0;
#[cfg(not(target_arch = "wasm32"))]
const CMD_HAS_KEYS: u8 = 1 << 1;
#[cfg(not(target_arch = "wasm32"))]
const CMD_HAS_CTRL: u8 = 1 << 2;

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PoolTask {
    Idle,
    Op(BatchOp),
    Rollout,
    Shutdown,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct PoolCmd {
    generation: u64,
    task: PoolTask,
    nstep: usize,
    stage: Stage,
    flags: u8,
    ctrl_spec: StateSpec,
    ncontrol: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl PoolCmd {
    const fn idle() -> Self {
        Self {
            generation: 0,
            task: PoolTask::Idle,
            nstep: 0,
            stage: Stage::None,
            flags: 0,
            ctrl_spec: StateSpec::from_bits_retain(0),
            ncontrol: 0,
        }
    }

    const fn has_ids(&self) -> bool {
        (self.flags & CMD_HAS_IDS) != 0
    }

    const fn has_keys(&self) -> bool {
        (self.flags & CMD_HAS_KEYS) != 0
    }

    const fn has_ctrl(&self) -> bool {
        (self.flags & CMD_HAS_CTRL) != 0
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum ShardRecordBuf {
    Field {
        meta: DataFieldMeta,
        buf: FieldData,
    },
    State {
        spec: StateSpec,
        row_len: usize,
        buf: Vec<Real>,
    },
}

/// Per-worker persistent shard owning static simulation slice `sim_lo..sim_hi` and pre-allocated
/// reusable transfer buffers (zero steady-state heap allocations).
#[cfg(not(target_arch = "wasm32"))]
struct WorkerShard {
    sim_lo: usize,
    sim_hi: usize,
    nstate: usize,
    persistent: bool,
    input_adr: usize,
    input_end: usize,
    batch_id: u64,
    data: Vec<MjData>,
    scratch_data: Option<MjData>,
    current: Vec<bool>,
    loaded: Vec<Real>,
    own_model: Option<MjModel>,
    ext_models: Vec<Arc<MjModel>>,
    state_buf: Vec<Real>,
    warning_buf: Vec<MjWarningStat>,
    status_buf: Vec<i32>,
    error_buf: Vec<String>,
    fail_count: usize,
    pos_lo: usize,
    pos_hi: usize,
    ids_buf: Vec<usize>,
    keys_buf: Vec<Option<usize>>,
    output_bufs: Vec<(DataFieldMeta, FieldData)>,
    expanded_bufs: Vec<(ModelFieldMeta, FieldData)>,
    applied_bufs: Vec<FieldData>,
    scalars_buf: Vec<SetConstScalars>,
    ctrl_buf: Vec<Real>,
    rec_bufs: Vec<ShardRecordBuf>,
    rec_active_len: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl WorkerShard {
    fn exec_op(&mut self, template: &MjModel, op: BatchOp, cmd: &PoolCmd) {
        let Self {
            sim_lo,
            pos_lo,
            pos_hi,
            nstate,
            persistent,
            input_adr,
            input_end,
            batch_id,
            data,
            current,
            loaded,
            own_model,
            ext_models,
            state_buf,
            warning_buf,
            status_buf,
            error_buf,
            fail_count,
            ids_buf,
            keys_buf,
            output_bufs,
            expanded_bufs,
            applied_bufs,
            scalars_buf,
            ..
        } = self;

        let _guard = ActiveBatchGuard::enter(*batch_id);
        let sim_lo = *sim_lo;
        let nstate = *nstate;
        let persistent = *persistent;
        let input_adr = *input_adr;
        let input_end = *input_end;
        let count = *pos_hi - *pos_lo;
        let has_ids = cmd.has_ids();
        let has_keys = cmd.has_keys();
        let sleep_or_ipc = (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed();
        let mut nfail = 0_usize;

        for local_j in 0..count {
            let sim_idx = if has_ids {
                ids_buf[local_j]
            } else {
                sim_lo + local_j
            };
            let local_i = sim_idx - sim_lo;
            status_buf[local_i] = 0;

            let d = if persistent {
                &mut data[local_i]
            } else {
                &mut data[0]
            };
            let key = if has_keys { keys_buf[local_j] } else { None };

            let res = catch_unwind(AssertUnwindSafe(|| {
                let m: &MjModel = if !ext_models.is_empty() {
                    &ext_models[local_i]
                } else if !expanded_bufs.is_empty()
                    && let Some(own) = own_model.as_mut()
                {
                    for (meta, expanded_buf) in &*expanded_bufs {
                        copy_model_field_in(own, *meta, expanded_buf.as_slice(), local_i);
                    }
                    scalars_buf[local_i].apply(own);
                    own
                } else {
                    template
                };

                assert_runtime_persistent(persistent, m, sleep_or_ipc);

                let row = &mut state_buf[local_i * nstate..(local_i + 1) * nstate];
                let warn_row = &mut warning_buf[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING];
                let continues = op == BatchOp::Step
                    && persistent
                    && current[local_i]
                    && m.opt.integrator != (Integrator::Rk4 as i32)
                    && m.callbacks.is_empty()
                    && shard_expanded_matches_applied(expanded_bufs, applied_bufs, local_i)
                    && state_matches_for_continuation(
                        m, d, row, loaded, input_adr, input_end, nstate,
                    );

                run_single_op(
                    op, cmd.nstep, cmd.stage, m, d, row, warn_row, key, continues,
                );

                for (meta, out_buf) in &mut *output_bufs {
                    let mut slice = out_buf.as_slice_mut();
                    copy_data_field_out(d, *meta, &mut slice, local_i);
                }
                if persistent {
                    let is_cur = (cmd.stage as i32) >= (Stage::Vel as i32);
                    current[local_i] = is_cur;
                    if is_cur {
                        for ((meta, expanded_buf), applied_buf) in
                            expanded_bufs.iter().zip(applied_bufs.iter_mut())
                        {
                            applied_buf.copy_range_from(
                                local_i * meta.size,
                                expanded_buf,
                                local_i * meta.size,
                                meta.size,
                            );
                        }
                    }
                }
            }));

            match res {
                Ok(()) => {
                    if !error_buf[local_i].is_empty() {
                        error_buf[local_i].clear();
                    }
                }
                Err(payload) => {
                    let reset_m: &MjModel = if !ext_models.is_empty() {
                        &ext_models[local_i]
                    } else if let Some(own) = own_model.as_ref() {
                        own
                    } else {
                        template
                    };
                    reset_data(reset_m, d);
                    if persistent {
                        current[local_i] = false;
                    }
                    status_buf[local_i] = 1;
                    error_buf[local_i] = panic_to_string(&*payload);
                    nfail += 1;
                }
            }
        }
        *fail_count = nfail;
    }

    fn exec_rollout(&mut self, template: &MjModel, cmd: &PoolCmd) {
        let Self {
            sim_lo,
            pos_lo,
            pos_hi,
            nstate,
            persistent,
            batch_id,
            data,
            current,
            own_model,
            ext_models,
            state_buf,
            warning_buf,
            status_buf,
            error_buf,
            fail_count,
            ids_buf,
            output_bufs,
            expanded_bufs,
            scalars_buf,
            ctrl_buf,
            rec_bufs,
            rec_active_len,
            ..
        } = self;

        let _guard = ActiveBatchGuard::enter(*batch_id);
        let sim_lo = *sim_lo;
        let nstate = *nstate;
        let persistent = *persistent;
        let count = *pos_hi - *pos_lo;
        let nstep = cmd.nstep;
        let has_ids = cmd.has_ids();
        let has_ctrl = cmd.has_ctrl();
        let ctrl_spec = cmd.ctrl_spec;
        let ncontrol = cmd.ncontrol;
        let active_recs = &mut rec_bufs[..*rec_active_len];
        let sleep_or_ipc = (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed();
        let mut nfail = 0_usize;

        for local_j in 0..count {
            let sim_idx = if has_ids {
                ids_buf[local_j]
            } else {
                sim_lo + local_j
            };
            let local_i = sim_idx - sim_lo;
            status_buf[local_i] = 0;

            let d = if persistent {
                &mut data[local_i]
            } else {
                &mut data[0]
            };

            let res = catch_unwind(AssertUnwindSafe(|| {
                let m: &MjModel = if !ext_models.is_empty() {
                    &ext_models[local_i]
                } else if !expanded_bufs.is_empty()
                    && let Some(own) = own_model.as_mut()
                {
                    for (meta, expanded_buf) in &*expanded_bufs {
                        copy_model_field_in(own, *meta, expanded_buf.as_slice(), local_i);
                    }
                    scalars_buf[local_i].apply(own);
                    own
                } else {
                    template
                };

                assert_runtime_persistent(persistent, m, sleep_or_ipc);

                let row = &mut state_buf[local_i * nstate..(local_i + 1) * nstate];
                let warn_row = &mut warning_buf[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING];
                d.set_state(m, row, StateSpec::INTEGRATION)
                    .expect("valid integration state");
                d.warning.copy_from_slice(warn_row);

                let init_warnings = warning_count(d);
                let mut stopped = false;
                for k in 0..nstep {
                    if !stopped {
                        if has_ctrl {
                            let crow = local_j * nstep + k;
                            let csub = &ctrl_buf[crow * ncontrol..(crow + 1) * ncontrol];
                            d.set_state(m, csub, ctrl_spec)
                                .expect("valid rollout control slice");
                        }
                        step(m, d);
                    }
                    let rec_row = local_j * nstep + k;
                    for rc in &mut *active_recs {
                        match rc {
                            ShardRecordBuf::Field { meta, buf } => {
                                record_field_substep(d, *meta, buf, rec_row, stopped);
                            }
                            ShardRecordBuf::State { spec, row_len, buf } => {
                                record_state_substep(m, d, *spec, *row_len, buf, rec_row, stopped);
                            }
                        }
                    }
                    stopped = stopped || warning_count(d) > init_warnings;
                }

                d.get_state_into(m, row, StateSpec::INTEGRATION)
                    .expect("valid integration state");
                warn_row.copy_from_slice(&d.warning);
                for (meta, out_buf) in &mut *output_bufs {
                    let mut slice = out_buf.as_slice_mut();
                    copy_data_field_out(d, *meta, &mut slice, local_i);
                }
                if persistent {
                    current[local_i] = false;
                }
            }));

            match res {
                Ok(()) => {
                    if !error_buf[local_i].is_empty() {
                        error_buf[local_i].clear();
                    }
                }
                Err(payload) => {
                    let reset_m: &MjModel = if !ext_models.is_empty() {
                        &ext_models[local_i]
                    } else if let Some(own) = own_model.as_ref() {
                        own
                    } else {
                        template
                    };
                    reset_data(reset_m, d);
                    if persistent {
                        current[local_i] = false;
                    }
                    status_buf[local_i] = 1;
                    error_buf[local_i] = panic_to_string(&*payload);
                    nfail += 1;
                }
            }
        }
        *fail_count = nfail;
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct PoolSignal {
    start_mu: Mutex<PoolCmd>,
    cond_start: Condvar,
    remaining: AtomicUsize,
    done_mu: Mutex<()>,
    cond_done: Condvar,
}

#[cfg(not(target_arch = "wasm32"))]
struct DoneGuard<'a>(&'a PoolSignal);

#[cfg(not(target_arch = "wasm32"))]
impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        if self.0.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            let _guard = lock_unpoison(&self.0.done_mu);
            self.0.cond_done.notify_one();
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_loop(signal: &PoolSignal, shard_arc: &Mutex<WorkerShard>, template: &MjModel) {
    // Signal completion of OS thread startup before entering the steady-state wait loop.
    drop(DoneGuard(signal));
    let mut local_gen = 0_u64;
    loop {
        let cmd = {
            let mut guard = lock_unpoison(&signal.start_mu);
            while guard.generation == local_gen && guard.task != PoolTask::Shutdown {
                guard = wait_unpoison(&signal.cond_start, guard);
            }
            if guard.task == PoolTask::Shutdown {
                break;
            }
            local_gen = guard.generation;
            *guard
        };

        let _done = DoneGuard(signal);
        let mut shard = lock_unpoison(shard_arc);
        if shard.pos_lo < shard.pos_hi {
            match cmd.task {
                PoolTask::Op(op) => shard.exec_op(template, op, &cmd),
                PoolTask::Rollout => shard.exec_rollout(template, &cmd),
                PoolTask::Idle | PoolTask::Shutdown => {}
            }
        }
        // Release shard lock before `_done` signals completion to the caller thread.
        drop(shard);
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct WorkerPool {
    signal: Arc<PoolSignal>,
    shards: Vec<Arc<Mutex<WorkerShard>>>,
    handles: Vec<JoinHandle<()>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl WorkerPool {
    fn new(
        shards: Vec<Arc<Mutex<WorkerShard>>>,
        template: &Arc<MjModel>,
    ) -> Result<Self, BatchError> {
        let nworkers = shards.len();
        let signal = Arc::new(PoolSignal {
            start_mu: Mutex::new(PoolCmd::idle()),
            cond_start: Condvar::new(),
            remaining: AtomicUsize::new(nworkers),
            done_mu: Mutex::new(()),
            cond_done: Condvar::new(),
        });
        let mut pool = Self {
            signal: Arc::clone(&signal),
            shards,
            handles: Vec::with_capacity(nworkers),
        };
        for shard_arc in &pool.shards {
            let sig = Arc::clone(&signal);
            let shard = Arc::clone(shard_arc);
            let tmpl = Arc::clone(template);
            let handle = std::thread::Builder::new()
                .spawn(move || worker_loop(&sig, &shard, &tmpl))
                .map_err(|e| {
                    BatchError::AllocationFailed(format!("failed to spawn batch worker: {e}"))
                })?;
            pool.handles.push(handle);
        }
        pool.wait_done();
        Ok(pool)
    }

    fn dispatch(&self, mut cmd: PoolCmd) {
        self.signal
            .remaining
            .store(self.shards.len(), Ordering::Release);
        {
            let mut guard = lock_unpoison(&self.signal.start_mu);
            cmd.generation = guard.generation.wrapping_add(1);
            *guard = cmd;
        }
        self.signal.cond_start.notify_all();
    }

    fn wait_done(&self) {
        if self.signal.remaining.load(Ordering::Acquire) > 0 {
            let mut guard = lock_unpoison(&self.signal.done_mu);
            while self.signal.remaining.load(Ordering::Acquire) > 0 {
                guard = wait_unpoison(&self.signal.cond_done, guard);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let mut guard = lock_unpoison(&self.signal.start_mu);
            guard.task = PoolTask::Shutdown;
            guard.generation = guard.generation.wrapping_add(1);
        }
        self.signal.cond_start.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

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
    shard0_hi: usize,
    persistent: bool,
    has_any_error: bool,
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
    // Caller-thread shard 0 (`0..shard0_hi`), owned directly without mutex overhead.
    data0: Vec<MjData>,
    scratch0: Option<MjData>,
    current0: Vec<bool>,
    loaded0: Vec<Real>,
    own_model0: Option<MjModel>,
    input_adr: usize,
    input_end: usize,
    ext_models: Vec<Arc<MjModel>>,
    rollout_descs: Vec<RecordDesc>,
    #[cfg(not(target_arch = "wasm32"))]
    pool: Option<WorkerPool>,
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

        let batch_id = NEXT_BATCH_ID.fetch_add(1, Ordering::Relaxed);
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

        // Allocate shard 0 (`0..shard0_hi`) owned directly by `MjBatch`.
        let shard0_hi = shard_bounds(nsim, nthread, 0).1;
        let ndata0 = if config.persistent { shard0_hi } else { 1 };
        let mut data0 = Vec::with_capacity(ndata0);
        for _ in 0..ndata0 {
            let mut d = try_make_data(&model_copy)
                .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
            reset_data(&model_copy, &mut d);
            data0.push(d);
        }
        let scratch0 = if config.persistent {
            let mut d = try_make_data(&model_copy)
                .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
            reset_data(&model_copy, &mut d);
            Some(d)
        } else {
            None
        };

        let mut state = vec![0.0 as Real; nsim * nstate];
        if nstate > 0 {
            let mut init_row = vec![0.0 as Real; nstate];
            data0[0]
                .get_state_into(&model_copy, &mut init_row, StateSpec::INTEGRATION)
                .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
            for i in 0..nsim {
                state[i * nstate..(i + 1) * nstate].copy_from_slice(&init_row);
            }
        }

        let init_scalars = SetConstScalars::of(&model_copy);
        let scalars = vec![init_scalars; nsim];
        let current0 = if config.persistent {
            vec![false; shard0_hi]
        } else {
            Vec::new()
        };
        let loaded0 = if config.persistent {
            vec![0.0 as Real; nstate]
        } else {
            Vec::new()
        };

        #[cfg(not(target_arch = "wasm32"))]
        let pool = if nthread > 1 {
            let mut shards = Vec::with_capacity(nthread - 1);
            for t in 1..nthread {
                let (sim_lo, sim_hi) = shard_bounds(nsim, nthread, t);
                let shard_len = sim_hi - sim_lo;
                let shard_ndata = if config.persistent { shard_len } else { 1 };
                let mut shard_data = Vec::with_capacity(shard_ndata);
                for _ in 0..shard_ndata {
                    let mut d = try_make_data(&model_copy)
                        .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
                    reset_data(&model_copy, &mut d);
                    shard_data.push(d);
                }
                let scratch_data = if config.persistent {
                    let mut d = try_make_data(&model_copy)
                        .map_err(|e| BatchError::AllocationFailed(e.to_string()))?;
                    reset_data(&model_copy, &mut d);
                    Some(d)
                } else {
                    None
                };
                let shard = WorkerShard {
                    sim_lo,
                    sim_hi,
                    nstate,
                    persistent: config.persistent,
                    input_adr,
                    input_end,
                    batch_id,
                    data: shard_data,
                    scratch_data,
                    current: if config.persistent {
                        vec![false; shard_len]
                    } else {
                        Vec::new()
                    },
                    loaded: if config.persistent {
                        vec![0.0 as Real; nstate]
                    } else {
                        Vec::new()
                    },
                    own_model: None,
                    ext_models: Vec::new(),
                    state_buf: vec![0.0 as Real; shard_len * nstate],
                    warning_buf: vec![MjWarningStat::default(); shard_len * MJ_NWARNING],
                    status_buf: vec![0_i32; shard_len],
                    error_buf: vec![String::new(); shard_len],
                    fail_count: 0,
                    pos_lo: 0,
                    pos_hi: 0,
                    ids_buf: Vec::with_capacity(shard_len),
                    keys_buf: Vec::with_capacity(shard_len),
                    output_bufs: Vec::new(),
                    expanded_bufs: Vec::new(),
                    applied_bufs: Vec::new(),
                    scalars_buf: vec![init_scalars; shard_len],
                    ctrl_buf: Vec::new(),
                    rec_bufs: Vec::new(),
                    rec_active_len: 0,
                };
                shards.push(Arc::new(Mutex::new(shard)));
            }
            let template_arc = Arc::new(model_copy.clone());
            Some(WorkerPool::new(shards, &template_arc)?)
        } else {
            None
        };

        Ok(Self {
            batch_id,
            nsim,
            nthread,
            nstate,
            shard0_hi,
            persistent: config.persistent,
            has_any_error: false,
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
            data0,
            scratch0,
            current0,
            loaded0,
            own_model0: None,
            input_adr,
            input_end,
            ext_models: Vec::new(),
            rollout_descs: Vec::new(),
            #[cfg(not(target_arch = "wasm32"))]
            pool,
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
            for i in 0..self.shard0_hi {
                copy_data_field_out(&self.data0[i], meta, &mut slice, i);
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(pool) = &self.pool {
            let mut slice = buf.as_slice_mut();
            for shard_arc in &pool.shards {
                let mut shard = lock_unpoison(shard_arc);
                if self.persistent {
                    for (local_i, d) in shard.data.iter().enumerate() {
                        copy_data_field_out(d, meta, &mut slice, shard.sim_lo + local_i);
                    }
                }
                let shard_len = shard.sim_hi - shard.sim_lo;
                shard
                    .output_bufs
                    .push((meta, FieldData::zeros(meta.kind, meta.size * shard_len)));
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
            let mut app0 = FieldData::zeros(meta.kind, meta.size * self.shard0_hi);
            app0.copy_range_from(0, &buf, 0, meta.size * self.shard0_hi);
            Some(app0)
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
        if self.own_model0.is_none() {
            self.own_model0 = Some(self.model.clone());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(pool) = &self.pool {
            let full_buf = &self.expanded.last().expect("expanded slot").buf;
            for shard_arc in &pool.shards {
                let mut shard = lock_unpoison(shard_arc);
                let shard_len = shard.sim_hi - shard.sim_lo;
                let mut shard_buf = FieldData::zeros(meta.kind, meta.size * shard_len);
                shard_buf.copy_range_from(
                    0,
                    full_buf,
                    shard.sim_lo * meta.size,
                    meta.size * shard_len,
                );
                if self.persistent {
                    shard.applied_bufs.push(shard_buf.clone());
                }
                shard.expanded_bufs.push((meta, shard_buf));
                if shard.own_model.is_none() {
                    shard.own_model = Some(self.model.clone());
                }
            }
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
        self.current0.fill(false);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(pool) = &self.pool {
            for shard_arc in &pool.shards {
                let mut shard = lock_unpoison(shard_arc);
                let (sim_lo, sim_hi) = (shard.sim_lo, shard.sim_hi);
                shard.current.fill(false);
                shard.ext_models.clear();
                if !self.ext_models.is_empty() {
                    shard
                        .ext_models
                        .extend(self.ext_models[sim_lo..sim_hi].iter().cloned());
                }
            }
        }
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
        Ok(self.run_op(BatchOp::Step, ids, nstep, stage, None))
    }

    /// Compute forward stages up to `stage` on selected simulations (`mjb_forward`).
    ///
    /// Returns the number of failed simulations in the selection.
    ///
    /// # Errors
    /// Returns [`BatchError`] if `ids` is invalid or called re-entrantly.
    pub fn forward(&mut self, ids: Option<&[usize]>, stage: Stage) -> Result<usize, BatchError> {
        self.check_ids("forward", ids)?;
        Ok(self.run_op(BatchOp::Forward, ids, 0, stage, None))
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
        Ok(self.run_op(BatchOp::Reset, ids, 0, stage, keys))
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
            if self.has_any_error {
                self.has_any_error = self.errors.iter().any(|e| !e.is_empty());
            }
            return Ok(0);
        }

        loop {
            let (nfail, newly_changed) = self.run_set_const_round(ids, groups);
            if newly_changed.is_empty() {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(pool) = &self.pool {
                    for shard_arc in &pool.shards {
                        let mut shard = lock_unpoison(shard_arc);
                        let (sim_lo, sim_hi) = (shard.sim_lo, shard.sim_hi);
                        shard
                            .scalars_buf
                            .copy_from_slice(&self.scalars[sim_lo..sim_hi]);
                    }
                }
                if nfail > 0 {
                    self.has_any_error = true;
                } else if self.has_any_error {
                    self.has_any_error = self.errors.iter().any(|e| !e.is_empty());
                }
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

        // Resolve and validate all records into reusable scratch metadata (0 allocs after warmup).
        self.rollout_descs.clear();
        for (idx, rec) in records.iter().enumerate() {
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
                    self.rollout_descs.push(RecordDesc::Field { meta });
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
                    self.rollout_descs.push(RecordDesc::State {
                        spec: *spec,
                        row_len: sz,
                    });
                }
            }
        }

        if n == 0 {
            return Ok(0);
        }

        let pos0_hi = ids.map_or(self.shard0_hi, |sel| {
            sel.partition_point(|&id| id < self.shard0_hi)
        });

        #[cfg(not(target_arch = "wasm32"))]
        let mut any_worker_work = false;

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(pool) = &self.pool {
            let mut cursor = pos0_hi;
            for shard_arc in &pool.shards {
                let mut shard = lock_unpoison(shard_arc);
                let has_work = prepare_shard_common(
                    &mut shard,
                    ids,
                    &mut cursor,
                    true,
                    self.nstate,
                    &self.state,
                    &self.warning,
                    &self.expanded,
                );
                if !has_work {
                    continue;
                }
                any_worker_work = true;
                let count = shard.pos_hi - shard.pos_lo;
                if let Some(cbuf) = ctrl_slice {
                    let ctrl_needed = count * nstep * ncontrol;
                    if ctrl_needed > 0 {
                        if shard.ctrl_buf.len() < ctrl_needed {
                            shard.ctrl_buf.resize(ctrl_needed, 0.0 as Real);
                        }
                        let ctrl_lo = shard.pos_lo * nstep * ncontrol;
                        shard.ctrl_buf[..ctrl_needed]
                            .copy_from_slice(&cbuf[ctrl_lo..ctrl_lo + ctrl_needed]);
                    }
                }
                prepare_shard_records(&mut shard, &self.rollout_descs, count, nstep);
            }

            if any_worker_work {
                let mut flags = 0_u8;
                if ids.is_some() {
                    flags |= CMD_HAS_IDS;
                }
                if ctrl_slice.is_some() {
                    flags |= CMD_HAS_CTRL;
                }
                pool.dispatch(PoolCmd {
                    generation: 0,
                    task: PoolTask::Rollout,
                    nstep,
                    stage: Stage::None,
                    flags,
                    ctrl_spec,
                    ncontrol,
                });
            }
        }

        let shard0_fail = if pos0_hi > 0 {
            exec_rollout_shard0(
                self.batch_id,
                self.persistent,
                self.nstate,
                nstep,
                ids,
                0,
                pos0_hi,
                ctrl_slice,
                ctrl_spec,
                ncontrol,
                &self.rollout_descs,
                records,
                &self.model,
                &self.ext_models,
                &mut self.own_model0,
                &self.expanded,
                &self.scalars,
                &mut self.data0,
                &mut self.current0,
                &mut self.state,
                &mut self.warning,
                &mut self.status,
                &mut self.errors,
                &mut self.outputs,
            )
        } else {
            0
        };
        if shard0_fail > 0 {
            self.has_any_error = true;
        }

        #[cfg(not(target_arch = "wasm32"))]
        let worker_fail = if any_worker_work && let Some(pool) = &self.pool {
            pool.wait_done();
            let mut failed = 0_usize;
            for shard_arc in &pool.shards {
                let shard = lock_unpoison(shard_arc);
                if shard.pos_lo == shard.pos_hi {
                    continue;
                }
                failed += copy_back_shard_common(
                    &shard,
                    ids,
                    self.nstate,
                    &mut self.state,
                    &mut self.warning,
                    &mut self.status,
                    &mut self.errors,
                    &mut self.outputs,
                    &mut self.has_any_error,
                );
                copy_back_shard_records(&shard, ids, nstep, records);
            }
            failed
        } else {
            0
        };
        #[cfg(target_arch = "wasm32")]
        let worker_fail = 0_usize;

        let total_fail = shard0_fail + worker_fail;
        if self.has_any_error && total_fail == 0 {
            self.has_any_error = self.errors.iter().any(|e| !e.is_empty());
        }

        Ok(total_fail)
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

        let (sim_ranges, pos_ranges) = partition_static_shards(ids, self.nsim, self.nthread);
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
                self.own_model0.as_mut(),
                &mut self.data0,
                state_chunks.into_iter().next().expect("chunk 0"),
                warning_chunks.into_iter().next().expect("chunk 0"),
                status_chunks.into_iter().next().expect("chunk 0"),
                error_chunks.into_iter().next().expect("chunk 0"),
                &mut self.current0,
            );
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let pool = self.pool.as_ref().expect("worker pool when p >= 2");
                let mut state_iter = state_chunks.into_iter();
                let mut warn_iter = warning_chunks.into_iter();
                let mut status_iter = status_chunks.into_iter();
                let mut err_iter = error_chunks.into_iter();

                let state0 = state_iter.next().expect("chunk 0");
                let warn0 = warn_iter.next().expect("chunk 0");
                let status0 = status_iter.next().expect("chunk 0");
                let err0 = err_iter.next().expect("chunk 0");

                let own0 = self.own_model0.as_mut();
                let data0 = &mut self.data0;
                let cur0 = &mut self.current0;
                let sim_range0 = sim_ranges[0];
                let pos_range0 = pos_ranges[0];

                let items: Vec<_> = pool
                    .shards
                    .iter()
                    .enumerate()
                    .zip(state_iter)
                    .zip(warn_iter)
                    .zip(status_iter)
                    .zip(err_iter)
                    .collect();

                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(items.len());
                    for (((((w, shard_arc), ss), ws), st), es) in items {
                        let sr = sim_ranges[w + 1];
                        let pr = pos_ranges[w + 1];
                        if pr.0 == pr.1 {
                            continue;
                        }
                        handles.push(scope.spawn(move || {
                            let mut shard = lock_unpoison(shard_arc);
                            let WorkerShard {
                                own_model,
                                data,
                                current,
                                ..
                            } = &mut *shard;
                            run_chunk(sr, pr, own_model.as_mut(), data, ss, ws, st, es, current);
                        }));
                    }
                    if pos_range0.0 < pos_range0.1 {
                        run_chunk(
                            sim_range0, pos_range0, own0, data0, state0, warn0, status0, err0, cur0,
                        );
                    }
                    for h in handles {
                        h.join().expect("batch worker thread");
                    }
                });
            }
        }

        let nfail = self.count_failures(ids);
        if nfail > 0 {
            self.has_any_error = true;
        } else if self.has_any_error {
            self.has_any_error = self.errors.iter().any(|e| !e.is_empty());
        }
        Ok(nfail)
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
        if dst.nbuffer != self.data0[0].nbuffer || dst.narena != self.data0[0].narena {
            return Err(BatchError::InvalidArgument(
                "get_data: data sizes differ from the batch's".to_owned(),
            ));
        }
        if self.persistent {
            if sim < self.shard0_hi {
                dst.clone_from(&self.data0[sim]);
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                if let Some(pool) = &self.pool {
                    let (t, local_i) = shard_of_sim(self.nsim, self.nthread, sim);
                    let shard = lock_unpoison(&pool.shards[t - 1]);
                    dst.clone_from(&shard.data[local_i]);
                }
            }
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
    ) -> usize {
        let n = ids.map_or(self.nsim, <[usize]>::len);
        if n == 0 {
            return 0;
        }

        let pos0_hi = ids.map_or(self.shard0_hi, |sel| {
            sel.partition_point(|&id| id < self.shard0_hi)
        });

        #[cfg(not(target_arch = "wasm32"))]
        let mut any_worker_work = false;

        #[cfg(not(target_arch = "wasm32"))]
        if let Some(pool) = &self.pool {
            let mut cursor = pos0_hi;
            let copy_in_state = op != BatchOp::Reset;
            for shard_arc in &pool.shards {
                let mut shard = lock_unpoison(shard_arc);
                let has_work = prepare_shard_common(
                    &mut shard,
                    ids,
                    &mut cursor,
                    copy_in_state,
                    self.nstate,
                    &self.state,
                    &self.warning,
                    &self.expanded,
                );
                if !has_work {
                    continue;
                }
                any_worker_work = true;
                if let Some(ks) = keys {
                    let pos_lo = shard.pos_lo;
                    let pos_hi = shard.pos_hi;
                    shard.keys_buf.clear();
                    shard.keys_buf.extend_from_slice(&ks[pos_lo..pos_hi]);
                }
            }

            if any_worker_work {
                let mut flags = 0_u8;
                if ids.is_some() {
                    flags |= CMD_HAS_IDS;
                }
                if keys.is_some() {
                    flags |= CMD_HAS_KEYS;
                }
                pool.dispatch(PoolCmd {
                    generation: 0,
                    task: PoolTask::Op(op),
                    nstep,
                    stage,
                    flags,
                    ctrl_spec: StateSpec::from_bits_retain(0),
                    ncontrol: 0,
                });
            }
        }

        let shard0_fail = if pos0_hi > 0 {
            exec_op_shard0(
                self.batch_id,
                self.persistent,
                self.nstate,
                self.input_adr,
                self.input_end,
                op,
                nstep,
                stage,
                ids,
                keys,
                0,
                pos0_hi,
                &self.model,
                &self.ext_models,
                &mut self.own_model0,
                &mut self.expanded,
                &self.scalars,
                &mut self.data0,
                &mut self.current0,
                &mut self.loaded0,
                &mut self.state,
                &mut self.warning,
                &mut self.status,
                &mut self.errors,
                &mut self.outputs,
            )
        } else {
            0
        };
        if shard0_fail > 0 {
            self.has_any_error = true;
        }

        #[cfg(not(target_arch = "wasm32"))]
        let worker_fail = if any_worker_work && let Some(pool) = &self.pool {
            pool.wait_done();
            let mut failed = 0_usize;
            for shard_arc in &pool.shards {
                let shard = lock_unpoison(shard_arc);
                if shard.pos_lo == shard.pos_hi {
                    continue;
                }
                failed += copy_back_shard_common(
                    &shard,
                    ids,
                    self.nstate,
                    &mut self.state,
                    &mut self.warning,
                    &mut self.status,
                    &mut self.errors,
                    &mut self.outputs,
                    &mut self.has_any_error,
                );
            }
            failed
        } else {
            0
        };
        #[cfg(target_arch = "wasm32")]
        let worker_fail = 0_usize;

        let total_fail = shard0_fail + worker_fail;
        if self.has_any_error && total_fail == 0 {
            self.has_any_error = self.errors.iter().any(|e| !e.is_empty());
        }

        total_fail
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
        if self.own_model0.is_none() {
            self.own_model0 = Some(self.model.clone());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(pool) = &self.pool {
            for shard_arc in &pool.shards {
                let mut shard = lock_unpoison(shard_arc);
                if shard.own_model.is_none() {
                    shard.own_model = Some(self.model.clone());
                }
            }
        }

        let (sim_ranges, pos_ranges) = partition_static_shards(ids, self.nsim, self.nthread);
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
            let own0 = self.own_model0.as_mut().expect("own_model0");
            let d0 = if persistent {
                self.scratch0.as_mut().expect("scratch0")
            } else {
                &mut self.data0[0]
            };
            run_chunk(
                sim_ranges[0],
                pos_ranges[0],
                own0,
                d0,
                &mut expanded_chunks.remove(0),
                scalar_chunks.into_iter().next().expect("chunk 0"),
                status_chunks.into_iter().next().expect("chunk 0"),
                error_chunks.into_iter().next().expect("chunk 0"),
                &mut self.current0,
            );
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let pool = self.pool.as_ref().expect("worker pool when p >= 2");
                let mut exp_iter = expanded_chunks.into_iter();
                let mut sc_iter = scalar_chunks.into_iter();
                let mut st_iter = status_chunks.into_iter();
                let mut err_iter = error_chunks.into_iter();

                let mut exp0 = exp_iter.next().expect("chunk 0");
                let scalars0 = sc_iter.next().expect("chunk 0");
                let status0 = st_iter.next().expect("chunk 0");
                let err0 = err_iter.next().expect("chunk 0");

                let own0 = self.own_model0.as_mut().expect("own_model0");
                let d0 = if persistent {
                    self.scratch0.as_mut().expect("scratch0")
                } else {
                    &mut self.data0[0]
                };
                let cur0 = &mut self.current0;
                let sim_range0 = sim_ranges[0];
                let pos_range0 = pos_ranges[0];

                let items: Vec<_> = pool
                    .shards
                    .iter()
                    .enumerate()
                    .zip(exp_iter)
                    .zip(sc_iter)
                    .zip(st_iter)
                    .zip(err_iter)
                    .collect();

                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(items.len());
                    for (((((w, shard_arc), mut ex), sc), st), es) in items {
                        let sr = sim_ranges[w + 1];
                        let pr = pos_ranges[w + 1];
                        if pr.0 == pr.1 {
                            continue;
                        }
                        handles.push(scope.spawn(move || {
                            let mut shard = lock_unpoison(shard_arc);
                            let WorkerShard {
                                own_model,
                                data,
                                scratch_data,
                                current,
                                ..
                            } = &mut *shard;
                            let own = own_model.as_mut().expect("shard own_model");
                            let d = if persistent {
                                scratch_data.as_mut().expect("shard scratch_data")
                            } else {
                                &mut data[0]
                            };
                            run_chunk(sr, pr, own, d, &mut ex, sc, st, es, current);
                        }));
                    }
                    if pos_range0.0 < pos_range0.1 {
                        run_chunk(
                            sim_range0, pos_range0, own0, d0, &mut exp0, scalars0, status0, err0,
                            cur0,
                        );
                    }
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

// ------------------------------------ Shard 0 & Worker Helpers -----------------------------------

fn expanded_matches_applied_at(expanded: &[ExpandedSlot], row_idx: usize) -> bool {
    for slot in expanded {
        if let Some(ref app) = slot.applied
            && slot.buf.row_differs_from(app, row_idx, slot.meta.size)
        {
            return false;
        }
    }
    true
}

#[cfg(not(target_arch = "wasm32"))]
fn shard_expanded_matches_applied(
    expanded_bufs: &[(ModelFieldMeta, FieldData)],
    applied_bufs: &[FieldData],
    row_idx: usize,
) -> bool {
    for ((meta, expanded_buf), applied_buf) in expanded_bufs.iter().zip(applied_bufs) {
        if expanded_buf.row_differs_from(applied_buf, row_idx, meta.size) {
            return false;
        }
    }
    true
}

fn state_matches_for_continuation(
    m: &MjModel,
    d: &MjData,
    row: &[Real],
    loaded: &mut [Real],
    input_adr: usize,
    input_end: usize,
    nstate: usize,
) -> bool {
    d.get_state_into(m, loaded, StateSpec::INTEGRATION)
        .expect("valid integration state");
    let asleep = (m.opt.enableflags & EnableFlags::SLEEP.bits().cast_signed()) != 0
        && i64::from(d.ntree_awake) < m.ntree;
    let end = if asleep {
        input_adr + usize::try_from(m.nu).unwrap_or(0)
    } else {
        input_end
    };
    let head_eq = loaded[..input_adr]
        .iter()
        .zip(&row[..input_adr])
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let tail_eq = loaded[end..nstate]
        .iter()
        .zip(&row[end..nstate])
        .all(|(a, b)| a.to_bits() == b.to_bits());
    head_eq && tail_eq
}

fn run_single_op(
    op: BatchOp,
    nstep: usize,
    stage: Stage,
    m: &MjModel,
    d: &mut MjData,
    row: &mut [Real],
    warn_row: &mut [MjWarningStat],
    key: Option<usize>,
    continues: bool,
) {
    if op == BatchOp::Reset {
        if let Some(k) = key {
            reset_data_keyframe(m, d, k);
        } else {
            reset_data(m, d);
        }
    } else {
        d.set_state(m, row, StateSpec::INTEGRATION)
            .expect("valid integration state");
        d.warning.copy_from_slice(warn_row);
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
    warn_row.copy_from_slice(&d.warning);
}

fn record_field_substep(
    d: &MjData,
    meta: DataFieldMeta,
    buf: &mut FieldData,
    rec_row: usize,
    stopped: bool,
) {
    let mut slice = buf.as_slice_mut();
    if stopped {
        slice.copy_row_from_prev(rec_row, rec_row - 1, meta.size);
    } else {
        copy_data_field_out(d, meta, &mut slice, rec_row);
    }
}

fn record_state_substep(
    m: &MjModel,
    d: &MjData,
    spec: StateSpec,
    row_len: usize,
    buf: &mut [Real],
    rec_row: usize,
    stopped: bool,
) {
    if row_len == 0 {
        return;
    }
    if stopped {
        let prev_lo = (rec_row - 1) * row_len;
        buf.copy_within(prev_lo..prev_lo + row_len, rec_row * row_len);
    } else {
        d.get_state_into(
            m,
            &mut buf[rec_row * row_len..(rec_row + 1) * row_len],
            spec,
        )
        .expect("valid rollout state spec");
    }
}

/// Execute `step` / `forward` / `reset` in-place for shard 0 (`0..shard0_hi`) with zero copies
/// and zero heap allocations.
fn exec_op_shard0(
    batch_id: u64,
    persistent: bool,
    nstate: usize,
    input_adr: usize,
    input_end: usize,
    op: BatchOp,
    nstep: usize,
    stage: Stage,
    ids: Option<&[usize]>,
    keys: Option<&[Option<usize>]>,
    pos_lo: usize,
    pos_hi: usize,
    template: &MjModel,
    ext_models: &[Arc<MjModel>],
    own_model0: &mut Option<MjModel>,
    expanded: &mut [ExpandedSlot],
    scalars: &[SetConstScalars],
    data0: &mut [MjData],
    current0: &mut [bool],
    loaded0: &mut [Real],
    state: &mut [Real],
    warning: &mut [MjWarningStat],
    status: &mut [i32],
    errors: &mut [String],
    outputs: &mut [OutputSlot],
) -> usize {
    let _guard = ActiveBatchGuard::enter(batch_id);
    let sleep_or_ipc = (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed();
    let mut nfail = 0_usize;

    for j in pos_lo..pos_hi {
        let i = ids.map_or(j, |s| s[j]);
        status[i] = 0;

        let d = if persistent {
            &mut data0[i]
        } else {
            &mut data0[0]
        };
        let key = keys.and_then(|ks| ks[j]);

        let res = catch_unwind(AssertUnwindSafe(|| {
            let m: &MjModel = if !ext_models.is_empty() {
                &ext_models[i]
            } else if !expanded.is_empty()
                && let Some(own) = own_model0.as_mut()
            {
                for slot in &*expanded {
                    copy_model_field_in(own, slot.meta, slot.buf.as_slice(), i);
                }
                scalars[i].apply(own);
                own
            } else {
                template
            };

            assert_runtime_persistent(persistent, m, sleep_or_ipc);

            let row = &mut state[i * nstate..(i + 1) * nstate];
            let warn_row = &mut warning[i * MJ_NWARNING..(i + 1) * MJ_NWARNING];
            let continues = op == BatchOp::Step
                && persistent
                && current0[i]
                && m.opt.integrator != (Integrator::Rk4 as i32)
                && m.callbacks.is_empty()
                && expanded_matches_applied_at(expanded, i)
                && state_matches_for_continuation(m, d, row, loaded0, input_adr, input_end, nstate);

            run_single_op(op, nstep, stage, m, d, row, warn_row, key, continues);

            for out in &mut *outputs {
                let mut slice = out.buf.as_slice_mut();
                copy_data_field_out(d, out.meta, &mut slice, i);
            }
            if persistent {
                let is_cur = (stage as i32) >= (Stage::Vel as i32);
                current0[i] = is_cur;
                if is_cur {
                    for slot in &mut *expanded {
                        if let Some(app) = &mut slot.applied {
                            app.copy_range_from(
                                i * slot.meta.size,
                                &slot.buf,
                                i * slot.meta.size,
                                slot.meta.size,
                            );
                        }
                    }
                }
            }
        }));

        match res {
            Ok(()) => {
                if !errors[i].is_empty() {
                    errors[i].clear();
                }
            }
            Err(payload) => {
                let reset_m: &MjModel = if !ext_models.is_empty() {
                    &ext_models[i]
                } else if let Some(own) = own_model0.as_ref() {
                    own
                } else {
                    template
                };
                reset_data(reset_m, d);
                if persistent {
                    current0[i] = false;
                }
                status[i] = 1;
                errors[i] = panic_to_string(&*payload);
                nfail += 1;
            }
        }
    }
    nfail
}

/// Execute `rollout` in-place for shard 0 (`0..shard0_hi`) with zero copies and zero heap
/// allocations.
fn exec_rollout_shard0(
    batch_id: u64,
    persistent: bool,
    nstate: usize,
    nstep: usize,
    ids: Option<&[usize]>,
    pos_lo: usize,
    pos_hi: usize,
    ctrl_slice: Option<&[Real]>,
    ctrl_spec: StateSpec,
    ncontrol: usize,
    rollout_descs: &[RecordDesc],
    records: &mut [BatchRecord<'_>],
    template: &MjModel,
    ext_models: &[Arc<MjModel>],
    own_model0: &mut Option<MjModel>,
    expanded: &[ExpandedSlot],
    scalars: &[SetConstScalars],
    data0: &mut [MjData],
    current0: &mut [bool],
    state: &mut [Real],
    warning: &mut [MjWarningStat],
    status: &mut [i32],
    errors: &mut [String],
    outputs: &mut [OutputSlot],
) -> usize {
    let _guard = ActiveBatchGuard::enter(batch_id);
    let sleep_or_ipc = (EnableFlags::SLEEP | EnableFlags::IPC).bits().cast_signed();
    let mut nfail = 0_usize;

    for j in pos_lo..pos_hi {
        let i = ids.map_or(j, |s| s[j]);
        status[i] = 0;

        let d = if persistent {
            &mut data0[i]
        } else {
            &mut data0[0]
        };

        let res = catch_unwind(AssertUnwindSafe(|| {
            let m: &MjModel = if !ext_models.is_empty() {
                &ext_models[i]
            } else if !expanded.is_empty()
                && let Some(own) = own_model0.as_mut()
            {
                for slot in expanded {
                    copy_model_field_in(own, slot.meta, slot.buf.as_slice(), i);
                }
                scalars[i].apply(own);
                own
            } else {
                template
            };

            assert_runtime_persistent(persistent, m, sleep_or_ipc);

            let row = &mut state[i * nstate..(i + 1) * nstate];
            let warn_row = &mut warning[i * MJ_NWARNING..(i + 1) * MJ_NWARNING];
            d.set_state(m, row, StateSpec::INTEGRATION)
                .expect("valid integration state");
            d.warning.copy_from_slice(warn_row);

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
                let rec_row = j * nstep + k;
                for (desc, rec) in rollout_descs.iter().zip(records.iter_mut()) {
                    match (desc, rec) {
                        (RecordDesc::Field { meta }, BatchRecord::Field { buf, .. }) => {
                            record_field_substep(d, *meta, buf, rec_row, stopped);
                        }
                        (RecordDesc::State { spec, row_len }, BatchRecord::State { buf, .. }) => {
                            record_state_substep(m, d, *spec, *row_len, buf, rec_row, stopped);
                        }
                        _ => unreachable!("rollout_descs matches records"),
                    }
                }
                stopped = stopped || warning_count(d) > init_warnings;
            }

            d.get_state_into(m, row, StateSpec::INTEGRATION)
                .expect("valid integration state");
            warn_row.copy_from_slice(&d.warning);
            for out in &mut *outputs {
                let mut slice = out.buf.as_slice_mut();
                copy_data_field_out(d, out.meta, &mut slice, i);
            }
            if persistent {
                current0[i] = false;
            }
        }));

        match res {
            Ok(()) => {
                if !errors[i].is_empty() {
                    errors[i].clear();
                }
            }
            Err(payload) => {
                let reset_m: &MjModel = if !ext_models.is_empty() {
                    &ext_models[i]
                } else if let Some(own) = own_model0.as_ref() {
                    own
                } else {
                    template
                };
                reset_data(reset_m, d);
                if persistent {
                    current0[i] = false;
                }
                status[i] = 1;
                errors[i] = panic_to_string(&*payload);
                nfail += 1;
            }
        }
    }
    nfail
}

#[cfg(not(target_arch = "wasm32"))]
fn prepare_shard_common(
    shard: &mut WorkerShard,
    ids: Option<&[usize]>,
    cursor: &mut usize,
    copy_in_state: bool,
    nstate: usize,
    state: &[Real],
    warning: &[MjWarningStat],
    expanded: &[ExpandedSlot],
) -> bool {
    let sim_lo = shard.sim_lo;
    let sim_hi = shard.sim_hi;
    let shard_len = sim_hi - sim_lo;
    let (pos_lo, pos_hi) = if let Some(sel) = ids {
        let lo = *cursor;
        let hi = lo + sel[lo..].partition_point(|&id| id < sim_hi);
        *cursor = hi;
        (lo, hi)
    } else {
        (sim_lo, sim_hi)
    };
    shard.pos_lo = pos_lo;
    shard.pos_hi = pos_hi;
    shard.fail_count = 0;
    if pos_lo == pos_hi {
        return false;
    }

    if let Some(sel) = ids {
        shard.ids_buf.clear();
        shard.ids_buf.extend_from_slice(&sel[pos_lo..pos_hi]);
    }

    if copy_in_state {
        if let Some(sel) = ids {
            for &i in &sel[pos_lo..pos_hi] {
                let local_i = i - sim_lo;
                if nstate > 0 {
                    shard.state_buf[local_i * nstate..(local_i + 1) * nstate]
                        .copy_from_slice(&state[i * nstate..(i + 1) * nstate]);
                }
                shard.warning_buf[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING]
                    .copy_from_slice(&warning[i * MJ_NWARNING..(i + 1) * MJ_NWARNING]);
            }
        } else {
            if nstate > 0 {
                shard.state_buf[..shard_len * nstate]
                    .copy_from_slice(&state[sim_lo * nstate..sim_hi * nstate]);
            }
            shard.warning_buf[..shard_len * MJ_NWARNING]
                .copy_from_slice(&warning[sim_lo * MJ_NWARNING..sim_hi * MJ_NWARNING]);
        }
    }

    for (slot_idx, slot) in expanded.iter().enumerate() {
        let sz = slot.meta.size;
        if sz == 0 {
            continue;
        }
        if let Some(sel) = ids {
            for &i in &sel[pos_lo..pos_hi] {
                let local_i = i - sim_lo;
                shard.expanded_bufs[slot_idx].1.copy_range_from(
                    local_i * sz,
                    &slot.buf,
                    i * sz,
                    sz,
                );
            }
        } else {
            shard.expanded_bufs[slot_idx].1.copy_range_from(
                0,
                &slot.buf,
                sim_lo * sz,
                shard_len * sz,
            );
        }
    }

    true
}

#[cfg(not(target_arch = "wasm32"))]
fn prepare_shard_records(
    shard: &mut WorkerShard,
    rollout_descs: &[RecordDesc],
    count: usize,
    nstep: usize,
) {
    shard.rec_active_len = rollout_descs.len();
    for (r, &desc) in rollout_descs.iter().enumerate() {
        match desc {
            RecordDesc::Field { meta } => {
                let needed = count * nstep * meta.size;
                if r < shard.rec_bufs.len() {
                    match &mut shard.rec_bufs[r] {
                        ShardRecordBuf::Field {
                            meta: slot_meta,
                            buf,
                        } if buf.kind() == meta.kind => {
                            *slot_meta = meta;
                            buf.ensure_len(needed);
                        }
                        slot => {
                            *slot = ShardRecordBuf::Field {
                                meta,
                                buf: FieldData::zeros(meta.kind, needed),
                            };
                        }
                    }
                } else {
                    shard.rec_bufs.push(ShardRecordBuf::Field {
                        meta,
                        buf: FieldData::zeros(meta.kind, needed),
                    });
                }
            }
            RecordDesc::State { spec, row_len } => {
                let needed = count * nstep * row_len;
                if r < shard.rec_bufs.len() {
                    match &mut shard.rec_bufs[r] {
                        ShardRecordBuf::State {
                            spec: slot_spec,
                            row_len: slot_rlen,
                            buf,
                        } => {
                            *slot_spec = spec;
                            *slot_rlen = row_len;
                            if buf.len() < needed {
                                buf.resize(needed, 0.0 as Real);
                            }
                        }
                        slot @ ShardRecordBuf::Field { .. } => {
                            *slot = ShardRecordBuf::State {
                                spec,
                                row_len,
                                buf: vec![0.0 as Real; needed],
                            };
                        }
                    }
                } else {
                    shard.rec_bufs.push(ShardRecordBuf::State {
                        spec,
                        row_len,
                        buf: vec![0.0 as Real; needed],
                    });
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn copy_back_shard_common(
    shard: &WorkerShard,
    ids: Option<&[usize]>,
    nstate: usize,
    state: &mut [Real],
    warning: &mut [MjWarningStat],
    status: &mut [i32],
    errors: &mut [String],
    outputs: &mut [OutputSlot],
    has_any_error: &mut bool,
) -> usize {
    let sim_lo = shard.sim_lo;
    let sim_hi = shard.sim_hi;
    let shard_len = sim_hi - sim_lo;

    if ids.is_none() && shard.fail_count == 0 {
        if nstate > 0 {
            state[sim_lo * nstate..sim_hi * nstate]
                .copy_from_slice(&shard.state_buf[..shard_len * nstate]);
        }
        warning[sim_lo * MJ_NWARNING..sim_hi * MJ_NWARNING]
            .copy_from_slice(&shard.warning_buf[..shard_len * MJ_NWARNING]);
        status[sim_lo..sim_hi].fill(0);
        if *has_any_error {
            for e in &mut errors[sim_lo..sim_hi] {
                if !e.is_empty() {
                    e.clear();
                }
            }
        }
        for (out_idx, out) in outputs.iter_mut().enumerate() {
            let sz = out.meta.size;
            if sz > 0 {
                out.buf.copy_range_from(
                    sim_lo * sz,
                    &shard.output_bufs[out_idx].1,
                    0,
                    shard_len * sz,
                );
            }
        }
    } else {
        let count = shard.pos_hi - shard.pos_lo;
        for local_j in 0..count {
            let i = ids.map_or(sim_lo + local_j, |sel| sel[shard.pos_lo + local_j]);
            let local_i = i - sim_lo;
            let st = shard.status_buf[local_i];
            status[i] = st;
            if st == 0 {
                if nstate > 0 {
                    state[i * nstate..(i + 1) * nstate].copy_from_slice(
                        &shard.state_buf[local_i * nstate..(local_i + 1) * nstate],
                    );
                }
                warning[i * MJ_NWARNING..(i + 1) * MJ_NWARNING].copy_from_slice(
                    &shard.warning_buf[local_i * MJ_NWARNING..(local_i + 1) * MJ_NWARNING],
                );
                if *has_any_error && !errors[i].is_empty() {
                    errors[i].clear();
                }
                for (out_idx, out) in outputs.iter_mut().enumerate() {
                    let sz = out.meta.size;
                    if sz > 0 {
                        out.buf.copy_range_from(
                            i * sz,
                            &shard.output_bufs[out_idx].1,
                            local_i * sz,
                            sz,
                        );
                    }
                }
            } else {
                errors[i].clone_from(&shard.error_buf[local_i]);
                *has_any_error = true;
            }
        }
    }

    shard.fail_count
}

#[cfg(not(target_arch = "wasm32"))]
fn copy_back_shard_records(
    shard: &WorkerShard,
    ids: Option<&[usize]>,
    nstep: usize,
    records: &mut [BatchRecord<'_>],
) {
    let pos_lo = shard.pos_lo;
    let count = shard.pos_hi - pos_lo;
    let active_recs = &shard.rec_bufs[..shard.rec_active_len];

    if shard.fail_count == 0 {
        for (src_rec, dst_rec) in active_recs.iter().zip(records.iter_mut()) {
            match (src_rec, dst_rec) {
                (
                    ShardRecordBuf::Field { meta, buf: src_buf },
                    BatchRecord::Field { buf: dst_buf, .. },
                ) => {
                    let total = count * nstep * meta.size;
                    dst_buf.copy_range_from(pos_lo * nstep * meta.size, src_buf, 0, total);
                }
                (
                    ShardRecordBuf::State {
                        row_len,
                        buf: src_buf,
                        ..
                    },
                    BatchRecord::State { buf: dst_buf, .. },
                ) => {
                    let total = count * nstep * *row_len;
                    if total > 0 {
                        let dst_lo = pos_lo * nstep * *row_len;
                        dst_buf[dst_lo..dst_lo + total].copy_from_slice(&src_buf[..total]);
                    }
                }
                _ => unreachable!("shard rec_bufs matches records"),
            }
        }
    } else {
        let sim_lo = shard.sim_lo;
        for local_j in 0..count {
            let j = pos_lo + local_j;
            let i = ids.map_or(sim_lo + local_j, |sel| sel[j]);
            let local_i = i - sim_lo;
            if shard.status_buf[local_i] != 0 {
                continue;
            }
            for (src_rec, dst_rec) in active_recs.iter().zip(records.iter_mut()) {
                match (src_rec, dst_rec) {
                    (
                        ShardRecordBuf::Field { meta, buf: src_buf },
                        BatchRecord::Field { buf: dst_buf, .. },
                    ) => {
                        let stride = nstep * meta.size;
                        dst_buf.copy_range_from(j * stride, src_buf, local_j * stride, stride);
                    }
                    (
                        ShardRecordBuf::State {
                            row_len,
                            buf: src_buf,
                            ..
                        },
                        BatchRecord::State { buf: dst_buf, .. },
                    ) => {
                        let stride = nstep * *row_len;
                        if stride > 0 {
                            dst_buf[j * stride..(j + 1) * stride].copy_from_slice(
                                &src_buf[local_j * stride..(local_j + 1) * stride],
                            );
                        }
                    }
                    _ => unreachable!("shard rec_bufs matches records"),
                }
            }
        }
    }
}

/// Partition `0..nsim` by static shard boundaries and map sorted `ids` into per-shard position
/// intervals covering `0..n`.
fn partition_static_shards(ids: Option<&[usize]>, nsim: usize, nthread: usize) -> PartitionRanges {
    let p = if cfg!(target_arch = "wasm32") {
        1
    } else {
        nthread
    };
    let mut sim_ranges = Vec::with_capacity(p);
    let mut pos_ranges = Vec::with_capacity(p);
    let mut cursor = 0_usize;
    for t in 0..p {
        let (sim_lo, sim_hi) = shard_bounds(nsim, p, t);
        let (pos_lo, pos_hi) = if let Some(sel) = ids {
            let lo = cursor;
            let hi = lo + sel[lo..].partition_point(|&id| id < sim_hi);
            cursor = hi;
            (lo, hi)
        } else {
            (sim_lo, sim_hi)
        };
        sim_ranges.push((sim_lo, sim_hi));
        pos_ranges.push((pos_lo, pos_hi));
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

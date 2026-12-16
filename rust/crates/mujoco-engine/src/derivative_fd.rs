// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Finite-difference derivatives of smooth forces, simulation stepping, and inverse dynamics
//! (`mjd_passive_velFD`, `mjd_smooth_velFD`, `mjd_stepFD`, `mjd_transitionFD`, `mjd_inverseFD`;
//! `src/engine/engine_derivative_fd.h` and `src/engine/engine_derivative_fd.c` port).

#![forbid(unsafe_code)]
#![allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use core::fmt;

use mujoco_types::{
    DisableFlags, EnableFlags, Integrator, MjData, MjModel, MjSize, Real, Stage, StateError,
    StateSpec, f64_to_real,
};

use crate::core_util::{model_disabled, model_enabled};
use crate::forward::{fwd_actuation, fwd_velocity};
use crate::inverse::{inv_position, inv_velocity, inverse_skip};
use crate::math::{add, copy, scl, sub, sub_from, transpose, zero};
use crate::sensor::{energy_pos, energy_vel, sensor_pos, sensor_vel};
use crate::step::step_skip;
use crate::support::{differentiate_pos, integrate_pos};

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
const fn to_i32(i: usize) -> i32 {
    i as i32
}

#[inline]
fn mjsize_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

/// Errors returned by finite-difference derivative routines.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DerivativeFdError {
    /// Finite-difference step `eps` was non-finite or zero.
    InvalidEps,
    /// `Integrator::Rk4` is not supported by [`step_fd`], [`transition_fd`], or [`inverse_fd`].
    Rk4NotSupported,
    /// Delay history buffers (`model.nhistory > 0`) are not supported by [`step_fd`] or
    /// [`transition_fd`].
    DelaysNotSupported,
    /// Sleeping (`EnableFlags::SLEEP`) is not supported by [`step_fd`], [`transition_fd`], or
    /// [`inverse_fd`].
    SleepNotSupported,
    /// Nonzero `model.opt.noslip_iterations` is not supported by [`inverse_fd`].
    NoslipNotSupported,
    /// Sparse `qDeriv` column scatter did not match `model.D_rownnz` in [`smooth_vel_fd`].
    SparsePatternMismatch,
    /// Caller-supplied output buffer did not match the expected matrix dimensions.
    BufferLengthMismatch {
        /// Output matrix name.
        name: &'static str,
        /// Required element count.
        expected: usize,
        /// Provided slice length.
        actual: usize,
    },
    /// Saving or restoring simulation state failed.
    State(StateError),
}

impl fmt::Display for DerivativeFdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEps => write!(f, "finite-difference step eps must be finite and nonzero"),
            Self::Rk4NotSupported => write!(f, "RK4 integrator is not supported"),
            Self::DelaysNotSupported => write!(f, "delays are not supported"),
            Self::SleepNotSupported => write!(f, "sleeping is not supported"),
            Self::NoslipNotSupported => write!(f, "noslip solver is not supported"),
            Self::SparsePatternMismatch => {
                write!(f, "error in constructing FD sparse derivative")
            }
            Self::BufferLengthMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "output buffer `{name}` has length {actual}, expected {expected}"
            ),
            Self::State(err) => write!(f, "state save/restore failed: {err}"),
        }
    }
}

impl std::error::Error for DerivativeFdError {}

impl From<StateError> for DerivativeFdError {
    fn from(err: StateError) -> Self {
        Self::State(err)
    }
}

/// Optional transposed Jacobian outputs for [`step_fd`] (`mjd_stepFD`).
///
/// Each present slice is stored row-major in transposed layout relative to control-theory
/// notation (`input_dim x output_dim`):
/// - `dy_dq`: `nv x (2*nv + na)`
/// - `dy_dv`: `nv x (2*nv + na)`
/// - `dy_da`: `na x (2*nv + na)`
/// - `dy_du`: `nu x (2*nv + na)`
/// - `ds_dq`: `nv x nsensordata`
/// - `ds_dv`: `nv x nsensordata`
/// - `ds_da`: `na x nsensordata`
/// - `ds_du`: `nu x nsensordata`
#[derive(Debug, Default)]
pub struct StepFdOut<'a> {
    /// Derivative of next state `[qpos; qvel; act]` with respect to `qpos`.
    pub dy_dq: Option<&'a mut [Real]>,
    /// Derivative of next state `[qpos; qvel; act]` with respect to `qvel`.
    pub dy_dv: Option<&'a mut [Real]>,
    /// Derivative of next state `[qpos; qvel; act]` with respect to `act`.
    pub dy_da: Option<&'a mut [Real]>,
    /// Derivative of next state `[qpos; qvel; act]` with respect to `ctrl`.
    pub dy_du: Option<&'a mut [Real]>,
    /// Derivative of `sensordata` with respect to `qpos`.
    pub ds_dq: Option<&'a mut [Real]>,
    /// Derivative of `sensordata` with respect to `qvel`.
    pub ds_dv: Option<&'a mut [Real]>,
    /// Derivative of `sensordata` with respect to `act`.
    pub ds_da: Option<&'a mut [Real]>,
    /// Derivative of `sensordata` with respect to `ctrl`.
    pub ds_du: Option<&'a mut [Real]>,
}

/// Optional transposed Jacobian outputs for [`inverse_fd`] (`mjd_inverseFD`).
///
/// Each present slice is stored row-major (`input_dim x output_dim`):
/// - `df_dq`: `nv x nv`
/// - `df_dv`: `nv x nv`
/// - `df_da`: `nv x nv`
/// - `ds_dq`: `nv x nsensordata`
/// - `ds_dv`: `nv x nsensordata`
/// - `ds_da`: `nv x nsensordata`
/// - `dm_dq`: `nv x nC`
#[derive(Debug, Default)]
pub struct InverseFdOut<'a> {
    /// Derivative of `qfrc_inverse` (minus optional `qfrc_actuator`) with respect to `qpos`.
    pub df_dq: Option<&'a mut [Real]>,
    /// Derivative of `qfrc_inverse` (minus optional `qfrc_actuator`) with respect to `qvel`.
    pub df_dv: Option<&'a mut [Real]>,
    /// Derivative of `qfrc_inverse` (minus optional `qfrc_actuator`) with respect to `qacc`.
    pub df_da: Option<&'a mut [Real]>,
    /// Derivative of `sensordata` with respect to `qpos`.
    pub ds_dq: Option<&'a mut [Real]>,
    /// Derivative of `sensordata` with respect to `qvel`.
    pub ds_dv: Option<&'a mut [Real]>,
    /// Derivative of `sensordata` with respect to `qacc`.
    pub ds_da: Option<&'a mut [Real]>,
    /// Derivative of sparse mass matrix `data.M` (`nC`) with respect to `qpos`.
    pub dm_dq: Option<&'a mut [Real]>,
}

// --------------------------- Finite-differencing utility helpers ---------------------------

#[inline]
fn check_eps(eps: Real) -> Result<(), DerivativeFdError> {
    if !eps.is_finite() || eps == 0.0 {
        return Err(DerivativeFdError::InvalidEps);
    }
    Ok(())
}

#[inline]
fn check_buf(
    name: &'static str,
    buf: Option<&[Real]>,
    expected: usize,
) -> Result<(), DerivativeFdError> {
    if let Some(slice) = buf
        && slice.len() != expected
    {
        return Err(DerivativeFdError::BufferLengthMismatch {
            name,
            expected,
            actual: slice.len(),
        });
    }
    Ok(())
}

/// Extract `state = [qpos; qvel; act]` and optionally `sensordata` (`getState`).
fn get_state_and_sensor(
    model: &MjModel,
    data: &MjData,
    state: &mut [Real],
    sensordata: Option<&mut [Real]>,
) {
    let nq = mjsize_usize(model.nq);
    let nv = mjsize_usize(model.nv);
    let na = mjsize_usize(model.na);
    state[..nq].copy_from_slice(&data.qpos[..nq]);
    state[nq..nq + nv].copy_from_slice(&data.qvel[..nv]);
    state[nq + nv..nq + nv + na].copy_from_slice(&data.act[..na]);
    if let Some(out) = sensordata {
        let ns = mjsize_usize(model.nsensordata);
        out[..ns].copy_from_slice(&data.sensordata[..ns]);
    }
}

/// Restore baseline simulation state and optional IPC continuation arrays (`restoreState`).
fn restore_state(
    model: &MjModel,
    data: &mut MjData,
    fullstate: &[Real],
    restore_spec: StateSpec,
    ipc_lambda: &[Real],
    ipc_conage: &[i32],
) -> Result<(), DerivativeFdError> {
    data.set_state(model, fullstate, restore_spec)?;
    let nflexvert = ipc_lambda.len();
    if nflexvert > 0 {
        data.flexvert_lambda[..nflexvert].copy_from_slice(ipc_lambda);
        data.flexvert_conage[..nflexvert].copy_from_slice(ipc_conage);
    }
    Ok(())
}

/// Compute `dx = (x2 - x1) / h` using reciprocal multiplication matching C `diff`.
#[inline]
fn diff(dx: &mut [Real], x1: &[Real], x2: &[Real], h: Real) {
    let inv_h: Real = 1.0 / h;
    for i in 0..dx.len() {
        dx[i] = inv_h * (x2[i] - x1[i]);
    }
}

/// Finite-difference two state vectors `ds = (s2 - s1) / h` on the configuration manifold
/// (`stateDiff`).
fn state_diff(model: &MjModel, ds: &mut [Real], s1: &[Real], s2: &[Real], h: Real) {
    let nq = mjsize_usize(model.nq);
    let nv = mjsize_usize(model.nv);
    let na = mjsize_usize(model.na);

    if nq == nv {
        diff(&mut ds[..nq + nv + na], s1, s2, h);
    } else {
        differentiate_pos(model, &mut ds[..nv], h, &s1[..nq], &s2[..nq]);
        diff(
            &mut ds[nv..2 * nv + na],
            &s1[nq..nq + nv + na],
            &s2[nq..nq + nv + na],
            h,
        );
    }
}

/// Finite-difference two vectors with forward, backward, or centered scheme (`clampedDiff`).
fn clamped_diff(
    dx: &mut [Real],
    x: &[Real],
    x_plus: Option<&[Real]>,
    x_minus: Option<&[Real]>,
    h: Real,
) {
    match (x_plus, x_minus) {
        (Some(xp), None) => diff(dx, x, xp, h),
        (None, Some(xm)) => diff(dx, xm, x, h),
        (Some(xp), Some(xm)) => diff(dx, xm, xp, 2.0 * h),
        (None, None) => zero(dx),
    }
}

/// Finite-difference two state vectors with forward, backward, or centered scheme
/// (`clampedStateDiff`).
fn clamped_state_diff(
    model: &MjModel,
    ds: &mut [Real],
    s: &[Real],
    s_plus: Option<&[Real]>,
    s_minus: Option<&[Real]>,
    h: Real,
) {
    match (s_plus, s_minus) {
        (Some(sp), None) => state_diff(model, ds, s, sp, h),
        (None, Some(sm)) => state_diff(model, ds, sm, s, h),
        (Some(sp), Some(sm)) => state_diff(model, ds, sm, sp, 2.0 * h),
        (None, None) => zero(ds),
    }
}

/// Return `true` if both `x1` and `x2` lie inside `[range[0], range[1]]` (`inRange`).
#[inline]
fn in_range(x1: Real, x2: Real, range: &[Real]) -> bool {
    x1 >= range[0] && x1 <= range[1] && x2 >= range[0] && x2 <= range[1]
}

/// Compute `qfrc_inverse`, optionally evaluating actuation and subtracting `qfrc_actuator`
/// (`inverseSkip`).
fn inverse_skip_act(
    model: &MjModel,
    data: &mut MjData,
    stage: Stage,
    skipsensor: bool,
    flg_actuation: bool,
    force: &mut [Real],
) {
    let nv = mjsize_usize(model.nv);
    if flg_actuation {
        let stage_i = stage as i32;
        if stage_i < (Stage::Pos as i32) {
            inv_position(model, data);
            if !skipsensor {
                sensor_pos(model, data);
            }
            if model_enabled(model, EnableFlags::ENERGY) && !data.flg_energypos {
                energy_pos(model, data);
            }
        }
        if stage_i < (Stage::Vel as i32) {
            inv_velocity(model, data);
            if !skipsensor {
                sensor_vel(model, data);
            }
            if model_enabled(model, EnableFlags::ENERGY) && !data.flg_energyvel {
                energy_vel(model, data);
            }
        }
        fwd_actuation(model, data);
        inverse_skip(model, data, Stage::Vel, skipsensor);
        sub(
            &mut force[..nv],
            &data.qfrc_inverse[..nv],
            &data.qfrc_actuator[..nv],
        );
    } else {
        inverse_skip(model, data, stage, skipsensor);
        copy(&mut force[..nv], &data.qfrc_inverse[..nv]);
    }
}

/// Scatter one finite-differenced column `fd` into sparse `data.qDeriv` using per-row cursors
/// (`scatterDerivCol`).
fn scatter_deriv_col(model: &MjModel, data: &mut MjData, fd: &[Real], cnt: &mut [i32], col: i32) {
    let nv = mjsize_usize(model.nv);
    for j in 0..nv {
        let adr = idx(model.D_rowadr[j] + cnt[j]);
        if cnt[j] < model.D_rownnz[j] && model.D_colind[adr] == col {
            data.qDeriv[adr] = fd[j];
            cnt[j] += 1;
        }
    }
}

// --------------------------- Smooth velocity FD routines ---------------------------

/// Write forward finite-difference approximation of `d(qfrc_passive) / d(qvel)` into sparse
/// `data.qDeriv` (`mjd_passive_velFD`).
///
/// Assumes [`fwd_velocity`] has already been called on `(model, data)` so `data.qfrc_passive`
/// holds the baseline passive force vector. Restores `data.qvel` and refreshes velocity-stage
/// quantities before returning.
///
/// # Errors
/// Returns [`DerivativeFdError::InvalidEps`] if `eps` is non-finite or zero.
pub fn passive_vel_fd(
    model: &MjModel,
    data: &mut MjData,
    eps: Real,
) -> Result<(), DerivativeFdError> {
    check_eps(eps)?;

    let nv = mjsize_usize(model.nv);
    let qfrc_passive = data.qfrc_passive[..nv].to_vec();
    let mut fd = vec![0.0 as Real; nv];
    let mut cnt = vec![0_i32; nv];
    let inv_eps: Real = 1.0 / eps;

    for i in 0..nv {
        let save_qvel = data.qvel[i];

        data.qvel[i] = save_qvel + eps;
        fwd_velocity(model, data);

        data.qvel[i] = save_qvel;

        sub(&mut fd, &data.qfrc_passive[..nv], &qfrc_passive);
        let fd_copy = fd.clone();
        scl(&mut fd, &fd_copy, inv_eps);

        scatter_deriv_col(model, data, &fd, &mut cnt, to_i32(i));
    }

    fwd_velocity(model, data);
    Ok(())
}

/// Write centered finite-difference approximation of
/// `d(qfrc_actuator + qfrc_passive - qfrc_bias) / d(qvel)` into sparse `data.qDeriv`
/// (`mjd_smooth_velFD`).
///
/// Restores `data.qvel` and refreshes velocity- and actuation-stage quantities before returning.
///
/// # Errors
/// Returns [`DerivativeFdError::InvalidEps`] if `eps` is non-finite or zero, or
/// [`DerivativeFdError::SparsePatternMismatch`] if the sparse `D_rownnz` cursor check fails.
pub fn smooth_vel_fd(
    model: &MjModel,
    data: &mut MjData,
    eps: Real,
) -> Result<(), DerivativeFdError> {
    check_eps(eps)?;

    let nv = mjsize_usize(model.nv);
    let mut plus = vec![0.0 as Real; nv];
    let mut minus = vec![0.0 as Real; nv];
    let mut fd = vec![0.0 as Real; nv];
    let mut cnt = vec![0_i32; nv];
    let half_inv_eps: Real = f64_to_real(0.5) / eps;

    for i in 0..nv {
        let save_qvel = data.qvel[i];

        data.qvel[i] = save_qvel + eps;
        fwd_velocity(model, data);
        fwd_actuation(model, data);
        add(
            &mut plus,
            &data.qfrc_actuator[..nv],
            &data.qfrc_passive[..nv],
        );
        sub_from(&mut plus, &data.qfrc_bias[..nv]);

        data.qvel[i] = save_qvel - eps;
        fwd_velocity(model, data);
        fwd_actuation(model, data);
        add(
            &mut minus,
            &data.qfrc_actuator[..nv],
            &data.qfrc_passive[..nv],
        );
        sub_from(&mut minus, &data.qfrc_bias[..nv]);

        data.qvel[i] = save_qvel;

        sub(&mut fd, &plus, &minus);
        let fd_copy = fd.clone();
        scl(&mut fd, &fd_copy, half_inv_eps);

        scatter_deriv_col(model, data, &fd, &mut cnt, to_i32(i));
    }

    fwd_velocity(model, data);
    fwd_actuation(model, data);

    for (&c, &nnz) in cnt.iter().zip(model.D_rownnz.iter()).take(nv) {
        if c != nnz {
            return Err(DerivativeFdError::SparsePatternMismatch);
        }
    }

    Ok(())
}

// --------------------------- Step & transition FD routines ---------------------------

struct StepFdCtx {
    restore_spec: StateSpec,
    skipsensor: bool,
    eps: Real,
    fullstate: Vec<Real>,
    ipc_lambda: Vec<Real>,
    ipc_conage: Vec<i32>,
    next: Vec<Real>,
    sensor: Vec<Real>,
    next_plus: Vec<Real>,
    next_minus: Vec<Real>,
    sensor_plus: Vec<Real>,
    sensor_minus: Vec<Real>,
}

impl StepFdCtx {
    fn step_and_capture_baseline(
        &mut self,
        model: &MjModel,
        data: &mut MjData,
    ) -> Result<(), DerivativeFdError> {
        step_skip(model, data, Stage::None, self.skipsensor);
        let sensor_opt = if self.skipsensor {
            None
        } else {
            Some(self.sensor.as_mut_slice())
        };
        get_state_and_sensor(model, data, &mut self.next, sensor_opt);
        restore_state(
            model,
            data,
            &self.fullstate,
            self.restore_spec,
            &self.ipc_lambda,
            &self.ipc_conage,
        )
    }

    fn step_and_capture_plus(
        &mut self,
        model: &MjModel,
        data: &mut MjData,
        skipstage: Stage,
    ) -> Result<(), DerivativeFdError> {
        step_skip(model, data, skipstage, self.skipsensor);
        let sensor_opt = if self.skipsensor {
            None
        } else {
            Some(self.sensor_plus.as_mut_slice())
        };
        get_state_and_sensor(model, data, &mut self.next_plus, sensor_opt);
        restore_state(
            model,
            data,
            &self.fullstate,
            self.restore_spec,
            &self.ipc_lambda,
            &self.ipc_conage,
        )
    }

    fn step_and_capture_minus(
        &mut self,
        model: &MjModel,
        data: &mut MjData,
        skipstage: Stage,
    ) -> Result<(), DerivativeFdError> {
        step_skip(model, data, skipstage, self.skipsensor);
        let sensor_opt = if self.skipsensor {
            None
        } else {
            Some(self.sensor_minus.as_mut_slice())
        };
        get_state_and_sensor(model, data, &mut self.next_minus, sensor_opt);
        restore_state(
            model,
            data,
            &self.fullstate,
            self.restore_spec,
            &self.ipc_lambda,
            &self.ipc_conage,
        )
    }

    fn diff_step_row(
        &self,
        model: &MjModel,
        dy: Option<&mut [Real]>,
        ds: Option<&mut [Real]>,
        i: usize,
        has_plus: bool,
        has_minus: bool,
    ) {
        if let Some(dy_buf) = dy {
            let ndx = 2 * mjsize_usize(model.nv) + mjsize_usize(model.na);
            let row = &mut dy_buf[i * ndx..(i + 1) * ndx];
            clamped_state_diff(
                model,
                row,
                &self.next,
                has_plus.then_some(self.next_plus.as_slice()),
                has_minus.then_some(self.next_minus.as_slice()),
                self.eps,
            );
        }
        if let Some(ds_buf) = ds {
            let ns = mjsize_usize(model.nsensordata);
            let row = &mut ds_buf[i * ns..(i + 1) * ns];
            clamped_diff(
                row,
                &self.sensor,
                has_plus.then_some(self.sensor_plus.as_slice()),
                has_minus.then_some(self.sensor_minus.as_slice()),
                self.eps,
            );
        }
    }
}

/// Finite-differenced Jacobians of `(next_state, sensors) = step(state, control)` in transposed
/// row-major layout (`mjd_stepFD`).
///
/// Restores `FULLPHYSICS | CTRL` (plus `WARMSTART` unless disabled) and IPC continuation arrays on
/// return. When `model.callbacks.passive` is registered, control and activation perturbation
/// columns step from [`Stage::Pos`] rather than [`Stage::Vel`] so custom passive callbacks are
/// re-evaluated on every column (`D-FD-CTRL-COLUMNS`).
///
/// # Errors
/// Returns [`DerivativeFdError`] if `eps` is invalid, RK4 / delays / sleeping are active, any
/// provided output buffer has the wrong length, or state save/restore fails.
pub fn step_fd(
    model: &MjModel,
    data: &mut MjData,
    eps: Real,
    flg_centered: bool,
    mut out: StepFdOut<'_>,
) -> Result<(), DerivativeFdError> {
    if model.opt.integrator == (Integrator::Rk4 as i32) {
        return Err(DerivativeFdError::Rk4NotSupported);
    }
    if model.nhistory > 0 {
        return Err(DerivativeFdError::DelaysNotSupported);
    }
    if model_enabled(model, EnableFlags::SLEEP) {
        return Err(DerivativeFdError::SleepNotSupported);
    }
    check_eps(eps)?;

    let nq = mjsize_usize(model.nq);
    let nv = mjsize_usize(model.nv);
    let na = mjsize_usize(model.na);
    let nu = mjsize_usize(model.nu);
    let ns = mjsize_usize(model.nsensordata);
    let ndx = 2 * nv + na;

    check_buf("dy_dq", out.dy_dq.as_deref(), nv * ndx)?;
    check_buf("dy_dv", out.dy_dv.as_deref(), nv * ndx)?;
    check_buf("dy_da", out.dy_da.as_deref(), na * ndx)?;
    check_buf("dy_du", out.dy_du.as_deref(), nu * ndx)?;
    check_buf("ds_dq", out.ds_dq.as_deref(), nv * ns)?;
    check_buf("ds_dv", out.ds_dv.as_deref(), nv * ns)?;
    check_buf("ds_da", out.ds_da.as_deref(), na * ns)?;
    check_buf("ds_du", out.ds_du.as_deref(), nu * ns)?;

    let mut restore_spec = StateSpec::FULLPHYSICS | StateSpec::CTRL;
    if !model_disabled(model, DisableFlags::WARMSTART) {
        restore_spec |= StateSpec::WARMSTART;
    }

    let fullstate = data.get_state(model, restore_spec)?;
    let nflexvert = if model_enabled(model, EnableFlags::IPC) {
        mjsize_usize(model.nflexvert)
    } else {
        0
    };
    let ipc_lambda = data.flexvert_lambda[..nflexvert].to_vec();
    let ipc_conage = data.flexvert_conage[..nflexvert].to_vec();
    let ctrl = data.ctrl[..nu].to_vec();

    let skipsensor =
        out.ds_dq.is_none() && out.ds_dv.is_none() && out.ds_da.is_none() && out.ds_du.is_none();

    let state_len = nq + nv + na;
    let sensor_len = if skipsensor { 0 } else { ns };

    let mut ctx = StepFdCtx {
        restore_spec,
        skipsensor,
        eps,
        fullstate,
        ipc_lambda,
        ipc_conage,
        next: vec![0.0 as Real; state_len],
        sensor: vec![0.0 as Real; sensor_len],
        next_plus: vec![0.0 as Real; state_len],
        next_minus: vec![0.0 as Real; state_len],
        sensor_plus: vec![0.0 as Real; sensor_len],
        sensor_minus: vec![0.0 as Real; sensor_len],
    };

    // Baseline step, capture output, and restore state.
    ctx.step_and_capture_baseline(model, data)?;

    // Re-evaluate velocity stage on ctrl/act columns when a custom passive callback is installed
    // (`D-FD-CTRL-COLUMNS`); otherwise match C `mjSTAGE_VEL`.
    let ctrl_act_skip = if model.callbacks.passive.is_some() {
        Stage::Pos
    } else {
        Stage::Vel
    };

    // Finite-difference controls with `ctrlrange` clamping.
    if out.dy_du.is_some() || out.ds_du.is_some() {
        for (i, &ctrl_i) in ctrl.iter().enumerate().take(nu) {
            let limited = model.actuator_ctrllimited[i];
            let range = &model.actuator_ctrlrange[2 * i..2 * i + 2];
            let nudge_fwd = !limited || in_range(ctrl_i, ctrl_i + eps, range);
            if nudge_fwd {
                data.ctrl[i] += eps;
                ctx.step_and_capture_plus(model, data, ctrl_act_skip)?;
            }

            let nudge_back =
                (flg_centered || !nudge_fwd) && (!limited || in_range(ctrl_i - eps, ctrl_i, range));
            if nudge_back {
                data.ctrl[i] -= eps;
                ctx.step_and_capture_minus(model, data, ctrl_act_skip)?;
            }

            ctx.diff_step_row(
                model,
                out.dy_du.as_deref_mut(),
                out.ds_du.as_deref_mut(),
                i,
                nudge_fwd,
                nudge_back,
            );
        }
    }

    // Finite-difference activations.
    if out.dy_da.is_some() || out.ds_da.is_some() {
        for i in 0..na {
            data.act[i] += eps;
            ctx.step_and_capture_plus(model, data, ctrl_act_skip)?;
            if flg_centered {
                data.act[i] -= eps;
                ctx.step_and_capture_minus(model, data, ctrl_act_skip)?;
            }
            ctx.diff_step_row(
                model,
                out.dy_da.as_deref_mut(),
                out.ds_da.as_deref_mut(),
                i,
                true,
                flg_centered,
            );
        }
    }

    // Finite-difference velocities (`skip = Stage::Pos`).
    if out.dy_dv.is_some() || out.ds_dv.is_some() {
        for i in 0..nv {
            data.qvel[i] += eps;
            ctx.step_and_capture_plus(model, data, Stage::Pos)?;
            if flg_centered {
                data.qvel[i] -= eps;
                ctx.step_and_capture_minus(model, data, Stage::Pos)?;
            }
            ctx.diff_step_row(
                model,
                out.dy_dv.as_deref_mut(),
                out.ds_dv.as_deref_mut(),
                i,
                true,
                flg_centered,
            );
        }
    }

    // Finite-difference positions (`skip = Stage::None`).
    if out.dy_dq.is_some() || out.ds_dq.is_some() {
        let mut dpos = vec![0.0 as Real; nv];
        for i in 0..nv {
            zero(&mut dpos);
            dpos[i] = 1.0;
            integrate_pos(model, &mut data.qpos, &dpos, eps);
            ctx.step_and_capture_plus(model, data, Stage::None)?;

            if flg_centered {
                integrate_pos(model, &mut data.qpos, &dpos, -eps);
                ctx.step_and_capture_minus(model, data, Stage::None)?;
            }

            ctx.diff_step_row(
                model,
                out.dy_dq.as_deref_mut(),
                out.ds_dq.as_deref_mut(),
                i,
                true,
                flg_centered,
            );
        }
    }

    Ok(())
}

/// Finite-differenced transition and observation matrices in control-theory notation
/// (`mjd_transitionFD`):
/// - `d(x_next) = A * dx + B * du`
/// - `d(sensor) = C * dx + D * du`
///
/// Required row-major output slice lengths when `Some`:
/// - `a`: `(2*nv + na) * (2*nv + na)`
/// - `b`: `(2*nv + na) * nu`
/// - `c`: `nsensordata * (2*nv + na)`
/// - `d`: `nsensordata * nu`
///
/// # Errors
/// Returns [`DerivativeFdError`] if RK4 / delays / sleeping are active, `eps` is invalid, any
/// output slice has the wrong length, or state save/restore fails.
pub fn transition_fd(
    model: &MjModel,
    data: &mut MjData,
    eps: Real,
    flg_centered: bool,
    a: Option<&mut [Real]>,
    b: Option<&mut [Real]>,
    c: Option<&mut [Real]>,
    d: Option<&mut [Real]>,
) -> Result<(), DerivativeFdError> {
    if model.opt.integrator == (Integrator::Rk4 as i32) {
        return Err(DerivativeFdError::Rk4NotSupported);
    }
    if model.nhistory > 0 {
        return Err(DerivativeFdError::DelaysNotSupported);
    }
    if model_enabled(model, EnableFlags::SLEEP) {
        return Err(DerivativeFdError::SleepNotSupported);
    }
    check_eps(eps)?;

    let nv = mjsize_usize(model.nv);
    let na = mjsize_usize(model.na);
    let nu = mjsize_usize(model.nu);
    let ns = mjsize_usize(model.nsensordata);
    let ndx = 2 * nv + na;

    check_buf("A", a.as_deref(), ndx * ndx)?;
    check_buf("B", b.as_deref(), ndx * nu)?;
    check_buf("C", c.as_deref(), ns * ndx)?;
    check_buf("D", d.as_deref(), ns * nu)?;

    let mut at = a.as_ref().map(|_| vec![0.0 as Real; ndx * ndx]);
    let mut bt = b.as_ref().map(|_| vec![0.0 as Real; nu * ndx]);
    let mut ct = c.as_ref().map(|_| vec![0.0 as Real; ndx * ns]);
    let mut dt = d.as_ref().map(|_| vec![0.0 as Real; nu * ns]);

    {
        let (dy_dq, dy_dv, dy_da) = if let Some(ref mut buf) = at {
            let (q, rest) = buf.split_at_mut(ndx * nv);
            let (v, act) = rest.split_at_mut(ndx * nv);
            (Some(q), Some(v), Some(act))
        } else {
            (None, None, None)
        };

        let (ds_dq, ds_dv, ds_da) = if let Some(ref mut buf) = ct {
            let (q, rest) = buf.split_at_mut(ns * nv);
            let (v, act) = rest.split_at_mut(ns * nv);
            (Some(q), Some(v), Some(act))
        } else {
            (None, None, None)
        };

        let out = StepFdOut {
            dy_dq,
            dy_dv,
            dy_da,
            dy_du: bt.as_deref_mut(),
            ds_dq,
            ds_dv,
            ds_da,
            ds_du: dt.as_deref_mut(),
        };
        step_fd(model, data, eps, flg_centered, out)?;
    }

    if let (Some(a_out), Some(at_buf)) = (a, at.as_deref()) {
        transpose(a_out, at_buf, ndx, ndx);
    }
    if let (Some(b_out), Some(bt_buf)) = (b, bt.as_deref()) {
        transpose(b_out, bt_buf, nu, ndx);
    }
    if let (Some(c_out), Some(ct_buf)) = (c, ct.as_deref()) {
        transpose(c_out, ct_buf, ndx, ns);
    }
    if let (Some(d_out), Some(dt_buf)) = (d, dt.as_deref()) {
        transpose(d_out, dt_buf, nu, ns);
    }

    Ok(())
}

// --------------------------- Inverse dynamics FD routines ---------------------------

/// Finite-differenced Jacobians of `(force, sensors, M) = inverse(state, acceleration)` in
/// transposed row-major layout (`mjd_inverseFD`).
///
/// When `flg_actuation` is `true`, actuation is evaluated prior to acceleration-stage sensors and
/// `qfrc_actuator` is subtracted from `qfrc_inverse` before differencing.
///
/// # Errors
/// Returns [`DerivativeFdError`] if RK4 / noslip / sleeping are active, `eps` is invalid, or any
/// provided output buffer has the wrong length.
pub fn inverse_fd(
    model: &MjModel,
    data: &mut MjData,
    eps: Real,
    flg_actuation: bool,
    mut out: InverseFdOut<'_>,
) -> Result<(), DerivativeFdError> {
    if model.opt.integrator == (Integrator::Rk4 as i32) {
        return Err(DerivativeFdError::Rk4NotSupported);
    }
    if model.opt.noslip_iterations != 0 {
        return Err(DerivativeFdError::NoslipNotSupported);
    }
    if model_enabled(model, EnableFlags::SLEEP) {
        return Err(DerivativeFdError::SleepNotSupported);
    }
    check_eps(eps)?;

    let nq = mjsize_usize(model.nq);
    let nv = mjsize_usize(model.nv);
    let nc = mjsize_usize(model.nC);
    let ns = mjsize_usize(model.nsensordata);

    check_buf("df_dq", out.df_dq.as_deref(), nv * nv)?;
    check_buf("df_dv", out.df_dv.as_deref(), nv * nv)?;
    check_buf("df_da", out.df_da.as_deref(), nv * nv)?;
    check_buf("ds_dq", out.ds_dq.as_deref(), nv * ns)?;
    check_buf("ds_dv", out.ds_dv.as_deref(), nv * ns)?;
    check_buf("ds_da", out.ds_da.as_deref(), nv * ns)?;
    check_buf("dm_dq", out.dm_dq.as_deref(), nv * nc)?;

    let skipsensor = out.ds_dq.is_none() && out.ds_dv.is_none() && out.ds_da.is_none();

    let pos = data.qpos[..nq].to_vec();
    let mut force = vec![0.0 as Real; nv];
    let mut force_plus = vec![0.0 as Real; nv];

    // Baseline inverse dynamics evaluation.
    inverse_skip_act(
        model,
        data,
        Stage::None,
        skipsensor,
        flg_actuation,
        &mut force,
    );
    let sensor = if skipsensor {
        Vec::new()
    } else {
        data.sensordata[..ns].to_vec()
    };
    let mass = if out.dm_dq.is_some() {
        data.M[..nc].to_vec()
    } else {
        Vec::new()
    };

    // Acceleration columns (`skip = Stage::Vel`).
    if out.df_da.is_some() || out.ds_da.is_some() {
        for i in 0..nv {
            let tmp = data.qacc[i];
            data.qacc[i] = tmp + eps;
            inverse_skip_act(
                model,
                data,
                Stage::Vel,
                skipsensor,
                flg_actuation,
                &mut force_plus,
            );
            data.qacc[i] = tmp;

            if let Some(df) = out.df_da.as_deref_mut() {
                diff(&mut df[i * nv..(i + 1) * nv], &force, &force_plus, eps);
            }
            if let Some(ds) = out.ds_da.as_deref_mut() {
                diff(
                    &mut ds[i * ns..(i + 1) * ns],
                    &sensor,
                    &data.sensordata[..ns],
                    eps,
                );
            }
        }
    }

    // Velocity columns (`skip = Stage::Pos`).
    if out.df_dv.is_some() || out.ds_dv.is_some() {
        for i in 0..nv {
            let tmp = data.qvel[i];
            data.qvel[i] = tmp + eps;
            inverse_skip_act(
                model,
                data,
                Stage::Pos,
                skipsensor,
                flg_actuation,
                &mut force_plus,
            );
            data.qvel[i] = tmp;

            if let Some(df) = out.df_dv.as_deref_mut() {
                diff(&mut df[i * nv..(i + 1) * nv], &force, &force_plus, eps);
            }
            if let Some(ds) = out.ds_dv.as_deref_mut() {
                diff(
                    &mut ds[i * ns..(i + 1) * ns],
                    &sensor,
                    &data.sensordata[..ns],
                    eps,
                );
            }
        }
    }

    // Position columns (`skip = Stage::None`).
    if out.df_dq.is_some() || out.ds_dq.is_some() || out.dm_dq.is_some() {
        let mut dpos = vec![0.0 as Real; nv];
        for i in 0..nv {
            zero(&mut dpos);
            dpos[i] = 1.0;
            integrate_pos(model, &mut data.qpos, &dpos, eps);

            inverse_skip_act(
                model,
                data,
                Stage::None,
                skipsensor,
                flg_actuation,
                &mut force_plus,
            );

            data.qpos[..nq].copy_from_slice(&pos);

            if let Some(df) = out.df_dq.as_deref_mut() {
                diff(&mut df[i * nv..(i + 1) * nv], &force, &force_plus, eps);
            }
            if let Some(ds) = out.ds_dq.as_deref_mut() {
                diff(
                    &mut ds[i * ns..(i + 1) * ns],
                    &sensor,
                    &data.sensordata[..ns],
                    eps,
                );
            }
            if let Some(dm) = out.dm_dq.as_deref_mut() {
                diff(&mut dm[i * nc..(i + 1) * nc], &mass, &data.M[..nc], eps);
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use mujoco_types::{
        BiasType, DynType, EnableFlags, GainType, Integrator, JointType, MjModelSizes, ObjType,
        SensorType, Stage, TrnType, f64_to_real,
    };

    use super::*;
    use crate::forward::forward;
    use crate::support::make_data;

    fn make_linear_1dof_model() -> MjModel {
        let sizes = MjModelSizes {
            nq: 1,
            nv: 1,
            nu: 1,
            nactuator: 1,
            nout: 1,
            nbody: 2,
            njnt: 1,
            ntree: 1,
            nM: 1,
            nB: 1,
            nC: 1,
            nD: 1,
            nJmom: 1,
            nsensor: 2,
            nsensordata: 2,
            narena: 4096,
            ..MjModelSizes::default()
        };
        let mut m = MjModel::make_from_sizes(&sizes).expect("linear 1-dof model");
        m.opt.timestep = f64_to_real(0.01);
        m.opt.gravity = [0.0, 0.0, 0.0];
        m.opt.integrator = Integrator::Euler as i32;

        m.body_mocapid.fill(-1);
        m.body_treeid.copy_from_slice(&[-1, 0]);
        m.body_parentid.copy_from_slice(&[0, 0]);
        m.body_rootid.copy_from_slice(&[0, 1]);
        m.body_weldid.copy_from_slice(&[0, 1]);
        m.body_jntadr.copy_from_slice(&[-1, 0]);
        m.body_jntnum.copy_from_slice(&[0, 1]);
        m.body_dofadr.copy_from_slice(&[-1, 0]);
        m.body_dofnum.copy_from_slice(&[0, 1]);
        m.body_quat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        m.body_iquat
            .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        m.body_mass.copy_from_slice(&[0.0, f64_to_real(2.0)]);
        m.body_subtreemass
            .copy_from_slice(&[f64_to_real(2.0), f64_to_real(2.0)]);
        m.body_inertia[3..6].copy_from_slice(&[1.0, 1.0, 1.0]);
        m.body_invweight0[2..4].copy_from_slice(&[f64_to_real(0.5), 1.0]);

        m.tree_bodyadr[0] = 1;
        m.tree_bodynum[0] = 1;
        m.tree_dofadr[0] = 0;
        m.tree_dofnum[0] = 1;

        m.jnt_type[0] = JointType::Slide as i32;
        m.jnt_bodyid[0] = 1;
        m.jnt_axis[0..3].copy_from_slice(&[1.0, 0.0, 0.0]);
        m.jnt_stiffness[0] = f64_to_real(6.0);
        m.jnt_plasticadr[0] = -1;

        m.dof_bodyid[0] = 1;
        m.dof_jntid[0] = 0;
        m.dof_parentid[0] = -1;
        m.dof_treeid[0] = 0;
        m.dof_Madr[0] = 0;
        m.dof_simplenum[0] = 1;
        m.dof_damping[0] = f64_to_real(1.5);
        m.dof_invweight0[0] = f64_to_real(0.5);
        m.dof_M0[0] = f64_to_real(2.0);
        m.dof_length[0] = 1.0;

        m.B_rownnz.copy_from_slice(&[0, 1]);
        m.B_rowadr.copy_from_slice(&[0, 0]);
        m.B_colind.copy_from_slice(&[0]);
        m.M_rownnz.copy_from_slice(&[1]);
        m.M_rowadr.copy_from_slice(&[0]);
        m.M_colind.copy_from_slice(&[0]);
        m.mapM2M.copy_from_slice(&[0]);
        m.D_rownnz.copy_from_slice(&[1]);
        m.D_rowadr.copy_from_slice(&[0]);
        m.D_colind.copy_from_slice(&[0]);
        m.mapM2D.copy_from_slice(&[0]);
        m.mapD2M.copy_from_slice(&[0]);

        m.actuator_trntype[0] = TrnType::Joint as i32;
        m.actuator_dyntype[0] = DynType::None as i32;
        m.actuator_gaintype[0] = GainType::Fixed as i32;
        m.actuator_biastype[0] = BiasType::None as i32;
        m.actuator_trnid[0] = 0;
        m.actuator_trnid[1] = -1;
        m.actuator_actadr[0] = -1;
        m.actuator_actnum[0] = 0;
        m.actuator_ctrladr[0] = 0;
        m.actuator_ctrlnum[0] = 1;
        m.actuator_outadr[0] = 0;
        m.actuator_outnum[0] = 1;
        m.actuator_gear[0] = f64_to_real(3.0);
        m.actuator_gainprm[0] = 1.0;
        m.actuator_historyadr[0] = -1;
        m.actuator_plugin[0] = -1;

        m.sensor_type[0] = SensorType::JointPos as i32;
        m.sensor_needstage[0] = Stage::Pos as i32;
        m.sensor_objtype[0] = ObjType::Joint as i32;
        m.sensor_objid[0] = 0;
        m.sensor_refid[0] = -1;
        m.sensor_dim[0] = 1;
        m.sensor_adr[0] = 0;
        m.sensor_historyadr[0] = -1;

        m.sensor_type[1] = SensorType::ActuatorFrc as i32;
        m.sensor_needstage[1] = Stage::Acc as i32;
        m.sensor_objtype[1] = ObjType::Actuator as i32;
        m.sensor_objid[1] = 0;
        m.sensor_refid[1] = -1;
        m.sensor_dim[1] = 1;
        m.sensor_adr[1] = 1;
        m.sensor_historyadr[1] = -1;

        m
    }

    #[test]
    fn linear_1dof_fd_matches_analytic_in_active_precision() {
        let model = make_linear_1dof_model();
        let mut data = make_data(&model);
        data.qpos[0] = f64_to_real(0.4);
        data.qvel[0] = f64_to_real(-0.2);
        data.ctrl[0] = f64_to_real(0.7);

        #[cfg(feature = "single-precision")]
        let (eps, tol) = (f64_to_real(1e-3), f64_to_real(2e-2));
        #[cfg(not(feature = "single-precision"))]
        let (eps, tol) = (f64_to_real(1e-6), f64_to_real(1e-6));

        // Velocity derivatives.
        forward(&model, &mut data);
        passive_vel_fd(&model, &mut data, eps).expect("passive_vel_fd");
        assert!((data.qDeriv[0] - f64_to_real(-1.5)).abs() < tol);
        smooth_vel_fd(&model, &mut data, eps).expect("smooth_vel_fd");
        assert!((data.qDeriv[0] - f64_to_real(-1.5)).abs() < tol);

        // Transition matrices for semi-implicit Euler with implicit damping `(m + h*c)`.
        let mut a = [0.0 as Real; 4];
        let mut b = [0.0 as Real; 2];
        let mut c = [0.0 as Real; 4];
        let mut d = [0.0 as Real; 2];
        transition_fd(
            &model,
            &mut data,
            eps,
            true,
            Some(&mut a),
            Some(&mut b),
            Some(&mut c),
            Some(&mut d),
        )
        .expect("transition_fd");

        let h = f64_to_real(0.01);
        let denom = f64_to_real(2.0) + h * f64_to_real(1.5);
        let dv_dq = -h * f64_to_real(6.0) / denom;
        let dv_dv = 1.0 - h * f64_to_real(1.5) / denom;
        let dv_du = h * f64_to_real(3.0) / denom;
        assert!((a[0] - (1.0 + h * dv_dq)).abs() < tol);
        assert!((a[1] - (h * dv_dv)).abs() < tol);
        assert!((a[2] - dv_dq).abs() < tol);
        assert!((a[3] - dv_dv).abs() < tol);
        assert!((b[0] - (h * dv_du)).abs() < tol);
        assert!((b[1] - dv_du).abs() < tol);
        // Sensor 0 = qpos -> d(s0)/dq = 1, sensor 1 = ctrl -> d(s1)/du = 1.
        assert!((c[0] - 1.0).abs() < tol);
        assert!((d[1] - 1.0).abs() < tol);

        // Inverse FD: qfrc_inverse = m*qacc + c*qvel + k*qpos.
        data.qacc[0] = f64_to_real(0.5);
        let mut df_dq = [0.0 as Real; 1];
        let mut df_dv = [0.0 as Real; 1];
        let mut df_da = [0.0 as Real; 1];
        let mut dm_dq = [0.0 as Real; 1];
        inverse_fd(
            &model,
            &mut data,
            eps,
            false,
            InverseFdOut {
                df_dq: Some(&mut df_dq),
                df_dv: Some(&mut df_dv),
                df_da: Some(&mut df_da),
                dm_dq: Some(&mut dm_dq),
                ..InverseFdOut::default()
            },
        )
        .expect("inverse_fd");
        assert!((df_dq[0] - f64_to_real(6.0)).abs() < tol);
        assert!((df_dv[0] - f64_to_real(1.5)).abs() < tol);
        assert!((df_da[0] - f64_to_real(2.0)).abs() < tol);
        assert!(dm_dq[0].abs() < tol);
    }

    #[test]
    fn error_guards_reject_unsupported_modes_and_bad_buffers() {
        let mut model = make_linear_1dof_model();
        let mut data = make_data(&model);
        let mut a = [0.0 as Real; 4];

        assert_eq!(
            transition_fd(&model, &mut data, 0.0, true, Some(&mut a), None, None, None),
            Err(DerivativeFdError::InvalidEps)
        );
        assert_eq!(
            passive_vel_fd(&model, &mut data, Real::NAN),
            Err(DerivativeFdError::InvalidEps)
        );

        let mut short_a = [0.0 as Real; 3];
        assert_eq!(
            transition_fd(
                &model,
                &mut data,
                f64_to_real(1e-6),
                false,
                Some(&mut short_a),
                None,
                None,
                None
            ),
            Err(DerivativeFdError::BufferLengthMismatch {
                name: "A",
                expected: 4,
                actual: 3,
            })
        );

        model.opt.integrator = Integrator::Rk4 as i32;
        assert_eq!(
            transition_fd(
                &model,
                &mut data,
                f64_to_real(1e-6),
                false,
                Some(&mut a),
                None,
                None,
                None
            ),
            Err(DerivativeFdError::Rk4NotSupported)
        );
        assert_eq!(
            inverse_fd(
                &model,
                &mut data,
                f64_to_real(1e-6),
                false,
                InverseFdOut::default()
            ),
            Err(DerivativeFdError::Rk4NotSupported)
        );
        model.opt.integrator = Integrator::Euler as i32;

        model.nhistory = 4;
        assert_eq!(
            transition_fd(
                &model,
                &mut data,
                f64_to_real(1e-6),
                false,
                Some(&mut a),
                None,
                None,
                None
            ),
            Err(DerivativeFdError::DelaysNotSupported)
        );
        model.nhistory = 0;

        model.opt.noslip_iterations = 2;
        assert_eq!(
            inverse_fd(
                &model,
                &mut data,
                f64_to_real(1e-6),
                false,
                InverseFdOut::default()
            ),
            Err(DerivativeFdError::NoslipNotSupported)
        );
        model.opt.noslip_iterations = 0;

        model.opt.enableflags |= i32::try_from(EnableFlags::SLEEP.bits()).expect("sleep flag");
        assert_eq!(
            transition_fd(
                &model,
                &mut data,
                f64_to_real(1e-6),
                false,
                Some(&mut a),
                None,
                None,
                None
            ),
            Err(DerivativeFdError::SleepNotSupported)
        );
        assert_eq!(
            inverse_fd(
                &model,
                &mut data,
                f64_to_real(1e-6),
                false,
                InverseFdOut::default()
            ),
            Err(DerivativeFdError::SleepNotSupported)
        );
    }
}

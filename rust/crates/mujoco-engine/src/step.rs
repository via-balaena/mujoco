// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Top-level simulation stepping (`mj_step`, `mj_stepSkip`, `mj_step1`, `mj_step2`) and state
//! validation re-exports (`mj_checkPos`, `mj_checkVel`, `mj_checkAcc`)
//! (`src/engine/engine_step.h` and `src/engine/engine_step.c` port).

#![forbid(unsafe_code)]
#![allow(clippy::float_cmp)]

use mujoco_types::{
    DisableFlags, EnableFlags, Integrator, MJ_NPOLY, MjData, MjModel, MjSize, Stage, TimerType,
    TrnType,
};

use crate::core_util::{check_discrete, is_zero, model_disabled, model_enabled};
pub use crate::forward::{check_acc, check_pos, check_vel};
use crate::forward::{
    discrete, euler, euler_skip, forward, forward_skip, fwd_actuation, fwd_constraint_stage,
    fwd_metric_acc, fwd_position, fwd_velocity, implicit, implicit_skip, runge_kutta,
};
use crate::inverse::compare_fwd_inv;
use crate::ipc::ipc;
use crate::sensor::{energy_pos, energy_vel, sensor_acc, sensor_pos, sensor_vel};

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn mjsize_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

/// Return `true` if the semi-implicit `Euler` damping matrix depends on `qvel` through nonlinear
/// polynomial `DoF` or joint-actuator damping (`eulerDampDependsOnVel`).
fn euler_damp_depends_on_vel(model: &MjModel) -> bool {
    if model_disabled(model, DisableFlags::EULERDAMP) || model_disabled(model, DisableFlags::DAMPER)
    {
        return false;
    }

    let nv = mjsize_usize(model.nv);
    for i in 0..nv {
        if !is_zero(&model.dof_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)]) {
            return true;
        }
    }

    let nactuator = mjsize_usize(model.nactuator);
    for i in 0..nactuator {
        let trntype = model.actuator_trntype[i];
        if trntype == (TrnType::Joint as i32) || trntype == (TrnType::JointInParent as i32) {
            let outadr = idx(model.actuator_outadr[i]);
            let gear = model.actuator_gear[6 * outadr];
            if gear != 0.0
                && !is_zero(&model.actuator_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)])
            {
                return true;
            }
        }
    }

    false
}

/// Advance simulation by one timestep using `model.callbacks.control` (when registered) and the
/// configured [`Integrator`] (`mj_step`).
///
/// # Panics
/// Panics if `model.opt.integrator` is not a valid [`Integrator`] discriminant or if discrete
/// integrator option checks fail inside [`forward`].
pub fn step(model: &MjModel, data: &mut MjData) {
    let _ = check_pos(model, data);
    let _ = check_vel(model, data);
    forward(model, data);
    let _ = check_acc(model, data);

    if model_enabled(model, EnableFlags::FWDINV) {
        compare_fwd_inv(model, data);
    }

    match Integrator::try_from(model.opt.integrator) {
        Ok(Integrator::Euler) => euler(model, data),
        Ok(Integrator::Rk4) => runge_kutta(model, data, 4),
        Ok(Integrator::Implicit | Integrator::ImplicitFast) => implicit(model, data),
        Ok(Integrator::Discrete) => {
            if model_enabled(model, EnableFlags::IPC) {
                ipc(model, data);
            } else {
                discrete(model, data);
            }
        }
        Err(err) => panic!("invalid integrator {}: {err}", model.opt.integrator),
    }

    let slot = &mut data.timer[TimerType::Step as usize];
    slot.number = slot.number.saturating_add(1);
}

/// Phase 1 of two-phase simulation stepping: evaluate position- and velocity-dependent quantities,
/// sensors, energies, and optional `model.callbacks.control` before user control/wrench overrides
/// (`mj_step1`).
///
/// # Panics
/// Panics if discrete-integrator option combinations are invalid (`mj_checkDiscrete`).
pub fn step1(model: &MjModel, data: &mut MjData) {
    if let Err(err) = check_discrete(model) {
        panic!("{err}");
    }
    let _ = check_pos(model, data);
    let _ = check_vel(model, data);
    fwd_position(model, data);
    sensor_pos(model, data);

    if !data.flg_energypos {
        if model_enabled(model, EnableFlags::ENERGY) {
            energy_pos(model, data);
        } else {
            data.energy = [0.0, 0.0];
        }
    }

    fwd_velocity(model, data);
    sensor_vel(model, data);
    if model_enabled(model, EnableFlags::ENERGY) && !data.flg_energyvel {
        energy_vel(model, data);
    }

    if !model_disabled(model, DisableFlags::ACTUATION)
        && let Some(ref cb) = model.callbacks.control
    {
        let mut ctrl_buf = core::mem::take(&mut data.ctrl);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cb(model, data, &mut ctrl_buf);
        }));
        data.ctrl = ctrl_buf;
        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
    }

    let slot = &mut data.timer[TimerType::Step as usize];
    slot.number = slot.number.saturating_add(1);
}

/// Phase 2 of two-phase simulation stepping: evaluate actuation, constraints, acceleration-stage
/// sensors, and time integration after user `ctrl` / `qfrc_applied` / `xfrc_applied` updates
/// (`mj_step2`).
///
/// Note: `Integrator::Rk4` falls back to `euler` in two-phase stepping, matching `mj_step2`.
pub fn step2(model: &MjModel, data: &mut MjData) {
    fwd_actuation(model, data);
    let skip_smooth = fwd_metric_acc(model, data, true);
    fwd_constraint_stage(model, data, skip_smooth);
    data.flg_rnepost = false;
    sensor_acc(model, data);
    let _ = check_acc(model, data);

    if model_enabled(model, EnableFlags::FWDINV) {
        compare_fwd_inv(model, data);
    }

    if model.opt.integrator == (Integrator::Discrete as i32) {
        if model_enabled(model, EnableFlags::IPC) {
            ipc(model, data);
        } else {
            discrete(model, data);
        }
    } else if model.opt.integrator == (Integrator::Implicit as i32)
        || model.opt.integrator == (Integrator::ImplicitFast as i32)
    {
        implicit(model, data);
    } else {
        euler(model, data);
    }

    // `step` count was already incremented by `step1` (`number--; TM_END(mjTIMER_STEP)` is net 0).
}

/// Advance simulation by one timestep while skipping stages up to `skipstage` and optionally
/// skipping sensor evaluation (`mj_stepSkip`).
///
/// # Panics
/// Panics if `model.opt.integrator` is not a valid [`Integrator`] discriminant or if discrete
/// integrator option checks fail inside [`forward_skip`].
pub fn step_skip(model: &MjModel, data: &mut MjData, skipstage: Stage, skipsensor: bool) {
    let _ = check_pos(model, data);
    let _ = check_vel(model, data);
    forward_skip(model, data, skipstage, skipsensor);
    let _ = check_acc(model, data);

    if model_enabled(model, EnableFlags::FWDINV) {
        compare_fwd_inv(model, data);
    }

    let skip_i32 = skipstage as i32;
    match Integrator::try_from(model.opt.integrator) {
        Ok(Integrator::Euler) => {
            let skipfactor = skip_i32 > (Stage::Pos as i32)
                || (skipstage == Stage::Pos && !euler_damp_depends_on_vel(model));
            euler_skip(model, data, skipfactor);
        }
        Ok(Integrator::Rk4) => {
            runge_kutta(model, data, 4);
        }
        Ok(Integrator::Implicit | Integrator::ImplicitFast) => {
            let skipfactor = skip_i32 > (Stage::Vel as i32)
                || (skipstage == Stage::Vel
                    && (model_disabled(model, DisableFlags::ACTUATION) || model.nactuator == 0));
            implicit_skip(model, data, skipfactor);
        }
        Ok(Integrator::Discrete) => {
            if model_enabled(model, EnableFlags::IPC) {
                ipc(model, data);
            } else {
                discrete(model, data);
            }
        }
        Err(err) => panic!("invalid integrator {}: {err}", model.opt.integrator),
    }

    let slot = &mut data.timer[TimerType::Step as usize];
    slot.number = slot.number.saturating_add(1);
}

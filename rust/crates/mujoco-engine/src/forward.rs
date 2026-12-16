// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Forward dynamics pipeline (`mj_forward`, `mj_forwardSkip`, `mj_fwdKinematics`, `mj_fwdPosition`,
//! `mj_fwdVelocity`, `mj_fwdActuation`, `mj_fwdAcceleration`, `mj_fwdConstraint`), state sanity
//! checks (`mj_checkPos`, `mj_checkVel`, `mj_checkAcc`), activation & state advancement
//! (`mj_nextActivation`, `mj_advance`, `mj_commit`), plastic spring return mapping, integrators
//! (`mj_Euler`, `mj_EulerSkip`, `mj_RungeKutta`, `mj_implicit`, `mj_implicitSkip`, `mj_discrete`),
//! and Hill-type muscle / DC motor / PID / `SO(3)` / [`ActuatorPlugin`](mujoco_types::ActuatorPlugin)
//! actuator models.

#![forbid(unsafe_code)]
#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::trivially_copy_pass_by_ref
)]

use mujoco_types::{
    ActuatorView, BiasType, CtrlChart, DisableFlags, DynType, EnableFlags, GainType, Integrator,
    JointType, MJ_MINVAL, MJ_NBIAS, MJ_NDYN, MJ_NGAIN, MJ_NISLAND, MJ_NPOLY, MJ_PI, MjData,
    MjModel, MjSize, ObjType, Real, SleepState, SolverType, Stage, TimerType, TrnType, WarningType,
    WrapType, ctrl_input, f64_to_real, i32_to_real,
};

use crate::collision::continuous::ipc_owns_flex_flex;
use crate::constraint::{
    constraint_update, make_constraint, project_constraint, reference_constraint,
    regularize_constraint, velocity_constraint,
};
use crate::core_util::{
    actuator_damping, check_discrete, dcmotor_resistance, dcmotor_slots, flex_cage_edge_num,
    flex_cage_elem_num, flex_gather_state, flex_gather_with_scratch, flex_has_stiffness,
    flex_node_gather, is_bad, is_dual, is_free_body, is_metric, is_sparse, is_zero, model_disabled,
    model_enabled, mul_jac_vec, rod_has_twist, sigmoid, warning, wrap_angle, x_poly_force,
};
use crate::derivative::{free_gyro_joints, free_mhat, smooth_vel};
use crate::flex_util::{
    FlexCageTopoScratch, RodScratch, dihedral_angle_grad, flex_cage_edge_len0,
    flex_cage_topo_model_into, rod_chain_advance_state_with_scratch,
    rod_plastic_return_with_scratch, stretch_tension3, stretch_tension6,
};
use crate::island::island;
use crate::math::{
    add, add_scl, add_to, add_to_scl, add_to_scl3, add_to3, copy, copy_ind, dot, dot3, mju_clip,
    mju_max, mju_min, mju_round, mul_mat_vec, mul_mat_vec3, norm3, normalize4, scl3, sub, sub_from,
    sub3, zero,
};
use crate::metric::{
    eff_actuation, eff_build, eff_cg_monolithic, eff_mul_add, eff_shift, eff_skip_qacc_smooth,
    eff_solve, eff_solve_unconstrained,
};
use crate::passive::{def_gradient, energy_pos, energy_vel, flex_gather_cell_state, passive};
use crate::scratch::{SLOT_FORWARD, reuse_cap, reuse_slice, reuse_zero, with_slot};
use crate::sensor::{compute_sensor, sensor_acc, sensor_pos, sensor_vel};
use crate::sleep::{
    actuator_sleep_state, sleep, sleep_state_or_awake, tendon_sleep_state, update_sleep,
    wake_collision, wake_equality, wake_tendon,
};
use crate::smooth::{
    camlight, com_pos, com_vel, factor_m, flex, kinematics, make_m, rne_into_bias, tendon,
    tendon_bias_into_bias, transmission,
};
use crate::solve::{factor_i, factor_lu_sparse, factor_lu6, solve_ld, solve_lu_sparse, solve_lu6};
use crate::solver::{
    dual_finish, sol_cg, sol_cg_island, sol_newton, sol_newton_island, sol_noslip,
    sol_noslip_island, sol_pgs, sol_pgs_island,
};
use crate::sparse::{copy_sparse, dot_sparse, mul_mat_t_vec_sparse, mul_mat_vec_sparse};
use crate::spatial::{
    axis_angle_2_quat, cross, deriv_expmap, quat_integrate, rot_vec_quat, sub_quat,
};
use crate::support::{
    actuator_disabled, history_insert, integrate_pos, integrate_pos_ind, mul_m, read_ctrl,
    reset_data, xfrc_accumulate,
};

#[derive(Default)]
struct StepScratch {
    ctrl: Vec<Real>,
    dyn_tmp: Vec<Real>,
    next_act_heap: Vec<Real>,
    tendon_total_force: Vec<Real>,
    qfrc_eff: Vec<Real>,
    qacc_eff: Vec<Real>,
    jar: Vec<Real>,
    arf: Vec<Real>,
    da: Vec<Real>,
    mda: Vec<Real>,
    efc_b: Vec<Real>,
    jnts: Vec<usize>,
}

#[derive(Default)]
struct IntegratorScratch {
    qfrc: Vec<Real>,
    qacc: Vec<Real>,
    act_dot: Vec<Real>,
    lu_scratch: Vec<i32>,
}

#[derive(Default)]
struct AdvanceWork {
    rod: RodScratch,
    cage_topo: FlexCageTopoScratch,
    cage_rest: Vec<Real>,
    xpos_g: Vec<Real>,
    xpos_e: Vec<Real>,
    xpos0_e: Vec<Real>,
    displ_e: Vec<Real>,
    gindices: Vec<usize>,
    xpos: Vec<Real>,
    npos0: Vec<Real>,
    vel: Vec<Real>,
    node_buf: Vec<Real>,
    deformed_sq: Vec<Real>,
    rest_sq: Vec<Real>,
}

#[derive(Default)]
struct AdvanceScratch {
    sensor_tmp: Vec<Real>,
    newly_slept: Vec<(usize, i32)>,
    v_snapshot: Vec<Real>,
    work: AdvanceWork,
}

#[derive(Default)]
struct Rk4Scratch {
    dx: Vec<Real>,
    x_stages: [Vec<Real>; 4],
    f_stages: [Vec<Real>; 4],
    actuator_length0: Vec<Real>,
    actuator_velocity0: Vec<Real>,
    ten_length0: Vec<Real>,
    ten_j0: Vec<Real>,
    flexvert_xpos0: Vec<Real>,
    cdof0: Vec<Real>,
    subtree_com0: Vec<Real>,
    xpos0: Vec<Real>,
    xquat0: Vec<Real>,
    xmat0: Vec<Real>,
    sensordata_delay0: Vec<Real>,
}

#[derive(Default)]
struct ForwardScratch {
    step: StepScratch,
    integrator: IntegratorScratch,
    advance: AdvanceScratch,
    rk4: Rk4Scratch,
}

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

#[inline]
const fn slice2(s: &[Real], offset: usize) -> [Real; 2] {
    [s[offset], s[offset + 1]]
}

#[inline]
const fn slice3(s: &[Real], offset: usize) -> [Real; 3] {
    [s[offset], s[offset + 1], s[offset + 2]]
}

#[inline]
const fn slice4(s: &[Real], offset: usize) -> [Real; 4] {
    [s[offset], s[offset + 1], s[offset + 2], s[offset + 3]]
}

#[inline]
#[allow(clippy::cast_sign_loss)]
fn add_ind(res: &mut [Real], vec1: &[Real], vec2: &[Real], ind: &[i32]) {
    for &i in ind {
        let k = i as usize;
        res[k] = vec1[k] + vec2[k];
    }
}

#[inline]
#[allow(clippy::cast_sign_loss)]
fn sub_ind(res: &mut [Real], vec1: &[Real], vec2: &[Real], ind: &[i32]) {
    for &i in ind {
        let k = i as usize;
        res[k] = vec1[k] - vec2[k];
    }
}

#[inline]
#[allow(clippy::cast_sign_loss)]
fn add_to_ind(res: &mut [Real], vec: &[Real], ind: &[i32]) {
    for &i in ind {
        let k = i as usize;
        res[k] += vec[k];
    }
}

// ------------------------------ State sanity checks & autoreset ------------------------------

fn warn_and_reset(model: &MjModel, data: &mut MjData, warn_type: WarningType, info: i32) -> bool {
    warning(data, warn_type, info);
    if !model_disabled(model, DisableFlags::AUTORESET) {
        reset_data(model, data);
        let slot = &mut data.warning[warn_type as usize];
        slot.number = slot.number.saturating_add(1);
        slot.lastinfo = info;
        return true;
    }
    false
}

/// Validate `data.qpos`, emitting [`WarningType::BadQpos`] and auto-resetting `data` (unless
/// [`DisableFlags::AUTORESET`] is set) if any coordinate is non-finite or exceeds `MJ_MAXVAL`
/// (`mj_checkPos`).
///
/// Returns `true` if `data` was auto-reset.
pub fn check_pos(model: &MjModel, data: &mut MjData) -> bool {
    let nq = mjsize_usize(model.nq);
    if let Some(bad_idx) = data.qpos[..nq].iter().position(|&x| is_bad(x)) {
        return warn_and_reset(model, data, WarningType::BadQpos, to_i32(bad_idx));
    }
    false
}

/// Validate awake entries of `data.qvel`, emitting [`WarningType::BadQvel`] and auto-resetting
/// `data` (unless [`DisableFlags::AUTORESET`] is set) if any velocity is bad (`mj_checkVel`).
///
/// Returns `true` if `data` was auto-reset.
pub fn check_vel(model: &MjModel, data: &mut MjData) -> bool {
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nv_awake) < model.nv;
    let nv = if sleep_filter {
        idx(data.nv_awake)
    } else {
        mjsize_usize(model.nv)
    };

    for j in 0..nv {
        let i = if sleep_filter {
            idx(data.dof_awake_ind[j])
        } else {
            j
        };
        if is_bad(data.qvel[i]) {
            return warn_and_reset(model, data, WarningType::BadQvel, to_i32(i));
        }
    }
    false
}

/// Validate awake entries of `data.qacc`, emitting [`WarningType::BadQacc`] and auto-resetting
/// `data` + recomputing forward dynamics (unless [`DisableFlags::AUTORESET`] is set) if any
/// acceleration is bad (`mj_checkAcc`).
///
/// Returns `true` if `data` was auto-reset.
pub fn check_acc(model: &MjModel, data: &mut MjData) -> bool {
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nv_awake) < model.nv;
    let nv = if sleep_filter {
        idx(data.nv_awake)
    } else {
        mjsize_usize(model.nv)
    };

    for j in 0..nv {
        let i = if sleep_filter {
            idx(data.dof_awake_ind[j])
        } else {
            j
        };
        if is_bad(data.qacc[i]) {
            if warn_and_reset(model, data, WarningType::BadQacc, to_i32(i)) {
                forward(model, data);
                return true;
            }
            return false;
        }
    }
    false
}

// ------------------------------ Muscle & activation helpers ------------------------------

#[inline]
fn step_exact_filter(act: Real, act_dot: Real, tau: Real, h: Real) -> Real {
    let tau_clamped = mju_max(MJ_MINVAL, tau);
    act + act_dot * tau_clamped * (1.0 - (-h / tau_clamped).exp())
}

#[inline]
fn lugre_stribeck(velocity: Real, f_c: Real, f_s: Real, v_s: Real) -> Real {
    let ratio = velocity / mju_max(MJ_MINVAL, v_s);
    f_c + (f_s - f_c) * (-ratio * ratio).exp()
}

/// Compute the next activation state at `t + timestep` given `act_dot`, applying exact ZOH
/// integration for `FilterExact` and DC motor current/LuGre bristle slots, anti-windup clamping
/// for DC motor integral slots, and `actuator_actrange` clamping (`mj_nextActivation`).
pub fn next_activation(
    model: &MjModel,
    data: &MjData,
    actuator_id: usize,
    act_adr: usize,
    act_dot: Real,
) -> Real {
    let mut act = data.act[act_adr];
    let dyntype_raw = model.actuator_dyntype[actuator_id];
    let h = model.opt.timestep;

    if dyntype_raw == (DynType::FilterExact as i32) {
        act = step_exact_filter(
            act,
            act_dot,
            model.actuator_dynprm[actuator_id * MJ_NDYN],
            h,
        );
    } else if dyntype_raw == (DynType::DcMotor as i32) {
        let dynprm = &model.actuator_dynprm[actuator_id * MJ_NDYN..(actuator_id + 1) * MJ_NDYN];
        let gainprm = &model.actuator_gainprm[actuator_id * MJ_NGAIN..(actuator_id + 1) * MJ_NGAIN];
        let slots = dcmotor_slots(dynprm, gainprm);
        let offset = to_i32(act_adr) - model.actuator_actadr[actuator_id];

        if offset == slots.current {
            act = step_exact_filter(act, act_dot, dynprm[0], h);
        } else if offset == slots.bristle {
            let biasprm =
                &model.actuator_biasprm[actuator_id * MJ_NBIAS..(actuator_id + 1) * MJ_NBIAS];
            let f_c = biasprm[3];
            let f_s = biasprm[4];
            let v_s = biasprm[5];
            let sigma0 = dynprm[5];
            let velocity = data.actuator_velocity[idx(model.actuator_outadr[actuator_id])];
            let g = lugre_stribeck(velocity, f_c, f_s, v_s);

            let a = -sigma0 * velocity.abs() / mju_max(MJ_MINVAL, g);
            let exp_ah = (a * h).exp();
            let int_h = if a.abs() > MJ_MINVAL {
                (exp_ah - 1.0) / a
            } else {
                h
            };
            act = exp_ah * act + int_h * velocity;
        } else if offset == slots.integral {
            act += act_dot * h;
            let imax = dynprm[8];
            if imax > 0.0 {
                act = mju_clip(act, -imax, imax);
            }
        } else {
            act += act_dot * h;
        }
    } else {
        act += act_dot * h;
    }

    if dyntype_raw != (DynType::DcMotor as i32) && model.actuator_actlimited[actuator_id] {
        let lo = model.actuator_actrange[2 * actuator_id];
        let hi = model.actuator_actrange[2 * actuator_id + 1];
        act = mju_clip(act, lo, hi);
    }

    act
}

fn muscle_gain_length(length: Real, lmin: Real, lmax: Real) -> Real {
    if lmin <= length && length <= lmax {
        let a = (lmin + 1.0) / 2.0;
        let b = (1.0 + lmax) / 2.0;
        if length <= a {
            let x = (length - lmin) / mju_max(MJ_MINVAL, a - lmin);
            x * x / 2.0
        } else if length <= 1.0 {
            let x = (1.0 - length) / mju_max(MJ_MINVAL, 1.0 - a);
            1.0 - x * x / 2.0
        } else if length <= b {
            let x = (length - 1.0) / mju_max(MJ_MINVAL, b - 1.0);
            1.0 - x * x / 2.0
        } else {
            let x = (lmax - length) / mju_max(MJ_MINVAL, lmax - b);
            x * x / 2.0
        }
    } else {
        0.0
    }
}

/// Evaluate Hill-type muscle active force-length-velocity gain (`mju_muscleGain`).
///
/// `prm` contains `[range0, range1, force, scale, lmin, lmax, vmax, fpmax, fvmax]`.
pub fn muscle_gain(
    len: Real,
    vel: Real,
    lengthrange: &[Real; 2],
    acc0: Real,
    prm: &[Real],
) -> Real {
    let range = [prm[0], prm[1]];
    let mut force = prm[2];
    let scale = prm[3];
    let lmin = prm[4];
    let lmax = prm[5];
    let vmax = prm[6];
    let fvmax = prm[8];

    if force < 0.0 {
        force = scale / mju_max(MJ_MINVAL, acc0);
    }

    let l0 = (lengthrange[1] - lengthrange[0]) / mju_max(MJ_MINVAL, range[1] - range[0]);
    let l_norm = range[0] + (len - lengthrange[0]) / mju_max(MJ_MINVAL, l0);
    let v_norm = vel / mju_max(MJ_MINVAL, l0 * vmax);

    let fl = muscle_gain_length(l_norm, lmin, lmax);

    let y = fvmax - 1.0;
    let fv = if v_norm <= -1.0 {
        0.0
    } else if v_norm <= 0.0 {
        (v_norm + 1.0) * (v_norm + 1.0)
    } else if v_norm <= y {
        fvmax - (y - v_norm) * (y - v_norm) / mju_max(MJ_MINVAL, y)
    } else {
        fvmax
    };

    -force * fl * fv
}

/// Evaluate Hill-type muscle passive parallel-elastic bias force (`mju_muscleBias`).
///
/// `prm` contains `[range0, range1, force, scale, lmin, lmax, vmax, fpmax, fvmax]`.
pub fn muscle_bias(len: Real, lengthrange: &[Real; 2], acc0: Real, prm: &[Real]) -> Real {
    let range = [prm[0], prm[1]];
    let mut force = prm[2];
    let scale = prm[3];
    let lmax = prm[5];
    let fpmax = prm[7];

    if force < 0.0 {
        force = scale / mju_max(MJ_MINVAL, acc0);
    }

    let l0 = (lengthrange[1] - lengthrange[0]) / mju_max(MJ_MINVAL, range[1] - range[0]);
    let l_norm = range[0] + (len - lengthrange[0]) / mju_max(MJ_MINVAL, l0);

    let b = (1.0 + lmax) / 2.0;
    if l_norm <= 1.0 {
        0.0
    } else if l_norm <= b {
        let x = (l_norm - 1.0) / mju_max(MJ_MINVAL, b - 1.0);
        -force * fpmax * x * x / 2.0
    } else {
        let x = (l_norm - b) / mju_max(MJ_MINVAL, b - 1.0);
        -force * fpmax * (0.5 + x)
    }
}

#[inline]
fn muscle_dynamics_timescale(
    dctrl: Real,
    tau_act: Real,
    tau_deact: Real,
    smoothing_width: Real,
) -> Real {
    if smoothing_width < MJ_MINVAL {
        if dctrl > 0.0 { tau_act } else { tau_deact }
    } else {
        tau_deact + (tau_act - tau_deact) * sigmoid(dctrl / smoothing_width + 0.5)
    }
}

/// Evaluate Millard asymmetric muscle activation rate `da/dt` (`mju_muscleDynamics`).
///
/// `prm` contains `[tau_act, tau_deact, smoothing_width]`.
pub fn muscle_dynamics(ctrl: Real, act: Real, prm: &[Real]) -> Real {
    let ctrlclamp = mju_clip(ctrl, 0.0, 1.0);
    let actclamp = mju_clip(act, 0.0, 1.0);

    let tau_act = prm[0] * (0.5 + 1.5 * actclamp);
    let tau_deact = prm[1] / (0.5 + 1.5 * actclamp);
    let smoothing_width = prm[2];
    let dctrl = ctrlclamp - act;

    let tau = muscle_dynamics_timescale(dctrl, tau_act, tau_deact, smoothing_width);
    dctrl / mju_max(MJ_MINVAL, tau)
}

// ------------------------------ Position & velocity stages ------------------------------

/// Run forward kinematics, center-of-mass/spatial inertia mapping, cameras & lights, flex
/// kinematics, tendon paths/Jacobians, and tendon sleep wakeups (`mj_fwdKinematics`).
pub fn fwd_kinematics(model: &MjModel, data: &mut MjData) {
    kinematics(model, data);
    com_pos(model, data);
    camlight(model, data);
    flex(model, data);
    tendon(model, data);
    if wake_tendon(model, data) > 0 {
        update_sleep(model, data);
    }
}

/// Run position-stage forward dynamics (`mj_fwdPosition`).
///
/// Evaluates smooth kinematics, composite rigid body + tendon armature inertia (`make_m`,
/// `factor_m`), collision detection (`collision`) with sleeping-tree wakeups (`wake_collision`),
/// equality sleep wakeups, constraint assembly (`make_constraint`), constraint islands (`island`),
/// constraint inertia projection (`project_constraint`), actuator transmissions (`transmission`),
/// and implicit effective-metric construction (`eff_build`).
pub fn fwd_position(model: &MjModel, data: &mut MjData) {
    data.flg_energypos = false;
    data.flg_energyvel = false;

    fwd_kinematics(model, data);
    let tm_kin = &mut data.timer[TimerType::PosKinematics as usize];
    tm_kin.number = tm_kin.number.saturating_add(1);

    make_m(model, data);
    factor_m(model, data);

    crate::collision::collision(model, data);

    if wake_collision(model, data).unwrap_or(0) > 0 {
        update_sleep(model, data);
        crate::collision::collision(model, data);
    }

    if wake_equality(model, data).unwrap_or(0) > 0 {
        update_sleep(model, data);
    }

    make_constraint(model, data);
    island(model, data);
    let tm_make = &mut data.timer[TimerType::PosMake as usize];
    tm_make.number = tm_make.number.saturating_add(1);

    project_constraint(model, data);
    let tm_proj = &mut data.timer[TimerType::PosProject as usize];
    tm_proj.number = tm_proj.number.saturating_add(1);

    transmission(model, data);

    eff_build(model, data, is_metric(model), true);

    let tm_pos = &mut data.timer[TimerType::Position as usize];
    tm_pos.number = tm_pos.number.saturating_add(1);
}

/// Run velocity-stage forward dynamics (`mj_fwdVelocity`): flex-edge, tendon, and actuator
/// velocities, `CoM`-based spatial velocities, passive forces, and Coriolis/gravity/tendon-armature
/// bias forces (`qfrc_bias`).
pub fn fwd_velocity(model: &MjModel, data: &mut MjData) {
    data.flg_subtreevel = false;
    data.flg_energyvel = false;

    let nv = mjsize_usize(model.nv);
    let nflex = mjsize_usize(model.nflex);
    let nflexedge = mjsize_usize(model.nflexedge);
    let ntendon = mjsize_usize(model.ntendon);
    let nout = mjsize_usize(model.nout);

    // Flexedge velocities: skip interpolated and rigid flexes.
    zero(&mut data.flexedge_velocity[..nflexedge]);
    for f in 0..nflex {
        if model.flex_rigid[f] || model.flex_interp[f] != 0 {
            continue;
        }
        let num = idx(model.flex_edgenum[f]);
        if num > 0 {
            let adr = idx(model.flex_edgeadr[f]);
            mul_mat_vec_sparse(
                &mut data.flexedge_velocity[adr..adr + num],
                &data.flexedge_J,
                &data.qvel[..nv],
                num,
                &model.flexedge_J_rownnz[adr..adr + num],
                &model.flexedge_J_rowadr[adr..adr + num],
                &model.flexedge_J_colind,
                None,
            );
        }
    }

    // Tendon velocities (always sparse).
    if ntendon > 0 {
        mul_mat_vec_sparse(
            &mut data.ten_velocity[..ntendon],
            &data.ten_J,
            &data.qvel[..nv],
            ntendon,
            &model.ten_J_rownnz,
            &model.ten_J_rowadr,
            &model.ten_J_colind,
            None,
        );
    }

    // Actuator transmission velocities (always sparse).
    if model_disabled(model, DisableFlags::ACTUATION) {
        zero(&mut data.actuator_velocity[..nout]);
    } else if nout > 0 {
        mul_mat_vec_sparse(
            &mut data.actuator_velocity[..nout],
            &data.actuator_moment,
            &data.qvel[..nv],
            nout,
            &data.moment_rownnz,
            &data.moment_rowadr,
            &data.moment_colind,
            None,
        );
    }

    com_vel(model, data);
    passive(model, data);

    if is_metric(model) {
        velocity_constraint(model, data);
    } else {
        reference_constraint(model, data);
    }

    rne_into_bias(model, data);
    tendon_bias_into_bias(model, data);

    eff_shift(model, data);

    let tm_vel = &mut data.timer[TimerType::Velocity as usize];
    tm_vel.number = tm_vel.number.saturating_add(1);
}

// ------------------------------ Actuation stage helpers ------------------------------

#[inline]
fn unpack_servo_inputs(u: &[Real], spec: i32) -> [Real; 4] {
    let mut adr = 0_usize;
    let pos = if (spec & ctrl_input::POS) != 0 {
        let v = u[adr];
        adr += 1;
        v
    } else {
        0.0
    };
    let vel = if (spec & ctrl_input::VEL) != 0 {
        let v = u[adr];
        adr += 1;
        v
    } else {
        0.0
    };
    let ff = if (spec & ctrl_input::FF) != 0 {
        let v = u[adr];
        adr += 1;
        v
    } else {
        0.0
    };
    let voltage = if (spec & ctrl_input::VOLTAGE) != 0 {
        u[adr]
    } else {
        0.0
    };
    [pos, vel, ff, voltage]
}

fn dcmotor_voltage(
    u: &[Real],
    spec: i32,
    length: Real,
    velocity: Real,
    x_i: Real,
    gainprm: &[Real],
) -> Real {
    let mut voltage: Real = 0.0;
    let u4 = unpack_servo_inputs(u, spec);

    if (spec & (ctrl_input::POS | ctrl_input::VEL | ctrl_input::FF)) != 0 {
        let kp = gainprm[4];
        let ki = gainprm[5];
        let kd = gainprm[6];
        let torque = kp * (u4[0] - length) + kd * (u4[1] - velocity) + ki * x_i + u4[2];

        let r = gainprm[0];
        let k = gainprm[1];
        voltage = r / k * torque + k * velocity;

        let vmax = gainprm[7];
        if vmax > 0.0 {
            voltage = mju_clip(voltage, -vmax, vmax);
        }
    }

    voltage + u4[3]
}

fn clamp_vec(vec: &mut [Real], range: &[Real], limited: &[bool], n: usize, index: Option<&[i32]>) {
    for i in 0..n {
        if limited[i] {
            let j = index.map_or(i, |ind| idx(ind[i]));
            vec[j] = mju_clip(vec[j], range[2 * i], range[2 * i + 1]);
        }
    }
}

#[inline]
fn expmap_2_quat(v: &[Real; 3]) -> [Real; 4] {
    let angle = norm3(v);
    if angle < MJ_MINVAL {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        let axis = [v[0] / angle, v[1] / angle, v[2] / angle];
        axis_angle_2_quat(&axis, angle)
    }
}

#[allow(clippy::float_cmp)]
fn wrap_period(model: &MjModel, i: usize) -> Real {
    let dyntype = model.actuator_dyntype[i];
    let servo = model.actuator_gaintype[i] == (GainType::Fixed as i32)
        && model.actuator_biastype[i] == (BiasType::Affine as i32)
        && model.actuator_gainprm[MJ_NGAIN * i] == -model.actuator_biasprm[MJ_NBIAS * i + 1]
        && (dyntype == (DynType::None as i32)
            || dyntype == (DynType::Integrator as i32)
            || dyntype == (DynType::Filter as i32)
            || dyntype == (DynType::FilterExact as i32));
    let pid = model.actuator_gaintype[i] == (GainType::Pid as i32);

    if !servo && !pid {
        return 0.0;
    }

    let gear_base = 6 * idx(model.actuator_outadr[i]);
    let gear = &model.actuator_gear[gear_base..gear_base + 6];
    let trntype = model.actuator_trntype[i];

    if trntype == (TrnType::Site as i32)
        && model.actuator_trnid[2 * i + 1] >= 0
        && gear[0] == 0.0
        && gear[1] == 0.0
        && gear[2] == 0.0
    {
        return 2.0 * MJ_PI * norm3(&slice3(gear, 3));
    }

    if (trntype == (TrnType::Joint as i32) || trntype == (TrnType::JointInParent as i32))
        && model.jnt_type[idx(model.actuator_trnid[2 * i])] == (JointType::Ball as i32)
    {
        return 2.0 * MJ_PI * norm3(&slice3(gear, 0));
    }

    0.0
}

#[inline]
fn wrap_setpoint(u: Real, length: Real, period: Real) -> Real {
    let err = u - length;
    u - period * i32_to_real(mju_round(err / period))
}

#[inline]
fn wrap_act_setpoint(model: &MjModel, i: usize, val: Real, length: Real) -> Real {
    let period = wrap_period(model, i);
    if period > 0.0 {
        wrap_setpoint(val, length, period)
    } else {
        val
    }
}

#[inline]
fn clamp_integral_dot(err: Real, z: Real, imax: Real) -> Real {
    if imax > 0.0 {
        if z >= imax {
            return mju_min(err, 0.0);
        }
        if z <= -imax {
            return mju_max(err, 0.0);
        }
    }
    err
}

#[inline]
fn slew_limit(
    mut u: Real,
    u_prev: Real,
    slew_s: Real,
    dt: Real,
    period: Real,
    act_dot: &mut Real,
) -> Real {
    if period > 0.0 {
        u = wrap_setpoint(u, u_prev, period);
    }
    let slew = slew_s * dt;
    let u_eff = mju_clip(u, u_prev - slew, u_prev + slew);
    *act_dot = (u_eff - u_prev) / dt;
    u_eff
}

fn act_gravcomp(model: &MjModel, data: &mut MjData) {
    let njnt = mjsize_usize(model.njnt);
    if model.flg_gravcomp
        && !model_disabled(model, DisableFlags::GRAVITY)
        && norm3(&model.opt.gravity) != 0.0
    {
        for i in 0..njnt {
            if !model.jnt_actgravcomp[i] {
                continue;
            }
            let dofnum = match JointType::try_from(model.jnt_type[i]) {
                Ok(JointType::Free) => 6,
                Ok(JointType::Ball) => 3,
                Ok(JointType::Slide | JointType::Hinge) => 1,
                Err(_) => continue,
            };
            let dofadr = idx(model.jnt_dofadr[i]);
            add_to(
                &mut data.qfrc_actuator[dofadr..dofadr + dofnum],
                &data.qfrc_gravcomp[dofadr..dofadr + dofnum],
            );
        }
    }

    clamp_vec(
        &mut data.qfrc_actuator,
        &model.jnt_actfrcrange,
        &model.jnt_actfrclimited,
        njnt,
        Some(&model.jnt_dofadr),
    );
}

#[allow(clippy::too_many_lines)]
fn act_dynamics(model: &MjModel, data: &mut MjData, ctrl: &mut [Real], sleep_filter: bool) {
    let nactuator = mjsize_usize(model.nactuator);
    for i in 0..nactuator {
        let Ok(act_first) = usize::try_from(model.actuator_actadr[i]) else {
            continue;
        };
        if sleep_filter && actuator_sleep_state(model, data, i) == SleepState::Asleep {
            continue;
        }

        let uadr = idx(model.actuator_ctrladr[i]);
        let oadr = idx(model.actuator_outadr[i]);
        let actnum = idx(model.actuator_actnum[i]);
        if actnum == 0 {
            continue;
        }
        zero(&mut data.act_dot[act_first..act_first + actnum]);

        let dynprm = &model.actuator_dynprm[i * MJ_NDYN..(i + 1) * MJ_NDYN];
        let act_last = act_first + actnum - 1;

        match DynType::try_from(model.actuator_dyntype[i]) {
            Ok(DynType::Integrator) => {
                let num = idx(model.actuator_ctrlnum[i]);
                if num > 0 {
                    data.act_dot[act_last + 1 - num..=act_last]
                        .copy_from_slice(&ctrl[uadr..uadr + num]);
                }
            }
            Ok(DynType::Filter | DynType::FilterExact) => {
                let u = wrap_act_setpoint(model, i, ctrl[uadr], data.act[act_last]);
                let tau = mju_max(MJ_MINVAL, dynprm[0]);
                data.act_dot[act_last] = (u - data.act[act_last]) / tau;
            }
            Ok(DynType::Muscle) => {
                data.act_dot[act_last] = muscle_dynamics(ctrl[uadr], data.act[act_last], dynprm);
            }
            Ok(DynType::Pid) => {
                let mut adr = act_first;
                let period = wrap_period(model, i);

                let slew_s = dynprm[1];
                if slew_s > 0.0 {
                    ctrl[uadr] = slew_limit(
                        ctrl[uadr],
                        data.act[adr],
                        slew_s,
                        model.opt.timestep,
                        period,
                        &mut data.act_dot[adr],
                    );
                    adr += 1;
                }

                if model.actuator_gainprm[MJ_NGAIN * i] > 0.0 {
                    let mut err = ctrl[uadr] - data.actuator_length[oadr];
                    if period > 0.0 {
                        err -= period * i32_to_real(mju_round(err / period));
                    }
                    data.act_dot[adr] = clamp_integral_dot(err, data.act[adr], dynprm[0]);
                }
            }
            Ok(DynType::DcMotor) => {
                let gainprm = &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)];
                if dcmotor_slots(dynprm, gainprm).num_slots != actnum {
                    continue;
                }

                let mut adr = act_first;
                let velocity = data.actuator_velocity[oadr];
                let mut r = gainprm[0];
                let k = gainprm[1];
                let ki = gainprm[5];
                let te = dynprm[0];

                let slew_s = dynprm[7];
                if slew_s > 0.0 {
                    ctrl[uadr] = slew_limit(
                        ctrl[uadr],
                        data.act[adr],
                        slew_s,
                        model.opt.timestep,
                        0.0,
                        &mut data.act_dot[adr],
                    );
                    adr += 1;
                }

                let mut x_i: Real = 0.0;
                if ki > 0.0 {
                    x_i = data.act[adr];
                    let err = ctrl[uadr] - data.actuator_length[oadr];
                    data.act_dot[adr] = clamp_integral_dot(err, x_i, dynprm[8]);
                    adr += 1;
                }

                let cnum = idx(model.actuator_ctrlnum[i]);
                let v = dcmotor_voltage(
                    &ctrl[uadr..uadr + cnum],
                    model.actuator_ctrlspec[i],
                    data.actuator_length[oadr],
                    velocity,
                    x_i,
                    gainprm,
                );

                let rt = dynprm[2];
                if rt > 0.0 {
                    let c_th = dynprm[3];
                    let ta = dynprm[4];
                    let alpha = gainprm[2];
                    let t0 = gainprm[3];
                    let t_rise = data.act[adr];
                    r *= 1.0 + alpha * (t_rise + ta - t0);

                    let current = if te > 0.0 {
                        data.act[act_last]
                    } else {
                        (v - k * velocity) / r
                    };
                    data.act_dot[adr] = (r * current * current - t_rise / rt) / c_th;
                    adr += 1;
                }

                let sigma0 = dynprm[5];
                if sigma0 > 0.0 {
                    let biasprm = &model.actuator_biasprm[MJ_NBIAS * i..MJ_NBIAS * (i + 1)];
                    let f_c = biasprm[3];
                    let f_s = biasprm[4];
                    let v_s = biasprm[5];
                    let z = data.act[adr];
                    let g = lugre_stribeck(velocity, f_c, f_s, v_s);
                    let a = -sigma0 * velocity.abs() / mju_max(MJ_MINVAL, g);
                    data.act_dot[adr] = a * z + velocity;
                }

                if te > 0.0 {
                    let dimax = dynprm[1];
                    let mut i_dot = (v / r - k / r * velocity - data.act[act_last]) / te;
                    if dimax > 0.0 {
                        i_dot = mju_clip(i_dot, -dimax, dimax);
                    }
                    data.act_dot[act_last] = i_dot;
                }
            }
            Ok(DynType::None | DynType::User) | Err(_) => {}
        }
    }
}

fn clamp_tendon_act_force(model: &MjModel, force: &mut [Real], tendon_total_force: &mut Vec<Real>) {
    let nactuator = mjsize_usize(model.nactuator);
    let ntendon = mjsize_usize(model.ntendon);
    reuse_zero(tendon_total_force, ntendon);

    for i in 0..nactuator {
        if model.actuator_trntype[i] == (TrnType::Tendon as i32) {
            let tendon_id = idx(model.actuator_trnid[2 * i]);
            if model.tendon_actfrclimited[tendon_id] {
                tendon_total_force[tendon_id] += force[idx(model.actuator_outadr[i])];
            }
        }
    }

    for i in 0..nactuator {
        if model.actuator_trntype[i] != (TrnType::Tendon as i32) {
            continue;
        }
        let tendon_id = idx(model.actuator_trnid[2 * i]);
        let tendon_force = tendon_total_force[tendon_id];
        if model.tendon_actfrclimited[tendon_id] && tendon_force != 0.0 {
            let lo = model.tendon_actfrcrange[2 * tendon_id];
            let hi = model.tendon_actfrcrange[2 * tendon_id + 1];
            let oadr = idx(model.actuator_outadr[i]);
            if tendon_force < lo {
                force[oadr] *= lo / tendon_force;
            } else if tendon_force > hi {
                force[oadr] *= hi / tendon_force;
            }
        }
    }
}

fn clamp_act_force(model: &MjModel, force: &mut [Real]) {
    let nactuator = mjsize_usize(model.nactuator);
    for i in 0..nactuator {
        if !model.actuator_forcelimited[i] {
            continue;
        }
        let lo = model.actuator_forcerange[2 * i];
        let hi = model.actuator_forcerange[2 * i + 1];
        let oadr = idx(model.actuator_outadr[i]);

        if model.actuator_gaintype[i] == (GainType::So3 as i32) {
            let f3 = slice3(force, oadr);
            let nrm = norm3(&f3);
            if nrm > hi {
                let scaled = scl3(&f3, hi / nrm);
                force[oadr..oadr + 3].copy_from_slice(&scaled);
            }
        } else {
            let outnum = idx(model.actuator_outnum[i]);
            for slot in &mut force[oadr..oadr + outnum] {
                *slot = mju_clip(*slot, lo, hi);
            }
        }
    }
}

fn act_force_dcmotor_mech(model: &MjModel, data: &MjData, force: &mut [Real], sleep_filter: bool) {
    let nactuator = mjsize_usize(model.nactuator);
    for i in 0..nactuator {
        if model.actuator_biastype[i] != (BiasType::DcMotor as i32) {
            continue;
        }
        if sleep_filter && actuator_sleep_state(model, data, i) == SleepState::Asleep {
            continue;
        }
        if actuator_disabled(model, i) || model.actuator_plugin[i] >= 0 {
            continue;
        }

        let biasprm = &model.actuator_biasprm[MJ_NBIAS * i..MJ_NBIAS * (i + 1)];
        let dynprm = &model.actuator_dynprm[MJ_NDYN * i..MJ_NDYN * (i + 1)];
        let oadr = idx(model.actuator_outadr[i]);

        let amp = biasprm[0];
        if amp != 0.0 {
            let np = biasprm[1];
            let phi = biasprm[2];
            force[oadr] += amp * (np * data.actuator_length[oadr] + phi).sin();
        }

        let sigma0 = dynprm[5];
        if sigma0 > 0.0 {
            let sigma1 = dynprm[6];
            let gainprm = &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)];
            let slots = dcmotor_slots(dynprm, gainprm);
            if slots.bristle >= 0 {
                let adr = idx(model.actuator_actadr[i] + slots.bristle);
                let z = data.act[adr];
                let z_dot = data.act_dot[adr];
                force[oadr] -= sigma0 * z + sigma1 * z_dot;
            }
        }
    }
}

// ------------------------------ Actuation & acceleration stages ------------------------------

/// Run actuation-stage forward dynamics (`mj_fwdActuation`), evaluating delayed/clamped controls,
/// activation derivatives `act_dot`, `actuator_force`, and generalized actuator forces
/// `qfrc_actuator` (including actuator-routed gravity compensation and joint force limits).
#[allow(clippy::too_many_lines)]
pub fn fwd_actuation(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let nu = mjsize_usize(model.nu);
    let nactuator = mjsize_usize(model.nactuator);
    let nout = mjsize_usize(model.nout);
    let ntendon = mjsize_usize(model.ntendon);

    zero(&mut data.actuator_force[..nout]);

    let sleep_filter = model_enabled(model, EnableFlags::SLEEP);

    if nactuator == 0 || model_disabled(model, DisableFlags::ACTUATION) {
        zero(&mut data.qfrc_actuator[..nv]);
        if !model_disabled(model, DisableFlags::ACTUATION) {
            act_gravcomp(model, data);
        }
        let tm_act = &mut data.timer[TimerType::Actuation as usize];
        tm_act.number = tm_act.number.saturating_add(1);
        return;
    }

    with_slot::<ForwardScratch, _>(data, SLOT_FORWARD, |data, sc| {
        let st = &mut sc.step;
        let mut tendon_frclimited = false;
        reuse_slice(&mut st.ctrl, &data.ctrl[..nu]);

        // Overwrite delayed actuators from circular history buffers.
        let mut hist_tmp = [0.0 as Real; 8];
        for i in 0..nactuator {
            if model.actuator_delay[i] != 0.0 {
                let adr = idx(model.actuator_ctrladr[i]);
                let dim = idx(model.actuator_ctrlnum[i]);
                if dim == 0 {
                    continue;
                }
                if dim <= hist_tmp.len() {
                    if let Ok(vals) = read_ctrl(model, data, i, data.time, &mut hist_tmp[..dim], -1)
                    {
                        st.ctrl[adr..adr + dim].copy_from_slice(vals);
                    }
                } else {
                    reuse_zero(&mut st.dyn_tmp, dim);
                    if let Ok(vals) = read_ctrl(model, data, i, data.time, &mut st.dyn_tmp, -1) {
                        st.ctrl[adr..adr + dim].copy_from_slice(vals);
                    }
                }
            }
        }

        if !model_disabled(model, DisableFlags::CLAMPCTRL) {
            clamp_vec(
                &mut st.ctrl,
                &model.actuator_ctrlrange,
                &model.actuator_ctrllimited,
                nu,
                None,
            );
        }

        if let Some(bad_idx) = st.ctrl[..nu].iter().position(|&x| is_bad(x)) {
            warning(data, WarningType::BadCtrl, to_i32(bad_idx));
            zero(&mut st.ctrl);
        }

        if model.na > 0 {
            act_dynamics(model, data, &mut st.ctrl, sleep_filter);
        }

        // Evaluate `act_dot` for stateful custom actuator plugins.
        if !model.actuator_plugins.is_empty() {
            let mut act_dot_buf = core::mem::take(&mut data.act_dot);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for i in 0..nactuator {
                    if model.actuator_plugin[i] < 0 || actuator_disabled(model, i) {
                        continue;
                    }
                    if sleep_filter && actuator_sleep_state(model, data, i) == SleepState::Asleep {
                        continue;
                    }
                    let actnum = idx(model.actuator_actnum[i]);
                    if actnum == 0 {
                        continue;
                    }
                    let Ok(act_first) = usize::try_from(model.actuator_actadr[i]) else {
                        continue;
                    };
                    if let Some(plugin) = model.actuator_plugin_for(i) {
                        let uadr = idx(model.actuator_ctrladr[i]);
                        let oadr = idx(model.actuator_outadr[i]);
                        let ctrl_val = if model.actuator_ctrlnum[i] > 0 {
                            st.ctrl[uadr]
                        } else {
                            0.0
                        };
                        let view = ActuatorView {
                            model,
                            data,
                            actuator_id: i,
                            length: data.actuator_length[oadr],
                            velocity: data.actuator_velocity[oadr],
                            ctrl: ctrl_val,
                            act: &data.act[act_first..act_first + actnum],
                        };
                        plugin.act_dot(view, &mut act_dot_buf[act_first..act_first + actnum]);
                    }
                }
            }));
            data.act_dot = act_dot_buf;
            if let Err(payload) = res {
                std::panic::resume_unwind(payload);
            }
        }

        // Compute actuator_force = gain .* [ctrl / act] + bias.
        for i in 0..nactuator {
            if sleep_filter && actuator_sleep_state(model, data, i) == SleepState::Asleep {
                continue;
            }
            if actuator_disabled(model, i) {
                continue;
            }
            if model.actuator_plugin[i] >= 0 {
                if ntendon > 0
                    && !tendon_frclimited
                    && model.actuator_trntype[i] == (TrnType::Tendon as i32)
                {
                    tendon_frclimited =
                        model.tendon_actfrclimited[idx(model.actuator_trnid[2 * i])];
                }
                if let Some(plugin) = model.actuator_plugin_for(i) {
                    let uadr = idx(model.actuator_ctrladr[i]);
                    let oadr = idx(model.actuator_outadr[i]);
                    let actnum = idx(model.actuator_actnum[i]);
                    let ctrl_val = if model.actuator_ctrlnum[i] > 0 {
                        st.ctrl[uadr]
                    } else {
                        0.0
                    };
                    let mut next_act_stack = [0.0 as Real; 8];
                    let act_slice: &[Real] = if actnum == 0 {
                        &[]
                    } else {
                        let act_first = idx(model.actuator_actadr[i]);
                        if model.actuator_actearly[i] {
                            if actnum <= next_act_stack.len() {
                                for (k, slot) in next_act_stack[..actnum].iter_mut().enumerate() {
                                    *slot = next_activation(
                                        model,
                                        data,
                                        i,
                                        act_first + k,
                                        data.act_dot[act_first + k],
                                    );
                                }
                                &next_act_stack[..actnum]
                            } else {
                                reuse_cap(&mut st.next_act_heap, actnum);
                                for k in 0..actnum {
                                    st.next_act_heap.push(next_activation(
                                        model,
                                        data,
                                        i,
                                        act_first + k,
                                        data.act_dot[act_first + k],
                                    ));
                                }
                                &st.next_act_heap[..actnum]
                            }
                        } else {
                            &data.act[act_first..act_first + actnum]
                        }
                    };
                    let view = ActuatorView {
                        model,
                        data,
                        actuator_id: i,
                        length: data.actuator_length[oadr],
                        velocity: data.actuator_velocity[oadr],
                        ctrl: ctrl_val,
                        act: act_slice,
                    };
                    let force = plugin.compute_force(view);
                    data.actuator_force[oadr] = force;
                }
                continue;
            }

            let uadr = idx(model.actuator_ctrladr[i]);
            let oadr = idx(model.actuator_outadr[i]);

            // SO(3) geodesic orientation servo.
            if model.actuator_gaintype[i] == (GainType::So3 as i32) {
                let q_tgt = if model.actuator_ctrlspec[i] == (CtrlChart::Quat as i32) {
                    let mut q = slice4(&st.ctrl, uadr);
                    let _ = normalize4(&mut q);
                    q
                } else {
                    let u = if model.actuator_dyntype[i] == (DynType::None as i32) {
                        slice3(&st.ctrl, uadr)
                    } else {
                        let act_adr = idx(model.actuator_actadr[i]);
                        if model.actuator_actearly[i] {
                            [
                                next_activation(model, data, i, act_adr, data.act_dot[act_adr]),
                                next_activation(
                                    model,
                                    data,
                                    i,
                                    act_adr + 1,
                                    data.act_dot[act_adr + 1],
                                ),
                                next_activation(
                                    model,
                                    data,
                                    i,
                                    act_adr + 2,
                                    data.act_dot[act_adr + 2],
                                ),
                            ]
                        } else {
                            slice3(&data.act, act_adr)
                        }
                    };
                    expmap_2_quat(&u)
                };

                let q_cur = expmap_2_quat(&slice3(&data.actuator_length, oadr));
                let err = sub_quat(&q_tgt, &q_cur);
                let kp = model.actuator_gainprm[MJ_NGAIN * i];
                let prm = &model.actuator_biasprm[MJ_NBIAS * i..MJ_NBIAS * (i + 1)];
                for k in 0..3 {
                    data.actuator_force[oadr + k] =
                        kp * err[k] + prm[0] + prm[2] * data.actuator_velocity[oadr + k];
                }
                continue;
            }

            if ntendon > 0
                && !tendon_frclimited
                && model.actuator_trntype[i] == (TrnType::Tendon as i32)
            {
                tendon_frclimited = model.tendon_actfrclimited[idx(model.actuator_trnid[2 * i])];
            }

            let dynprm = &model.actuator_dynprm[MJ_NDYN * i..MJ_NDYN * (i + 1)];
            let gainprm = &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)];
            let gaintype = GainType::try_from(model.actuator_gaintype[i]);
            let actnum = idx(model.actuator_actnum[i]);

            let gain = match gaintype {
                Ok(GainType::Fixed) => gainprm[0],
                Ok(GainType::Pid) => 0.0,
                Ok(GainType::Affine) => {
                    gainprm[0]
                        + gainprm[1] * data.actuator_length[oadr]
                        + gainprm[2] * data.actuator_velocity[oadr]
                }
                Ok(GainType::Muscle) => muscle_gain(
                    data.actuator_length[oadr],
                    data.actuator_velocity[oadr],
                    &slice2(&model.actuator_lengthrange, 2 * oadr),
                    model.actuator_acc0[oadr],
                    gainprm,
                ),
                Ok(GainType::DcMotor) => {
                    let r = dcmotor_resistance(model, data, i);
                    let k = gainprm[1];
                    let slots = dcmotor_slots(dynprm, gainprm);
                    let g = if dynprm[0] > 0.0 { k } else { k / r };
                    let cnum = idx(model.actuator_ctrlnum[i]);
                    if model.actuator_ctrlspec[i] != ctrl_input::VOLTAGE && cnum > 0 {
                        let x_i = if slots.integral >= 0 {
                            data.act[idx(model.actuator_actadr[i] + slots.integral)]
                        } else {
                            0.0
                        };
                        st.ctrl[uadr] = dcmotor_voltage(
                            &st.ctrl[uadr..uadr + cnum],
                            model.actuator_ctrlspec[i],
                            data.actuator_length[oadr],
                            data.actuator_velocity[oadr],
                            x_i,
                            gainprm,
                        );
                    }
                    g
                }
                Ok(GainType::So3 | GainType::User) | Err(_) => 1.0,
            };

            let dcmotor_no_current = gaintype == Ok(GainType::DcMotor) && dynprm[0] <= 0.0;

            if gaintype == Ok(GainType::Pid) {
                let prm = &model.actuator_biasprm[MJ_NBIAS * i..MJ_NBIAS * (i + 1)];
                let cnum = idx(model.actuator_ctrlnum[i]);
                let u4 =
                    unpack_servo_inputs(&st.ctrl[uadr..uadr + cnum], model.actuator_ctrlspec[i]);
                let qref = wrap_act_setpoint(model, i, u4[0], data.actuator_length[oadr]);
                let vref = u4[1];
                let ff = u4[2];
                data.actuator_force[oadr] = -prm[1] * qref - prm[2] * vref + ff;

                if actnum > 0 && gainprm[0] > 0.0 {
                    let act_adr = idx(model.actuator_actadr[i]) + actnum - 1;
                    let z = if model.actuator_actearly[i] {
                        next_activation(model, data, i, act_adr, data.act_dot[act_adr])
                    } else {
                        data.act[act_adr]
                    };
                    data.actuator_force[oadr] += gainprm[0] * z;
                }
            } else {
                let raw_input = if actnum == 0 || dcmotor_no_current {
                    if model.actuator_ctrlnum[i] > 0 {
                        st.ctrl[uadr]
                    } else {
                        0.0
                    }
                } else {
                    let act_adr = idx(model.actuator_actadr[i]) + actnum - 1;
                    if model.actuator_actearly[i] {
                        next_activation(model, data, i, act_adr, data.act_dot[act_adr])
                    } else {
                        data.act[act_adr]
                    }
                };
                let input = wrap_act_setpoint(model, i, raw_input, data.actuator_length[oadr]);
                data.actuator_force[oadr] = gain * input;
            }

            let biasprm = &model.actuator_biasprm[MJ_NBIAS * i..MJ_NBIAS * (i + 1)];
            let bias = match BiasType::try_from(model.actuator_biastype[i]) {
                Ok(BiasType::None | BiasType::So3 | BiasType::User) | Err(_) => 0.0,
                Ok(BiasType::Affine) => {
                    biasprm[0]
                        + biasprm[1] * data.actuator_length[oadr]
                        + biasprm[2] * data.actuator_velocity[oadr]
                }
                Ok(BiasType::Muscle) => muscle_bias(
                    data.actuator_length[oadr],
                    &slice2(&model.actuator_lengthrange, 2 * oadr),
                    model.actuator_acc0[oadr],
                    biasprm,
                ),
                Ok(BiasType::DcMotor) => {
                    let te = model.actuator_dynprm[MJ_NDYN * i];
                    if te <= 0.0 {
                        -gain * gainprm[1] * data.actuator_velocity[oadr]
                    } else {
                        0.0
                    }
                }
            };

            data.actuator_force[oadr] += bias;
        }

        if tendon_frclimited {
            clamp_tendon_act_force(
                model,
                &mut data.actuator_force[..nout],
                &mut st.tendon_total_force,
            );
        }
    });
    clamp_act_force(model, &mut data.actuator_force[..nout]);

    let mut force_buf = core::mem::take(&mut data.actuator_force);
    act_force_dcmotor_mech(model, data, &mut force_buf[..nout], sleep_filter);
    mul_mat_t_vec_sparse(
        &mut data.qfrc_actuator[..nv],
        &data.actuator_moment,
        &force_buf[..nout],
        nout,
        nv,
        &data.moment_rownnz,
        &data.moment_rowadr,
        &data.moment_colind,
    );
    data.actuator_force = force_buf;

    act_gravcomp(model, data);

    let tm_act = &mut data.timer[TimerType::Actuation as usize];
    tm_act.number = tm_act.number.saturating_add(1);
}

#[inline]
const fn slice9(s: &[Real], offset: usize) -> [Real; 9] {
    [
        s[offset],
        s[offset + 1],
        s[offset + 2],
        s[offset + 3],
        s[offset + 4],
        s[offset + 5],
        s[offset + 6],
        s[offset + 7],
        s[offset + 8],
    ]
}

#[inline]
#[allow(clippy::cast_sign_loss)]
fn add_to_scl_ind(res: &mut [Real], vec: &[Real], ind: &[i32], scl: Real) {
    for &i in ind {
        let k = i as usize;
        res[k] += vec[k] * scl;
    }
}

#[inline]
#[allow(clippy::cast_sign_loss)]
fn gather(res: &mut [Real], vec: &[Real], ind: &[i32], n: usize) {
    for i in 0..n {
        res[i] = vec[ind[i] as usize];
    }
}

#[inline]
#[allow(clippy::cast_sign_loss)]
fn gather_masked(res: &mut [Real], vec: &[Real], ind: &[i32], n: usize) {
    for i in 0..n {
        let k = ind[i];
        res[i] = if k >= 0 { vec[k as usize] } else { 0.0 };
    }
}

#[inline]
#[allow(clippy::cast_sign_loss)]
fn gather_int(res: &mut [i32], vec: &[i32], ind: &[i32], n: usize) {
    for i in 0..n {
        res[i] = vec[ind[i] as usize];
    }
}

#[inline]
#[allow(clippy::cast_sign_loss)]
fn scatter(res: &mut [Real], vec: &[Real], ind: &[i32], n: usize) {
    for i in 0..n {
        res[ind[i] as usize] = vec[i];
    }
}

/// Assemble unconstrained generalized smooth force `qfrc_smooth` and solve for `qacc_smooth`
/// (`fwdAcceleration`, `skip_smooth`: `0` = all, `1` = skip, `2` = unconstrained tail only).
#[allow(clippy::too_many_lines)]
fn fwd_acceleration_impl(model: &MjModel, data: &mut MjData, skip_smooth: i32) {
    let full_nv = mjsize_usize(model.nv);
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nv_awake) < model.nv;

    if sleep_filter {
        let nv_awake = idx(data.nv_awake);
        let awake = &data.dof_awake_ind[..nv_awake];
        sub_ind(
            &mut data.qfrc_smooth,
            &data.qfrc_passive,
            &data.qfrc_bias,
            awake,
        );
        add_to_ind(&mut data.qfrc_smooth, &data.qfrc_applied, awake);
        add_to_ind(&mut data.qfrc_smooth, &data.qfrc_actuator, awake);
    } else {
        sub(
            &mut data.qfrc_smooth[..full_nv],
            &data.qfrc_passive[..full_nv],
            &data.qfrc_bias[..full_nv],
        );
        add_to(
            &mut data.qfrc_smooth[..full_nv],
            &data.qfrc_applied[..full_nv],
        );
        add_to(
            &mut data.qfrc_smooth[..full_nv],
            &data.qfrc_actuator[..full_nv],
        );
    }

    let mut qfrc_smooth = core::mem::take(&mut data.qfrc_smooth);
    xfrc_accumulate(model, data, &mut qfrc_smooth[..full_nv]);
    data.qfrc_smooth = qfrc_smooth;

    if data.efm_active != 0 {
        if skip_smooth == 1 {
            if sleep_filter {
                let nv_awake = idx(data.nv_awake);
                for j in 0..nv_awake {
                    let k = idx(data.dof_awake_ind[j]);
                    data.qacc_smooth[k] = 0.0;
                }
            } else {
                zero(&mut data.qacc_smooth[..full_nv]);
            }
            return;
        }
        if skip_smooth == 2 {
            let mut qacc_smooth = core::mem::take(&mut data.qacc_smooth);
            eff_solve_unconstrained(model, data, &mut qacc_smooth[..full_nv]);
            data.qacc_smooth = qacc_smooth;
            return;
        }

        with_slot::<ForwardScratch, _>(data, SLOT_FORWARD, |data, sc| {
            let st = &mut sc.step;
            reuse_zero(&mut st.qfrc_eff, full_nv);
            if sleep_filter {
                let nv_awake = idx(data.nv_awake);
                let awake = &data.dof_awake_ind[..nv_awake];
                add_ind(&mut st.qfrc_eff, &data.qfrc_smooth, &data.efm_c, awake);
                if !data.efm_ca.is_empty() {
                    add_to_ind(&mut st.qfrc_eff, &data.efm_ca, awake);
                }
                reuse_zero(&mut st.qacc_eff, full_nv);
                eff_solve(model, data, &mut st.qacc_eff, &st.qfrc_eff);
                let awake = &data.dof_awake_ind[..nv_awake];
                copy_ind(&mut data.qacc_smooth, &st.qacc_eff, awake);
            } else {
                add(
                    &mut st.qfrc_eff[..full_nv],
                    &data.qfrc_smooth[..full_nv],
                    &data.efm_c[..full_nv],
                );
                if !data.efm_ca.is_empty() {
                    add_to(&mut st.qfrc_eff[..full_nv], &data.efm_ca[..full_nv]);
                }
                let mut qacc_smooth = core::mem::take(&mut data.qacc_smooth);
                eff_solve(model, data, &mut qacc_smooth[..full_nv], &st.qfrc_eff);
                data.qacc_smooth = qacc_smooth;
            }
        });
        return;
    }

    if sleep_filter {
        let nv_awake = idx(data.nv_awake);
        let awake = &data.dof_awake_ind[..nv_awake];
        copy_ind(&mut data.qacc_smooth, &data.qfrc_smooth, awake);
        solve_ld(
            &mut data.qacc_smooth[..full_nv],
            &data.qLD,
            &data.qLDiagInv,
            nv_awake,
            1,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            Some(awake),
        );
    } else {
        copy(
            &mut data.qacc_smooth[..full_nv],
            &data.qfrc_smooth[..full_nv],
        );
        solve_ld(
            &mut data.qacc_smooth[..full_nv],
            &data.qLD,
            &data.qLDiagInv,
            full_nv,
            1,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            None,
        );
    }
}

/// Assemble unconstrained generalized smooth force `qfrc_smooth` (`qfrc_passive - qfrc_bias +
/// qfrc_applied + qfrc_actuator + J^T * xfrc_applied`) and solve `M * qacc_smooth = qfrc_smooth`
/// (or `(M + K) * qacc_smooth = qfrc_smooth + c` when the discrete effective metric is active)
/// (`mj_fwdAcceleration`).
pub fn fwd_acceleration(model: &MjModel, data: &mut MjData) {
    fwd_acceleration_impl(model, data, 0);
}

// ------------------------------ Constraint stage & warmstart ------------------------------

fn warmstart(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let nefc = idx(data.nefc);

    if model_disabled(model, DisableFlags::WARMSTART) {
        copy(&mut data.qacc[..nv], &data.qacc_smooth[..nv]);
        zero(&mut data.efc_force[..nefc]);
        return;
    }

    copy(&mut data.qacc[..nv], &data.qacc_warmstart[..nv]);

    with_slot::<ForwardScratch, _>(data, SLOT_FORWARD, |data, sc| {
        let st = &mut sc.step;
        reuse_zero(&mut st.jar, nefc);
        mul_jac_vec(model, data, &mut st.jar, &data.qacc_warmstart[..nv]);
        sub_from(&mut st.jar, &data.efc_aref[..nefc]);

        let mut cost_warmstart: Real = 0.0;
        constraint_update(model, data, &st.jar, Some(&mut cost_warmstart));

        if model.opt.solver == (SolverType::Pgs as i32) {
            let mut pgs_warmstart = dot(&data.efc_force[..nefc], &data.efc_b[..nefc]);
            reuse_zero(&mut st.arf, nefc);
            if is_sparse(model) {
                mul_mat_vec_sparse(
                    &mut st.arf,
                    &data.efc_AR,
                    &data.efc_force[..nefc],
                    nefc,
                    &data.efc_AR_rownnz[..nefc],
                    &data.efc_AR_rowadr[..nefc],
                    &data.efc_AR_colind,
                    None,
                );
            } else {
                mul_mat_vec(
                    &mut st.arf,
                    &data.efc_AR,
                    &data.efc_force[..nefc],
                    nefc,
                    nefc,
                );
            }
            pgs_warmstart += dot(&data.efc_force[..nefc], &st.arf) / 2.0;

            if pgs_warmstart > 0.0 {
                zero(&mut data.efc_force[..nefc]);
            }
        } else {
            reuse_zero(&mut st.da, nv);
            reuse_zero(&mut st.mda, nv);
            sub(
                &mut st.da,
                &data.qacc_warmstart[..nv],
                &data.qacc_smooth[..nv],
            );
            mul_m(model, data, &mut st.mda, &st.da);
            if data.efm_active != 0 {
                eff_mul_add(model, data, &mut st.mda, &st.da, true);
            }
            cost_warmstart += dot(&st.da, &st.mda) / 2.0;

            reuse_slice(&mut st.efc_b, &data.efc_b[..nefc]);
            let mut cost_smooth: Real = 0.0;
            constraint_update(model, data, &st.efc_b, Some(&mut cost_smooth));

            if cost_warmstart > cost_smooth {
                copy(&mut data.qacc[..nv], &data.qacc_smooth[..nv]);
            }
        }
    });

    // `constraint_update` populates `qfrc_constraint`; `fwd_constraint_core` owns `qfrc_constraint`
    // and expects unconstrained tail DOFs to remain zero when islands scatter only `nidof` DOFs.
    zero(&mut data.qfrc_constraint[..nv]);

    if data.nisland > 0 {
        let nidof = idx(data.nidof);
        for i in nidof..nv {
            let dof = idx(data.map_idof2dof[i]);
            data.qacc[dof] = data.qacc_smooth[dof];
        }
    }
}

fn solve_island_task(model: &MjModel, data: &mut MjData, skip_smooth: i32, island_id: usize) {
    let flg_skip = i32::from(skip_smooth != 0 && data.island_nefc[island_id] > 0);
    if model.opt.solver == (SolverType::Newton as i32) {
        sol_newton_island(model, data, island_id, model.opt.iterations, flg_skip);
    } else if model.opt.solver == (SolverType::Cg as i32) {
        sol_cg_island(model, data, island_id, model.opt.iterations, flg_skip);
    } else {
        sol_pgs_island(model, data, island_id, model.opt.iterations);
    }
}

fn discrete_gyro(model: &MjModel, data: &mut MjData) {
    let ntree = mjsize_usize(model.ntree);
    if model.opt.integrator != (Integrator::Discrete as i32) || data.efm_active == 0 || ntree == 0 {
        return;
    }

    with_slot::<ForwardScratch, _>(data, SLOT_FORWARD, |data, sc| {
        let st = &mut sc.step;
        reuse_zero(&mut st.jnts, ntree);
        let njnt = free_gyro_joints(model, data, &mut st.jnts);
        for &j in &st.jnts[..njnt] {
            let mut a_mat = [0.0 as Real; 36];
            if !free_mhat(model, data, j, model.opt.timestep, &mut a_mat, true) {
                continue;
            }

            let adr = idx(model.jnt_dofadr[j]);
            let mut rhs = [0.0 as Real; 6];
            add(
                &mut rhs,
                &data.qfrc_smooth[adr..adr + 6],
                &data.efm_c[adr..adr + 6],
            );
            if !data.efm_ca.is_empty() {
                add_to(&mut rhs, &data.efm_ca[adr..adr + 6]);
            }

            let mut pivot = [0_usize; 6];
            if factor_lu6(&mut a_mat, &mut pivot) {
                let x = solve_lu6(&a_mat, &rhs, &pivot);
                data.qacc[adr..adr + 6].copy_from_slice(&x);
            }
        }
    });
}

#[allow(clippy::too_many_lines)]
fn fwd_constraint_core(
    model: &MjModel,
    data: &mut MjData,
    solver: SolverType,
    flg_island: bool,
    skip_smooth: i32,
) {
    let nv = mjsize_usize(model.nv);
    let nefc = idx(data.nefc);
    let nisland = idx(data.nisland);

    zero(&mut data.qfrc_constraint[..nv]);

    if nefc == 0 {
        copy(&mut data.qacc[..nv], &data.qacc_smooth[..nv]);
        data.solver_niter[..MJ_NISLAND].fill(0);
        discrete_gyro(model, data);
        let tm_con = &mut data.timer[TimerType::Constraint as usize];
        tm_con.number = tm_con.number.saturating_add(1);
        return;
    }

    // D-SKIP-AFTER-INVERSE safety guard: if `inv_position` ran without `DIAGEXACT`, `efc_AR` was
    // left unpopulated (`clear_efc`); lazily project `efc_AR` before any dual (`PGS`) or `NoSlip`
    // pass reads it.
    let needs_ar = is_dual(model)
        || (model.opt.noslip_iterations > 0
            && (solver == SolverType::Pgs || !model_enabled(model, EnableFlags::PRIMALNOSLIP)));
    if needs_ar && data.efc_AR.is_empty() {
        project_constraint(model, data);
    }

    if skip_smooth != 0 {
        zero(&mut data.efc_b[..nefc]);
        copy(&mut data.qacc[..nv], &data.qacc_warmstart[..nv]);
        let nidof = idx(data.nidof);
        if nisland > 0 && nidof < nv {
            if skip_smooth == 2 {
                let sleep_on = model_enabled(model, EnableFlags::SLEEP);
                for i in nidof..nv {
                    let dof = idx(data.map_idof2dof[i]);
                    let asleep = sleep_on && data.tree_awake[idx(model.dof_treeid[dof])] == 0;
                    data.qacc[dof] = if asleep { 0.0 } else { data.qacc_smooth[dof] };
                }
            } else if model_enabled(model, EnableFlags::SLEEP) {
                for i in nidof..nv {
                    let dof = idx(data.map_idof2dof[i]);
                    data.qacc[dof] = 0.0;
                }
            }
        }
    } else {
        let mut efc_b = core::mem::take(&mut data.efc_b);
        mul_jac_vec(model, data, &mut efc_b[..nefc], &data.qacc_smooth[..nv]);
        sub_from(&mut efc_b[..nefc], &data.efc_aref[..nefc]);
        data.efc_b = efc_b;

        warmstart(model, data);
    }
    data.solver_niter[..MJ_NISLAND].fill(0);

    let islands_supported = flg_island
        && nisland > 0
        && !model_enabled(model, EnableFlags::IPC)
        && !eff_cg_monolithic(model, data, solver as i32);

    if islands_supported {
        match solver {
            SolverType::Pgs => {
                for isl in 0..nisland {
                    solve_island_task(model, data, skip_smooth, isl);
                }
            }
            SolverType::Cg | SolverType::Newton => {
                let nidof = idx(data.nidof);
                if nisland == 1 && nidof == nv {
                    copy(&mut data.ifrc_smooth[..nv], &data.qfrc_smooth[..nv]);
                    if skip_smooth == 1 {
                        zero(&mut data.iacc_smooth[..nv]);
                    } else {
                        copy(&mut data.iacc_smooth[..nv], &data.qacc_smooth[..nv]);
                    }
                    copy(&mut data.iacc[..nv], &data.qacc[..nv]);
                } else {
                    gather(
                        &mut data.ifrc_smooth[..nidof],
                        &data.qfrc_smooth[..nv],
                        &data.map_idof2dof,
                        nidof,
                    );
                    if skip_smooth == 1 {
                        zero(&mut data.iacc_smooth[..nidof]);
                    } else {
                        gather(
                            &mut data.iacc_smooth[..nidof],
                            &data.qacc_smooth[..nv],
                            &data.map_idof2dof,
                            nidof,
                        );
                    }
                    gather(
                        &mut data.iacc[..nidof],
                        &data.qacc[..nv],
                        &data.map_idof2dof,
                        nidof,
                    );
                }

                // Always synchronize `efc_aref -> iefc_aref` because Rust stores separate `Vec`s
                // even when `nisland == 1`.
                if nisland == 1 {
                    copy(&mut data.iefc_aref[..nefc], &data.efc_aref[..nefc]);
                } else {
                    gather(
                        &mut data.iefc_aref[..nefc],
                        &data.efc_aref[..nefc],
                        &data.map_iefc2efc,
                        nefc,
                    );
                }

                for isl in 0..nisland {
                    solve_island_task(model, data, skip_smooth, isl);
                }

                if nisland == 1 && nidof == nv {
                    copy(&mut data.qacc[..nv], &data.iacc[..nv]);
                    copy(&mut data.qfrc_constraint[..nv], &data.ifrc_constraint[..nv]);
                } else {
                    scatter(
                        &mut data.qacc[..nv],
                        &data.iacc[..nidof],
                        &data.map_idof2dof,
                        nidof,
                    );
                    scatter(
                        &mut data.qfrc_constraint[..nv],
                        &data.ifrc_constraint[..nidof],
                        &data.map_idof2dof,
                        nidof,
                    );
                }

                // Always synchronize `iefc_force -> efc_force` and `iefc_state -> efc_state`
                // (`D-ISLAND-EFC-STATE` fix: unconditional across all integrators, not gated on
                // `skip_smooth`).
                if nisland == 1 {
                    copy(&mut data.efc_force[..nefc], &data.iefc_force[..nefc]);
                    data.efc_state[..nefc].copy_from_slice(&data.iefc_state[..nefc]);
                } else {
                    gather(
                        &mut data.efc_force[..nefc],
                        &data.iefc_force[..nefc],
                        &data.map_efc2iefc,
                        nefc,
                    );
                    gather_int(
                        &mut data.efc_state[..nefc],
                        &data.iefc_state[..nefc],
                        &data.map_efc2iefc,
                        nefc,
                    );
                }
            }
        }

        if model.opt.noslip_iterations > 0
            && (solver == SolverType::Pgs || !model_enabled(model, EnableFlags::PRIMALNOSLIP))
        {
            for isl in 0..nisland {
                sol_noslip_island(model, data, isl, model.opt.noslip_iterations);
            }
        }
    } else {
        match solver {
            SolverType::Pgs => sol_pgs(model, data, model.opt.iterations),
            SolverType::Cg => sol_cg(model, data, model.opt.iterations, skip_smooth),
            SolverType::Newton => sol_newton(model, data, model.opt.iterations, skip_smooth),
        }

        if model.opt.noslip_iterations > 0
            && (solver == SolverType::Pgs || !model_enabled(model, EnableFlags::PRIMALNOSLIP))
        {
            sol_noslip(model, data, model.opt.noslip_iterations);
        }
    }

    if is_dual(model) {
        dual_finish(model, data);
    }

    discrete_gyro(model, data);
    let tm_con = &mut data.timer[TimerType::Constraint as usize];
    tm_con.number = tm_con.number.saturating_add(1);
}

fn fwd_constraint_checked(model: &MjModel, data: &mut MjData, skip_smooth: i32) {
    let solver = if data.nefc == 0 {
        SolverType::try_from(model.opt.solver).unwrap_or(SolverType::Newton)
    } else {
        SolverType::try_from(model.opt.solver).unwrap_or_else(|_| {
            panic!("mj_fwdConstraint: unknown solver type {}", model.opt.solver)
        })
    };
    fwd_constraint_core(
        model,
        data,
        solver,
        !model_disabled(model, DisableFlags::ISLAND),
        skip_smooth,
    );
}

/// Solve constraints for `efc_force`, `efc_state`, `qfrc_constraint`, and constrained `qacc`
/// using the model's configured [`SolverType`] and island policy (`mj_fwdConstraint`).
pub fn fwd_constraint(model: &MjModel, data: &mut MjData) {
    fwd_constraint_checked(model, data, 0);
}

// ------------------------------ State advancement & plasticity ------------------------------

#[inline]
fn is_delayed_sensor_due(model: &MjModel, data: &MjData, i: usize) -> bool {
    if model.sensor_history[2 * i] <= 0 || model.sensor_delay[i] <= 0.0 {
        return false;
    }
    let interval = model.sensor_interval[2 * i];
    let hadr = idx(model.sensor_historyadr[i]);
    interval <= 0.0 || data.history[hadr] + interval <= data.time
}

#[allow(clippy::too_many_lines)]
fn advance_history_and_act(
    model: &MjModel,
    data: &mut MjData,
    act_dot: &[Real],
    sensordata_delay: Option<&[Real]>,
    sensor_tmp: &mut Vec<Real>,
) {
    let nactuator = mjsize_usize(model.nactuator);
    let nsensor = mjsize_usize(model.nsensor);

    // Advance circular control & sensor history buffers (`D-HISTORY-NEGATIVE-NSAMPLE` guarded).
    if model.nhistory > 0 {
        for i in 0..nactuator {
            let nsample_i = model.actuator_history[2 * i];
            if nsample_i <= 0 {
                continue;
            }
            let nsample = idx(nsample_i);
            let dim = idx(model.actuator_ctrlnum[i]);
            if dim == 0 {
                continue;
            }
            let hadr = idx(model.actuator_historyadr[i]);
            let cadr = idx(model.actuator_ctrladr[i]);
            let t = data.time;
            let slot = history_insert(&mut data.history[hadr..], nsample, dim, t);
            if slot.len() >= dim {
                slot[..dim].copy_from_slice(&data.ctrl[cadr..cadr + dim]);
            }
        }

        let mut delay_offset = 0_usize;
        for i in 0..nsensor {
            let nsample_i = model.sensor_history[2 * i];
            if nsample_i <= 0 {
                continue;
            }
            let nsample = idx(nsample_i);
            let dim = idx(model.sensor_dim[i]);
            if dim == 0 {
                continue;
            }
            let hadr = idx(model.sensor_historyadr[i]);
            let delay = model.sensor_delay[i];
            let interval = model.sensor_interval[2 * i];

            if interval > 0.0 {
                // Negated `<=` preserves NaN skip semantics matching C `!(buf[0] + interval <= d->time)`.
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if !(data.history[hadr] + interval <= data.time) {
                    continue;
                }
                data.history[hadr] += interval;
            }

            if delay > 0.0 {
                if let Some(delay_buf) = sensordata_delay {
                    let t = data.time;
                    let slot = history_insert(&mut data.history[hadr..], nsample, dim, t);
                    if slot.len() >= dim {
                        slot[..dim].copy_from_slice(&delay_buf[delay_offset..delay_offset + dim]);
                    }
                    delay_offset += dim;
                } else {
                    reuse_zero(sensor_tmp, dim);
                    compute_sensor(model, data, i, sensor_tmp);
                    let t = data.time;
                    let slot = history_insert(&mut data.history[hadr..], nsample, dim, t);
                    if slot.len() >= dim {
                        slot[..dim].copy_from_slice(sensor_tmp);
                    }
                }
            } else {
                let sadr = idx(model.sensor_adr[i]);
                let t = data.time;
                let (sensordata_ref, history_mut) = (&data.sensordata, &mut data.history);
                let slot = history_insert(&mut history_mut[hadr..], nsample, dim, t);
                if slot.len() >= dim {
                    slot[..dim].copy_from_slice(&sensordata_ref[sadr..sadr + dim]);
                }
            }
        }
    }

    // Advance actuator activations.
    if model.na > 0 && !model_disabled(model, DisableFlags::ACTUATION) {
        for i in 0..nactuator {
            let Ok(actadr) = usize::try_from(model.actuator_actadr[i]) else {
                continue;
            };
            let actnum = idx(model.actuator_actnum[i]);
            let disabled = actuator_disabled(model, i);
            for j in actadr..actadr + actnum {
                let rate = if disabled { 0.0 } else { act_dot[j] };
                data.act[j] = next_activation(model, data, i, j, rate);
            }
        }

        // Wrap rotational setpoints stored in `act` to bounded canonical representatives.
        for i in 0..nactuator {
            let dyntype = model.actuator_dyntype[i];
            if dyntype != (DynType::Integrator as i32)
                && dyntype != (DynType::Filter as i32)
                && dyntype != (DynType::FilterExact as i32)
            {
                continue;
            }
            let Ok(actadr) = usize::try_from(model.actuator_actadr[i]) else {
                continue;
            };
            let actnum = idx(model.actuator_actnum[i]);
            if actnum == 0 {
                continue;
            }

            let period = wrap_period(model, i);
            if period > 0.0 {
                let adr = actadr + actnum - 1;
                let oadr = idx(model.actuator_outadr[i]);
                data.act[adr] = wrap_setpoint(data.act[adr], data.actuator_length[oadr], period);
            } else if model.actuator_gaintype[i] == (GainType::So3 as i32) && actnum >= 3 {
                let angle = norm3(&slice3(&data.act, actadr));
                if angle > MJ_PI {
                    let scale = (angle
                        - 2.0 * MJ_PI * i32_to_real(mju_round(angle / (2.0 * MJ_PI))))
                        / angle;
                    for k in 0..3 {
                        data.act[actadr + k] *= scale;
                    }
                }
            }
        }
    }
}

fn advance_sleep(
    model: &MjModel,
    data: &mut MjData,
    from_rk4: bool,
    mut sc: Box<ForwardScratch>,
) -> Box<ForwardScratch> {
    // Put islands to sleep according to velocity tolerance (`D-RK4-SLEEP`: under `RK4`, re-evaluate
    // from `Stage::None` so position-dependent kinematics correspond to `X[0]` rather than stage 3;
    // temporarily hide newly-created `tree_asleep >= 0` cycles across `forward_skip(Stage::None)`
    // so `kinematics -> wake` does not mistake the intentional `tree_asleep >= 0 && tree_awake != 0`
    // state for a user perturbation and immediately wake the newly slept trees).
    if sleep(model, data).unwrap_or(0) > 0 {
        let ntree = mjsize_usize(model.ntree);
        if from_rk4 {
            sc.advance.newly_slept.clear();
            for i in 0..ntree {
                if data.tree_asleep[i] >= 0 && data.tree_awake[i] != 0 {
                    sc.advance.newly_slept.push((i, data.tree_asleep[i]));
                    data.tree_asleep[i] = -1;
                }
            }
            data.scratch.put_slot(SLOT_FORWARD, sc);
            forward_skip(model, data, Stage::None, false);
            sc = data.scratch.take_slot::<ForwardScratch>(SLOT_FORWARD);
            for &(i, cycle_next) in &sc.advance.newly_slept {
                data.tree_asleep[i] = cycle_next;
            }
        } else {
            data.scratch.put_slot(SLOT_FORWARD, sc);
            forward_skip(model, data, Stage::Pos, false);
            sc = data.scratch.take_slot::<ForwardScratch>(SLOT_FORWARD);
        }

        for i in 0..ntree {
            if data.tree_asleep[i] >= 0 && data.tree_awake[i] != 0 {
                let adr = idx(model.tree_dofadr[i]);
                let num = idx(model.tree_dofnum[i]);
                zero(&mut data.qacc[adr..adr + num]);
                zero(&mut data.qacc_smooth[adr..adr + num]);
            }
        }
        data.flg_rnepost = false;
        update_sleep(model, data);
    }
    sc
}

/// Gram determinant and optional gradient for 6 squared edge lengths in `mj_stretchEdges[1]` order.
fn gram_det_3d(grad: Option<&mut [Real; 6]>, q: &[Real; 6]) -> Real {
    let a = q[0];
    let b = q[2];
    let c = q[4];
    let d = (q[0] + q[2] - q[1]) / 2.0;
    let e = (q[0] + q[4] - q[5]) / 2.0;
    let f = (q[2] + q[4] - q[3]) / 2.0;
    let c0 = b * c - f * f;
    let c1 = a * c - e * e;
    let c2 = a * b - d * d;
    let c3 = e * f - c * d;
    let c4 = d * f - b * e;
    let c5 = d * e - a * f;
    if let Some(g) = grad {
        g[0] = c0 + c3 + c4;
        g[1] = -c3;
        g[2] = c1 + c3 + c5;
        g[3] = -c5;
        g[4] = c2 + c4 + c5;
        g[5] = -c4;
    }
    a * c0 + d * c3 + e * c4
}

#[allow(clippy::too_many_lines)]
fn advance_finish_with_scratch(
    model: &MjModel,
    data: &mut MjData,
    qvel: &[Real],
    work: &mut AdvanceWork,
) {
    data.time += model.opt.timestep;

    let nflex = mjsize_usize(model.nflex);

    // Carry the twist reference of 1D DER rods to the configuration of this step.
    if model.nplastic > 0 {
        let sleep_filter = model_enabled(model, EnableFlags::SLEEP)
            && MjSize::from(data.ntree_awake) < model.ntree;
        for f in 0..nflex {
            if model.flex_dim[f] != 1 || model.flex_plasticadr[f] < 0 || !rod_has_twist(model, f) {
                continue;
            }
            if sleep_filter
                && sleep_state_or_awake(model, data, ObjType::Flex, f) != SleepState::Awake
            {
                continue;
            }
            let _ = rod_chain_advance_state_with_scratch(model, data, f, &mut work.rod);
        }
    }

    // Advance plastic spring references (return mapping).
    if model.nplastic > 0 && !model_disabled(model, DisableFlags::SPRING) {
        let sleep_filter = model_enabled(model, EnableFlags::SLEEP)
            && MjSize::from(data.ntree_awake) < model.ntree;

        // Joints.
        let njnt = mjsize_usize(model.njnt);
        for j in 0..njnt {
            let Ok(p_adr) = usize::try_from(model.jnt_plasticadr[j]) else {
                continue;
            };
            let body_id = idx(model.jnt_bodyid[j]);
            if sleep_filter && data.body_awake[body_id] != (SleepState::Awake as i32) {
                continue;
            }
            let padr = idx(model.jnt_qposadr[j]);
            let yld = mju_max(0.0, model.jnt_springyield[j]);

            match JointType::try_from(model.jnt_type[j]) {
                Ok(JointType::Slide | JointType::Hinge) => {
                    let x = data.qpos[padr] - data.plastic[p_adr];
                    if x > yld {
                        data.plastic[p_adr] = data.qpos[padr] - yld;
                    } else if x < -yld {
                        data.plastic[p_adr] = data.qpos[padr] + yld;
                    }
                }
                Ok(JointType::Ball) => {
                    let mut quat = slice4(&data.qpos, padr);
                    let _ = normalize4(&mut quat);
                    let mut qspring = slice4(&data.plastic, p_adr);
                    let dif = sub_quat(&quat, &qspring);
                    let r = norm3(&dif);
                    if r > yld {
                        quat_integrate(&mut qspring, &dif, (r - yld) / r);
                        let _ = normalize4(&mut qspring);
                        data.plastic[p_adr..p_adr + 4].copy_from_slice(&qspring);
                    }
                }
                Ok(JointType::Free) | Err(_) => {}
            }
        }

        // Tendons.
        let ntendon = mjsize_usize(model.ntendon);
        for i in 0..ntendon {
            let Ok(p_adr) = usize::try_from(model.tendon_plasticadr[i]) else {
                continue;
            };
            if sleep_filter && tendon_sleep_state(model, data, i) != SleepState::Awake {
                continue;
            }
            let yld = mju_max(0.0, model.tendon_springyield[i]);
            let adr = idx(model.tendon_adr[i]);
            let l_next = if model.wrap_type[adr] == (WrapType::Joint as i32) {
                let num = idx(model.tendon_num[i]);
                let mut sum: Real = 0.0;
                for j in 0..num {
                    let jntid = idx(model.wrap_objid[adr + j]);
                    sum += model.wrap_prm[adr + j] * data.qpos[idx(model.jnt_qposadr[jntid])];
                }
                sum
            } else {
                let rownnz = idx(model.ten_J_rownnz[i]);
                let rowadr = idx(model.ten_J_rowadr[i]);
                data.ten_length[i]
                    + model.opt.timestep
                        * dot_sparse(
                            &data.ten_J[rowadr..rowadr + rownnz],
                            qvel,
                            rownnz,
                            &model.ten_J_colind[rowadr..rowadr + rownnz],
                        )
            };

            let lower = data.plastic[p_adr];
            let upper = data.plastic[p_adr + 1];
            let x = if l_next > upper {
                l_next - upper
            } else if l_next < lower {
                l_next - lower
            } else {
                0.0
            };
            if x > yld {
                let delta = x - yld;
                if lower != 0.0 || upper <= 0.0 {
                    data.plastic[p_adr] += delta;
                }
                data.plastic[p_adr + 1] += delta;
            } else if x < -yld {
                let delta = x + yld;
                data.plastic[p_adr] += delta;
                data.plastic[p_adr + 1] += delta;
            }
        }

        // Flexes.
        for f in 0..nflex {
            let Ok(p_adr) = usize::try_from(model.flex_plasticadr[f]) else {
                continue;
            };
            if sleep_filter
                && sleep_state_or_awake(model, data, ObjType::Flex, f) != SleepState::Awake
            {
                continue;
            }

            let yld = mju_max(0.0, model.flex_yield[2 * f]);
            let yld_bend = mju_max(0.0, model.flex_yield[2 * f + 1]);
            let mode = model.flex_plasticmode[f];

            // Volumetric interpolated flex: cell-center corotational strain return mapping.
            if model.flex_interp[f] > 0 {
                if model.flex_edgeequality[f] == 3 || !flex_has_stiffness(model, f) {
                    continue;
                }
                let order = model.flex_interp[f];
                let order_u = idx(order);
                let cx = idx(model.flex_cellnum[3 * f]);
                let cy = idx(model.flex_cellnum[3 * f + 1]);
                let cz = idx(model.flex_cellnum[3 * f + 2]);
                let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
                let nelem_fe = cx * cy * cz;
                let nodenum = idx(model.flex_nodenum[f]);
                let nstart = idx(model.flex_nodeadr[f]);
                let bodyid = &model.flex_nodebodyid[nstart..nstart + nodenum];
                let xpos0 = &model.flex_node0[3 * nstart..3 * (nstart + nodenum)];
                let k_adr = idx(model.flex_stiffnessadr[f]);
                let k_all = &model.flex_stiffness[k_adr..];

                reuse_zero(&mut work.xpos_g, 3 * nodenum);
                reuse_zero(&mut work.xpos_e, 3 * npe);
                reuse_zero(&mut work.xpos0_e, 3 * npe);
                reuse_zero(&mut work.displ_e, 3 * npe);
                reuse_zero(&mut work.gindices, npe);

                for i in 0..nodenum {
                    let bid_raw = bodyid[i];
                    if bid_raw < 0 {
                        continue;
                    }
                    let bid = idx(bid_raw);
                    let fnode = slice3(&model.flex_node, 3 * (i + nstart));
                    let mut pnode = if model.flex_centered[f]
                        || (fnode[0] == 0.0 && fnode[1] == 0.0 && fnode[2] == 0.0)
                    {
                        slice3(&data.xpos, 3 * bid)
                    } else {
                        let mut p = mul_mat_vec3(&slice9(&data.xmat, 9 * bid), &fnode);
                        add_to3(&mut p, &slice3(&data.xpos, 3 * bid));
                        p
                    };

                    let body = idx(model.body_weldid[bid]);
                    let dofnum = idx(model.body_dofnum[body]);
                    if dofnum > 0 {
                        let da = idx(model.body_dofadr[body]);
                        let mut vnode = [0.0 as Real; 3];
                        if model.body_simple[body] == 2 {
                            for j in 0..dofnum {
                                add_to_scl3(
                                    &mut vnode,
                                    &slice3(&data.cdof, 6 * (da + j) + 3),
                                    qvel[da + j],
                                );
                            }
                        } else {
                            let root = idx(model.body_rootid[body]);
                            let offset = sub3(&pnode, &slice3(&data.subtree_com, 3 * root));
                            let mut j_i32 = to_i32(da + dofnum - 1);
                            while j_i32 >= 0 {
                                let j = idx(j_i32);
                                let mut column = cross(&slice3(&data.cdof, 6 * j), &offset);
                                add_to3(&mut column, &slice3(&data.cdof, 6 * j + 3));
                                add_to_scl3(&mut vnode, &column, qvel[j]);
                                j_i32 = model.dof_parentid[j];
                            }
                        }
                        add_to_scl3(&mut pnode, &vnode, model.opt.timestep);
                    }
                    work.xpos_g[3 * i..3 * i + 3].copy_from_slice(&pnode);
                }

                let elem_stride = 9 * npe * npe;
                let clamp_norm_sq = f64_to_real(0.1225);
                let clamp_max = f64_to_real(0.35);
                for fe in 0..nelem_fe {
                    let k_elem = &k_all[fe * elem_stride..(fe + 1) * elem_stride];
                    if k_elem[0] == 0.0 {
                        continue;
                    }
                    let ci = fe / (cy * cz);
                    let cj = (fe / cz) % cy;
                    let ck = fe % cz;
                    let quat = flex_gather_cell_state(
                        order,
                        cy,
                        cz,
                        ci,
                        cj,
                        ck,
                        &work.xpos_g,
                        None,
                        xpos0,
                        &mut work.xpos_e,
                        None,
                        &mut work.xpos0_e,
                        &mut work.gindices,
                    );

                    for n in 0..npe {
                        let rotated = rot_vec_quat(&slice3(&work.xpos_e, 3 * n), &quat);
                        work.xpos_e[3 * n..3 * n + 3].copy_from_slice(&rotated);
                        let disp = sub3(&rotated, &slice3(&work.xpos0_e, 3 * n));
                        work.displ_e[3 * n..3 * n + 3].copy_from_slice(&disp);
                    }

                    let dx = work.xpos0_e[3 * (npe - 1)] - work.xpos0_e[0];
                    let dy = work.xpos0_e[3 * (npe - 1) + 1] - work.xpos0_e[1];
                    let dz = work.xpos0_e[3 * (npe - 1) + 2] - work.xpos0_e[2];
                    if dx <= MJ_MINVAL || dy <= MJ_MINVAL || dz <= MJ_MINVAL {
                        continue;
                    }
                    let p_center = [0.5, 0.5, 0.5];
                    let mut grad_d = [0.0 as Real; 9];
                    def_gradient(&mut grad_d, &p_center, &work.displ_e, order);

                    let sp = &mut data.plastic[p_adr + 6 * fe..p_adr + 6 * (fe + 1)];
                    let e_el = [
                        grad_d[0] / dx - sp[0],
                        grad_d[4] / dy - sp[1],
                        grad_d[8] / dz - sp[2],
                        (grad_d[1] / dy + grad_d[3] / dx) - sp[3],
                        (grad_d[2] / dz + grad_d[6] / dx) - sp[4],
                        (grad_d[5] / dz + grad_d[7] / dy) - sp[5],
                    ];
                    let mean = (e_el[0] + e_el[1] + e_el[2]) / 3.0;
                    let dev = [
                        e_el[0] - mean,
                        e_el[1] - mean,
                        e_el[2] - mean,
                        e_el[3],
                        e_el[4],
                        e_el[5],
                    ];
                    let dev_norm_sq = dev[0] * dev[0]
                        + dev[1] * dev[1]
                        + dev[2] * dev[2]
                        + (dev[3] * dev[3] + dev[4] * dev[4] + dev[5] * dev[5]) / 2.0;
                    let eps_eq = ((2.0 * dev_norm_sq) / 3.0).sqrt();
                    if eps_eq > yld {
                        let scale = 1.0 - yld / eps_eq;
                        for c in 0..6 {
                            sp[c] += scale * dev[c];
                        }
                        let fnorm_sq = sp[0] * sp[0]
                            + sp[1] * sp[1]
                            + sp[2] * sp[2]
                            + (sp[3] * sp[3] + sp[4] * sp[4] + sp[5] * sp[5]) / 2.0;
                        if fnorm_sq > clamp_norm_sq {
                            let clamp_scale = clamp_max / fnorm_sq.sqrt();
                            for slot in sp.iter_mut() {
                                *slot *= clamp_scale;
                            }
                        }
                    }
                }
                continue;
            }

            let is_cage = model.flex_interp[f] < 0;
            if !is_cage && model.flex_dim[f] == 1 {
                if (mode & 1) != 0 {
                    rod_plastic_return_with_scratch(model, data, f, qvel, &mut work.rod);
                }
                continue;
            }

            if !is_cage && model.flex_dim[f] < 2 {
                continue;
            }

            let dim = if is_cage { 2 } else { idx(model.flex_dim[f]) };
            let nedge = if dim == 2 { 3_usize } else { 6_usize };
            let vertnum = if is_cage {
                idx(model.flex_nodenum[f])
            } else {
                idx(model.flex_vertnum[f])
            };
            let edgenum = if is_cage {
                flex_cage_edge_num(model, f)
            } else {
                idx(model.flex_edgenum[f])
            };
            let elemnum = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };

            if is_cage {
                flex_cage_topo_model_into(model, f, true, &mut work.cage_topo);
                reuse_zero(&mut work.cage_rest, edgenum);
                flex_cage_edge_len0(
                    model,
                    f,
                    &work.cage_topo.topo.edge,
                    edgenum,
                    &mut work.cage_rest,
                );
            }

            reuse_zero(&mut work.xpos, 3 * vertnum);
            if is_cage {
                reuse_zero(&mut work.npos0, 3 * vertnum);
                flex_gather_state(model, data, f, &mut work.npos0, None);
                reuse_zero(&mut work.vel, 3 * vertnum);
                flex_node_gather(model, data, f, &mut work.vel, qvel);
                add_scl(&mut work.xpos, &work.npos0, &work.vel, model.opt.timestep);
            } else {
                reuse_zero(&mut work.vel, 3 * vertnum);
                flex_gather_with_scratch(model, data, f, &mut work.vel, qvel, &mut work.node_buf);
                let vadr = idx(model.flex_vertadr[f]);
                add_scl(
                    &mut work.xpos,
                    &data.flexvert_xpos[3 * vadr..3 * (vadr + vertnum)],
                    &work.vel,
                    model.opt.timestep,
                );
            }

            // Element stretch return mapping (von Mises / J2 deviatoric strain).
            let stiffnessadr = model.flex_stiffnessadr[f];
            let stretch_pnum = if (mode & 2) != 0 { nedge * elemnum } else { 0 };
            if stretch_pnum > 0 && stiffnessadr >= 0 {
                let k_all = &model.flex_stiffness[idx(stiffnessadr)..];
                let (eelem, edges, rest): (&[i32], &[i32], &[Real]) = if is_cage {
                    (
                        &work.cage_topo.topo.elemedge,
                        &work.cage_topo.topo.edge,
                        &work.cage_rest,
                    )
                } else {
                    let eeadr = idx(model.flex_elemedgeadr[f]);
                    let eadr = idx(model.flex_edgeadr[f]);
                    (
                        &model.flex_elemedge[eeadr..],
                        &model.flex_edge[2 * eadr..],
                        &model.flexedge_length0[eadr..],
                    )
                };
                let stride = if dim == 2 { 21_usize } else { 24_usize };

                reuse_zero(&mut work.deformed_sq, edgenum);
                reuse_zero(&mut work.rest_sq, edgenum);
                for e in 0..edgenum {
                    let v0 = idx(edges[2 * e]);
                    let v1 = idx(edges[2 * e + 1]);
                    let diff = sub3(&slice3(&work.xpos, 3 * v1), &slice3(&work.xpos, 3 * v0));
                    work.deformed_sq[e] = dot3(&diff, &diff);
                    work.rest_sq[e] = rest[e] * rest[e];
                }

                let min_ratio = f64_to_real(0.99);
                let one_third = f64_to_real(1.0 / 3.0);
                for t in 0..elemnum {
                    let packed = &k_all[stride * t..stride * (t + 1)];
                    let te = &eelem[nedge * t..nedge * (t + 1)];
                    let splastic = &mut data.plastic[p_adr + nedge * t..p_adr + nedge * (t + 1)];

                    let mut g = [0.0 as Real; 6];
                    let mut s_el = [0.0 as Real; 6];
                    let mut f_vec = [0.0 as Real; 6];
                    let mut h_vec = [0.0 as Real; 6];
                    let tr_pk: Real;

                    if dim == 3 {
                        for e in 0..6 {
                            let ei = idx(te[e]);
                            g[e] = work.rest_sq[ei];
                            s_el[e] = work.deformed_sq[ei] - g[e] - splastic[e];
                        }
                        f_vec = stretch_tension6(packed, &s_el);
                        h_vec = stretch_tension6(packed, &g);

                        let d01 = g[0] + g[1] - g[2];
                        let d02 = g[0] + g[2] - g[1];
                        let d12 = g[1] + g[2] - g[0];
                        let d04 = g[0] + g[4] - g[5];
                        let d05 = g[0] + g[5] - g[4];
                        let d45 = g[4] + g[5] - g[0];
                        let d13 = g[1] + g[3] - g[5];
                        let d15 = g[1] + g[5] - g[3];
                        let d35 = g[3] + g[5] - g[1];
                        let d23 = g[2] + g[3] - g[4];
                        let d24 = g[2] + g[4] - g[3];
                        let d34 = g[3] + g[4] - g[2];
                        let s0 = g[0] + g[3];
                        let s1 = g[1] + g[4];
                        let s2 = g[2] + g[5];
                        let d03 = s1 - s2;
                        let d14 = s2 - s0;
                        let d25 = s0 - s1;
                        tr_pk = g[0] * g[0] * packed[0]
                            + g[1] * g[1] * packed[6]
                            + g[2] * g[2] * packed[11]
                            + g[3] * g[3] * packed[15]
                            + g[4] * g[4] * packed[18]
                            + g[5] * g[5] * packed[20]
                            + 0.5
                                * (d01 * d01 * packed[1]
                                    + d02 * d02 * packed[2]
                                    + d12 * d12 * packed[7]
                                    + d04 * d04 * packed[4]
                                    + d05 * d05 * packed[5]
                                    + d45 * d45 * packed[19]
                                    + d13 * d13 * packed[8]
                                    + d15 * d15 * packed[10]
                                    + d35 * d35 * packed[17]
                                    + d23 * d23 * packed[12]
                                    + d24 * d24 * packed[13]
                                    + d34 * d34 * packed[16]
                                    + d03 * d03 * packed[3]
                                    + d14 * d14 * packed[9]
                                    + d25 * d25 * packed[14]);
                    } else {
                        let mut g3 = [0.0 as Real; 3];
                        let mut s3 = [0.0 as Real; 3];
                        for e in 0..3 {
                            let ei = idx(te[e]);
                            g3[e] = work.rest_sq[ei];
                            s3[e] = work.deformed_sq[ei] - g3[e] - splastic[e];
                            g[e] = g3[e];
                            s_el[e] = s3[e];
                        }
                        let f3 = stretch_tension3(packed, &s3);
                        let h3 = stretch_tension3(packed, &g3);
                        f_vec[..3].copy_from_slice(&f3);
                        h_vec[..3].copy_from_slice(&h3);

                        let d01 = g[0] + g[1] - g[2];
                        let d02 = g[0] + g[2] - g[1];
                        let d12 = g[1] + g[2] - g[0];
                        tr_pk = g[0] * g[0] * packed[0]
                            + g[1] * g[1] * packed[3]
                            + g[2] * g[2] * packed[5]
                            + 0.5
                                * (d01 * d01 * packed[1]
                                    + d02 * d02 * packed[2]
                                    + d12 * d12 * packed[4]);
                    }

                    let g_h = dot(&g[..nedge], &h_vec[..nedge]);
                    if g_h.abs() <= MJ_MINVAL {
                        continue;
                    }
                    let alpha = dot(&g[..nedge], &f_vec[..nedge]) / g_h;

                    let mut s_dev = [0.0 as Real; 6];
                    let mut f_dev = [0.0 as Real; 6];
                    for e in 0..nedge {
                        s_dev[e] = s_el[e] - alpha * g[e];
                        f_dev[e] = f_vec[e] - alpha * h_vec[e];
                    }

                    let dim_real = i32_to_real(to_i32(dim));
                    let nedge_m1 = i32_to_real(to_i32(nedge - 1));
                    let mu_t = (tr_pk - g_h / dim_real) / nedge_m1;
                    if mu_t <= MJ_MINVAL {
                        continue;
                    }

                    let dev_norm_sq =
                        mju_max(0.0, dot(&s_dev[..nedge], &f_dev[..nedge]) / (4.0 * mu_t));
                    let alpha_pos = if dim == 2 { mju_max(0.0, alpha) } else { 0.0 };
                    let eps_eq = ((2.0 * dev_norm_sq) / 3.0 + alpha_pos * alpha_pos).sqrt();
                    if eps_eq > yld {
                        let scale = 1.0 - yld / eps_eq;
                        if dim == 2 {
                            for e in 0..3 {
                                splastic[e] += scale * (s_dev[e] + alpha_pos * g[e]);
                                splastic[e] = mju_max(splastic[e], -min_ratio * g[e]);
                            }
                        } else {
                            let mut sp_dev = [0.0 as Real; 6];
                            for e in 0..6 {
                                sp_dev[e] = splastic[e] + scale * s_dev[e];
                            }
                            let beta = dot(&h_vec, &sp_dev) / g_h;
                            for e in 0..6 {
                                sp_dev[e] -= beta * g[e];
                            }

                            let mut g_max: Real = 0.0;
                            for &ge in &g {
                                g_max = mju_max(g_max, ge);
                            }
                            let mut u: Real = 1.0;
                            if g_max > MJ_MINVAL {
                                let inv_g = 1.0 / g_max;
                                let mut g_hat = [0.0 as Real; 6];
                                let mut sp_hat = [0.0 as Real; 6];
                                for e in 0..6 {
                                    g_hat[e] = g[e] * inv_g;
                                    sp_hat[e] = sp_dev[e] * inv_g;
                                }
                                let mut grad = [0.0 as Real; 6];
                                let c3 = gram_det_3d(None, &g_hat);
                                let c0 = gram_det_3d(Some(&mut grad), &sp_hat);
                                let c1 = dot(&grad, &g_hat);
                                if c3 > MJ_MINVAL {
                                    let m2 = mju_max(0.0, -c1 / (3.0 * c3));
                                    let q = (c3 - c0) / (2.0 * c3);
                                    let m2_cubed = m2 * m2 * m2;
                                    let q2 = q * q;
                                    if q >= 0.0 && q2 >= m2_cubed {
                                        let w = (q + mju_max(0.0, q2 - m2_cubed).sqrt())
                                            .powf(one_third);
                                        u = if w > MJ_MINVAL { w + m2 / w } else { 0.0 };
                                    } else if m2 > MJ_MINVAL {
                                        let m_val = m2.sqrt();
                                        let r_val = q / (m_val * m2);
                                        u = 2.0
                                            * m_val
                                            * (mju_max(-1.0, mju_min(1.0, r_val)).acos() / 3.0)
                                                .cos();
                                    }
                                }
                            }
                            for e in 0..6 {
                                splastic[e] =
                                    mju_max(sp_dev[e] + (u - 1.0) * g[e], -min_ratio * g[e]);
                            }
                        }
                        data.flex_hessian_valid[f] = false;
                    }
                }
            }

            // 2D shell bending return mapping in dihedral angle space.
            let bendingadr = model.flex_bendingadr[f];
            if (mode & 1) != 0 && (is_cage || dim == 2) && bendingadr >= 0 && stiffnessadr >= 0 {
                let thickness = model.flex_stiffness[idx(stiffnessadr) + 6];
                if thickness > MJ_MINVAL {
                    let bend_base = p_adr + stretch_pnum;
                    let b_all = &model.flex_bending[idx(bendingadr)..];
                    let (bedgebase, bflapbase, rest): (&[i32], &[i32], &[Real]) = if is_cage {
                        (
                            &work.cage_topo.topo.edge,
                            &work.cage_topo.topo.edgeflap,
                            &work.cage_rest,
                        )
                    } else {
                        let eadr = idx(model.flex_edgeadr[f]);
                        (
                            &model.flex_edge[2 * eadr..],
                            &model.flex_edgeflap[2 * eadr..],
                            &model.flexedge_length0[eadr..],
                        )
                    };
                    let kappa_yield = 2.0 * yld_bend / thickness;
                    let mut dummy_grad = [[0.0 as Real; 3]; 4];

                    for e in 0..edgenum {
                        let v3_raw = bflapbase[2 * e + 1];
                        if v3_raw == -1 {
                            continue;
                        }
                        let v0 = idx(bedgebase[2 * e]);
                        let v1 = idx(bedgebase[2 * e + 1]);
                        let v2 = idx(bflapbase[2 * e]);
                        let v3 = idx(v3_raw);

                        let x0 = slice3(&work.xpos, 3 * v0);
                        let x1 = slice3(&work.xpos, 3 * v1);
                        let x2 = slice3(&work.xpos, 3 * v2);
                        let x3 = slice3(&work.xpos, 3 * v3);
                        let Some(theta) = dihedral_angle_grad(&x0, &x1, &x2, &x3, &mut dummy_grad)
                        else {
                            continue;
                        };

                        let ed0 = sub3(&x1, &x0);
                        let ed1 = sub3(&x2, &x0);
                        let ed2 = sub3(&x3, &x0);
                        let n1 = cross(&ed0, &ed1);
                        let n2 = cross(&ed2, &ed0);
                        let l0 = rest[e];
                        if l0 <= MJ_MINVAL {
                            continue;
                        }

                        let theta_yield = (norm3(&n1) + norm3(&n2)) / (2.0 * l0) * kappa_yield;
                        let bp = data.plastic[bend_base + e];
                        let theta_el = wrap_angle(theta - (b_all[e] + bp));
                        if theta_el > theta_yield {
                            data.plastic[bend_base + e] = wrap_angle(bp + theta_el - theta_yield);
                        } else if theta_el < -theta_yield {
                            data.plastic[bend_base + e] = wrap_angle(bp + theta_el + theta_yield);
                        }
                    }
                }
            }
        }
    }
}

fn advance_integrate_and_finish(
    model: &MjModel,
    data: &mut MjData,
    qacc: &[Real],
    qvel: Option<&[Real]>,
    adv: &mut AdvanceScratch,
) {
    let nv = mjsize_usize(model.nv);

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.ntree_awake) < model.ntree;
    if sleep_filter {
        let nv_awake = idx(data.nv_awake);
        add_to_scl_ind(
            &mut data.qvel,
            qacc,
            &data.dof_awake_ind[..nv_awake],
            model.opt.timestep,
        );
    } else {
        add_to_scl(&mut data.qvel[..nv], &qacc[..nv], model.opt.timestep);
    }

    let nbody = if sleep_filter {
        idx(data.nbody_awake)
    } else {
        mjsize_usize(model.nbody)
    };
    if let Some(v) = qvel {
        let body_ind = sleep_filter.then_some(&data.body_awake_ind[..nbody]);
        integrate_pos_ind(
            model,
            &mut data.qpos,
            v,
            model.opt.timestep,
            body_ind,
            nbody,
        );
        advance_finish_with_scratch(model, data, v, &mut adv.work);
    } else {
        let mut qpos = core::mem::take(&mut data.qpos);
        let body_ind = sleep_filter.then_some(&data.body_awake_ind[..nbody]);
        integrate_pos_ind(
            model,
            &mut qpos,
            &data.qvel[..nv],
            model.opt.timestep,
            body_ind,
            nbody,
        );
        data.qpos = qpos;
        reuse_slice(&mut adv.v_snapshot, &data.qvel[..nv]);
        advance_finish_with_scratch(model, data, &adv.v_snapshot, &mut adv.work);
    }

    copy(&mut data.qacc_warmstart[..nv], &data.qacc[..nv]);
}

/// Advance history buffers, activations, sleep state, velocities, positions, `time`, and plastic
/// spring references by one timestep (`mj_advance`).
pub fn advance(
    model: &MjModel,
    data: &mut MjData,
    act_dot: &[Real],
    qacc: &[Real],
    qvel: Option<&[Real]>,
) {
    let mut sc = data.scratch.take_slot::<ForwardScratch>(SLOT_FORWARD);
    advance_history_and_act(model, data, act_dot, None, &mut sc.advance.sensor_tmp);
    sc = advance_sleep(model, data, false, sc);
    advance_integrate_and_finish(model, data, qacc, qvel, &mut sc.advance);
    data.scratch.put_slot(SLOT_FORWARD, sc);
}

/// Commit a position-level verified endpoint (`qpos`, `qvel`, effective `qacc`) after updating
/// pre-step history/activations/sleep and post-step time/plasticity (`mj_commit`).
pub fn commit(
    model: &MjModel,
    data: &mut MjData,
    act_dot: &[Real],
    qpos: &[Real],
    qvel: &[Real],
    qacc: &[Real],
) {
    let nq = mjsize_usize(model.nq);
    let nv = mjsize_usize(model.nv);
    copy(&mut data.qacc[..nv], &qacc[..nv]);
    let mut sc = data.scratch.take_slot::<ForwardScratch>(SLOT_FORWARD);
    advance_history_and_act(model, data, act_dot, None, &mut sc.advance.sensor_tmp);
    sc = advance_sleep(model, data, false, sc);
    copy(&mut data.qpos[..nq], &qpos[..nq]);
    copy(&mut data.qvel[..nv], &qvel[..nv]);
    advance_finish_with_scratch(model, data, &qvel[..nv], &mut sc.advance.work);
    data.scratch.put_slot(SLOT_FORWARD, sc);
}

// ------------------------------ Integrators ------------------------------

/// Return `true` if `Euler` implicit diagonal damping is enabled and applies to any indexed (or
/// all) `DoF`s (`mj_hasEulerDamping`).
#[must_use]
pub fn has_euler_damping(model: &MjModel, index: Option<&[i32]>, nv: usize) -> bool {
    if model_disabled(model, DisableFlags::EULERDAMP) || model_disabled(model, DisableFlags::DAMPER)
    {
        return false;
    }
    for v in 0..nv {
        let i = index.map_or(v, |ind| idx(ind[v]));
        if model.dof_damping[i] > 0.0
            || !is_zero(&model.dof_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)])
            || model.jnt_actuatorid[idx(model.dof_jntid[i])] != -1
        {
            return true;
        }
    }
    false
}

/// Velocity derivative of joint and actuator damping force for a single `DoF`
/// (`mj_dofDampingDeriv`).
#[must_use]
pub fn dof_damping_deriv(model: &MjModel, data: &MjData, dof: usize) -> Real {
    let mut poly = [0.0 as Real; MJ_NPOLY];
    poly.copy_from_slice(&model.dof_dampingpoly[MJ_NPOLY * dof..MJ_NPOLY * (dof + 1)]);
    let damping = model.dof_damping[dof]
        + actuator_damping(model, ObjType::Joint, idx(model.dof_jntid[dof]), &mut poly);
    x_poly_force(damping, &poly, data.qvel[dof], true)
}

/// Semi-implicit `Euler` integrator, optionally reusing the previous `M + h*diag(B)` factorization
/// (`mj_EulerSkip`).
#[allow(clippy::too_many_lines, clippy::if_not_else)]
pub fn euler_skip(model: &MjModel, data: &mut MjData, skipfactor: bool) {
    let full_nv = mjsize_usize(model.nv);
    let mut sc = data.scratch.take_slot::<ForwardScratch>(SLOT_FORWARD);
    reuse_zero(&mut sc.integrator.qfrc, full_nv);
    reuse_zero(&mut sc.integrator.qacc, full_nv);

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nv_awake) < model.nv;
    let nv = if sleep_filter {
        idx(data.nv_awake)
    } else {
        full_nv
    };

    let dof_damping = if sleep_filter {
        has_euler_damping(model, Some(&data.dof_awake_ind[..nv]), nv)
    } else {
        has_euler_damping(model, None, nv)
    };

    if !dof_damping {
        if sleep_filter {
            copy_ind(
                &mut sc.integrator.qacc,
                &data.qacc,
                &data.dof_awake_ind[..nv],
            );
        } else {
            copy(&mut sc.integrator.qacc[..nv], &data.qacc[..nv]);
        }
    } else {
        if !skipfactor {
            if sleep_filter {
                copy_sparse(
                    &mut data.qH,
                    &data.M,
                    &model.M_rownnz,
                    &model.M_rowadr,
                    &data.dof_awake_ind[..nv],
                );
            } else {
                let nc = mjsize_usize(model.nC);
                copy(&mut data.qH[..nc], &data.M[..nc]);
            }

            for v in 0..nv {
                let i = if sleep_filter {
                    idx(data.dof_awake_ind[v])
                } else {
                    v
                };
                let diag_idx = idx(model.M_rowadr[i] + model.M_rownnz[i] - 1);
                data.qH[diag_idx] += model.opt.timestep * dof_damping_deriv(model, data, i);
            }

            let clamped = if sleep_filter {
                let mut qh = core::mem::take(&mut data.qH);
                let mut qh_diag_inv = core::mem::take(&mut data.qHDiagInv);
                let res = factor_i(
                    &mut qh,
                    Some(&mut qh_diag_inv),
                    nv,
                    &model.M_rownnz,
                    &model.M_rowadr,
                    &model.M_colind,
                    Some(&data.dof_awake_ind[..nv]),
                );
                data.qH = qh;
                data.qHDiagInv = qh_diag_inv;
                res
            } else {
                let mut qh = core::mem::take(&mut data.qH);
                let mut qh_diag_inv = core::mem::take(&mut data.qHDiagInv);
                let res = factor_i(
                    &mut qh,
                    Some(&mut qh_diag_inv),
                    nv,
                    &model.M_rownnz,
                    &model.M_rowadr,
                    &model.M_colind,
                    None,
                );
                data.qH = qh;
                data.qHDiagInv = qh_diag_inv;
                res
            };
            if let Some(clamped_row) = clamped {
                warning(data, WarningType::Inertia, to_i32(clamped_row));
            }
        }

        if sleep_filter {
            let awake = &data.dof_awake_ind[..nv];
            add_ind(
                &mut sc.integrator.qfrc,
                &data.qfrc_smooth,
                &data.qfrc_constraint,
                awake,
            );
            copy_ind(&mut sc.integrator.qacc, &sc.integrator.qfrc, awake);
            solve_ld(
                &mut sc.integrator.qacc,
                &data.qH,
                &data.qHDiagInv,
                nv,
                1,
                &model.M_rownnz,
                &model.M_rowadr,
                &model.M_colind,
                Some(awake),
            );
        } else {
            add(
                &mut sc.integrator.qfrc[..nv],
                &data.qfrc_smooth[..nv],
                &data.qfrc_constraint[..nv],
            );
            copy(&mut sc.integrator.qacc[..nv], &sc.integrator.qfrc[..nv]);
            solve_ld(
                &mut sc.integrator.qacc,
                &data.qH,
                &data.qHDiagInv,
                nv,
                1,
                &model.M_rownnz,
                &model.M_rowadr,
                &model.M_colind,
                None,
            );
        }
    }

    reuse_slice(&mut sc.integrator.act_dot, &data.act_dot);
    advance_history_and_act(
        model,
        data,
        &sc.integrator.act_dot,
        None,
        &mut sc.advance.sensor_tmp,
    );
    sc = advance_sleep(model, data, false, sc);
    advance_integrate_and_finish(model, data, &sc.integrator.qacc, None, &mut sc.advance);
    data.scratch.put_slot(SLOT_FORWARD, sc);

    let tm_adv = &mut data.timer[TimerType::Advance as usize];
    tm_adv.number = tm_adv.number.saturating_add(1);
}

/// Semi-implicit `Euler` integrator (`mj_Euler`).
pub fn euler(model: &MjModel, data: &mut MjData) {
    euler_skip(model, data, false);
}

/// 4.1 effective-metric `Discrete` integrator (`mj_discrete`).
pub fn discrete(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let mut sc = data.scratch.take_slot::<ForwardScratch>(SLOT_FORWARD);
    reuse_slice(&mut sc.integrator.act_dot, &data.act_dot);
    reuse_slice(&mut sc.integrator.qacc, &data.qacc[..nv]);
    advance_history_and_act(
        model,
        data,
        &sc.integrator.act_dot,
        None,
        &mut sc.advance.sensor_tmp,
    );
    sc = advance_sleep(model, data, false, sc);
    advance_integrate_and_finish(model, data, &sc.integrator.qacc, None, &mut sc.advance);
    data.scratch.put_slot(SLOT_FORWARD, sc);
    let tm_adv = &mut data.timer[TimerType::Advance as usize];
    tm_adv.number = tm_adv.number.saturating_add(1);
}

const RK4_A: [f64; 9] = [0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0];
const RK4_B: [f64; 4] = [1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0];

fn rk_correct_vel(model: &MjModel, vel: &mut [Real], dqvel: &[Real], h: Real) {
    let njnt = mjsize_usize(model.njnt);
    for j in 0..njnt {
        let mut vadr = idx(model.jnt_dofadr[j]);
        match JointType::try_from(model.jnt_type[j]) {
            Ok(JointType::Free) => vadr += 3,
            Ok(JointType::Ball) => {}
            Ok(JointType::Slide | JointType::Hinge) | Err(_) => continue,
        }
        let rot = [h * dqvel[vadr], h * dqvel[vadr + 1], h * dqvel[vadr + 2]];
        let mapped = deriv_expmap(&rot, &slice3(vel, vadr));
        vel[vadr..vadr + 3].copy_from_slice(&mapped);
    }
}

/// Explicit order-`n` Runge-Kutta-Munthe-Kaas (`RKMK`) integrator (`mj_RungeKutta`; `n = 4`).
///
/// # Panics
/// Panics if `n != 4`.
#[allow(clippy::too_many_lines)]
pub fn runge_kutta(model: &MjModel, data: &mut MjData, n: usize) {
    assert_eq!(n, 4, "supported RK orders: N=4");

    let nv = mjsize_usize(model.nv);
    let nq = mjsize_usize(model.nq);
    let na = mjsize_usize(model.na);
    let h = model.opt.timestep;
    let time0 = data.time;

    let a_tab = RK4_A.map(f64_to_real);
    let b_tab = RK4_B.map(f64_to_real);

    let mut sc = data.scratch.take_slot::<ForwardScratch>(SLOT_FORWARD);
    reuse_zero(&mut sc.rk4.dx, 2 * nv + na);
    for stage in &mut sc.rk4.x_stages {
        reuse_zero(stage, nq + nv + na);
    }
    for stage in &mut sc.rk4.f_stages {
        reuse_zero(stage, nv + na);
    }

    let mut c_nodes = [0.0 as Real; 3];
    let mut t_nodes = [0.0 as Real; 3];
    for i in 1..n {
        let mut sum: Real = 0.0;
        for j in 0..i {
            sum += a_tab[(i - 1) * (n - 1) + j];
        }
        c_nodes[i - 1] = sum;
        t_nodes[i - 1] = data.time + sum * h;
    }

    copy(&mut sc.rk4.x_stages[0][..nq], &data.qpos[..nq]);
    copy(&mut sc.rk4.x_stages[0][nq..nq + nv], &data.qvel[..nv]);
    copy(&mut sc.rk4.f_stages[0][..nv], &data.qacc[..nv]);
    if na > 0 {
        copy(
            &mut sc.rk4.x_stages[0][nq + nv..nq + nv + na],
            &data.act[..na],
        );
        copy(&mut sc.rk4.f_stages[0][nv..nv + na], &data.act_dot[..na]);
    }

    // Save stage-0 derived fields read by `advance_history_and_act` / `advance_finish_with_scratch`.
    let nout = mjsize_usize(model.nout);
    let mut has_actuator_length0 = false;
    let mut has_actuator_velocity0 = false;
    if na > 0 && nout > 0 && !model_disabled(model, DisableFlags::ACTUATION) {
        let mut save_len = false;
        let mut save_vel = false;
        let nactuator = mjsize_usize(model.nactuator);
        for i in 0..nactuator {
            let dyntype = model.actuator_dyntype[i];
            if (dyntype == (DynType::Integrator as i32)
                || dyntype == (DynType::Filter as i32)
                || dyntype == (DynType::FilterExact as i32))
                && wrap_period(model, i) > 0.0
            {
                save_len = true;
            } else if dyntype == (DynType::DcMotor as i32) {
                save_vel = true;
            }
        }
        if save_len {
            reuse_slice(&mut sc.rk4.actuator_length0, &data.actuator_length[..nout]);
            has_actuator_length0 = true;
        }
        if save_vel {
            reuse_slice(
                &mut sc.rk4.actuator_velocity0,
                &data.actuator_velocity[..nout],
            );
            has_actuator_velocity0 = true;
        }
    }

    let ntendon = mjsize_usize(model.ntendon);
    let njten = mjsize_usize(model.nJten);
    let has_ten_length0 = model.nplastic > 0 && ntendon > 0;
    if has_ten_length0 {
        reuse_slice(&mut sc.rk4.ten_length0, &data.ten_length[..ntendon]);
    }
    let has_ten_j0 = has_ten_length0 && njten > 0;
    if has_ten_j0 {
        reuse_slice(&mut sc.rk4.ten_j0, &data.ten_J[..njten]);
    }

    let nflexvert = mjsize_usize(model.nflexvert);
    let nbody = mjsize_usize(model.nbody);
    let save_flex_plastic = model.nplastic > 0 && nflexvert > 0;
    if save_flex_plastic {
        reuse_slice(
            &mut sc.rk4.flexvert_xpos0,
            &data.flexvert_xpos[..3 * nflexvert],
        );
    }
    let has_cdof0 = save_flex_plastic && nv > 0;
    if has_cdof0 {
        reuse_slice(&mut sc.rk4.cdof0, &data.cdof[..6 * nv]);
    }
    let has_body0 = save_flex_plastic && nbody > 0;
    if has_body0 {
        reuse_slice(&mut sc.rk4.subtree_com0, &data.subtree_com[..3 * nbody]);
        reuse_slice(&mut sc.rk4.xpos0, &data.xpos[..3 * nbody]);
        reuse_slice(&mut sc.rk4.xquat0, &data.xquat[..4 * nbody]);
        reuse_slice(&mut sc.rk4.xmat0, &data.xmat[..9 * nbody]);
    }

    // Pre-evaluate due delayed sensors at stage 0 before stages 1..n-1 overwrite `data`.
    let mut has_sensordata_delay0 = false;
    if model.nhistory > 0 {
        let nsensor = mjsize_usize(model.nsensor);
        let mut ndelaydata = 0_usize;
        for i in 0..nsensor {
            if is_delayed_sensor_due(model, data, i) {
                ndelaydata += idx(model.sensor_dim[i]);
            }
        }
        if ndelaydata > 0 {
            reuse_zero(&mut sc.rk4.sensordata_delay0, ndelaydata);
            let mut offset = 0_usize;
            for i in 0..nsensor {
                if is_delayed_sensor_due(model, data, i) {
                    let dim = idx(model.sensor_dim[i]);
                    compute_sensor(
                        model,
                        data,
                        i,
                        &mut sc.rk4.sensordata_delay0[offset..offset + dim],
                    );
                    offset += dim;
                }
            }
            has_sensordata_delay0 = true;
        }
    }

    for i in 1..n {
        zero(&mut sc.rk4.dx);
        for j in 0..i {
            let w = a_tab[(i - 1) * (n - 1) + j];
            add_to_scl(&mut sc.rk4.dx[..nv], &sc.rk4.x_stages[j][nq..nq + nv], w);
            add_to_scl(
                &mut sc.rk4.dx[nv..2 * nv + na],
                &sc.rk4.f_stages[j][..nv + na],
                w,
            );
        }

        let (head, tail) = sc.rk4.x_stages.split_at_mut(i);
        let x_i = &mut tail[0];
        x_i.copy_from_slice(&head[0]);
        integrate_pos(model, &mut x_i[..nq], &sc.rk4.dx[..nv], h);
        add_to_scl(&mut x_i[nq..nq + nv + na], &sc.rk4.dx[nv..2 * nv + na], h);

        copy(&mut data.qpos[..nq], &x_i[..nq]);
        copy(&mut data.qvel[..nv], &x_i[nq..nq + nv]);
        if na > 0 {
            copy(&mut data.act[..na], &x_i[nq + nv..nq + nv + na]);
        }
        data.time = t_nodes[i - 1];

        rk_correct_vel(model, &mut x_i[nq..nq + nv], &sc.rk4.dx[..nv], h);

        data.scratch.put_slot(SLOT_FORWARD, sc);
        forward_skip(model, data, Stage::None, true);
        sc = data.scratch.take_slot::<ForwardScratch>(SLOT_FORWARD);
        copy(&mut sc.rk4.f_stages[i][..nv], &data.qacc[..nv]);
        if na > 0 {
            copy(&mut sc.rk4.f_stages[i][nv..nv + na], &data.act_dot[..na]);
        }
    }

    zero(&mut sc.rk4.dx);
    for j in 0..n {
        let w = b_tab[j];
        add_to_scl(&mut sc.rk4.dx[..nv], &sc.rk4.x_stages[j][nq..nq + nv], w);
        add_to_scl(
            &mut sc.rk4.dx[nv..2 * nv + na],
            &sc.rk4.f_stages[j][..nv + na],
            w,
        );
    }

    data.time = time0;
    copy(&mut data.qpos[..nq], &sc.rk4.x_stages[0][..nq]);
    copy(&mut data.qvel[..nv], &sc.rk4.x_stages[0][nq..nq + nv]);
    if na > 0 {
        copy(
            &mut data.act[..na],
            &sc.rk4.x_stages[0][nq + nv..nq + nv + na],
        );
    }
    if has_actuator_length0 {
        copy(&mut data.actuator_length[..nout], &sc.rk4.actuator_length0);
    }
    if has_actuator_velocity0 {
        copy(
            &mut data.actuator_velocity[..nout],
            &sc.rk4.actuator_velocity0,
        );
    }
    if has_ten_length0 {
        copy(&mut data.ten_length[..ntendon], &sc.rk4.ten_length0);
        if has_ten_j0 {
            copy(&mut data.ten_J[..njten], &sc.rk4.ten_j0);
        }
    }
    if save_flex_plastic {
        copy(
            &mut data.flexvert_xpos[..3 * nflexvert],
            &sc.rk4.flexvert_xpos0,
        );
        if has_cdof0 {
            copy(&mut data.cdof[..6 * nv], &sc.rk4.cdof0);
        }
        if has_body0 {
            copy(&mut data.subtree_com[..3 * nbody], &sc.rk4.subtree_com0);
            copy(&mut data.xpos[..3 * nbody], &sc.rk4.xpos0);
            copy(&mut data.xquat[..4 * nbody], &sc.rk4.xquat0);
            copy(&mut data.xmat[..9 * nbody], &sc.rk4.xmat0);
        }
    }

    let delay_slice = has_sensordata_delay0.then_some(sc.rk4.sensordata_delay0.as_slice());
    advance_history_and_act(
        model,
        data,
        &sc.rk4.dx[2 * nv..2 * nv + na],
        delay_slice,
        &mut sc.advance.sensor_tmp,
    );
    sc = advance_sleep(model, data, true, sc);
    advance_integrate_and_finish(
        model,
        data,
        &sc.rk4.dx[nv..2 * nv],
        Some(&sc.rk4.dx[..nv]),
        &mut sc.advance,
    );

    copy(&mut data.qacc[..nv], &sc.rk4.dx[nv..2 * nv]);
    copy(
        &mut data.qacc_warmstart[..nv],
        &sc.rk4.f_stages[n - 1][..nv],
    );
    data.scratch.put_slot(SLOT_FORWARD, sc);
}

/// Assemble `M - dt * qDeriv` into `mat` (`flg_full = true`: full asymmetric `nD` sparsity
/// including `RNE` velocity derivatives; `flg_full = false`: symmetric lower-triangular `nC`
/// sparsity omitting `RNE` derivatives) (`mj_implicitMatrix`).
pub fn implicit_matrix(model: &MjModel, data: &mut MjData, mat: &mut [Real], flg_full: bool) {
    smooth_vel(model, data, flg_full);

    if flg_full {
        let nd = mjsize_usize(model.nD);
        gather_masked(&mut mat[..nd], &data.M, &model.mapM2D, nd);
        add_to_scl(&mut mat[..nd], &data.qDeriv[..nd], -model.opt.timestep);
    } else {
        let nc = mjsize_usize(model.nC);
        let neg_dt = -model.opt.timestep;
        for i in 0..nc {
            mat[i] = data.M[i] + data.qDeriv[idx(model.mapD2M[i])] * neg_dt;
        }
    }
}

/// Velocity-implicit integrator (`Implicit` or `ImplicitFast`), optionally reusing the previous
/// `M - dt * qDeriv` factorization (`mj_implicitSkip`).
///
/// # Panics
/// Panics if `model.opt.integrator` is neither [`Integrator::Implicit`] nor
/// [`Integrator::ImplicitFast`].
#[allow(clippy::too_many_lines)]
pub fn implicit_skip(model: &MjModel, data: &mut MjData, skipfactor: bool) {
    let is_implicit = match Integrator::try_from(model.opt.integrator) {
        Ok(Integrator::Implicit) => true,
        Ok(Integrator::ImplicitFast) => false,
        _ => panic!("integrator must be implicit or implicitfast"),
    };

    let full_nv = mjsize_usize(model.nv);
    let njnt = mjsize_usize(model.njnt);
    let mut sc = data.scratch.take_slot::<ForwardScratch>(SLOT_FORWARD);
    reuse_zero(&mut sc.integrator.qfrc, full_nv);
    reuse_zero(&mut sc.integrator.qacc, full_nv);

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nv_awake) < model.nv;
    let nv = if sleep_filter {
        idx(data.nv_awake)
    } else {
        full_nv
    };

    if sleep_filter {
        add_ind(
            &mut sc.integrator.qfrc,
            &data.qfrc_smooth,
            &data.qfrc_constraint,
            &data.dof_awake_ind[..nv],
        );
    } else {
        add(
            &mut sc.integrator.qfrc[..nv],
            &data.qfrc_smooth[..nv],
            &data.qfrc_constraint[..nv],
        );
    }

    if !skipfactor {
        if is_implicit {
            let mut qlu = core::mem::take(&mut data.qLU);
            implicit_matrix(model, data, &mut qlu, true);
            data.qLU = qlu;
        } else {
            let mut qh = core::mem::take(&mut data.qH);
            implicit_matrix(model, data, &mut qh, false);
            for j in 0..njnt {
                if model.jnt_type[j] != (JointType::Free as i32)
                    || !is_free_body(model, idx(model.jnt_bodyid[j]))
                {
                    continue;
                }
                let adr = idx(model.jnt_dofadr[j]);
                for r in 0..6 {
                    let rowadr = idx(model.M_rowadr[adr + r]);
                    let rownnz = idx(model.M_rownnz[adr + r]);
                    qh[rowadr..rowadr + rownnz].copy_from_slice(&data.M[rowadr..rowadr + rownnz]);
                }
            }
            data.qH = qh;
        }

        let clamped = if is_implicit {
            reuse_zero(&mut sc.integrator.lu_scratch, nv);
            let mut qlu = core::mem::take(&mut data.qLU);
            let res = if sleep_filter {
                factor_lu_sparse(
                    &mut qlu,
                    nv,
                    &mut sc.integrator.lu_scratch,
                    &model.D_rownnz,
                    &model.D_rowadr,
                    &model.D_colind,
                    Some(&data.dof_awake_ind[..nv]),
                )
            } else {
                factor_lu_sparse(
                    &mut qlu,
                    nv,
                    &mut sc.integrator.lu_scratch,
                    &model.D_rownnz,
                    &model.D_rowadr,
                    &model.D_colind,
                    None,
                )
            };
            data.qLU = qlu;
            res.unwrap_or(None)
        } else {
            let mut qh = core::mem::take(&mut data.qH);
            let mut qh_diag_inv = core::mem::take(&mut data.qHDiagInv);
            let res = if sleep_filter {
                factor_i(
                    &mut qh,
                    Some(&mut qh_diag_inv),
                    nv,
                    &model.M_rownnz,
                    &model.M_rowadr,
                    &model.M_colind,
                    Some(&data.dof_awake_ind[..nv]),
                )
            } else {
                factor_i(
                    &mut qh,
                    Some(&mut qh_diag_inv),
                    nv,
                    &model.M_rownnz,
                    &model.M_rowadr,
                    &model.M_colind,
                    None,
                )
            };
            data.qH = qh;
            data.qHDiagInv = qh_diag_inv;
            res
        };

        if let Some(clamped_row) = clamped {
            warning(data, WarningType::Inertia, to_i32(clamped_row));
        }
    }

    if is_implicit {
        let awake = sleep_filter.then_some(&data.dof_awake_ind[..nv]);
        solve_lu_sparse(
            &mut sc.integrator.qacc,
            &data.qLU,
            &sc.integrator.qfrc,
            nv,
            &model.D_rownnz,
            &model.D_rowadr,
            &model.D_diag,
            &model.D_colind,
            awake,
        );
    } else if sleep_filter {
        let awake = &data.dof_awake_ind[..nv];
        copy_ind(&mut sc.integrator.qacc, &sc.integrator.qfrc, awake);
        solve_ld(
            &mut sc.integrator.qacc,
            &data.qH,
            &data.qHDiagInv,
            nv,
            1,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            Some(awake),
        );
    } else {
        copy(&mut sc.integrator.qacc[..nv], &sc.integrator.qfrc[..nv]);
        solve_ld(
            &mut sc.integrator.qacc,
            &data.qH,
            &data.qHDiagInv,
            nv,
            1,
            &model.M_rownnz,
            &model.M_rowadr,
            &model.M_colind,
            None,
        );
    }

    // `ImplicitFast`: local unsymmetric 6x6 solve for standalone free bodies.
    if !is_implicit {
        for j in 0..njnt {
            let mut a_mat = [0.0 as Real; 36];
            if !free_mhat(model, data, j, model.opt.timestep, &mut a_mat, false) {
                continue;
            }
            let adr = idx(model.jnt_dofadr[j]);
            let mut pivot = [0_usize; 6];
            if factor_lu6(&mut a_mat, &mut pivot) {
                let mut b_rhs = [0.0 as Real; 6];
                b_rhs.copy_from_slice(&sc.integrator.qfrc[adr..adr + 6]);
                let x = solve_lu6(&a_mat, &b_rhs, &pivot);
                sc.integrator.qacc[adr..adr + 6].copy_from_slice(&x);
            }
        }
    }

    reuse_slice(&mut sc.integrator.act_dot, &data.act_dot);
    advance_history_and_act(
        model,
        data,
        &sc.integrator.act_dot,
        None,
        &mut sc.advance.sensor_tmp,
    );
    sc = advance_sleep(model, data, false, sc);
    advance_integrate_and_finish(model, data, &sc.integrator.qacc, None, &mut sc.advance);
    data.scratch.put_slot(SLOT_FORWARD, sc);

    let tm_adv = &mut data.timer[TimerType::Advance as usize];
    tm_adv.number = tm_adv.number.saturating_add(1);
}

/// Velocity-implicit integrator (`Implicit` or `ImplicitFast`) (`mj_implicit`).
pub fn implicit(model: &MjModel, data: &mut MjData) {
    implicit_skip(model, data, false);
}

// ------------------------------ Top-level forward API ------------------------------

fn ipc_skip_constraint(model: &MjModel) -> bool {
    if !model_enabled(model, EnableFlags::IPC) {
        return false;
    }
    let nflex = mjsize_usize(model.nflex);
    (0..nflex).any(|i| ipc_owns_flex_flex(model, i, i))
}

/// Execute the constraint stage unless `IPC` owns deformable constraints on this model
/// (`mj_fwdConstraintStage`).
pub fn fwd_constraint_stage(model: &MjModel, data: &mut MjData, skip_smooth: i32) {
    if ipc_skip_constraint(model) {
        let nv = mjsize_usize(model.nv);
        copy(&mut data.qacc[..nv], &data.qacc_smooth[..nv]);
        data.solver_niter[..MJ_NISLAND].fill(0);
        let tm_con = &mut data.timer[TimerType::Constraint as usize];
        tm_con.number = tm_con.number.saturating_add(1);
    } else {
        fwd_constraint_checked(model, data, skip_smooth);
    }
}

/// Refresh actuation-dependent effective-metric terms, finalize discrete constraint regularization
/// and references, and solve smooth acceleration (`mj_fwdMetricAcc`), returning `skip_smooth`
/// (`0`, `1`, or `2`).
pub fn fwd_metric_acc(model: &MjModel, data: &mut MjData, flg_diag: bool) -> i32 {
    eff_actuation(model, data, true);
    if is_metric(model) {
        regularize_constraint(model, data, true, flg_diag);
        reference_constraint(model, data);
    }
    let skip_smooth = eff_skip_qacc_smooth(model, data);
    fwd_acceleration_impl(model, data, skip_smooth);
    skip_smooth
}

/// Execute forward dynamics starting after `skipstage` and optionally skipping sensor evaluation
/// (`mj_forwardSkip`).
///
/// # Panics
/// Panics if discrete-integrator option combinations are invalid (`mj_checkDiscrete`).
pub fn forward_skip(model: &MjModel, data: &mut MjData, skipstage: Stage, skipsensor: bool) {
    if let Err(err) = check_discrete(model) {
        panic!("{err}");
    }

    let skip_i32 = skipstage as i32;

    if skip_i32 < (Stage::Pos as i32) {
        fwd_position(model, data);

        if !skipsensor {
            sensor_pos(model, data);
        }

        if !data.flg_energypos {
            if model_enabled(model, EnableFlags::ENERGY) {
                energy_pos(model, data);
            } else {
                data.energy = [0.0, 0.0];
            }
        }
    }

    if skip_i32 < (Stage::Vel as i32) {
        fwd_velocity(model, data);

        if !skipsensor {
            sensor_vel(model, data);
        }

        if model_enabled(model, EnableFlags::ENERGY) && !data.flg_energyvel {
            energy_vel(model, data);
        }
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

    fwd_actuation(model, data);
    let skip_smooth = fwd_metric_acc(model, data, skip_i32 >= (Stage::Pos as i32));
    fwd_constraint_stage(model, data, skip_smooth);

    if !skipsensor {
        data.flg_rnepost = false;
        sensor_acc(model, data);
    }

    let tm_fwd = &mut data.timer[TimerType::Forward as usize];
    tm_fwd.number = tm_fwd.number.saturating_add(1);
}

/// Execute the full forward dynamics pipeline (`mj_forward`), invoking `model.callbacks.control`
/// when registered and actuation is enabled, evaluating `data.sensordata`, and updating
/// `data.energy` when [`EnableFlags::ENERGY`] is active.
pub fn forward(model: &MjModel, data: &mut MjData) {
    forward_skip(model, data, Stage::None, false);
}

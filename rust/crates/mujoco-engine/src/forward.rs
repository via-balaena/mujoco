//! Forward dynamics pipeline (`mj_forward`, `mj_fwdKinematics`, `mj_fwdPosition`,
//! `mj_fwdVelocity`, `mj_fwdActuation`, `mj_fwdAcceleration`), state sanity checks
//! (`mj_checkPos`, `mj_checkVel`, `mj_checkAcc`), activation integration (`mj_nextActivation`),
//! and Hill-type muscle / DC motor / PID / `SO(3)` actuator models.

#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::trivially_copy_pass_by_ref
)]

use mujoco_types::{
    BiasType, CtrlChart, DisableFlags, DynType, EnableFlags, GainType, JointType, MJ_MINVAL,
    MJ_NBIAS, MJ_NDYN, MJ_NGAIN, MJ_NISLAND, MJ_PI, MjData, MjModel, MjSize, Real, SleepState,
    TrnType, WarningType, ctrl_input, i32_to_real,
};

use crate::core_util::{
    dcmotor_resistance, dcmotor_slots, is_bad, model_disabled, model_enabled, sigmoid, warning,
};
use crate::math::{
    add, add_to, copy, copy_ind, mju_clip, mju_max, mju_min, mju_round, norm3, normalize4, scl3,
    sub, zero,
};
use crate::passive::{energy_pos, energy_vel, passive};
use crate::sleep::{actuator_sleep_state, update_sleep, wake_equality, wake_tendon};
use crate::smooth::{
    camlight, com_pos, com_vel, factor_m, flex, kinematics, make_m, rne_into_bias, tendon,
    tendon_bias_into_bias, transmission,
};
use crate::solve::solve_ld;
use crate::sparse::{mul_mat_t_vec_sparse, mul_mat_vec_sparse};
use crate::spatial::{axis_angle_2_quat, sub_quat};
use crate::support::{actuator_disabled, read_ctrl, reset_data, xfrc_accumulate};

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
                forward_core(model, data);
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
/// `factor_m`), equality sleep wakeups, and actuator transmissions. Collision and constraint
/// assembly counters (`ncon`, `nefc`, arena allocations) are reset to zero until Phase 3/4
/// collision and constraint stages are enabled.
pub fn fwd_position(model: &MjModel, data: &mut MjData) {
    data.flg_energypos = false;
    data.flg_energyvel = false;

    fwd_kinematics(model, data);

    make_m(model, data);
    factor_m(model, data);

    // Clear arena-backed contact/constraint state (Phase 3/4 collision & constraint hook point).
    data.clear_arena();
    data.ncon = 0;
    data.ne = 0;
    data.nf = 0;
    data.nl = 0;
    data.nefc = 0;
    data.nJ = 0;
    data.nY = 0;
    data.nA = 0;
    data.nisland = 0;
    data.nidof = 0;
    data.efm_active = 0;

    if wake_equality(model, data).unwrap_or(0) > 0 {
        update_sleep(model, data);
    }

    transmission(model, data);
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

    rne_into_bias(model, data);
    tendon_bias_into_bias(model, data);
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

fn clamp_tendon_act_force(model: &MjModel, force: &mut [Real]) {
    let nactuator = mjsize_usize(model.nactuator);
    let ntendon = mjsize_usize(model.ntendon);
    let mut tendon_total_force = vec![0.0 as Real; ntendon];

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
        return;
    }

    let mut tendon_frclimited = false;
    let mut ctrl = vec![0.0 as Real; nu];
    copy(&mut ctrl, &data.ctrl[..nu]);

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
                if let Ok(vals) = read_ctrl(model, data, i, data.time, &mut hist_tmp[..dim], -1) {
                    ctrl[adr..adr + dim].copy_from_slice(vals);
                }
            } else {
                let mut dyn_tmp = vec![0.0 as Real; dim];
                if let Ok(vals) = read_ctrl(model, data, i, data.time, &mut dyn_tmp, -1) {
                    ctrl[adr..adr + dim].copy_from_slice(vals);
                }
            }
        }
    }

    if !model_disabled(model, DisableFlags::CLAMPCTRL) {
        clamp_vec(
            &mut ctrl,
            &model.actuator_ctrlrange,
            &model.actuator_ctrllimited,
            nu,
            None,
        );
    }

    if let Some(bad_idx) = ctrl[..nu].iter().position(|&x| is_bad(x)) {
        warning(data, WarningType::BadCtrl, to_i32(bad_idx));
        zero(&mut ctrl);
    }

    if model.na > 0 {
        act_dynamics(model, data, &mut ctrl, sleep_filter);
    }

    // Compute actuator_force = gain .* [ctrl / act] + bias.
    for i in 0..nactuator {
        if sleep_filter && actuator_sleep_state(model, data, i) == SleepState::Asleep {
            continue;
        }
        if actuator_disabled(model, i) || model.actuator_plugin[i] >= 0 {
            continue;
        }

        let uadr = idx(model.actuator_ctrladr[i]);
        let oadr = idx(model.actuator_outadr[i]);

        // SO(3) geodesic orientation servo.
        if model.actuator_gaintype[i] == (GainType::So3 as i32) {
            let q_tgt = if model.actuator_ctrlspec[i] == (CtrlChart::Quat as i32) {
                let mut q = slice4(&ctrl, uadr);
                let _ = normalize4(&mut q);
                q
            } else {
                let u = if model.actuator_dyntype[i] == (DynType::None as i32) {
                    slice3(&ctrl, uadr)
                } else {
                    let act_adr = idx(model.actuator_actadr[i]);
                    if model.actuator_actearly[i] {
                        [
                            next_activation(model, data, i, act_adr, data.act_dot[act_adr]),
                            next_activation(model, data, i, act_adr + 1, data.act_dot[act_adr + 1]),
                            next_activation(model, data, i, act_adr + 2, data.act_dot[act_adr + 2]),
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
                    ctrl[uadr] = dcmotor_voltage(
                        &ctrl[uadr..uadr + cnum],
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
            let u4 = unpack_servo_inputs(&ctrl[uadr..uadr + cnum], model.actuator_ctrlspec[i]);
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
                    ctrl[uadr]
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
        clamp_tendon_act_force(model, &mut data.actuator_force[..nout]);
    }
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
}

/// Assemble unconstrained generalized smooth force `qfrc_smooth` (`qfrc_passive - qfrc_bias +
/// qfrc_applied + qfrc_actuator + J^T * xfrc_applied`) and solve `M * qacc_smooth = qfrc_smooth`
/// (`mj_fwdAcceleration`).
pub fn fwd_acceleration(model: &MjModel, data: &mut MjData) {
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

fn forward_core(model: &MjModel, data: &mut MjData) {
    fwd_position(model, data);

    if !data.flg_energypos {
        if model_enabled(model, EnableFlags::ENERGY) {
            energy_pos(model, data);
        } else {
            data.energy = [0.0, 0.0];
        }
    }

    fwd_velocity(model, data);

    if model_enabled(model, EnableFlags::ENERGY) && !data.flg_energyvel {
        energy_vel(model, data);
    }

    if !model_disabled(model, DisableFlags::ACTUATION)
        && let Some(ref cb) = model.callbacks.control
    {
        cb(data.time, &data.qpos, &data.qvel, &mut data.ctrl);
    }

    fwd_actuation(model, data);
    fwd_acceleration(model, data);

    let full_nv = mjsize_usize(model.nv);
    if data.nefc == 0 {
        zero(&mut data.qfrc_constraint[..full_nv]);
        copy(&mut data.qacc[..full_nv], &data.qacc_smooth[..full_nv]);
        data.solver_niter[..MJ_NISLAND].fill(0);
    } else {
        let sleep_filter =
            model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nv_awake) < model.nv;
        if sleep_filter {
            let nv_awake = idx(data.nv_awake);
            let awake = &data.dof_awake_ind[..nv_awake];
            add_ind(
                &mut data.qacc,
                &data.qfrc_smooth,
                &data.qfrc_constraint,
                awake,
            );
            solve_ld(
                &mut data.qacc[..full_nv],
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
            add(
                &mut data.qacc[..full_nv],
                &data.qfrc_smooth[..full_nv],
                &data.qfrc_constraint[..full_nv],
            );
            solve_ld(
                &mut data.qacc[..full_nv],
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

    data.flg_rnepost = false;
}

/// Execute the full forward dynamics pipeline (`mj_checkPos`, `mj_checkVel`, `mj_forward`,
/// `mj_checkAcc`), invoking `model.callbacks.control` when registered and actuation is enabled,
/// and evaluating `data.energy` when [`EnableFlags::ENERGY`] is active.
pub fn forward(model: &MjModel, data: &mut MjData) {
    let _ = check_pos(model, data);
    let _ = check_vel(model, data);
    forward_core(model, data);
    let _ = check_acc(model, data);
}

// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Engine support utilities: `.mjb` and `MjData` lifecycle helpers, manifold position
//! integration/differentiation, sparse inertia operations, external wrench accumulation,
//! camera intrinsics, and circular history buffers (`src/engine/engine_support.c` and
//! `src/engine/engine_util_misc.c` port).

use core::fmt;

use mujoco_types::{
    JointType, MJ_MINVAL, MJ_PI, MjData, MjModel, MjbError, ModelLayoutError, ProjectionType, Real,
};

use crate::math::{add_to3, dot3, mju_max, normalize4, scl3, sub3};
use crate::sparse::{
    add_to_mat_sparse, add_to_sym_sparse, dot_sparse, mul_sym_vec_sparse, sym2dense,
};
use crate::spatial::{cross, quat_integrate, sub_quat};

/// Error returned by fallible engine support functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SupportError {
    /// Body index was outside `0..model.nbody`.
    BodyOutOfBounds {
        /// Requested body index.
        body: usize,
        /// Total bodies in the model.
        nbody: usize,
    },
    /// Keyframe index was outside `0..model.nkey`.
    KeyframeOutOfBounds {
        /// Requested keyframe index.
        keyframe: usize,
        /// Total keyframes in the model.
        nkey: usize,
    },
    /// Camera index was outside `0..model.ncam`.
    CameraOutOfBounds {
        /// Requested camera index.
        cam_id: usize,
        /// Total cameras in the model.
        ncam: usize,
    },
    /// Actuator index was outside `0..model.nactuator`.
    ActuatorOutOfBounds {
        /// Requested actuator index.
        id: usize,
        /// Total actuators in the model.
        nactuator: usize,
    },
    /// Sensor index was outside `0..model.nsensor`.
    SensorOutOfBounds {
        /// Requested sensor index.
        id: usize,
        /// Total sensors in the model.
        nsensor: usize,
    },
    /// History buffer timestamps were not strictly increasing (`times[i+1] - times[i] < MJ_MINVAL`).
    NonMonotonicHistoryTimes,
}

impl fmt::Display for SupportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BodyOutOfBounds { body, nbody } => {
                write!(f, "body index {body} out of bounds (nbody = {nbody})")
            }
            Self::KeyframeOutOfBounds { keyframe, nkey } => {
                write!(f, "keyframe index {keyframe} out of bounds (nkey = {nkey})")
            }
            Self::CameraOutOfBounds { cam_id, ncam } => {
                write!(f, "camera index {cam_id} out of bounds (ncam = {ncam})")
            }
            Self::ActuatorOutOfBounds { id, nactuator } => {
                write!(
                    f,
                    "actuator index {id} out of bounds (nactuator = {nactuator})"
                )
            }
            Self::SensorOutOfBounds { id, nsensor } => {
                write!(f, "sensor index {id} out of bounds (nsensor = {nsensor})")
            }
            Self::NonMonotonicHistoryTimes => {
                f.write_str("history buffer timestamps must be strictly increasing")
            }
        }
    }
}

impl std::error::Error for SupportError {}

/// Camera pixel intrinsics computed by [`cam_intrinsics`] (`mju_camIntrinsics`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CamIntrinsics {
    /// Horizontal focal length in pixels.
    pub fx: Real,
    /// Vertical focal length in pixels.
    pub fy: Real,
    /// Horizontal principal point in pixels.
    pub cx: Real,
    /// Vertical principal point in pixels.
    pub cy: Real,
    /// Orthographic vertical extent in length units (`cam_fovy`).
    pub extent: Real,
}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn mjsize_usize(n: i64) -> usize {
    usize::try_from(n).expect("negative model dimension")
}

// ------------------------------ Model & Data lifecycle helpers ------------------------------

/// Deserialize and validate an [`MjModel`] from MuJoCo 4.1.1 `.mjb` binary bytes (`mj_loadModelBuffer`).
///
/// # Errors
/// Returns [`MjbError`] if the header, sizes, payload length, or internal index references are invalid.
#[inline]
pub fn load_model_mjb(bytes: &[u8]) -> Result<MjModel, MjbError> {
    MjModel::from_mjb_bytes(bytes)
}

/// Serialize an [`MjModel`] to MuJoCo 4.1.1 `.mjb` binary bytes (`mj_saveModel`).
#[inline]
#[must_use]
pub fn save_model_mjb(model: &MjModel) -> Vec<u8> {
    model.to_mjb_bytes()
}

/// Exact byte length of [`MjModel`]'s `.mjb` binary representation (`mj_sizeModel`).
#[inline]
#[must_use]
pub fn size_model_mjb(model: &MjModel) -> usize {
    model.size_mjb()
}

fn finish_reset_sleep(model: &MjModel, data: &mut MjData) {
    if !crate::core_util::model_enabled(model, mujoco_types::EnableFlags::SLEEP) {
        return;
    }
    let ntree = mjsize_usize(model.ntree);
    let num_asleep_init = model.tree_sleep_policy[..ntree]
        .iter()
        .filter(|&&p| p == (mujoco_types::SleepPolicy::Init as i32))
        .count();

    crate::sleep::update_sleep_init(model, data, true);
    if num_asleep_init == 0 {
        crate::smooth::kinematics(model, data);
        crate::smooth::com_pos(model, data);
        crate::smooth::camlight(model, data);
        crate::smooth::tendon(model, data);
    } else {
        crate::forward::forward(model, data);
        for i in 0..ntree {
            data.tree_asleep[i] =
                if model.tree_sleep_policy[i] == (mujoco_types::SleepPolicy::Init as i32) {
                    -1
                } else {
                    mujoco_types::MJ_TREE_AWAKE
                };
        }
        let nslept = crate::sleep::sleep(model, data).unwrap_or(0);
        if nslept != num_asleep_init {
            for i in 0..ntree {
                if model.tree_sleep_policy[i] == (mujoco_types::SleepPolicy::Init as i32)
                    && data.tree_asleep[i] < 0
                {
                    data.tree_asleep[i] = mujoco_types::MJ_TREE_AWAKE;
                }
            }
        }
        data.qacc_smooth.fill(0.0);
        data.qfrc_smooth.fill(0.0);
        data.clear_efc();
    }
    crate::sleep::update_sleep(model, data);
}

/// Allocate and reset an [`MjData`] state instance for `model` (`mj_makeData`).
#[inline]
#[must_use]
pub fn make_data(model: &MjModel) -> MjData {
    let mut data = MjData::new(model);
    finish_reset_sleep(model, &mut data);
    data
}

/// Fallibly allocate and reset an [`MjData`] state instance for `model` (`mj_makeData`).
///
/// # Errors
/// Returns [`ModelLayoutError`] if `model`'s buffer or arena dimensions overflow.
#[inline]
pub fn try_make_data(model: &MjModel) -> Result<MjData, ModelLayoutError> {
    let mut data = MjData::try_new(model)?;
    finish_reset_sleep(model, &mut data);
    Ok(data)
}

/// Reset `data` to `model`'s default initial configuration `qpos0` (`mj_resetData`).
#[inline]
pub fn reset_data(model: &MjModel, data: &mut MjData) {
    data.reset(model);
    finish_reset_sleep(model, data);
}

/// Reset `data` and load `model`'s `keyframe` when `keyframe < model.nkey` (`mj_resetDataKeyframe`).
pub fn reset_data_keyframe(model: &MjModel, data: &mut MjData, keyframe: usize) {
    reset_data(model, data);
    let nkey = mjsize_usize(model.nkey);
    if keyframe >= nkey {
        return;
    }
    let (nq, nv, na, nu, nmocap, nplastic) = (
        mjsize_usize(model.nq),
        mjsize_usize(model.nv),
        mjsize_usize(model.na),
        mjsize_usize(model.nu),
        mjsize_usize(model.nmocap),
        mjsize_usize(model.nplastic),
    );
    data.time = model.key_time[keyframe];
    data.qpos
        .copy_from_slice(&model.key_qpos[keyframe * nq..(keyframe + 1) * nq]);
    data.qvel
        .copy_from_slice(&model.key_qvel[keyframe * nv..(keyframe + 1) * nv]);
    data.act
        .copy_from_slice(&model.key_act[keyframe * na..(keyframe + 1) * na]);
    data.mocap_pos
        .copy_from_slice(&model.key_mpos[keyframe * 3 * nmocap..(keyframe + 1) * 3 * nmocap]);
    data.mocap_quat
        .copy_from_slice(&model.key_mquat[keyframe * 4 * nmocap..(keyframe + 1) * 4 * nmocap]);
    data.ctrl
        .copy_from_slice(&model.key_ctrl[keyframe * nu..(keyframe + 1) * nu]);
    data.plastic
        .copy_from_slice(&model.key_plastic[keyframe * nplastic..(keyframe + 1) * nplastic]);
}

/// Copy `data`'s current state into `model`'s `keyframe`-th keyframe slot (`mj_setKeyframe`).
///
/// # Errors
/// Returns [`SupportError::KeyframeOutOfBounds`] if `keyframe >= model.nkey`.
pub fn set_keyframe(
    model: &mut MjModel,
    data: &MjData,
    keyframe: usize,
) -> Result<(), SupportError> {
    let nkey = mjsize_usize(model.nkey);
    if keyframe >= nkey {
        return Err(SupportError::KeyframeOutOfBounds { keyframe, nkey });
    }

    let nq = mjsize_usize(model.nq);
    let nv = mjsize_usize(model.nv);
    let na = mjsize_usize(model.na);
    let nmocap = mjsize_usize(model.nmocap);
    let nu = mjsize_usize(model.nu);
    let nplastic = mjsize_usize(model.nplastic);

    model.key_time[keyframe] = data.time;
    model.key_qpos[keyframe * nq..(keyframe + 1) * nq].copy_from_slice(&data.qpos[..nq]);
    model.key_qvel[keyframe * nv..(keyframe + 1) * nv].copy_from_slice(&data.qvel[..nv]);
    model.key_act[keyframe * na..(keyframe + 1) * na].copy_from_slice(&data.act[..na]);
    model.key_mpos[keyframe * 3 * nmocap..(keyframe + 1) * 3 * nmocap]
        .copy_from_slice(&data.mocap_pos[..3 * nmocap]);
    model.key_mquat[keyframe * 4 * nmocap..(keyframe + 1) * 4 * nmocap]
        .copy_from_slice(&data.mocap_quat[..4 * nmocap]);
    model.key_ctrl[keyframe * nu..(keyframe + 1) * nu].copy_from_slice(&data.ctrl[..nu]);
    model.key_plastic[keyframe * nplastic..(keyframe + 1) * nplastic]
        .copy_from_slice(&data.plastic[..nplastic]);
    Ok(())
}

// ------------------------------ Inertia matrix operations ------------------------------

/// Expand sparse lower-triangular inertia matrix `data.M` into dense `nv x nv` `dst` (`mj_fullM`).
pub fn full_m(model: &MjModel, data: &MjData, dst: &mut [Real]) {
    let nv = mjsize_usize(model.nv);
    sym2dense(
        dst,
        &data.M,
        nv,
        &model.M_rownnz,
        &model.M_rowadr,
        &model.M_colind,
    );
}

/// Multiply vector `vec` by sparse inertia matrix `data.M`: `res = M * vec` (`mj_mulM`).
pub fn mul_m(model: &MjModel, data: &MjData, res: &mut [Real], vec: &[Real]) {
    let nv = mjsize_usize(model.nv);
    mul_sym_vec_sparse(
        res,
        &data.M,
        vec,
        nv,
        &model.M_rownnz,
        &model.M_rowadr,
        &model.M_colind,
    );
}

/// Multiply vector `vec` by `M^(1/2) = sqrt(D) * L`: `res = sqrt(D) * L * vec` (`mj_mulM2`).
pub fn mul_m2(model: &MjModel, data: &MjData, res: &mut [Real], vec: &[Real]) {
    let nv = mjsize_usize(model.nv);
    let q_ld = &data.qLD;

    for i in 0..nv {
        let mut val = vec[i];
        if model.dof_simplenum[i] == 0 {
            let adr = idx(model.M_rowadr[i]);
            let off_nnz = idx(model.M_rownnz[i]) - 1;
            val += dot_sparse(&q_ld[adr..], vec, off_nnz, &model.M_colind[adr..]);
        }
        res[i] = val;
    }

    for (i, slot) in res.iter_mut().take(nv).enumerate() {
        let diag = idx(model.M_rowadr[i]) + idx(model.M_rownnz[i]) - 1;
        *slot *= q_ld[diag].sqrt();
    }
}

/// Add lower-triangular entries of `data.M` into dense `nv x nv` matrix `dst` (`mj_addM` dense path).
pub fn add_m_dense(model: &MjModel, data: &MjData, dst: &mut [Real]) {
    let nv = mjsize_usize(model.nv);
    add_to_sym_sparse(
        dst,
        &data.M,
        nv,
        &model.M_rownnz,
        &model.M_rowadr,
        &model.M_colind,
        false,
    );
}

/// Add sparse inertia matrix `data.M` into preallocated CSR matrix `dst` (`mj_addM` sparse path).
pub fn add_m_sparse(
    model: &MjModel,
    data: &MjData,
    dst: &mut [Real],
    rownnz: &mut [i32],
    rowadr: &[i32],
    colind: &mut [i32],
) {
    let nv = mjsize_usize(model.nv);
    add_to_mat_sparse(
        dst,
        rownnz,
        rowadr,
        colind,
        nv,
        &data.M,
        &model.M_rownnz,
        &model.M_rowadr,
        &model.M_colind,
    );
}

// ------------------------------ Perturbations ------------------------------

/// Project a world-frame Cartesian `force` and/or `torque` applied at `point` on `body` into
/// generalized force array `qfrc_target` (`mj_applyFT`).
///
/// # Errors
/// Returns [`SupportError::BodyOutOfBounds`] if `body >= model.nbody`.
pub fn apply_ft(
    model: &MjModel,
    data: &MjData,
    force: Option<&[Real; 3]>,
    torque: Option<&[Real; 3]>,
    point: &[Real; 3],
    body: usize,
    qfrc_target: &mut [Real],
) -> Result<(), SupportError> {
    let nbody = mjsize_usize(model.nbody);
    if body >= nbody {
        return Err(SupportError::BodyOutOfBounds { body, nbody });
    }

    let b = idx(model.body_weldid[body]);
    if model.nv == 0 || (force.is_none() && torque.is_none()) || model.body_dofnum[b] == 0 {
        return Ok(());
    }

    let offset = force.map(|_| {
        let root = idx(model.body_rootid[body]);
        let com = [
            data.subtree_com[3 * root],
            data.subtree_com[3 * root + 1],
            data.subtree_com[3 * root + 2],
        ];
        sub3(point, &com)
    });

    let mut da = model.body_dofadr[b] + model.body_dofnum[b] - 1;
    while da >= 0 {
        let dau = idx(da);
        let cdof_ang = [
            data.cdof[6 * dau],
            data.cdof[6 * dau + 1],
            data.cdof[6 * dau + 2],
        ];
        let cdof_lin = [
            data.cdof[6 * dau + 3],
            data.cdof[6 * dau + 4],
            data.cdof[6 * dau + 5],
        ];

        if let (Some(f), Some(off)) = (force, &offset) {
            let mut jacp = cross(&cdof_ang, off);
            add_to3(&mut jacp, &cdof_lin);
            qfrc_target[dau] += dot3(&jacp, f);
        }
        if let Some(t) = torque {
            qfrc_target[dau] += dot3(&cdof_ang, t);
        }

        da = model.dof_parentid[dau];
    }

    Ok(())
}

/// Accumulate all non-zero external body wrenches `data.xfrc_applied` (applied at `data.xipos`)
/// into `qfrc` (`mj_xfrcAccumulate`).
pub fn xfrc_accumulate(model: &MjModel, data: &MjData, qfrc: &mut [Real]) {
    let nbody = mjsize_usize(model.nbody);
    if nbody <= 1 {
        return;
    }

    for i in 1..nbody {
        let wrench = &data.xfrc_applied[6 * i..6 * i + 6];
        if wrench.iter().any(|&v| v != 0.0) {
            let force = [wrench[0], wrench[1], wrench[2]];
            let torque = [wrench[3], wrench[4], wrench[5]];
            let point = [
                data.xipos[3 * i],
                data.xipos[3 * i + 1],
                data.xipos[3 * i + 2],
            ];
            let _ = apply_ft(model, data, Some(&force), Some(&torque), &point, i, qfrc);
        }
    }
}

// ------------------------------ Manifold position integration & differencing ------------------------------

/// Compute generalized velocity `qvel` by finite-differencing `(qpos2 - qpos1) / dt` on the
/// configuration manifold (`mj_differentiatePos`).
pub fn differentiate_pos(
    model: &MjModel,
    qvel: &mut [Real],
    dt: Real,
    qpos1: &[Real],
    qpos2: &[Real],
) {
    let njnt = mjsize_usize(model.njnt);
    for j in 0..njnt {
        let padr = idx(model.jnt_qposadr[j]);
        let vadr = idx(model.jnt_dofadr[j]);

        match JointType::try_from(model.jnt_type[j]) {
            Ok(JointType::Free) => {
                for i in 0..3 {
                    qvel[vadr + i] = (qpos2[padr + i] - qpos1[padr + i]) / dt;
                }
                let q1 = [
                    qpos1[padr + 3],
                    qpos1[padr + 4],
                    qpos1[padr + 5],
                    qpos1[padr + 6],
                ];
                let q2 = [
                    qpos2[padr + 3],
                    qpos2[padr + 4],
                    qpos2[padr + 5],
                    qpos2[padr + 6],
                ];
                let w = scl3(&sub_quat(&q2, &q1), 1.0 / dt);
                qvel[vadr + 3..vadr + 6].copy_from_slice(&w);
            }
            Ok(JointType::Ball) => {
                let q1 = [
                    qpos1[padr],
                    qpos1[padr + 1],
                    qpos1[padr + 2],
                    qpos1[padr + 3],
                ];
                let q2 = [
                    qpos2[padr],
                    qpos2[padr + 1],
                    qpos2[padr + 2],
                    qpos2[padr + 3],
                ];
                let w = scl3(&sub_quat(&q2, &q1), 1.0 / dt);
                qvel[vadr..vadr + 3].copy_from_slice(&w);
            }
            Ok(JointType::Hinge | JointType::Slide) => {
                qvel[vadr] = (qpos2[padr] - qpos1[padr]) / dt;
            }
            Err(_) => {}
        }
    }
}

/// Integrate `qpos` forward by `dt` along `qvel` for the selected body list (`mj_integratePosInd`).
///
/// Follows `mj_integratePosInd`'s `b = 1..nbody` loop (skipping world body slot `0`).
pub fn integrate_pos_ind(
    model: &MjModel,
    qpos: &mut [Real],
    qvel: &[Real],
    dt: Real,
    index: Option<&[i32]>,
    nbody: usize,
) {
    for b in 1..nbody {
        let k = index.map_or(b, |ind| idx(ind[b]));
        let jnt_num = model.body_jntnum[k];
        if jnt_num <= 0 {
            continue;
        }
        let start = idx(model.body_jntadr[k]);
        let end = start + idx(jnt_num);
        for j in start..end {
            let padr = idx(model.jnt_qposadr[j]);
            let vadr = idx(model.jnt_dofadr[j]);

            match JointType::try_from(model.jnt_type[j]) {
                Ok(JointType::Free) => {
                    for i in 0..3 {
                        qpos[padr + i] += dt * qvel[vadr + i];
                    }
                    let mut q = [
                        qpos[padr + 3],
                        qpos[padr + 4],
                        qpos[padr + 5],
                        qpos[padr + 6],
                    ];
                    let v = [qvel[vadr + 3], qvel[vadr + 4], qvel[vadr + 5]];
                    quat_integrate(&mut q, &v, dt);
                    qpos[padr + 3..padr + 7].copy_from_slice(&q);
                }
                Ok(JointType::Ball) => {
                    let mut q = [qpos[padr], qpos[padr + 1], qpos[padr + 2], qpos[padr + 3]];
                    let v = [qvel[vadr], qvel[vadr + 1], qvel[vadr + 2]];
                    quat_integrate(&mut q, &v, dt);
                    qpos[padr..padr + 4].copy_from_slice(&q);
                }
                Ok(JointType::Hinge | JointType::Slide) => {
                    qpos[padr] += dt * qvel[vadr];
                }
                Err(_) => {}
            }
        }
    }
}

/// Integrate `qpos` forward by `dt` along `qvel` across all bodies (`mj_integratePos`).
#[inline]
pub fn integrate_pos(model: &MjModel, qpos: &mut [Real], qvel: &[Real], dt: Real) {
    let nbody = mjsize_usize(model.nbody);
    integrate_pos_ind(model, qpos, qvel, dt, None, nbody);
}

/// Normalize all ball and free joint quaternions in a `qpos`-shaped vector (`mj_normalizeQuat`).
pub fn normalize_quat(model: &MjModel, qpos: &mut [Real]) {
    let njnt = mjsize_usize(model.njnt);
    for i in 0..njnt {
        let jnt_type = JointType::try_from(model.jnt_type[i]);
        let quat_offset = match jnt_type {
            Ok(JointType::Ball) => Some(idx(model.jnt_qposadr[i])),
            Ok(JointType::Free) => Some(idx(model.jnt_qposadr[i]) + 3),
            _ => None,
        };
        if let Some(off) = quat_offset {
            let mut q = [qpos[off], qpos[off + 1], qpos[off + 2], qpos[off + 3]];
            let _ = normalize4(&mut q);
            qpos[off..off + 4].copy_from_slice(&q);
        }
    }
}

// ------------------------------ Actuators, mass, cameras & history buffers ------------------------------

/// Return `true` if `actuator_id` belongs to a disabled group `0..=30` (`mj_actuatorDisabled`).
#[inline]
#[must_use]
pub fn actuator_disabled(model: &MjModel, actuator_id: usize) -> bool {
    let group = model.actuator_group[actuator_id];
    if (0..=30).contains(&group) {
        (model.opt.disableactuator & (1_i32 << group)) != 0
    } else {
        false
    }
}

/// Sum all non-world body masses `body_mass[1..nbody]` (`mj_getTotalmass`).
#[must_use]
pub fn get_totalmass(model: &MjModel) -> Real {
    let nbody = mjsize_usize(model.nbody);
    let mut res: Real = 0.0;
    for &mass in &model.body_mass[1..nbody] {
        res += mass;
    }
    res
}

/// Scale all non-world body masses and principal inertias to achieve `newmass` (`mj_setTotalmass`).
pub fn set_totalmass(model: &mut MjModel, newmass: Real) {
    let nbody = mjsize_usize(model.nbody);
    let scale = mju_max(
        MJ_MINVAL,
        newmass / mju_max(MJ_MINVAL, get_totalmass(model)),
    );
    for i in 1..nbody {
        model.body_mass[i] *= scale;
        model.body_inertia[3 * i] *= scale;
        model.body_inertia[3 * i + 1] *= scale;
        model.body_inertia[3 * i + 2] *= scale;
    }
}

/// Compute camera pixel intrinsics `(fx, fy, cx, cy, extent)` for `cam_id` (`mju_camIntrinsics`).
///
/// # Errors
/// Returns [`SupportError::CameraOutOfBounds`] if `cam_id >= model.ncam`.
#[allow(clippy::cast_precision_loss, clippy::cast_lossless)]
pub fn cam_intrinsics(model: &MjModel, cam_id: usize) -> Result<CamIntrinsics, SupportError> {
    let ncam = mjsize_usize(model.ncam);
    if cam_id >= ncam {
        return Err(SupportError::CameraOutOfBounds { cam_id, ncam });
    }

    let width = model.cam_resolution[2 * cam_id] as Real;
    let height = model.cam_resolution[2 * cam_id + 1] as Real;
    let sx = model.cam_sensorsize[2 * cam_id];
    let sy = model.cam_sensorsize[2 * cam_id + 1];
    let intr = &model.cam_intrinsic[4 * cam_id..4 * cam_id + 4];
    let proj = ProjectionType::try_from(model.cam_projection[cam_id])
        .unwrap_or(ProjectionType::Perspective);

    let (fx, fy, cx, cy) = match proj {
        ProjectionType::Perspective | ProjectionType::Fisheye => {
            if sx != 0.0 && sy != 0.0 {
                (
                    (intr[0] / sx) as Real * width,
                    (intr[1] / sy) as Real * height,
                    (intr[2] / sx) as Real * width,
                    (intr[3] / sy) as Real * height,
                )
            } else {
                let f = 0.5 / (model.cam_fovy[cam_id] * MJ_PI / 360.0).tan() * height;
                (f, f, width / 2.0, height / 2.0)
            }
        }
        ProjectionType::Orthographic => {
            let fx = width / 2.0;
            let fy = height / 2.0;
            (fx, fy, fx, fy)
        }
    };

    Ok(CamIntrinsics {
        fx,
        fy,
        cx,
        cy,
        extent: model.cam_fovy[cam_id],
    })
}

#[inline]
const fn history_physical_index(cursor: usize, n: usize, logical: usize) -> usize {
    (cursor + 1 + logical) % n
}

fn history_find_index(times: &[Real], n: usize, cursor: usize, t: Real) -> usize {
    let oldest_phys = history_physical_index(cursor, n, 0);
    let newest_phys = history_physical_index(cursor, n, n - 1);
    if t <= times[oldest_phys] {
        return 0;
    }
    if t > times[newest_phys] {
        return n;
    }

    let mut lo = 0_usize;
    let mut hi = n - 1;
    while hi - lo > 1 {
        let mid = usize::midpoint(lo, hi);
        let mid_phys = history_physical_index(cursor, n, mid);
        if times[mid_phys] < t {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

/// Initialize circular history buffer `[user, cursor, times(n), values(n*dim)]` (`mju_historyInit`).
///
/// If `times` is `None`, preserves existing buffer timestamps using the current cursor.
///
/// # Errors
/// Returns [`SupportError::NonMonotonicHistoryTimes`] if consecutive timestamps do not increase by
/// at least `MJ_MINVAL`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn history_init(
    buf: &mut [Real],
    n: usize,
    dim: usize,
    times: Option<&[Real]>,
    values: Option<&[Real]>,
    user: Real,
) -> Result<(), SupportError> {
    let cursor = if times.is_none() {
        let c = buf[1] as isize;
        if c >= 0 && (c as usize) < n {
            c as usize
        } else {
            n - 1
        }
    } else {
        n - 1
    };

    if let Some(ext_times) = times {
        for i in 0..n.saturating_sub(1) {
            if ext_times[i + 1] - ext_times[i] < MJ_MINVAL {
                return Err(SupportError::NonMonotonicHistoryTimes);
            }
        }
    } else {
        let buf_times = &buf[2..2 + n];
        for i in 0..n.saturating_sub(1) {
            let idx0 = history_physical_index(cursor, n, i);
            let idx1 = history_physical_index(cursor, n, i + 1);
            if buf_times[idx1] - buf_times[idx0] < MJ_MINVAL {
                return Err(SupportError::NonMonotonicHistoryTimes);
            }
        }
    }

    buf[0] = user;
    buf[1] = cursor as Real;

    if let Some(ext_times) = times {
        buf[2..2 + n].copy_from_slice(&ext_times[..n]);
        if let Some(ext_vals) = values {
            buf[2 + n..2 + n + n * dim].copy_from_slice(&ext_vals[..n * dim]);
        }
    } else if let Some(ext_vals) = values {
        let buf_values = &mut buf[2 + n..2 + n + n * dim];
        for i in 0..n {
            let phys = history_physical_index(cursor, n, i);
            buf_values[phys * dim..(phys + 1) * dim]
                .copy_from_slice(&ext_vals[i * dim..(i + 1) * dim]);
        }
    }

    Ok(())
}

/// Find or allocate the `dim`-element sample slot for timestamp `t` in circular history buffer `buf` (`mju_historyInsert`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn history_insert(buf: &mut [Real], n: usize, dim: usize, t: Real) -> &mut [Real] {
    if n == 0 || dim == 0 || buf.len() < 2 + n + n * dim {
        return &mut [];
    }
    let mut cursor = buf[1] as usize;
    let i = history_find_index(&buf[2..2 + n], n, cursor, t);

    if i < n {
        let phys_i = history_physical_index(cursor, n, i);
        if (t - buf[2 + phys_i]).abs() < MJ_MINVAL {
            let base = 2 + n + phys_i * dim;
            return &mut buf[base..base + dim];
        }
    }

    if i == 0 {
        let oldest_phys = history_physical_index(cursor, n, 0);
        buf[2 + oldest_phys] = t;
        let base = 2 + n + oldest_phys * dim;
        return &mut buf[base..base + dim];
    }

    if i == n {
        cursor = (cursor + 1) % n;
        buf[1] = cursor as Real;
        buf[2 + cursor] = t;
        let base = 2 + n + cursor * dim;
        return &mut buf[base..base + dim];
    }

    for j in 0..(i - 1) {
        let src_phys = history_physical_index(cursor, n, j + 1);
        let dst_phys = history_physical_index(cursor, n, j);
        buf[2 + dst_phys] = buf[2 + src_phys];
        let src_base = 2 + n + src_phys * dim;
        let dst_base = 2 + n + dst_phys * dim;
        buf.copy_within(src_base..src_base + dim, dst_base);
    }
    let insert_phys = history_physical_index(cursor, n, i - 1);
    buf[2 + insert_phys] = t;
    let base = 2 + n + insert_phys * dim;
    &mut buf[base..base + dim]
}

/// Read or interpolate a `dim`-element vector at timestamp `t` from circular history buffer `buf`
/// (`interp`: `0` = ZOH, `1` = linear, `2` = Catmull-Rom cubic Hermite; `mju_historyRead`).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn history_read<'a>(
    buf: &'a [Real],
    n: usize,
    dim: usize,
    res: &'a mut [Real],
    t: Real,
    interp: i32,
) -> &'a [Real] {
    if n == 0 || dim == 0 || buf.len() < 2 + n + n * dim {
        return &[];
    }
    let cursor = buf[1] as usize;
    let times = &buf[2..2 + n];
    let values = &buf[2 + n..2 + n + n * dim];

    let oldest_phys = history_physical_index(cursor, n, 0);
    let newest_phys = history_physical_index(cursor, n, n - 1);
    if t <= times[oldest_phys] + MJ_MINVAL {
        return &values[oldest_phys * dim..(oldest_phys + 1) * dim];
    }
    if t >= times[newest_phys] - MJ_MINVAL {
        return &values[newest_phys * dim..(newest_phys + 1) * dim];
    }

    let i = history_find_index(times, n, cursor, t);
    let hi_slot = history_physical_index(cursor, n, i);
    if (t - times[hi_slot]).abs() < MJ_MINVAL {
        return &values[hi_slot * dim..(hi_slot + 1) * dim];
    }

    let lo_slot = history_physical_index(cursor, n, i - 1);
    if interp == 0 {
        return &values[lo_slot * dim..(lo_slot + 1) * dim];
    }

    let dt = times[hi_slot] - times[lo_slot];
    let alpha = (t - times[lo_slot]) / dt;

    if interp == 1 {
        for d in 0..dim {
            let v_lo = values[lo_slot * dim + d];
            let v_hi = values[hi_slot * dim + d];
            res[d] = v_lo + alpha * (v_hi - v_lo);
        }
    } else {
        let alpha2 = alpha * alpha;
        let alpha3 = alpha2 * alpha;
        let h00 = 2.0 * alpha3 - 3.0 * alpha2 + 1.0;
        let h10 = alpha3 - 2.0 * alpha2 + alpha;
        let h01 = -2.0 * alpha3 + 3.0 * alpha2;
        let h11 = alpha3 - alpha2;

        for d in 0..dim {
            let m_lo = if i > 1 {
                let prev_slot = history_physical_index(cursor, n, i - 2);
                let dt_lo = times[hi_slot] - times[prev_slot];
                (values[hi_slot * dim + d] - values[prev_slot * dim + d]) / dt_lo
            } else {
                0.0
            };

            let m_hi = if i < n - 1 {
                let next_slot = history_physical_index(cursor, n, i + 1);
                let dt_hi = times[next_slot] - times[lo_slot];
                (values[next_slot * dim + d] - values[lo_slot * dim + d]) / dt_hi
            } else {
                0.0
            };

            res[d] = h00 * values[lo_slot * dim + d]
                + h10 * dt * m_lo
                + h01 * values[hi_slot * dim + d]
                + h11 * dt * m_hi;
        }
    }

    &res[..dim]
}

/// Read delayed control value for actuator `id` at `time` (`mj_readCtrl`).
///
/// # Errors
/// Returns [`SupportError::ActuatorOutOfBounds`] if `id >= model.nactuator`.
pub fn read_ctrl<'a>(
    model: &MjModel,
    data: &'a MjData,
    id: usize,
    time: Real,
    result: &'a mut [Real],
    interp: i32,
) -> Result<&'a [Real], SupportError> {
    let nactuator = mjsize_usize(model.nactuator);
    if id >= nactuator {
        return Err(SupportError::ActuatorOutOfBounds { id, nactuator });
    }

    let dim = idx(model.actuator_ctrlnum[id]);
    if dim == 0 {
        return Ok(&[]);
    }
    let nsample = model.actuator_history[2 * id];
    if nsample <= 0 {
        let adr = idx(model.actuator_ctrladr[id]);
        return Ok(&data.ctrl[adr..adr + dim]);
    }

    let resolved_interp = if interp < 0 {
        model.actuator_history[2 * id + 1]
    } else {
        interp
    };
    let delay = model.actuator_delay[id];
    let hist_adr = idx(model.actuator_historyadr[id]);
    let n = idx(nsample);
    let len = 2 + n + n * dim;
    Ok(history_read(
        &data.history[hist_adr..hist_adr + len],
        n,
        dim,
        result,
        time - delay,
        resolved_interp,
    ))
}

/// Read delayed sensor value for sensor `id` at `time` (`mj_readSensor`).
///
/// # Errors
/// Returns [`SupportError::SensorOutOfBounds`] if `id >= model.nsensor`.
pub fn read_sensor<'a>(
    model: &MjModel,
    data: &'a MjData,
    id: usize,
    time: Real,
    result: &'a mut [Real],
    interp: i32,
) -> Result<&'a [Real], SupportError> {
    let nsensor = mjsize_usize(model.nsensor);
    if id >= nsensor {
        return Err(SupportError::SensorOutOfBounds { id, nsensor });
    }

    let dim = idx(model.sensor_dim[id]);
    if dim == 0 {
        return Ok(&[]);
    }
    let nsample = model.sensor_history[2 * id];
    if nsample <= 0 {
        let adr = idx(model.sensor_adr[id]);
        return Ok(&data.sensordata[adr..adr + dim]);
    }

    let resolved_interp = if interp < 0 {
        model.sensor_history[2 * id + 1]
    } else {
        interp
    };
    let delay = model.sensor_delay[id];
    let hist_adr = idx(model.sensor_historyadr[id]);
    let n = idx(nsample);
    let len = 2 + n + n * dim;
    Ok(history_read(
        &data.history[hist_adr..hist_adr + len],
        n,
        dim,
        result,
        time - delay,
        resolved_interp,
    ))
}

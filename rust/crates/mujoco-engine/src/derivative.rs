// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Analytical derivatives of spatial algebra, quaternion kinematics, smooth forces (`mjd_smooth_vel`),
//! recursive Newton-Euler Coriolis/centrifugal bias (`mjd_rne_vel_dense`, `mjd_freeBias_vel`,
//! `mjd_freeMhat`, `mjd_freeGyroJoints`), actuators (`mjd_actuator_vel`, `mjd_actuatorLenDeriv`,
//! `mjd_actuatorVelDeriv`), ellipsoid and inertia-box fluid models (`mjd_ellipsoidFluid`,
//! `mjd_inertiaBoxFluid`), passive dampers (`mjd_passive_vel`), deformable flex matrix-free
//! operators and `CSR` implicit stiffness assemblers (`mjd_flexInterp_mul`, `mjd_flexBend_mul`,
//! `mjd_flexStretch_mul`, `mjd_flexStiff_assembleGen`), and the passive flex contact law
//! (`src/engine/engine_derivative.h` and `src/engine/engine_derivative.c` port).

#![forbid(unsafe_code)]
#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use core::cmp::Ordering;

use mujoco_types::{
    BiasType, DisableFlags, DynType, EnableFlags, GainType, GeomType, Integrator, JointType,
    MJ_MINVAL, MJ_NBIAS, MJ_NDYN, MJ_NFLUID, MJ_NGAIN, MJ_NPOLY, MJ_PI, MjContact, MjData, MjModel,
    MjSize, ObjType, Real, SleepState, TrnType, ctrl_input, f64_to_real, usize_to_real,
};

use crate::core_util::{
    MJ_MAX_FLEX_INTERP_W, MJ_ROD_HINGE_SIZE, MJ_SHELL_BEND_SIZE, actuator_damping, body_chain,
    cdof_slide_is_eye, contact_body_weight, dcmotor_resistance, dcmotor_slots,
    eff_flex_contact_possible, eff_flex_damping, eff_flex_possible, flex_cage_edge_num,
    flex_cage_elem_num, flex_dphi, flex_gather_state, flex_gather_with_scratch, flex_has_stiffness,
    flex_node_gather, flex_node_scatter, flex_phi, flex_scatter_with_scratch, flex_simple,
    geom_semi_axes, is_free_body, is_sparse, is_zero, jac_body_com, jac_geom, jac_sparse,
    model_disabled, model_enabled, object_velocity, read_fluid_geom_interaction, rod_has_twist,
    tendon_cable, x_poly_force,
};
use crate::flex_util::{
    FlexCageTopoScratch, RodChainWork, dihedral_angle_grad, flex_cage_edge_len0, flex_cage_hessian,
    flex_cage_hessian_mul, flex_cage_topo_model_into, flex_hessian, flex_hessian_mul,
    rod_chain_with_scratch, rod_hinge, rod_hinge_vert, rod_hinge_weights, rod_pair, rod_pair_prm,
    rod_pair_weights, rod_single_kb0, shell_bend_patch,
};
use crate::forward::next_activation;
use crate::math::{
    add_to, add_to_scl, add_to3, copy9, dot3, mju_clip, mju_max, mju_min, mul_mat_mat,
    mul_mat_mat3, mul_mat_t_mat, mul_mat_t_mat3, mul_mat_vec, mul_mat_vec3, norm3, normalize3, scl,
    scl_in_place, sub_from, sub_from3, sub3, symmetrize, transpose,
};
use crate::scratch::{SLOT_DERIV, reuse_cap, reuse_fill, reuse_slice, reuse_zero, with_slot};
use crate::sleep::actuator_sleep_state;
use crate::sparse::add_to_scl_sparse_inc;
use crate::spatial::{
    cross, eig3, mat_2_rot, mul_inert_vec, neg_quat, quat_2_mat, sub_quat, transform_spatial,
};
use crate::support::{actuator_disabled, read_ctrl};

/// Squared angular frequency (`rad/s`)^2 scaling the passive flex contact barrier stiffness
/// (`mjFLEXCONTACT_OMEGA2`, `~1100 Hz`).
pub const MJ_FLEXCONTACT_OMEGA2: Real = f64_to_real(5e7);

/// Tangential slip regularization velocity (`m/s`) of the lagged passive flex contact friction law
/// (`mjFLEXCONTACT_VSLIP`).
pub const MJ_FLEXCONTACT_VSLIP: Real = f64_to_real(1e-3);

/// Maximum number of nodes per 3D volumetric interpolated cell (`(4 + 1)^3 = 125` for quartic
/// order, `FLEX_MAX_NPE`).
const FLEX_MAX_NPE: usize = 125;

/// `DC` motor electrical force saturation bitflag (`DCMOTOR_SAT_FORCE`).
const DCMOTOR_SAT_FORCE: u8 = 1;
/// `DC` motor controller terminal voltage `Vmax` saturation bitflag (`DCMOTOR_SAT_VOLT`).
const DCMOTOR_SAT_VOLT: u8 = 2;
/// `DC` motor current slew `dimax` saturation bitflag (`DCMOTOR_SAT_DIMAX`).
const DCMOTOR_SAT_DIMAX: u8 = 4;

#[derive(Default)]
struct RneScratch {
    dcvel: Vec<Real>,
    dcdofdot: Vec<Real>,
    dcacc: Vec<Real>,
    dcfrcbody: Vec<Real>,
    tmp_frc: Vec<Real>,
    row: Vec<Real>,
}

#[derive(Default)]
struct GyroScratch {
    cand: Vec<bool>,
    rem_adr: Vec<usize>,
    rem_tree: Vec<usize>,
}

#[derive(Default)]
struct InterpScratch {
    xpos: Vec<Real>,
    xpos_c: Vec<Real>,
    k_rot_cell: Vec<Real>,
    fast_tmp: Vec<Real>,
    j_rownnz: Vec<i32>,
    j_rowadr: Vec<i32>,
    j_val: Vec<Real>,
    j_colind: Vec<i32>,
    chain_colind: Vec<i32>,
    blk_jac: Vec<Real>,
    jv_buf: Vec<Real>,
    bjv_buf: Vec<Real>,
}

#[derive(Default)]
struct FlexMulScratch {
    cage_topo: FlexCageTopoScratch,
    xpos: Vec<Real>,
    rest: Vec<Real>,
    diag: Vec<Real>,
    offdiag: Vec<Real>,
    wvec: Vec<Real>,
    wres: Vec<Real>,
    gdotv: Vec<Real>,
    tau: Vec<Real>,
    node_buf: Vec<Real>,
    rod_w: Vec<Real>,
    rod_work: RodChainWork,
}

#[derive(Default)]
struct StiffPatternScratch {
    active: Vec<bool>,
    interp_proc: Vec<bool>,
    bodyslot: Vec<i32>,
    vslot: Vec<i32>,
    nslot: Vec<i32>,
    vdof: Vec<usize>,
    slotbody: Vec<usize>,
    ncand: Vec<usize>,
    mark: Vec<i32>,
    cadr: Vec<usize>,
    cand: Vec<i32>,
    nadr: Vec<usize>,
    neigh: Vec<i32>,
    local_rowadr: Vec<i32>,
    slot_eye: Vec<bool>,
    badr: Vec<usize>,
    bchain: Vec<i32>,
    rbadr: Vec<usize>,
    rbcur: Vec<usize>,
    rbody: Vec<usize>,
    cmark: Vec<i32>,
}

#[derive(Default)]
struct StiffValScratch {
    cage_topo: FlexCageTopoScratch,
    xpos: Vec<Real>,
    rest: Vec<Real>,
    cage_dh: Vec<Real>,
    cage_oh: Vec<Real>,
    grads: Vec<[[Real; 3]; 4]>,
    valid: Vec<bool>,
    rod_w: Vec<Real>,
    rod_work: RodChainWork,
    tmp_bj: Vec<Real>,
    cpos: Vec<i32>,
    vjadr: Vec<i32>,
    vjac: Vec<Real>,
    njadr: Vec<i32>,
    njac: Vec<Real>,
    colpos: Vec<usize>,
    tmp_all: Vec<Real>,
}

#[derive(Default)]
struct FluidScratch {
    j_mat: Vec<Real>,
    tmp: Vec<Real>,
    colind: Vec<i32>,
    row: Vec<Real>,
}

#[derive(Default)]
struct DerivScratch {
    rne: RneScratch,
    gyro: GyroScratch,
    interp: InterpScratch,
    flex_mul: FlexMulScratch,
    stiff_pat: StiffPatternScratch,
    stiff_val: StiffValScratch,
    fluid: FluidScratch,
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
#[allow(clippy::cast_possible_truncation)]
fn real_to_i32(x: Real) -> i32 {
    x as i32
}

#[inline]
const fn slice3(buf: &[Real], base: usize) -> [Real; 3] {
    [buf[base], buf[base + 1], buf[base + 2]]
}

#[inline]
const fn slice3_i32(buf: &[i32], base: usize) -> [i32; 3] {
    [buf[base], buf[base + 1], buf[base + 2]]
}

#[inline]
const fn slice6(buf: &[Real], base: usize) -> [Real; 6] {
    [
        buf[base],
        buf[base + 1],
        buf[base + 2],
        buf[base + 3],
        buf[base + 4],
        buf[base + 5],
    ]
}

#[inline]
const fn slice9(buf: &[Real], base: usize) -> [Real; 9] {
    [
        buf[base],
        buf[base + 1],
        buf[base + 2],
        buf[base + 3],
        buf[base + 4],
        buf[base + 5],
        buf[base + 6],
        buf[base + 7],
        buf[base + 8],
    ]
}

#[inline]
const fn slice10(buf: &[Real], base: usize) -> [Real; 10] {
    [
        buf[base],
        buf[base + 1],
        buf[base + 2],
        buf[base + 3],
        buf[base + 4],
        buf[base + 5],
        buf[base + 6],
        buf[base + 7],
        buf[base + 8],
        buf[base + 9],
    ]
}

// ------------------------- Derivatives of spatial algebra -------------------------

/// Partial derivatives of 3D cross product `a x b` with respect to `a` and `b` (`mjd_cross`).
#[inline]
fn cross_deriv(
    a: &[Real; 3],
    b: &[Real; 3],
    da: Option<&mut [Real; 9]>,
    db: Option<&mut [Real; 9]>,
) {
    if let Some(da_out) = da {
        *da_out = [0.0, b[2], -b[1], -b[2], 0.0, b[0], b[1], -b[0], 0.0];
    }
    if let Some(db_out) = db {
        *db_out = [0.0, -a[2], a[1], a[2], 0.0, -a[0], -a[1], a[0], 0.0];
    }
}

/// Derivative of `cross_motion(vel, v)` with respect to `vel` (`mjd_crossMotion_vel`).
#[inline]
fn cross_motion_vel(v: &[Real; 6]) -> [Real; 36] {
    let mut d = [0.0 as Real; 36];

    // res[0] = -vel[2]*v[1] + vel[1]*v[2]
    d[2] = -v[1];
    d[1] = v[2];

    // res[1] = vel[2]*v[0] - vel[0]*v[2]
    d[6 + 2] = v[0];
    d[6] = -v[2];

    // res[2] = -vel[1]*v[0] + vel[0]*v[1]
    d[12 + 1] = -v[0];
    d[12] = v[1];

    // res[3] = -vel[2]*v[4] + vel[1]*v[5] - vel[5]*v[1] + vel[4]*v[2]
    d[18 + 2] = -v[4];
    d[18 + 1] = v[5];
    d[18 + 5] = -v[1];
    d[18 + 4] = v[2];

    // res[4] = vel[2]*v[3] - vel[0]*v[5] + vel[5]*v[0] - vel[3]*v[2]
    d[24 + 2] = v[3];
    d[24] = -v[5];
    d[24 + 5] = v[0];
    d[24 + 3] = -v[2];

    // res[5] = -vel[1]*v[3] + vel[0]*v[4] - vel[4]*v[0] + vel[3]*v[1]
    d[30 + 1] = -v[3];
    d[30] = v[4];
    d[30 + 4] = -v[0];
    d[30 + 3] = v[1];

    d
}

/// Derivative of `cross_force(vel, f)` with respect to `vel` (`mjd_crossForce_vel`).
#[inline]
fn cross_force_vel(f: &[Real; 6]) -> [Real; 36] {
    let mut d = [0.0 as Real; 36];

    // res[0] = -vel[2]*f[1] + vel[1]*f[2] - vel[5]*f[4] + vel[4]*f[5]
    d[2] = -f[1];
    d[1] = f[2];
    d[5] = -f[4];
    d[4] = f[5];

    // res[1] = vel[2]*f[0] - vel[0]*f[2] + vel[5]*f[3] - vel[3]*f[5]
    d[6 + 2] = f[0];
    d[6] = -f[2];
    d[6 + 5] = f[3];
    d[6 + 3] = -f[5];

    // res[2] = -vel[1]*f[0] + vel[0]*f[1] - vel[4]*f[3] + vel[3]*f[4]
    d[12 + 1] = -f[0];
    d[12] = f[1];
    d[12 + 4] = -f[3];
    d[12 + 3] = f[4];

    // res[3] = -vel[2]*f[4] + vel[1]*f[5]
    d[18 + 2] = -f[4];
    d[18 + 1] = f[5];

    // res[4] = vel[2]*f[3] - vel[0]*f[5]
    d[24 + 2] = f[3];
    d[24] = -f[5];

    // res[5] = -vel[1]*f[3] + vel[0]*f[4]
    d[30 + 1] = -f[3];
    d[30] = f[4];

    d
}

/// Derivative of `cross_force(vel, f)` with respect to `f` (`mjd_crossForce_frc`).
#[inline]
fn cross_force_frc(vel: &[Real; 6]) -> [Real; 36] {
    let mut d = [0.0 as Real; 36];

    // res[0] = -vel[2]*f[1] + vel[1]*f[2] - vel[5]*f[4] + vel[4]*f[5]
    d[1] = -vel[2];
    d[2] = vel[1];
    d[4] = -vel[5];
    d[5] = vel[4];

    // res[1] = vel[2]*f[0] - vel[0]*f[2] + vel[5]*f[3] - vel[3]*f[5]
    d[6] = vel[2];
    d[6 + 2] = -vel[0];
    d[6 + 3] = vel[5];
    d[6 + 5] = -vel[3];

    // res[2] = -vel[1]*f[0] + vel[0]*f[1] - vel[4]*f[3] + vel[3]*f[4]
    d[12] = -vel[1];
    d[12 + 1] = vel[0];
    d[12 + 3] = -vel[4];
    d[12 + 4] = vel[3];

    // res[3] = -vel[2]*f[4] + vel[1]*f[5]
    d[18 + 4] = -vel[2];
    d[18 + 5] = vel[1];

    // res[4] = vel[2]*f[3] - vel[0]*f[5]
    d[24 + 3] = vel[2];
    d[24 + 5] = -vel[0];

    // res[5] = -vel[1]*f[3] + vel[0]*f[4]
    d[30 + 3] = -vel[1];
    d[30 + 4] = vel[0];

    d
}

/// Derivative of `mul_inert_vec(i, v)` with respect to `v` (`mjd_mulInertVec_vel`).
#[inline]
fn mul_inert_vec_vel(i: &[Real; 10]) -> [Real; 36] {
    let mut d = [0.0 as Real; 36];

    // res[0] = i[0]*v[0] + i[3]*v[1] + i[4]*v[2] - i[8]*v[4] + i[7]*v[5]
    d[0] = i[0];
    d[1] = i[3];
    d[2] = i[4];
    d[4] = -i[8];
    d[5] = i[7];

    // res[1] = i[3]*v[0] + i[1]*v[1] + i[5]*v[2] + i[8]*v[3] - i[6]*v[5]
    d[6] = i[3];
    d[6 + 1] = i[1];
    d[6 + 2] = i[5];
    d[6 + 3] = i[8];
    d[6 + 5] = -i[6];

    // res[2] = i[4]*v[0] + i[5]*v[1] + i[2]*v[2] - i[7]*v[3] + i[6]*v[4]
    d[12] = i[4];
    d[12 + 1] = i[5];
    d[12 + 2] = i[2];
    d[12 + 3] = -i[7];
    d[12 + 4] = i[6];

    // res[3] = i[8]*v[1] - i[7]*v[2] + i[9]*v[3]
    d[18 + 1] = i[8];
    d[18 + 2] = -i[7];
    d[18 + 3] = i[9];

    // res[4] = i[6]*v[2] - i[8]*v[0] + i[9]*v[4]
    d[24 + 2] = i[6];
    d[24] = -i[8];
    d[24 + 4] = i[9];

    // res[5] = i[7]*v[0] - i[6]*v[1] + i[9]*v[5]
    d[30] = i[7];
    d[30 + 1] = -i[6];
    d[30 + 5] = i[9];

    d
}

/// Compute `3x3` right-tangent Jacobians `da` and `db` of `sub_quat(qa, qb)` with respect to `qa`
/// and `qb` (`mjd_subQuat`).
pub fn sub_quat_deriv(
    qa: &[Real; 4],
    qb: &[Real; 4],
    da: Option<&mut [Real; 9]>,
    db: Option<&mut [Real; 9]>,
) {
    if da.is_none() && db.is_none() {
        return;
    }

    let mut axis = sub_quat(qa, qb);
    let half_angle = normalize3(&mut axis) / 2.0;

    let mut da_tmp: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let k: [Real; 9] = [
        0.0, -axis[2], axis[1], axis[2], 0.0, -axis[0], -axis[1], axis[0], 0.0,
    ];
    add_to_scl(&mut da_tmp, &k, half_angle);

    let kk = mul_mat_mat3(&k, &k);
    let coef = 1.0
        - if half_angle < f64_to_real(6e-8) {
            1.0
        } else {
            half_angle / half_angle.tan()
        };
    add_to_scl(&mut da_tmp, &kk, coef);

    if let Some(da_out) = da {
        copy9(da_out, &da_tmp);
    }
    if let Some(db_out) = db {
        transpose(db_out, &da_tmp, 3, 3);
        scl_in_place(db_out, -1.0);
    }
}

/// Compute right-tangent derivatives `dquat` (`3x3`), `dvel` (`3x3`), and `dscale` (`3x1`) of
/// `quat_integrate(quat, vel, scale)` (`mjd_quatIntegrate`).
///
/// Note that `dvel` is the derivative with respect to the scaled step `scale * vel`; multiply
/// `dvel` by `scale` to obtain the derivative with respect to unscaled `vel`.
pub fn quat_integrate_deriv(
    vel: &[Real; 3],
    scale: Real,
    dquat: &mut [Real; 9],
    dvel: &mut [Real; 9],
    dscale: &mut [Real; 3],
) {
    let s = [scale * vel[0], scale * vel[1], scale * vel[2]];
    let eye: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let cross_mat: [Real; 9] = [0.0, s[2], -s[1], -s[2], 0.0, s[0], s[1], -s[0], 0.0];
    let outer: [Real; 9] = [
        s[0] * s[0],
        s[0] * s[1],
        s[0] * s[2],
        s[1] * s[0],
        s[1] * s[1],
        s[1] * s[2],
        s[2] * s[0],
        s[2] * s[1],
        s[2] * s[2],
    ];

    let xx = dot3(&s, &s);
    let x = xx.sqrt();
    let a = x.cos();

    let (b, c, d) = if x.abs() > (1.0 / 32.0) {
        let b_val = x.sin() / x;
        let c_val = (1.0 - a) / xx;
        let d_val = (1.0 - b_val) / xx;
        (b_val, c_val, d_val)
    } else {
        let b_val = 1.0 + (xx / 6.0) * ((xx / 20.0) * (1.0 - xx / 42.0) - 1.0);
        let c_val = (1.0 + (xx / 12.0) * ((xx / 30.0) * (1.0 - xx / 56.0) - 1.0)) / 2.0;
        let d_val = (1.0 + (xx / 20.0) * ((xx / 42.0) * (1.0 - xx / 72.0) - 1.0)) / 6.0;
        (b_val, c_val, d_val)
    };

    let mut dvel_tmp = [0.0 as Real; 9];
    for i in 0..9 {
        dquat[i] = (a * eye[i] + b * cross_mat[i]) + c * outer[i];
        dvel_tmp[i] = (b * eye[i] + c * cross_mat[i]) + d * outer[i];
    }
    copy9(dvel, &dvel_tmp);
    *dscale = mul_mat_vec3(&dvel_tmp, vel);
}

// ------------------------- Dense RNE velocity derivatives -------------------------

/// Dense velocity Jacobians of `cvel` (`nbody * 6 * nv`) and `cdof_dot` (`nv * 6 * nv`) with
/// respect to `qvel` (`mjd_comVel_vel_dense`).
fn com_vel_vel_dense(model: &MjModel, data: &MjData, dcvel: &mut [Real], dcdofdot: &mut [Real]) {
    let nv = mjsize_usize(model.nv);
    let nbody = mjsize_usize(model.nbody);
    let stride = 6 * nv;

    dcvel[..nbody * stride].fill(0.0);

    for i in 1..nbody {
        let parent = idx(model.body_parentid[i]);
        dcvel.copy_within(parent * stride..(parent + 1) * stride, i * stride);

        let dof_num = idx(model.body_dofnum[i]);
        if dof_num == 0 {
            continue;
        }
        let dof_start = idx(model.body_dofadr[i]);
        let dof_end = dof_start + dof_num;
        let mut j = dof_start;
        while j < dof_end {
            match JointType::try_from(model.jnt_type[idx(model.dof_jntid[j])]) {
                Ok(JointType::Free) => {
                    dcdofdot[j * stride..(j + 3) * stride].fill(0.0);
                    for k in 0..6 {
                        dcvel[i * stride + k * nv + j] += data.cdof[j * 6 + k];
                        dcvel[i * stride + k * nv + j + 1] += data.cdof[(j + 1) * 6 + k];
                        dcvel[i * stride + k * nv + j + 2] += data.cdof[(j + 2) * 6 + k];
                    }
                    j += 3;
                    for k in 0..3 {
                        let mat = cross_motion_vel(&slice6(&data.cdof, 6 * (j + k)));
                        mul_mat_mat(
                            &mut dcdofdot[(j + k) * stride..(j + k + 1) * stride],
                            &mat,
                            &dcvel[i * stride..(i + 1) * stride],
                            6,
                            6,
                            nv,
                        );
                    }
                    for k in 0..6 {
                        dcvel[i * stride + k * nv + j] += data.cdof[j * 6 + k];
                        dcvel[i * stride + k * nv + j + 1] += data.cdof[(j + 1) * 6 + k];
                        dcvel[i * stride + k * nv + j + 2] += data.cdof[(j + 2) * 6 + k];
                    }
                    j += 3;
                }
                Ok(JointType::Ball) => {
                    for k in 0..3 {
                        let mat = cross_motion_vel(&slice6(&data.cdof, 6 * (j + k)));
                        mul_mat_mat(
                            &mut dcdofdot[(j + k) * stride..(j + k + 1) * stride],
                            &mat,
                            &dcvel[i * stride..(i + 1) * stride],
                            6,
                            6,
                            nv,
                        );
                    }
                    for k in 0..6 {
                        dcvel[i * stride + k * nv + j] += data.cdof[j * 6 + k];
                        dcvel[i * stride + k * nv + j + 1] += data.cdof[(j + 1) * 6 + k];
                        dcvel[i * stride + k * nv + j + 2] += data.cdof[(j + 2) * 6 + k];
                    }
                    j += 3;
                }
                _ => {
                    let mat = cross_motion_vel(&slice6(&data.cdof, 6 * j));
                    mul_mat_mat(
                        &mut dcdofdot[j * stride..(j + 1) * stride],
                        &mat,
                        &dcvel[i * stride..(i + 1) * stride],
                        6,
                        6,
                        nv,
                    );
                    for k in 0..6 {
                        dcvel[i * stride + k * nv + j] += data.cdof[j * 6 + k];
                    }
                    j += 1;
                }
            }
        }
    }
}

/// Subtract dense `d(qfrc_bias) / d(qvel)` from `data.qDeriv` (`mjd_rne_vel_dense`).
fn rne_vel_dense_with_scratch(model: &MjModel, data: &mut MjData, sc: &mut RneScratch) {
    let nv = mjsize_usize(model.nv);
    let nbody = mjsize_usize(model.nbody);
    let stride = 6 * nv;

    reuse_zero(&mut sc.dcvel, nbody * stride);
    reuse_zero(&mut sc.dcdofdot, nv * stride);
    reuse_zero(&mut sc.dcacc, nbody * stride);
    reuse_zero(&mut sc.dcfrcbody, nbody * stride);
    reuse_zero(&mut sc.tmp_frc, stride);
    reuse_zero(&mut sc.row, nv);

    com_vel_vel_dense(model, data, &mut sc.dcvel, &mut sc.dcdofdot);

    for i in 1..nbody {
        let parent = idx(model.body_parentid[i]);
        sc.dcacc
            .copy_within(parent * stride..(parent + 1) * stride, i * stride);

        let dof_num = idx(model.body_dofnum[i]);
        if dof_num > 0 {
            let dof_start = idx(model.body_dofadr[i]);
            for j in dof_start..dof_start + dof_num {
                for k in 0..6 {
                    sc.dcacc[i * stride + k * nv + j] += data.cdof_dot[j * 6 + k];
                }
                add_to_scl(
                    &mut sc.dcacc[i * stride..(i + 1) * stride],
                    &sc.dcdofdot[j * stride..(j + 1) * stride],
                    data.qvel[j],
                );
            }
        }

        let cinert_i = slice10(&data.cinert, 10 * i);
        let cvel_i = slice6(&data.cvel, 6 * i);
        let dmul = mul_inert_vec_vel(&cinert_i);
        mul_mat_mat(
            &mut sc.dcfrcbody[i * stride..(i + 1) * stride],
            &dmul,
            &sc.dcacc[i * stride..(i + 1) * stride],
            6,
            6,
            nv,
        );

        let tmp = mul_inert_vec(&cinert_i, &cvel_i);
        let mut mat = cross_force_vel(&tmp);
        let mat1 = cross_force_frc(&cvel_i);
        let mut mat2 = [0.0 as Real; 36];
        mul_mat_mat(&mut mat2, &mat1, &dmul, 6, 6, 6);
        add_to(&mut mat, &mat2);

        mul_mat_mat(
            &mut sc.tmp_frc,
            &mat,
            &sc.dcvel[i * stride..(i + 1) * stride],
            6,
            6,
            nv,
        );
        add_to(&mut sc.dcfrcbody[i * stride..(i + 1) * stride], &sc.tmp_frc);
    }

    sc.dcfrcbody[..stride].fill(0.0);

    for i in (1..nbody).rev() {
        let parent = idx(model.body_parentid[i]);
        if parent != 0 {
            for k in 0..stride {
                sc.dcfrcbody[parent * stride + k] += sc.dcfrcbody[i * stride + k];
            }
        }
    }

    for i in 0..nv {
        let body_i = idx(model.dof_bodyid[i]);
        let start = idx(model.D_rowadr[i]);
        let end = start + idx(model.D_rownnz[i]);
        for k in 0..6 {
            let base = (body_i * 6 + k) * nv;
            scl(
                &mut sc.row,
                &sc.dcfrcbody[base..base + nv],
                data.cdof[i * 6 + k],
            );
            for adr in start..end {
                data.qDeriv[adr] -= sc.row[idx(model.D_colind[adr])];
            }
        }
    }
}

/// Subtract dense `d(qfrc_bias) / d(qvel)` from `data.qDeriv` (`mjd_rne_vel_dense`).
pub fn rne_vel_dense(model: &MjModel, data: &mut MjData) {
    if mjsize_usize(model.nv) == 0 {
        return;
    }
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        rne_vel_dense_with_scratch(model, data, &mut sc.rne);
    });
}

// ------------------------- Sparse RNE velocity derivatives -------------------------

/// Copy shared ancestor `B`-row blocks from `body_parentid[n]` into body `n` (`copyFromParent`).
fn copy_from_parent(model: &MjModel, mat: &mut [Real], n: usize) {
    if n == 0 {
        return;
    }
    let parent = idx(model.body_parentid[n]);
    if model.body_weldid[parent] == 0 {
        return;
    }

    let mut ndof = 0_usize;
    let mut np = idx(model.body_weldid[parent]);
    while np > 0 {
        ndof += idx(model.body_dofnum[np]);
        np = idx(model.body_weldid[idx(model.body_parentid[np])]);
    }

    if ndof > 0 {
        let src = 6 * idx(model.B_rowadr[parent]);
        let dst = 6 * idx(model.B_rowadr[n]);
        mat.copy_within(src..src + 6 * ndof, dst);
    }
}

/// Accumulate sparse `B`-row blocks of body `n` into `body_parentid[n]` (`addToParent`).
fn add_to_parent(model: &MjModel, mat: &mut [Real], n: usize) {
    if n == 0 {
        return;
    }
    let np = idx(model.body_parentid[n]);
    if model.body_weldid[np] == 0 {
        return;
    }

    let nnz_n = idx(model.B_rownnz[n]);
    let nnz_np = idx(model.B_rownnz[np]);
    let adr_n = idx(model.B_rowadr[n]);
    let adr_np = idx(model.B_rowadr[np]);
    let mut i = 0_usize;
    let mut ip = 0_usize;
    while i < nnz_n && ip < nnz_np {
        match model.B_colind[adr_n + i].cmp(&model.B_colind[adr_np + ip]) {
            Ordering::Equal => {
                let dst = 6 * (adr_np + ip);
                let src = 6 * (adr_n + i);
                for k in 0..6 {
                    mat[dst + k] += mat[src + k];
                }
                i += 1;
                ip += 1;
            }
            Ordering::Greater => {
                ip += 1;
            }
            Ordering::Less => {
                debug_assert!(false, "child B-row nonzeros must be a subset of parent");
                i += 1;
            }
        }
    }
}

/// Sparse kinematic-tree velocity Jacobians of `cvel` and `cdof_dot` (`mjd_comVel_vel`).
fn com_vel_vel(model: &MjModel, data: &MjData, dcvel: &mut [Real], dcdofdot: &mut [Real]) {
    let nv = mjsize_usize(model.nv);
    let n_m = mjsize_usize(model.nM);
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nbody_awake) < model.nbody;
    let nbody = if sleep_filter {
        idx(data.nbody_awake)
    } else {
        mjsize_usize(model.nbody)
    };

    let mut mat_t = [0.0 as Real; 36];

    for b in 1..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };

        copy_from_parent(model, dcvel, i);

        let dof_num = idx(model.body_dofnum[i]);
        if dof_num == 0 {
            continue;
        }
        let badr_i = idx(model.B_rowadr[i]);
        let dof_start = idx(model.body_dofadr[i]);
        let dof_last = dof_start + dof_num;
        let mut j = dof_start;
        while j < dof_last {
            let next_madr = if j + 1 < nv {
                idx(model.dof_Madr[j + 1])
            } else {
                n_m
            };
            let mut jadr = next_madr - (idx(model.dof_Madr[j]) + 1);

            match JointType::try_from(model.jnt_type[idx(model.dof_jntid[j])]) {
                Ok(JointType::Free) => {
                    for dj in 0..3 {
                        let dst = 6 * (badr_i + jadr + dj);
                        add_to(
                            &mut dcvel[dst..dst + 6],
                            &data.cdof[6 * (j + dj)..6 * (j + dj + 1)],
                        );
                    }
                    j += 3;
                    jadr += 3;

                    for dj in 0..3 {
                        let mat = cross_motion_vel(&slice6(&data.cdof, 6 * (j + dj)));
                        transpose(&mut mat_t, &mat, 6, 6);
                        let rows = jadr + dj;
                        let dadr = idx(model.D_rowadr[j + dj]);
                        mul_mat_mat(
                            &mut dcdofdot[6 * dadr..6 * (dadr + rows)],
                            &dcvel[6 * badr_i..6 * (badr_i + rows)],
                            &mat_t,
                            rows,
                            6,
                            6,
                        );
                    }
                    for dj in 0..3 {
                        let dst = 6 * (badr_i + jadr + dj);
                        add_to(
                            &mut dcvel[dst..dst + 6],
                            &data.cdof[6 * (j + dj)..6 * (j + dj + 1)],
                        );
                    }
                    j += 3;
                }
                Ok(JointType::Ball) => {
                    for dj in 0..3 {
                        let mat = cross_motion_vel(&slice6(&data.cdof, 6 * (j + dj)));
                        transpose(&mut mat_t, &mat, 6, 6);
                        let rows = jadr + dj;
                        let dadr = idx(model.D_rowadr[j + dj]);
                        mul_mat_mat(
                            &mut dcdofdot[6 * dadr..6 * (dadr + rows)],
                            &dcvel[6 * badr_i..6 * (badr_i + rows)],
                            &mat_t,
                            rows,
                            6,
                            6,
                        );
                    }
                    for dj in 0..3 {
                        let dst = 6 * (badr_i + jadr + dj);
                        add_to(
                            &mut dcvel[dst..dst + 6],
                            &data.cdof[6 * (j + dj)..6 * (j + dj + 1)],
                        );
                    }
                    j += 3;
                }
                Ok(JointType::Hinge | JointType::Slide) | Err(_) => {
                    let mat = cross_motion_vel(&slice6(&data.cdof, 6 * j));
                    transpose(&mut mat_t, &mat, 6, 6);
                    let dadr = idx(model.D_rowadr[j]);
                    mul_mat_mat(
                        &mut dcdofdot[6 * dadr..6 * (dadr + jadr)],
                        &dcvel[6 * badr_i..6 * (badr_i + jadr)],
                        &mat_t,
                        jadr,
                        6,
                        6,
                    );
                    let dst = 6 * (badr_i + jadr);
                    add_to(&mut dcvel[dst..dst + 6], &data.cdof[6 * j..6 * (j + 1)]);
                    j += 1;
                }
            }
        }
    }
}

/// Subtract sparse `d(qfrc_bias) / d(qvel)` from `data.qDeriv` (`mjd_rne_vel`).
fn rne_vel(model: &MjModel, data: &mut MjData, sc: &mut RneScratch) {
    let mnv = mjsize_usize(model.nv);
    if mnv == 0 {
        return;
    }
    let n_m = mjsize_usize(model.nM);
    let n_b = mjsize_usize(model.nB);
    let n_d = mjsize_usize(model.nD);

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.nbody_awake) < model.nbody;
    let nbody = if sleep_filter {
        idx(data.nbody_awake)
    } else {
        mjsize_usize(model.nbody)
    };
    let nparent = if sleep_filter {
        idx(data.nparent_awake)
    } else {
        mjsize_usize(model.nbody)
    };
    let nv = if sleep_filter {
        idx(data.nv_awake)
    } else {
        mnv
    };

    reuse_zero(&mut sc.dcdofdot, 6 * n_d);
    reuse_zero(&mut sc.dcvel, 6 * n_b);
    reuse_zero(&mut sc.dcacc, 6 * n_b);
    reuse_zero(&mut sc.dcfrcbody, 6 * n_b);
    reuse_zero(&mut sc.tmp_frc, 6 * mnv);
    reuse_zero(&mut sc.row, mnv);

    com_vel_vel(model, data, &mut sc.dcvel, &mut sc.dcdofdot);

    let mut mat1 = [0.0 as Real; 36];
    let mut mat2 = [0.0 as Real; 36];

    for b in 1..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };

        copy_from_parent(model, &mut sc.dcacc, i);

        let badr_i = idx(model.B_rowadr[i]);
        let bnnz_i = idx(model.B_rownnz[i]);
        let dof_num = idx(model.body_dofnum[i]);
        if dof_num > 0 {
            let dof_start = idx(model.body_dofadr[i]);
            for j in dof_start..dof_start + dof_num {
                let next_madr = if j + 1 < mnv {
                    idx(model.dof_Madr[j + 1])
                } else {
                    n_m
                };
                let jadr = next_madr - (idx(model.dof_Madr[j]) + 1);
                let dst = 6 * (badr_i + jadr);
                add_to(
                    &mut sc.dcacc[dst..dst + 6],
                    &data.cdof_dot[6 * j..6 * (j + 1)],
                );

                let dadr_j = idx(model.D_rowadr[j]);
                add_to_scl(
                    &mut sc.dcacc[6 * badr_i..6 * (badr_i + bnnz_i)],
                    &sc.dcdofdot[6 * dadr_j..6 * (dadr_j + bnnz_i)],
                    data.qvel[j],
                );
            }
        }

        let cinert_i = slice10(&data.cinert, 10 * i);
        let cvel_i = slice6(&data.cvel, 6 * i);
        let dmul = mul_inert_vec_vel(&cinert_i);
        transpose(&mut mat1, &dmul, 6, 6);
        mul_mat_mat(
            &mut sc.dcfrcbody[6 * badr_i..6 * (badr_i + bnnz_i)],
            &sc.dcacc[6 * badr_i..6 * (badr_i + bnnz_i)],
            &mat1,
            bnnz_i,
            6,
            6,
        );

        let tmp = mul_inert_vec(&cinert_i, &cvel_i);
        let mut mat = cross_force_vel(&tmp);
        mat1 = cross_force_frc(&cvel_i);
        mul_mat_mat(&mut mat2, &mat1, &dmul, 6, 6, 6);
        add_to(&mut mat, &mat2);

        transpose(&mut mat1, &mat, 6, 6);
        mul_mat_mat(
            &mut sc.tmp_frc[..6 * bnnz_i],
            &sc.dcvel[6 * badr_i..6 * (badr_i + bnnz_i)],
            &mat1,
            bnnz_i,
            6,
            6,
        );
        add_to(
            &mut sc.dcfrcbody[6 * badr_i..6 * (badr_i + bnnz_i)],
            &sc.tmp_frc[..6 * bnnz_i],
        );
    }

    let bnnz_0 = idx(model.B_rownnz[0]);
    sc.dcfrcbody[..6 * bnnz_0].fill(0.0);

    for b in (1..nparent).rev() {
        let i = if sleep_filter {
            idx(data.parent_awake_ind[b])
        } else {
            b
        };
        add_to_parent(model, &mut sc.dcfrcbody, i);
    }

    for v in 0..nv {
        let j = if sleep_filter {
            idx(data.dof_awake_ind[v])
        } else {
            v
        };
        let i = idx(model.dof_bodyid[j]);
        let badr_i = idx(model.B_rowadr[i]);
        let bnnz_i = idx(model.B_rownnz[i]);
        let dadr_j = idx(model.D_rowadr[j]);
        mul_mat_vec(
            &mut sc.row[..bnnz_i],
            &sc.dcfrcbody[6 * badr_i..6 * (badr_i + bnnz_i)],
            &data.cdof[6 * j..6 * (j + 1)],
            bnnz_i,
            6,
        );
        sub_from(&mut data.qDeriv[dadr_j..dadr_j + bnnz_i], &sc.row[..bnnz_i]);
    }
}

// ------------------------- Free rigid subtree gyroscopic blocks -------------------------

/// Evaluate the `3x3` sub-blocks `lin` and `rot` of `d(qfrc_bias) / d(qvel)` for a free rigid
/// subtree (`freeBias_vel_blocks`).
fn free_bias_vel_blocks(
    mass: Real,
    r_mat: &[Real; 9],
    iw: &[Real; 9],
    s: &[Real; 3],
    qvel_rot: &[Real; 3],
) -> ([Real; 9], [Real; 9]) {
    let w = mul_mat_vec3(r_mat, qvel_rot);
    let ws = cross(&w, s);
    let iww = mul_mat_vec3(iw, &w);

    let w_dot_s = (w[0] * s[0] + w[1] * s[1]) + w[2] * s[2];
    let k: [Real; 9] = [
        s[0] * w[0] - w_dot_s,
        s[0] * w[1] - ws[2],
        s[0] * w[2] + ws[1],
        s[1] * w[0] + ws[2],
        s[1] * w[1] - w_dot_s,
        s[1] * w[2] - ws[0],
        s[2] * w[0] - ws[1],
        s[2] * w[1] + ws[0],
        s[2] * w[2] - w_dot_s,
    ];

    let lin = mul_mat_mat3(&k, r_mat);

    let mut c_mat = [0.0 as Real; 9];
    for c in 0..3 {
        let s_x_k_row0 = s[1] * k[6 + c] - s[2] * k[3 + c];
        let s_x_k_row1 = s[2] * k[c] - s[0] * k[6 + c];
        let s_x_k_row2 = s[0] * k[3 + c] - s[1] * k[c];

        let w_x_iw_row0 = w[1] * iw[6 + c] - w[2] * iw[3 + c];
        let w_x_iw_row1 = w[2] * iw[c] - w[0] * iw[6 + c];
        let w_x_iw_row2 = w[0] * iw[3 + c] - w[1] * iw[c];

        let neg_iww_0 = match c {
            1 => iww[2],
            2 => -iww[1],
            _ => 0.0,
        };
        let neg_iww_1 = match c {
            0 => -iww[2],
            2 => iww[0],
            _ => 0.0,
        };
        let neg_iww_2 = match c {
            0 => iww[1],
            1 => -iww[0],
            _ => 0.0,
        };

        c_mat[c] = (-mass * s_x_k_row0 + w_x_iw_row0) + neg_iww_0;
        c_mat[3 + c] = (-mass * s_x_k_row1 + w_x_iw_row1) + neg_iww_1;
        c_mat[6 + c] = (-mass * s_x_k_row2 + w_x_iw_row2) + neg_iww_2;
    }

    let tmp = mul_mat_t_mat3(r_mat, &c_mat);
    let rot = mul_mat_mat3(&tmp, r_mat);
    (lin, rot)
}

/// Compute the `6x6` Coriolis/gyroscopic bias derivative block `B = d(qfrc_bias) / d(qvel)` for
/// free rigid subtree joint `jnt` using `data.crb` (`mjd_freeBias_vel`).
pub fn free_bias_vel(model: &MjModel, data: &MjData, jnt: usize, b_out: &mut [Real; 36]) {
    let body = idx(model.jnt_bodyid[jnt]);
    let adr = idx(model.jnt_dofadr[jnt]);
    let crb = &data.crb[10 * body..10 * (body + 1)];
    let mass = crb[9];

    let iw: [Real; 9] = [
        crb[0], crb[3], crb[4], crb[3], crb[1], crb[5], crb[4], crb[5], crb[2],
    ];
    let s = sub3(
        &slice3(&data.subtree_com, 3 * body),
        &slice3(&data.xpos, 3 * body),
    );
    let (lin, rot) = free_bias_vel_blocks(
        mass,
        &slice9(&data.xmat, 9 * body),
        &iw,
        &s,
        &slice3(&data.qvel, adr + 3),
    );

    *b_out = [0.0; 36];
    for r in 0..3 {
        for c in 0..3 {
            b_out[6 * r + 3 + c] = -mass * lin[3 * r + c];
            b_out[6 * (r + 3) + 3 + c] = rot[3 * r + c];
        }
    }
}

/// Assemble the `6x6` modified inertia block `A = M - h * (d qfrc_smooth / d qvel)` for the free
/// joint `jnt` of an awake rigid subtree, returning `true` when `jnt` qualifies (`mjd_freeMhat`).
///
/// Under implicit-family integrators (`flg_discrete == false`), reads `data.qDeriv` computed with
/// `flg_bias == false` and adds `+h * free_bias_vel`; under `Discrete` (`flg_discrete == true`),
/// combines `data.M`, `data.efm_diag`, `data.efm_fluid`, and `+h * free_bias_vel`.
#[must_use]
pub fn free_mhat(
    model: &MjModel,
    data: &MjData,
    jnt: usize,
    h: Real,
    a_out: &mut [Real; 36],
    flg_discrete: bool,
) -> bool {
    let body = idx(model.jnt_bodyid[jnt]);
    let adr = idx(model.jnt_dofadr[jnt]);

    if !is_free_body(model, body) || data.tree_awake[idx(model.dof_treeid[adr])] == 0 {
        return false;
    }

    *a_out = [0.0; 36];
    for r in 0..6 {
        let rowadr = idx(model.M_rowadr[adr + r]);
        let rownnz = idx(model.M_rownnz[adr + r]);
        for k in 0..rownnz {
            let c = idx(model.M_colind[rowadr + k]) - adr;
            let val = data.M[rowadr + k];
            a_out[6 * r + c] = val;
            a_out[6 * c + r] = val;
        }
    }

    if flg_discrete {
        if !data.efm_diag.is_empty() {
            for r in 0..6 {
                a_out[6 * r + r] += data.efm_diag[adr + r];
            }
        }
        if !data.efm_fluid.is_empty() {
            for r in 0..6 {
                let rowadr = idx(model.M_rowadr[adr + r]);
                let rownnz = idx(model.M_rownnz[adr + r]);
                for k in 0..rownnz {
                    let c = idx(model.M_colind[rowadr + k]) - adr;
                    let fval = data.efm_fluid[rowadr + k];
                    a_out[6 * r + c] += fval;
                    if c != r {
                        a_out[6 * c + r] += fval;
                    }
                }
            }
        }
    } else {
        for r in 0..6 {
            let rowadr = idx(model.D_rowadr[adr + r]);
            let rownnz = idx(model.D_rownnz[adr + r]);
            for k in 0..rownnz {
                let c = idx(model.D_colind[rowadr + k]) - adr;
                a_out[6 * r + c] -= h * data.qDeriv[rowadr + k];
            }
        }
    }

    let mut b_mat = [0.0 as Real; 36];
    free_bias_vel(model, data, jnt, &mut b_mat);
    add_to_scl(a_out, &b_mat, h);

    true
}

fn free_gyro_joints_with_scratch(
    model: &MjModel,
    data: &MjData,
    jnts: &mut [usize],
    ncand: usize,
    sc: &mut GyroScratch,
) -> usize {
    let ntree = mjsize_usize(model.ntree);
    reuse_fill(&mut sc.cand, ntree, false);
    for &j in &jnts[..ncand] {
        let tree = idx(model.dof_treeid[idx(model.jnt_dofadr[j])]);
        sc.cand[tree] = true;
    }
    let mut nrem = ncand;

    // Matrix-free flex attachments can couple a free body without any CSR or constraint row.
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if nrem == 0 {
            break;
        }
        if !eff_flex_possible(model, f) {
            continue;
        }
        let is_interp = model.flex_interp[f] != 0;
        let bodies: &[i32] = if is_interp {
            &model.flex_nodebodyid
        } else {
            &model.flex_vertbodyid
        };
        let vertadr = if is_interp {
            idx(model.flex_nodeadr[f])
        } else {
            idx(model.flex_vertadr[f])
        };
        let num = if is_interp {
            idx(model.flex_nodenum[f])
        } else {
            idx(model.flex_vertnum[f])
        };
        for &b_raw in &bodies[vertadr..vertadr + num] {
            if b_raw >= 0 {
                let tree_raw = model.body_treeid[idx(b_raw)];
                if tree_raw >= 0 {
                    let tree = idx(tree_raw);
                    if sc.cand[tree] {
                        sc.cand[tree] = false;
                        nrem -= 1;
                        if nrem == 0 {
                            break;
                        }
                    }
                }
            }
        }
    }

    // Constraint Jacobian support on any of the 6 DoFs couples them to the solve.
    let nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);
    if nrem > 0 && nefc > 0 {
        if is_sparse(model) {
            let has_rowsuper = !data.efc_J_rowsuper.is_empty();
            let mut i = 0_usize;
            while i < nefc && nrem > 0 {
                let start = idx(data.efc_J_rowadr[i]);
                let end = start + idx(data.efc_J_rownnz[i]);
                for &col in &data.efc_J_colind[start..end] {
                    let tree = idx(model.dof_treeid[idx(col)]);
                    if sc.cand[tree] {
                        sc.cand[tree] = false;
                        nrem -= 1;
                        if nrem == 0 {
                            break;
                        }
                    }
                }
                if has_rowsuper {
                    i += idx(data.efc_J_rowsuper[i]);
                }
                i += 1;
            }
        } else {
            let nv = mjsize_usize(model.nv);
            reuse_cap(&mut sc.rem_adr, nrem);
            reuse_cap(&mut sc.rem_tree, nrem);
            for &j in &jnts[..ncand] {
                let adr = idx(model.jnt_dofadr[j]);
                let tree = idx(model.dof_treeid[adr]);
                if sc.cand[tree] {
                    sc.rem_adr.push(adr);
                    sc.rem_tree.push(tree);
                }
            }
            let mut nrem_dense = sc.rem_adr.len();
            let mut i = 0_usize;
            while i < nefc && nrem_dense > 0 {
                let row = &data.efc_J[nv * i..nv * (i + 1)];
                let mut k = 0_usize;
                while k < nrem_dense {
                    let a = sc.rem_adr[k];
                    let blk = &row[a..a + 6];
                    if blk[0] != 0.0
                        || blk[1] != 0.0
                        || blk[2] != 0.0
                        || blk[3] != 0.0
                        || blk[4] != 0.0
                        || blk[5] != 0.0
                    {
                        sc.cand[sc.rem_tree[k]] = false;
                        nrem -= 1;
                        nrem_dense -= 1;
                        sc.rem_adr[k] = sc.rem_adr[nrem_dense];
                        sc.rem_tree[k] = sc.rem_tree[nrem_dense];
                    } else {
                        k += 1;
                    }
                }
                i += 1;
            }
        }
    }

    // Any tendon with metric terms touching these DoFs couples them to other trees.
    let nefm_t = usize::try_from(data.nefmT.max(0)).unwrap_or(0);
    for t in 0..nefm_t {
        if nrem == 0 {
            break;
        }
        if data.efm_ts[t] == 0.0 {
            continue;
        }
        let i = idx(data.efm_tid[t]);
        let start = idx(model.ten_J_rowadr[i]);
        let end = start + idx(model.ten_J_rownnz[i]);
        for &col in &model.ten_J_colind[start..end] {
            let tree = idx(model.dof_treeid[idx(col)]);
            if sc.cand[tree] {
                sc.cand[tree] = false;
                nrem -= 1;
                if nrem == 0 {
                    break;
                }
            }
        }
    }

    // Any actuator with metric terms touching these DoFs couples them to other trees.
    let nefm_a = usize::try_from(data.nefmA.max(0)).unwrap_or(0);
    for t in 0..nefm_a {
        if nrem == 0 {
            break;
        }
        let i = idx(data.efm_aid[t]);
        let oadr = idx(model.actuator_outadr[i]);
        let onum = idx(model.actuator_outnum[i]);
        for k in 0..onum {
            if nrem == 0 {
                break;
            }
            let r = oadr + k;
            let start = idx(data.moment_rowadr[r]);
            let end = start + idx(data.moment_rownnz[r]);
            for &col in &data.moment_colind[start..end] {
                let tree = idx(model.dof_treeid[idx(col)]);
                if sc.cand[tree] {
                    sc.cand[tree] = false;
                    nrem -= 1;
                    if nrem == 0 {
                        break;
                    }
                }
            }
        }
    }

    // Any active passive flex contact touching these DoFs couples them to other trees.
    let nefmcon = usize::try_from(data.nefmcon.max(0)).unwrap_or(0);
    if nrem > 0 && nefmcon > 0 {
        let mut adr = 0_usize;
        while adr < nefmcon && nrem > 0 {
            let nnz = idx(data.efm_con_ind[adr]);
            let s = data.efm_con_val[adr];
            let ci_start = adr + 2;
            adr += 2 + nnz;
            if s == 0.0 {
                continue;
            }
            for &col in &data.efm_con_ind[ci_start..ci_start + nnz] {
                let tree = idx(model.dof_treeid[idx(col)]);
                if sc.cand[tree] {
                    sc.cand[tree] = false;
                    nrem -= 1;
                    if nrem == 0 {
                        break;
                    }
                }
            }
        }
    }

    let mut nout = 0_usize;
    if nrem > 0 {
        for k in 0..ncand {
            let j = jnts[k];
            let tree = idx(model.dof_treeid[idx(model.jnt_dofadr[j])]);
            if sc.cand[tree] {
                jnts[nout] = j;
                nout += 1;
            }
        }
    }
    nout
}

/// Collect awake free rigid subtrees whose `6` `DoFs` are completely decoupled from constraints,
/// flex `CSR` / matrix-free operators, tendon/actuator effective-metric terms, and passive flex
/// contacts under `Discrete`, writing joint indices into `jnts` and returning the count
/// (`mjd_freeGyroJoints`).
pub fn free_gyro_joints(model: &MjModel, data: &mut MjData, jnts: &mut [usize]) -> usize {
    let ntree = mjsize_usize(model.ntree);
    if ntree == 0 {
        return 0;
    }

    let njnt = mjsize_usize(model.njnt);
    let mut ncand = 0_usize;
    for j in 0..njnt {
        if model.jnt_type[j] != (JointType::Free as i32)
            || !is_free_body(model, idx(model.jnt_bodyid[j]))
        {
            continue;
        }
        let adr = idx(model.jnt_dofadr[j]);
        if data.tree_awake[idx(model.dof_treeid[adr])] == 0 {
            continue;
        }
        if data.nefmK != 0 && (0..6).any(|r| data.efm_K_rownnz[adr + r] != 0) {
            continue;
        }
        jnts[ncand] = j;
        ncand += 1;
    }

    if ncand == 0 {
        return 0;
    }

    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        free_gyro_joints_with_scratch(model, data, jnts, ncand, &mut sc.gyro)
    })
}

// --------------------- Utility functions for (d force / d vel) Jacobians ---------------------

/// Accumulate dense `J^T * B * J` (`J` is `n x nv`, `B` is `n x n`) into `res` in `D` sparsity
/// layout (`addJTBJ`).
fn add_jtbj(
    model: &MjModel,
    res: &mut [Real],
    j_mat: &[Real],
    b_mat: &[Real],
    n: usize,
    row: &mut Vec<Real>,
) {
    let nv = mjsize_usize(model.nv);
    if nv == 0 {
        return;
    }
    reuse_zero(row, nv);

    for i in 0..n {
        for j in 0..n {
            let bij = b_mat[i * n + j];
            if bij == 0.0 {
                continue;
            }
            let j_row_j = &j_mat[j * nv..(j + 1) * nv];
            for k in 0..nv {
                let jik = j_mat[i * nv + k];
                if jik != 0.0 {
                    scl(row, j_row_j, jik * bij);
                    let rowadr_k = idx(model.D_rowadr[k]);
                    let rownnz_k = idx(model.D_rownnz[k]);
                    for s in 0..rownnz_k {
                        let adr = rowadr_k + s;
                        res[adr] += row[idx(model.D_colind[adr])];
                    }
                }
            }
        }
    }
}

/// Accumulate sparse `J^T * B * J` (`n` rows of `J` starting at row `offset`) into `res` in `D`
/// sparsity layout (`addJTBJSparse`).
fn add_jtbj_sparse(
    model: &MjModel,
    res: &mut [Real],
    j_val: &[Real],
    b_mat: &[Real],
    n: usize,
    offset: usize,
    j_rownnz: &[i32],
    j_rowadr: &[i32],
    j_colind: &[i32],
) {
    for i in 0..n {
        for j in 0..n {
            let bij = b_mat[i * n + j];
            if bij == 0.0 {
                continue;
            }
            let nnz_i = idx(j_rownnz[offset + i]);
            let adr_i = idx(j_rowadr[offset + i]);
            let nnz_j = idx(j_rownnz[offset + j]);
            let adr_j = idx(j_rowadr[offset + j]);
            for k in 0..nnz_i {
                let ik = adr_i + k;
                let colik = idx(j_colind[ik]);
                let d_adr = idx(model.D_rowadr[colik]);
                let d_nnz = idx(model.D_rownnz[colik]);
                add_to_scl_sparse_inc(
                    &mut res[d_adr..d_adr + d_nnz],
                    &j_val[adr_j..adr_j + nnz_j],
                    d_nnz,
                    &model.D_colind[d_adr..d_adr + d_nnz],
                    nnz_j,
                    &j_colind[adr_j..adr_j + nnz_j],
                    j_val[ik] * bij,
                );
            }
        }
    }
}

/// Accumulate `res += J^T * B * J * vec` where `J` (`n x nv`) is `CSR` and `B` (`n x n`) is dense
/// (`addJTBJMulSparse`).
fn add_jtbj_mul_sparse(
    res: &mut [Real],
    vec: &[Real],
    j_rownnz: &[i32],
    j_rowadr: &[i32],
    j_colind: &[i32],
    j_val: &[Real],
    b_mat: &[Real],
    n: usize,
    jv: &mut [Real],
    bjv: &mut [Real],
) {
    jv[..n].fill(0.0);
    for i in 0..n {
        let nnz = idx(j_rownnz[i]);
        let adr = idx(j_rowadr[i]);
        for k in 0..nnz {
            jv[i] += j_val[adr + k] * vec[idx(j_colind[adr + k])];
        }
    }

    mul_mat_vec(&mut bjv[..n], b_mat, &jv[..n], n, n);

    for i in 0..n {
        let nnz = idx(j_rownnz[i]);
        let adr = idx(j_rowadr[i]);
        let val = bjv[i];
        for k in 0..nnz {
            res[idx(j_colind[adr + k])] += j_val[adr + k] * val;
        }
    }
}

// ------------------------- Hill-type muscle force derivatives -------------------------

/// Active muscle force-length curve `F_L(length)` (`mju_muscleGainLength`).
#[inline]
fn muscle_gain_length(length: Real, lmin: Real, lmax: Real) -> Real {
    if lmin <= length && length <= lmax {
        let a = (lmin + 1.0) / 2.0;
        let b = (1.0 + lmax) / 2.0;
        if length <= a {
            let x = (length - lmin) / mju_max(MJ_MINVAL, a - lmin);
            0.5 * x * x
        } else if length <= 1.0 {
            let x = (1.0 - length) / mju_max(MJ_MINVAL, 1.0 - a);
            1.0 - 0.5 * x * x
        } else if length <= b {
            let x = (length - 1.0) / mju_max(MJ_MINVAL, b - 1.0);
            1.0 - 0.5 * x * x
        } else {
            let x = (lmax - length) / mju_max(MJ_MINVAL, lmax - b);
            0.5 * x * x
        }
    } else {
        0.0
    }
}

/// Derivative `d F_L / d L` of the muscle active force-length curve (`mjd_muscleGainLength`).
#[inline]
fn muscle_gain_length_deriv(length: Real, lmin: Real, lmax: Real) -> Real {
    if lmin <= length && length <= lmax {
        let a = (lmin + 1.0) / 2.0;
        let b = (1.0 + lmax) / 2.0;
        if length <= a {
            let denom = mju_max(MJ_MINVAL, a - lmin);
            let x = (length - lmin) / denom;
            x / denom
        } else if length <= 1.0 {
            let denom = mju_max(MJ_MINVAL, 1.0 - a);
            let x = (1.0 - length) / denom;
            x / denom
        } else if length <= b {
            let denom = mju_max(MJ_MINVAL, b - 1.0);
            let x = (length - 1.0) / denom;
            -x / denom
        } else {
            let denom = mju_max(MJ_MINVAL, lmax - b);
            let x = (lmax - length) / denom;
            -x / denom
        }
    } else {
        0.0
    }
}

/// Derivative of Hill-type muscle gain with respect to actuator length (`mjd_muscleGain_len`).
fn muscle_gain_len_deriv(
    len: Real,
    vel: Real,
    lengthrange: &[Real],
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

    let dfl = muscle_gain_length_deriv(l_norm, lmin, lmax);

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

    -force * dfl * fv / mju_max(MJ_MINVAL, l0)
}

/// Derivative of Hill-type muscle passive bias with respect to actuator length
/// (`mjd_muscleBias_len`).
fn muscle_bias_len_deriv(len: Real, lengthrange: &[Real], acc0: Real, prm: &[Real]) -> Real {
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
    let dfp = if l_norm <= 1.0 {
        0.0
    } else if l_norm <= b {
        let denom = mju_max(MJ_MINVAL, b - 1.0);
        let x = (l_norm - 1.0) / denom;
        x / denom
    } else {
        1.0 / mju_max(MJ_MINVAL, b - 1.0)
    };

    -force * fpmax * dfp / mju_max(MJ_MINVAL, l0)
}

/// Derivative of Hill-type muscle gain with respect to actuator velocity (`mjd_muscleGain_vel`).
fn muscle_gain_vel_deriv(
    len: Real,
    vel: Real,
    lengthrange: &[Real],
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
    let dfv = if v_norm <= -1.0 {
        0.0
    } else if v_norm <= 0.0 {
        2.0 * v_norm + 2.0
    } else if v_norm <= y {
        (-2.0 * v_norm + 2.0 * y) / mju_max(MJ_MINVAL, y)
    } else {
        0.0
    };

    -force * fl * dfv / mju_max(MJ_MINVAL, l0 * vmax)
}

// ------------------------- Flex matrix-free operators & stack queries -------------------------

/// Compute `(max_nodenum, max_npe)` across all non-rigid volumetric interpolated flexes
/// (`flexInterpBounds`).
fn flex_interp_bounds(model: &MjModel) -> (usize, usize) {
    let mut max_nodenum = 0_usize;
    let mut max_npe = 0_usize;
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        let order = model.flex_interp[f];
        if order <= 0 || model.flex_rigid[f] {
            continue;
        }
        let ord_u = idx(order);
        let npe = (ord_u + 1) * (ord_u + 1) * (ord_u + 1);
        if npe > max_npe {
            max_npe = npe;
        }
        let nodenum = idx(model.flex_nodenum[f]);
        if nodenum > max_nodenum {
            max_nodenum = nodenum;
        }
    }
    (max_nodenum, max_npe)
}

/// Exact non-ASAN C `mj_stackBytes(bytes, alignment)` upper bound (`engine_memory.c`).
#[inline]
const fn stack_bytes(bytes: usize, alignment: usize) -> usize {
    if bytes == 0 { 0 } else { bytes + alignment - 1 }
}

/// Exact non-ASAN C `mj_stackFrameBytes()` upper bound (`sizeof(mjStackFrame) == 3 * sizeof(usize)`).
#[inline]
const fn stack_frame_bytes() -> usize {
    stack_bytes(
        3 * core::mem::size_of::<usize>(),
        core::mem::align_of::<usize>(),
    )
}

/// Upper bound in bytes on the `mjData` scratch stack required by [`flex_interp_mul`]
/// (`mjd_flexInterp_mulBytes`).
#[must_use]
pub fn flex_interp_mul_bytes(model: &MjModel) -> usize {
    let (max_nodenum, max_npe) = flex_interp_bounds(model);
    if max_npe == 0 {
        return 0;
    }
    let nv = mjsize_usize(model.nv);
    let dim = 3 * max_npe;
    let an = core::mem::align_of::<Real>();
    let ai = core::mem::align_of::<i32>();
    let sn = core::mem::size_of::<Real>();
    let si = core::mem::size_of::<i32>();
    let frame = stack_frame_bytes();
    frame
        + stack_bytes(sn * 3 * max_nodenum, an)
        + stack_bytes(sn * 3 * max_npe, an)
        + stack_bytes(sn * dim * dim, an)
        + 2 * stack_bytes(si * dim, ai)
        + stack_bytes(sn * dim * nv, an)
        + stack_bytes(si * dim * nv, ai)
        + stack_bytes(si * nv, ai)
        + stack_bytes(sn * 3 * nv, an)
        + stack_bytes(sn * dim, an)
        + frame
        + 2 * stack_bytes(sn * dim, an)
}

/// Evaluate the `3x3` deformation gradient at local cell point `p` (`def_gradient`).
fn def_gradient(res: &mut [Real; 9], p: &[Real; 3], dof: &[Real], order: i32) {
    *res = [0.0; 9];
    if order == 1 {
        const DP: [Real; 2] = [-1.0, 1.0];
        let p0 = [1.0 - p[0], p[0]];
        let p1 = [1.0 - p[1], p[1]];
        let p2 = [1.0 - p[2], p[2]];
        let mut node = 0_usize;
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    let g0 = DP[i] * p1[j] * p2[k];
                    let g1 = p0[i] * DP[j] * p2[k];
                    let g2 = p0[i] * p1[j] * DP[k];
                    let x = &dof[3 * node..3 * node + 3];
                    res[0] += x[0] * g0;
                    res[1] += x[0] * g1;
                    res[2] += x[0] * g2;
                    res[3] += x[1] * g0;
                    res[4] += x[1] * g1;
                    res[5] += x[1] * g2;
                    res[6] += x[2] * g0;
                    res[7] += x[2] * g1;
                    res[8] += x[2] * g2;
                    node += 1;
                }
            }
        }
        return;
    }

    let order_u = idx(order);
    let mut node = 0_usize;
    for i in 0..=order_u {
        for j in 0..=order_u {
            for k in 0..=order_u {
                let g0 =
                    flex_dphi(p[0], i, order) * flex_phi(p[1], j, order) * flex_phi(p[2], k, order);
                let g1 =
                    flex_phi(p[0], i, order) * flex_dphi(p[1], j, order) * flex_phi(p[2], k, order);
                let g2 =
                    flex_phi(p[0], i, order) * flex_phi(p[1], j, order) * flex_dphi(p[2], k, order);
                let x = &dof[3 * node..3 * node + 3];
                res[0] += x[0] * g0;
                res[1] += x[0] * g1;
                res[2] += x[0] * g2;
                res[3] += x[1] * g0;
                res[4] += x[1] * g1;
                res[5] += x[1] * g2;
                res[6] += x[2] * g0;
                res[7] += x[2] * g1;
                res[8] += x[2] * g2;
                node += 1;
            }
        }
    }
}

/// Extract polar-decomposition corotation quaternion for an interpolated flex cell
/// (`mju_flexInterpRotation`).
fn flex_interp_rotation(
    order: i32,
    xpos_c: &[Real],
    dref: &[Real; 3],
    local: &[Real; 3],
) -> [Real; 4] {
    let mut mat = [0.0 as Real; 9];
    if order > 0 {
        def_gradient(&mut mat, local, xpos_c, order);
        for col in 0..3 {
            if dref[col] > MJ_MINVAL {
                let inv = 1.0 / dref[col];
                mat[col] *= inv;
                mat[3 + col] *= inv;
                mat[6 + col] *= inv;
            }
        }
    } else {
        mat[0] = 1.0;
        mat[4] = 1.0;
        mat[8] = 1.0;
    }

    let mut quat: [Real; 4] = [1.0, 0.0, 0.0, 0.0];
    let _ = mat_2_rot(&mut quat, &mat);
    neg_quat(&quat)
}

/// Gather cell-local node positions and corotation quaternion (`mju_flexGatherCellState` with
/// `vel_c == NULL` and `xpos0_c == NULL`).
fn flex_gather_cell_state(
    order: i32,
    cy: usize,
    cz: usize,
    ci: usize,
    cj: usize,
    ck: usize,
    xpos_g: &[Real],
    xpos0_g: &[Real],
    xpos_c: &mut [Real],
    mut nodeindices: Option<&mut [usize]>,
) -> [Real; 4] {
    let order_u = idx(order);
    let ny_g = cy * order_u + 1;
    let nz_g = cz * order_u + 1;

    let mut local = 0_usize;
    for li in 0..=order_u {
        for lj in 0..=order_u {
            for lk in 0..=order_u {
                let gi = ci * order_u + li;
                let gj = cj * order_u + lj;
                let gk = ck * order_u + lk;
                let gidx = gi * ny_g * nz_g + gj * nz_g + gk;
                xpos_c[3 * local..3 * local + 3].copy_from_slice(&xpos_g[3 * gidx..3 * gidx + 3]);
                if let Some(ref mut g_out) = nodeindices {
                    g_out[local] = gidx;
                }
                local += 1;
            }
        }
    }

    let p: [Real; 3] = [0.5, 0.5, 0.5];
    let dref = if order > 0 {
        let gidx0 = (ci * order_u) * ny_g * nz_g + (cj * order_u) * nz_g + (ck * order_u);
        let gidx1 =
            ((ci + 1) * order_u) * ny_g * nz_g + ((cj + 1) * order_u) * nz_g + ((ck + 1) * order_u);
        sub3(&slice3(xpos0_g, 3 * gidx1), &slice3(xpos0_g, 3 * gidx0))
    } else {
        [1.0, 1.0, 1.0]
    };
    flex_interp_rotation(order, xpos_c, &dref, &p)
}

/// Rotate block-structured `3*npe x 3*npe` element stiffness matrix `dst = R^T * src * R` where
/// `R = quat_2_mat(quat)` (`flexRotateElemK`).
#[allow(clippy::float_cmp)]
fn flex_rotate_elem_k(dst: &mut [Real], src: &[Real], quat: &[Real; 4], npe: usize) {
    let dim_e = 3 * npe;
    if quat[0] == 1.0 && quat[1] == 0.0 && quat[2] == 0.0 && quat[3] == 0.0 {
        dst[..dim_e * dim_e].copy_from_slice(&src[..dim_e * dim_e]);
        return;
    }

    let r = quat_2_mat(quat);
    for a in 0..npe {
        let row0 = (3 * a) * dim_e;
        let row1 = (3 * a + 1) * dim_e;
        let row2 = (3 * a + 2) * dim_e;
        for b in a..npe {
            let c = 3 * b;
            let k00 = src[row0 + c];
            let k01 = src[row0 + c + 1];
            let k02 = src[row0 + c + 2];
            let k10 = src[row1 + c];
            let k11 = src[row1 + c + 1];
            let k12 = src[row1 + c + 2];
            let k20 = src[row2 + c];
            let k21 = src[row2 + c + 1];
            let k22 = src[row2 + c + 2];

            let mut t0 = [0.0 as Real; 3];
            let mut t1 = [0.0 as Real; 3];
            let mut t2 = [0.0 as Real; 3];
            for col in 0..3 {
                t0[col] = (k00 * r[col] + k01 * r[3 + col]) + k02 * r[6 + col];
                t1[col] = (k10 * r[col] + k11 * r[3 + col]) + k12 * r[6 + col];
                t2[col] = (k20 * r[col] + k21 * r[3 + col]) + k22 * r[6 + col];
            }

            let mut o0 = [0.0 as Real; 3];
            let mut o1 = [0.0 as Real; 3];
            let mut o2 = [0.0 as Real; 3];
            for col in 0..3 {
                o0[col] = (r[0] * t0[col] + r[3] * t1[col]) + r[6] * t2[col];
                o1[col] = (r[1] * t0[col] + r[4] * t1[col]) + r[7] * t2[col];
                o2[col] = (r[2] * t0[col] + r[5] * t1[col]) + r[8] * t2[col];
            }

            dst[row0 + c..row0 + c + 3].copy_from_slice(&o0);
            dst[row1 + c..row1 + c + 3].copy_from_slice(&o1);
            dst[row2 + c..row2 + c + 3].copy_from_slice(&o2);

            if b > a {
                let ca = 3 * a;
                let brow0 = (3 * b) * dim_e + ca;
                let brow1 = (3 * b + 1) * dim_e + ca;
                let brow2 = (3 * b + 2) * dim_e + ca;
                dst[brow0] = o0[0];
                dst[brow0 + 1] = o1[0];
                dst[brow0 + 2] = o2[0];
                dst[brow1] = o0[1];
                dst[brow1 + 1] = o1[1];
                dst[brow1 + 2] = o2[1];
                dst[brow2] = o0[2];
                dst[brow2 + 1] = o1[2];
                dst[brow2 + 2] = o2[2];
            }
        }
    }
}

/// Fill flex-local 3D lattice node indices for cell `fe` (`flexCellNodeIndices`).
#[inline]
fn flex_cell_node_indices(
    gindices: &mut [usize; FLEX_MAX_NPE],
    order: usize,
    cy: usize,
    cz: usize,
    ny_g: usize,
    nz_g: usize,
    fe: usize,
) {
    let ci = fe / (cy * cz);
    let cj = (fe / cz) % cy;
    let ck = fe % cz;
    let mut local = 0_usize;
    for li in 0..=order {
        let gi_off = (ci * order + li) * ny_g * nz_g;
        for lj in 0..=order {
            let gj_off = gi_off + (cj * order + lj) * nz_g + ck * order;
            for lk in 0..=order {
                gindices[local] = gj_off + lk;
                local += 1;
            }
        }
    }
}

/// Shared kernel for interpolated flex matrix-free products and `K_rot` caching
/// (`mjd_flexInterp_kernel`).
#[allow(clippy::float_cmp)]
fn flex_interp_kernel(
    model: &MjModel,
    data: &MjData,
    mut res: Option<&mut [Real]>,
    vec: Option<&[Real]>,
    s1: Real,
    s2: Real,
    k_rot_cache: Option<&[Real]>,
    mut k_rot_out: Option<&mut [Real]>,
    first: usize,
    last: usize,
    sc: &mut InterpScratch,
) {
    let nflex = mjsize_usize(model.nflex);
    let end_flex = last.min(nflex);
    if first >= end_flex {
        return;
    }
    let (max_nodenum, max_npe) = flex_interp_bounds(model);
    if max_npe == 0 {
        return;
    }

    let nv = mjsize_usize(model.nv);
    let max_dim_c = 3 * max_npe;
    let want_res = res.is_some();

    if k_rot_cache.is_none() {
        reuse_zero(&mut sc.xpos_c, 3 * max_npe);
    }
    if want_res {
        reuse_zero(&mut sc.fast_tmp, max_dim_c);
    }
    let mut xpos_ready = false;
    let mut k_rot_cell_ready = false;
    let mut jac_ready = false;

    for f in first..end_flex {
        if !flex_interp_processed(model, f) {
            continue;
        }

        let stiffnessadr = idx(model.flex_stiffnessadr[f]);
        let k_flex = &model.flex_stiffness[stiffnessadr..];

        let damping = eff_flex_damping(model, f);
        let scale = s1 + s2 * damping;
        if scale == 0.0 {
            continue;
        }

        let order = model.flex_interp[f];
        let order_u = idx(order);
        let cx = idx(model.flex_cellnum[3 * f]);
        let cy = idx(model.flex_cellnum[3 * f + 1]);
        let cz = idx(model.flex_cellnum[3 * f + 2]);
        let ny_g = cy * order_u + 1;
        let nz_g = cz * order_u + 1;

        let nadr = idx(model.flex_nodeadr[f]);
        let nodenum_f = idx(model.flex_nodenum[f]);
        let bodyid = &model.flex_nodebodyid[nadr..nadr + nodenum_f];
        let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
        let nelem_fe = cx * cy * cz;
        let dim_e = 3 * npe;
        let elem_mat_len = dim_e * dim_e;

        let mut use_fast_path = false;
        let mut all_eye = true;
        if want_res {
            use_fast_path = true;
            for &bid_raw in bodyid {
                let b = idx(model.body_weldid[idx(bid_raw)]);
                let dofnum = model.body_dofnum[b];
                if dofnum == 0 {
                    continue;
                }
                if model.body_simple[b] != 2 || dofnum != 3 {
                    use_fast_path = false;
                    break;
                }
                if all_eye && !cdof_slide_is_eye(&data.cdof, idx(model.body_dofadr[b])) {
                    all_eye = false;
                }
            }
        }

        if k_rot_cache.is_none() || (want_res && !use_fast_path) {
            if !xpos_ready {
                reuse_zero(&mut sc.xpos, 3 * max_nodenum);
                xpos_ready = true;
            }
            flex_gather_state(model, data, f, &mut sc.xpos, None);
        }

        if want_res
            && ((k_rot_cache.is_none() && k_rot_out.is_none()) || !use_fast_path)
            && !k_rot_cell_ready
        {
            reuse_zero(&mut sc.k_rot_cell, max_dim_c * max_dim_c);
            k_rot_cell_ready = true;
        }

        if want_res && !use_fast_path && !jac_ready {
            reuse_zero(&mut sc.j_rownnz, max_dim_c);
            reuse_zero(&mut sc.j_rowadr, max_dim_c);
            reuse_zero(&mut sc.j_val, max_dim_c * nv.max(1));
            reuse_zero(&mut sc.j_colind, max_dim_c * nv.max(1));
            reuse_zero(&mut sc.chain_colind, nv.max(1));
            reuse_zero(&mut sc.blk_jac, 3 * nv.max(1));
            reuse_zero(&mut sc.jv_buf, max_dim_c);
            reuse_zero(&mut sc.bjv_buf, max_dim_c);
            jac_ready = true;
        }

        let xpos0 = &model.flex_node0[3 * nadr..3 * (nadr + nodenum_f)];
        for fe in 0..nelem_fe {
            let k_elem = &k_flex[fe * elem_mat_len..(fe + 1) * elem_mat_len];
            let krot_adr = stiffnessadr + fe * elem_mat_len;

            if k_elem[0] == 0.0 {
                if let Some(ref mut k_out) = k_rot_out {
                    k_out[krot_adr..krot_adr + elem_mat_len].fill(0.0);
                }
                continue;
            }

            let mut gindices = [0_usize; FLEX_MAX_NPE];
            if k_rot_cache.is_some() {
                flex_cell_node_indices(&mut gindices, order_u, cy, cz, ny_g, nz_g, fe);
            } else {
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
                    &sc.xpos,
                    xpos0,
                    &mut sc.xpos_c,
                    if want_res { Some(&mut gindices) } else { None },
                );
                if let Some(ref mut k_out) = k_rot_out {
                    flex_rotate_elem_k(
                        &mut k_out[krot_adr..krot_adr + elem_mat_len],
                        k_elem,
                        &quat,
                        npe,
                    );
                } else {
                    if !k_rot_cell_ready {
                        reuse_zero(&mut sc.k_rot_cell, max_dim_c * max_dim_c);
                        k_rot_cell_ready = true;
                    }
                    flex_rotate_elem_k(&mut sc.k_rot_cell[..elem_mat_len], k_elem, &quat, npe);
                }
            }

            let (Some(res_out), Some(vec_in)) = (res.as_deref_mut(), vec) else {
                continue;
            };

            if use_fast_path {
                let kmat: &[Real] = if let Some(cache) = k_rot_cache {
                    &cache[krot_adr..krot_adr + elem_mat_len]
                } else if let Some(ref k_out) = k_rot_out {
                    &k_out[krot_adr..krot_adr + elem_mat_len]
                } else {
                    &sc.k_rot_cell[..elem_mat_len]
                };

                for n in 0..npe {
                    let b = idx(model.body_weldid[idx(bodyid[gindices[n]])]);
                    if model.body_dofnum[b] == 0 {
                        sc.fast_tmp[3 * n] = 0.0;
                        sc.fast_tmp[3 * n + 1] = 0.0;
                        sc.fast_tmp[3 * n + 2] = 0.0;
                    } else if all_eye {
                        let da = idx(model.body_dofadr[b]);
                        sc.fast_tmp[3 * n..3 * n + 3].copy_from_slice(&vec_in[da..da + 3]);
                    } else {
                        let da = idx(model.body_dofadr[b]);
                        let c0 = &data.cdof[6 * da + 3..6 * da + 6];
                        let c1 = &data.cdof[6 * (da + 1) + 3..6 * (da + 1) + 6];
                        let c2 = &data.cdof[6 * (da + 2) + 3..6 * (da + 2) + 6];
                        let (v0, v1, v2) = (vec_in[da], vec_in[da + 1], vec_in[da + 2]);
                        sc.fast_tmp[3 * n] = (c0[0] * v0 + c1[0] * v1) + c2[0] * v2;
                        sc.fast_tmp[3 * n + 1] = (c0[1] * v0 + c1[1] * v1) + c2[1] * v2;
                        sc.fast_tmp[3 * n + 2] = (c0[2] * v0 + c1[2] * v1) + c2[2] * v2;
                    }
                }
                for a in 0..npe {
                    let b = idx(model.body_weldid[idx(bodyid[gindices[a]])]);
                    if model.body_dofnum[b] == 0 {
                        continue;
                    }
                    let da = idx(model.body_dofadr[b]);
                    let r0 = &kmat[(3 * a) * dim_e..(3 * a + 1) * dim_e];
                    let r1 = &kmat[(3 * a + 1) * dim_e..(3 * a + 2) * dim_e];
                    let r2 = &kmat[(3 * a + 2) * dim_e..(3 * a + 3) * dim_e];
                    let mut row = [0.0 as Real; 3];
                    for k in 0..dim_e {
                        let vk = sc.fast_tmp[k];
                        row[0] += (scale * r0[k]) * vk;
                        row[1] += (scale * r1[k]) * vk;
                        row[2] += (scale * r2[k]) * vk;
                    }
                    if all_eye {
                        res_out[da] += row[0];
                        res_out[da + 1] += row[1];
                        res_out[da + 2] += row[2];
                    } else {
                        res_out[da] += dot3(&slice3(&data.cdof, 6 * da + 3), &row);
                        res_out[da + 1] += dot3(&slice3(&data.cdof, 6 * (da + 1) + 3), &row);
                        res_out[da + 2] += dot3(&slice3(&data.cdof, 6 * (da + 2) + 3), &row);
                    }
                }
            } else {
                let kgen: &[Real] = if let Some(cache) = k_rot_cache {
                    let src = &cache[krot_adr..krot_adr + elem_mat_len];
                    if scale == 1.0 {
                        src
                    } else {
                        scl(&mut sc.k_rot_cell[..elem_mat_len], src, scale);
                        &sc.k_rot_cell[..elem_mat_len]
                    }
                } else if let Some(ref k_out) = k_rot_out {
                    let src = &k_out[krot_adr..krot_adr + elem_mat_len];
                    if scale == 1.0 {
                        src
                    } else {
                        scl(&mut sc.k_rot_cell[..elem_mat_len], src, scale);
                        &sc.k_rot_cell[..elem_mat_len]
                    }
                } else {
                    if scale != 1.0 {
                        scl_in_place(&mut sc.k_rot_cell[..elem_mat_len], scale);
                    }
                    &sc.k_rot_cell[..elem_mat_len]
                };

                let mut current_adr = 0_usize;
                for n in 0..npe {
                    let gn = gindices[n];
                    let bid = idx(bodyid[gn]);
                    let chain_nnz = body_chain(model, bid, &mut sc.chain_colind);
                    let pt = slice3(&sc.xpos, 3 * gn);
                    jac_sparse(
                        model,
                        data,
                        Some(&mut sc.blk_jac[..3 * chain_nnz]),
                        None,
                        &pt,
                        bid,
                        chain_nnz,
                        &sc.chain_colind[..chain_nnz],
                        false,
                    );

                    for r in 0..3 {
                        let row_idx = 3 * n + r;
                        sc.j_rownnz[row_idx] = to_i32(chain_nnz);
                        sc.j_rowadr[row_idx] = to_i32(current_adr);
                        for col_i in 0..chain_nnz {
                            sc.j_colind[current_adr] = sc.chain_colind[col_i];
                            sc.j_val[current_adr] = sc.blk_jac[r * chain_nnz + col_i];
                            current_adr += 1;
                        }
                    }
                }

                add_jtbj_mul_sparse(
                    res_out,
                    vec_in,
                    &sc.j_rownnz[..dim_e],
                    &sc.j_rowadr[..dim_e],
                    &sc.j_colind[..current_adr],
                    &sc.j_val[..current_adr],
                    kgen,
                    dim_e,
                    &mut sc.jv_buf,
                    &mut sc.bjv_buf,
                );
            }
        }
    }
}

/// Accumulate `res += (s1 + s2 * damping) * J^T * K_rot * J * vec` for volumetric interpolated
/// flexes in `[first, last)` (`mjd_flexInterp_mulRange`).
pub fn flex_interp_mul_range(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    s1: Real,
    s2: Real,
    k_rot_cache: Option<&[Real]>,
    first: usize,
    last: usize,
) {
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        flex_interp_kernel(
            model,
            data,
            Some(res),
            Some(vec),
            s1,
            s2,
            k_rot_cache,
            None,
            first,
            last,
            &mut sc.interp,
        );
    });
}

/// Accumulate `res += (s1 + s2 * damping) * J^T * K_rot * J * vec` across all volumetric
/// interpolated flexes (`mjd_flexInterp_mul`).
pub fn flex_interp_mul(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    s1: Real,
    s2: Real,
    k_rot_cache: Option<&[Real]>,
) {
    flex_interp_mul_range(
        model,
        data,
        res,
        vec,
        s1,
        s2,
        k_rot_cache,
        0,
        mjsize_usize(model.nflex),
    );
}

/// Precompute unscaled corotated element stiffness blocks `K_rot` for all volumetric interpolated
/// flexes into `k_rot_out` (`mjd_flexInterp_cacheKrot`).
pub fn flex_interp_cache_krot(model: &MjModel, data: &mut MjData, k_rot_out: &mut [Real]) {
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        flex_interp_kernel(
            model,
            data,
            None,
            None,
            1.0,
            0.0,
            None,
            Some(k_rot_out),
            0,
            mjsize_usize(model.nflex),
            &mut sc.interp,
        );
    });
}

fn flex_bend_mul_range_with_scratch(
    model: &MjModel,
    data: &MjData,
    res: &mut [Real],
    vec: &[Real],
    s1: Real,
    s2: Real,
    first: usize,
    last: usize,
    sc: &mut FlexMulScratch,
) {
    let nflex = mjsize_usize(model.nflex);
    let end_flex = last.min(nflex);
    for f in first..end_flex {
        let is_cage = model.flex_interp[f] < 0;
        if model.flex_interp[f] > 0 || model.flex_rigid[f] || (!is_cage && model.flex_dim[f] != 2) {
            continue;
        }
        let Ok(bendingadr) = usize::try_from(model.flex_bendingadr[f]) else {
            continue;
        };
        let scale = s1 + s2 * eff_flex_damping(model, f);
        if scale == 0.0 {
            continue;
        }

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
        let m_base = &model.flex_bending[bendingadr + edgenum..];

        let has_cage_topo = is_cage && flex_cage_topo_model_into(model, f, true, &mut sc.cage_topo);
        let (fedge, fflap, eedges): (&[i32], &[i32], &[i32]) = if has_cage_topo {
            (
                &sc.cage_topo.topo.edge,
                &sc.cage_topo.topo.edgeflap,
                &sc.cage_topo.topo.elemedge,
            )
        } else {
            let eadr = idx(model.flex_edgeadr[f]);
            let eeadr = idx(model.flex_elemedgeadr[f]);
            (
                &model.flex_edge[2 * eadr..2 * (eadr + edgenum)],
                &model.flex_edgeflap[2 * eadr..2 * (eadr + edgenum)],
                &model.flex_elemedge[eeadr..eeadr + 3 * elemnum],
            )
        };

        let xpos: &[Real] = if is_cage {
            reuse_zero(&mut sc.xpos, 3 * vertnum);
            flex_gather_state(model, data, f, &mut sc.xpos, None);
            &sc.xpos
        } else {
            let vadr = idx(model.flex_vertadr[f]);
            &data.flexvert_xpos[3 * vadr..3 * (vadr + vertnum)]
        };

        reuse_zero(&mut sc.wvec, 3 * vertnum);
        reuse_zero(&mut sc.wres, 3 * vertnum);
        reuse_zero(&mut sc.gdotv, edgenum);
        reuse_zero(&mut sc.tau, edgenum);

        if is_cage {
            flex_node_gather(model, data, f, &mut sc.wvec, vec);
        } else {
            flex_gather_with_scratch(model, data, f, &mut sc.wvec, vec, &mut sc.node_buf);
        }

        for e in 0..edgenum {
            if fflap[2 * e + 1] == -1 {
                continue;
            }
            let v = [
                idx(fedge[2 * e]),
                idx(fedge[2 * e + 1]),
                idx(fflap[2 * e]),
                idx(fflap[2 * e + 1]),
            ];
            let mut grad = [[0.0 as Real; 3]; 4];
            if dihedral_angle_grad(
                &slice3(xpos, 3 * v[0]),
                &slice3(xpos, 3 * v[1]),
                &slice3(xpos, 3 * v[2]),
                &slice3(xpos, 3 * v[3]),
                &mut grad,
            )
            .is_none()
            {
                continue;
            }
            let mut gv: Real = 0.0;
            for i in 0..4 {
                gv += dot3(&grad[i], &slice3(&sc.wvec, 3 * v[i]));
            }
            sc.gdotv[e] = gv;
        }

        for t in 0..elemnum {
            let mt = &m_base[MJ_SHELL_BEND_SIZE * t..MJ_SHELL_BEND_SIZE * (t + 1)];
            let e0 = idx(eedges[3 * t]);
            let e1 = idx(eedges[3 * t + 1]);
            let e2 = idx(eedges[3 * t + 2]);
            let (q0, q1, q2) = (sc.gdotv[e0], sc.gdotv[e1], sc.gdotv[e2]);
            sc.tau[e0] += (mt[0] * q0 + mt[1] * q1) + mt[2] * q2;
            sc.tau[e1] += (mt[1] * q0 + mt[3] * q1) + mt[4] * q2;
            sc.tau[e2] += (mt[2] * q0 + mt[4] * q1) + mt[5] * q2;
        }

        for e in 0..edgenum {
            let te = sc.tau[e];
            if te == 0.0 || fflap[2 * e + 1] == -1 {
                continue;
            }
            let v = [
                idx(fedge[2 * e]),
                idx(fedge[2 * e + 1]),
                idx(fflap[2 * e]),
                idx(fflap[2 * e + 1]),
            ];
            let mut grad = [[0.0 as Real; 3]; 4];
            if dihedral_angle_grad(
                &slice3(xpos, 3 * v[0]),
                &slice3(xpos, 3 * v[1]),
                &slice3(xpos, 3 * v[2]),
                &slice3(xpos, 3 * v[3]),
                &mut grad,
            )
            .is_none()
            {
                continue;
            }
            for i in 0..4 {
                let base = 3 * v[i];
                sc.wres[base] += grad[i][0] * te;
                sc.wres[base + 1] += grad[i][1] * te;
                sc.wres[base + 2] += grad[i][2] * te;
            }
        }

        if is_cage {
            flex_node_scatter(model, data, f, res, &sc.wres, scale);
        } else {
            flex_scatter_with_scratch(model, data, f, res, &sc.wres, scale, &mut sc.node_buf);
        }
    }
}

/// Accumulate `res += (s1 + s2 * damping) * K_bend * vec` for standard 2D shell and shrink-wrapped
/// cage flexes in `[first, last)` (`mjd_flexBend_mulRange`).
pub fn flex_bend_mul_range(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    s1: Real,
    s2: Real,
    first: usize,
    last: usize,
) {
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        flex_bend_mul_range_with_scratch(
            model,
            data,
            res,
            vec,
            s1,
            s2,
            first,
            last,
            &mut sc.flex_mul,
        );
    });
}

/// Precompute dihedral gradients for all interior edges of a 2D shell or shrink-wrapped cage
/// (`shellBendEdgeGrads`).
fn shell_bend_edge_grads(
    xpos: &[Real],
    edgenum: usize,
    fedge: &[i32],
    fflap: &[i32],
    grads: &mut [[[Real; 3]; 4]],
    valid: &mut [bool],
) {
    for e in 0..edgenum {
        valid[e] = false;
        if fflap[2 * e + 1] == -1 {
            continue;
        }
        let mut grad = [[0.0 as Real; 3]; 4];
        if dihedral_angle_grad(
            &slice3(xpos, 3 * idx(fedge[2 * e])),
            &slice3(xpos, 3 * idx(fedge[2 * e + 1])),
            &slice3(xpos, 3 * idx(fflap[2 * e])),
            &slice3(xpos, 3 * idx(fflap[2 * e + 1])),
            &mut grad,
        )
        .is_none()
        {
            continue;
        }
        valid[e] = true;
        grads[e] = grad;
    }
}

/// Build local gradient `g_mat` and `M_T * G` (`mg_mat`) for triangle `t`'s up-to-6-vertex bending
/// patch (`shellBendTriPatch`).
fn shell_bend_tri_patch(
    elem: &[i32; 3],
    eedge: &[i32; 3],
    fedge: &[i32],
    fflap: &[i32],
    grads: &[[[Real; 3]; 4]],
    valid: &[bool],
    mt: &[Real],
    patch: &mut [i32; 6],
    g_mat: &mut [[[Real; 3]; 6]; 3],
    mg_mat: &mut [[[Real; 3]; 6]; 3],
) -> usize {
    if is_zero(&mt[..6]) {
        return 0;
    }
    let np = shell_bend_patch(elem, eedge, fflap, patch);
    *g_mat = [[[0.0; 3]; 6]; 3];
    let mut any = false;
    for k in 0..3 {
        let ei = idx(eedge[k]);
        if !valid[ei] {
            continue;
        }
        let f0 = fflap[2 * ei];
        let f1 = fflap[2 * ei + 1];
        if f0 != elem[k] && f1 != elem[k] {
            continue;
        }
        let ev = [fedge[2 * ei], fedge[2 * ei + 1], f0, f1];
        let g = &grads[ei];
        for a in 0..4 {
            for p in 0..np {
                if patch[p] == ev[a] {
                    add_to3(&mut g_mat[k][p], &g[a]);
                    break;
                }
            }
        }
        any = true;
    }
    if !any {
        return 0;
    }
    for p in 0..np {
        for c in 0..3 {
            let (g0, g1, g2) = (g_mat[0][p][c], g_mat[1][p][c], g_mat[2][p][c]);
            mg_mat[0][p][c] = (mt[0] * g0 + mt[1] * g1) + mt[2] * g2;
            mg_mat[1][p][c] = (mt[1] * g0 + mt[3] * g1) + mt[4] * g2;
            mg_mat[2][p][c] = (mt[2] * g0 + mt[4] * g1) + mt[5] * g2;
        }
    }
    np
}

/// Accumulate `res += (s1 + s2 * damping) * K_bend * vec` across all standard 2D shell and
/// shrink-wrapped cage flexes (`mjd_flexBend_mul`).
pub fn flex_bend_mul(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    s1: Real,
    s2: Real,
) {
    flex_bend_mul_range(model, data, res, vec, s1, s2, 0, mjsize_usize(model.nflex));
}

/// Evaluate `Wk` and `Wd` (`9 * nhinge` each, concatenated into `18 * nhinge`) for all hinges of
/// a 1D `DER` rod chain into `w`, returning `false` if flex `f` is not handled by `rod_chain`
/// (`rodChainWeights`).
fn rod_chain_weights_into(
    model: &MjModel,
    data: &MjData,
    f: usize,
    s1: Real,
    s2: Real,
    w: &mut Vec<Real>,
    work: &mut RodChainWork,
) -> bool {
    let badr = idx(model.flex_bendingadr[f]);
    let b = &model.flex_bending[badr..];
    let nhinge_i = real_to_i32(b[0]);
    if nhinge_i <= 0 || b[1 + 3] >= 0.0 {
        return false;
    }
    let nhinge = idx(nhinge_i);
    reuse_zero(w, 18 * nhinge);
    let (wk_part, wd_part) = w.split_at_mut(9 * nhinge);
    let want_wk = s1 != 0.0;
    let want_wd = s2 != 0.0 && eff_flex_damping(model, f) != 0.0;
    rod_chain_with_scratch(
        model,
        data,
        f,
        None,
        None,
        None,
        if want_wk { Some(wk_part) } else { None },
        if want_wd { Some(wd_part) } else { None },
        None,
        None,
        work,
    )
}

/// Evaluate Jacobian `j_out` (`nvrt x 3*nvrt`) and weight `w_out = s1*Wk + s2*damping*Wd` of 1D
/// rod hinge `h` of flex `f`, returning `Some(nvrt)` (`3` or `4`) or `None` when degenerate
/// (`rodHingeWeight`).
fn rod_hinge_weight(
    model: &MjModel,
    data: &MjData,
    f: usize,
    h: usize,
    s1: Real,
    s2: Real,
    chain: Option<&[Real]>,
    has_twist: bool,
    v: &mut [usize; 4],
    j_out: &mut [Real; 48],
    w_out: &mut [Real; 16],
) -> Option<usize> {
    let badr = idx(model.flex_bendingadr[f]);
    let hinge = &model.flex_bending[badr + 1 + MJ_ROD_HINGE_SIZE * h..];
    let vadr = idx(model.flex_vertadr[f]);
    let xpos = &data.flexvert_xpos[3 * vadr..];
    let n = rod_hinge_vert(hinge);
    for i in 0..n {
        v[i] = idx(real_to_i32(hinge[i]));
    }
    let sd = s2 * eff_flex_damping(model, f);

    if n == 3 {
        let mut kb = [0.0 as Real; 3];
        let mut j27 = [0.0 as Real; 27];
        if !rod_hinge(
            &slice3(xpos, 3 * v[0]),
            &slice3(xpos, 3 * v[1]),
            &slice3(xpos, 3 * v[2]),
            &mut kb,
            Some(&mut j27),
        ) {
            return None;
        }
        j_out[..27].copy_from_slice(&j27);

        if let Some(ch) = chain {
            let nhinge = idx(real_to_i32(model.flex_bending[badr]));
            for i in 0..9 {
                let term_k = if s1 == 0.0 { 0.0 } else { s1 * ch[9 * h + i] };
                let term_d = if sd == 0.0 {
                    0.0
                } else {
                    sd * ch[9 * nhinge + 9 * h + i]
                };
                w_out[i] = term_k + term_d;
            }
            return Some(3);
        }

        let mut wk9 = [0.0 as Real; 9];
        let mut wd9 = [0.0 as Real; 9];
        let kb0 = rod_single_kb0(model, data, f, hinge, has_twist);
        rod_hinge_weights(None, Some(&mut wk9), Some(&mut wd9), &kb, hinge[4], kb0);
        for i in 0..9 {
            w_out[i] = s1 * wk9[i] + sd * wd9[i];
        }
        Some(3)
    } else {
        let mut om = [0.0 as Real; 4];
        if !rod_pair(
            &slice3(xpos, 3 * v[0]),
            &slice3(xpos, 3 * v[1]),
            &slice3(xpos, 3 * v[2]),
            &slice3(xpos, 3 * v[3]),
            &mut om,
            Some(j_out),
        ) {
            return None;
        }
        let prm = rod_pair_prm(model, data, f, h, hinge, has_twist);
        let mut wk16 = [0.0 as Real; 16];
        let mut wd16 = [0.0 as Real; 16];
        rod_pair_weights(
            None,
            Some(&mut wk16),
            Some(&mut wd16),
            &om,
            hinge[4],
            hinge[5],
            &prm,
        );
        for i in 0..16 {
            w_out[i] = s1 * wk16[i] + sd * wd16[i];
        }
        Some(4)
    }
}

/// Evaluate vertex Bishop-twist row `j_psi` (`1x9`) and scaled weight `(s1 + s2*damp) * 2 * kt`
/// for `DER` hinge `h` (`rodHingeTorsionRow`).
fn rod_hinge_torsion_row(
    model: &MjModel,
    data: &MjData,
    f: usize,
    h: usize,
    s1: Real,
    s2: Real,
    has_chain: bool,
    j_psi: &mut [Real; 9],
) -> Real {
    if !has_chain {
        return 0.0;
    }
    let badr = idx(model.flex_bendingadr[f]);
    let hinge = &model.flex_bending[badr + 1 + MJ_ROD_HINGE_SIZE * h..];
    let kt = hinge[8];
    let scale = (s1 + s2 * eff_flex_damping(model, f)) * 2.0 * kt;
    if scale <= 0.0 {
        return 0.0;
    }
    let vadr = idx(model.flex_vertadr[f]);
    let xpos = &data.flexvert_xpos[3 * vadr..];
    let v0 = idx(real_to_i32(hinge[0]));
    let v1 = idx(real_to_i32(hinge[1]));
    let v2 = idx(real_to_i32(hinge[2]));
    let x0 = slice3(xpos, 3 * v0);
    let x1 = slice3(xpos, 3 * v1);
    let x2 = slice3(xpos, 3 * v2);
    let mut kb = [0.0 as Real; 3];
    if !rod_hinge(&x0, &x1, &x2, &mut kb, None) {
        return 0.0;
    }
    let e0 = sub3(&x1, &x0);
    let e1 = sub3(&x2, &x1);
    let l0 = norm3(&e0);
    let l1 = norm3(&e1);
    if l0 < MJ_MINVAL || l1 < MJ_MINVAL {
        return 0.0;
    }
    let inv0 = 0.5 / l0;
    let inv1 = 0.5 / l1;
    for c in 0..3 {
        j_psi[c] = -kb[c] * inv0;
        j_psi[3 + c] = kb[c] * (inv0 - inv1);
        j_psi[6 + c] = kb[c] * inv1;
    }
    scale
}

/// Evaluate world-space `3*nvrt x 3*nvrt` stiffness matrix `k_out` of 1D rod hinge `h` of flex
/// `f`, returning `Some(nvrt)` or `None` when degenerate (`rodHingeStiffness`).
fn rod_hinge_stiffness(
    model: &MjModel,
    data: &MjData,
    f: usize,
    h: usize,
    s1: Real,
    s2: Real,
    chain: Option<&[Real]>,
    has_twist: bool,
    v: &mut [usize; 4],
    k_out: &mut [Real; 144],
) -> Option<usize> {
    let mut j_mat = [0.0 as Real; 48];
    let mut w_mat = [0.0 as Real; 16];
    let n = rod_hinge_weight(
        model, data, f, h, s1, s2, chain, has_twist, v, &mut j_mat, &mut w_mat,
    )?;

    let cols = 3 * n;
    let mut wj = [0.0 as Real; 48];
    mul_mat_mat(
        &mut wj[..n * cols],
        &w_mat[..n * n],
        &j_mat[..n * cols],
        n,
        n,
        cols,
    );
    mul_mat_t_mat(
        &mut k_out[..cols * cols],
        &j_mat[..n * cols],
        &wj[..n * cols],
        n,
        cols,
        cols,
    );

    let mut j_psi = [0.0 as Real; 9];
    let wt = rod_hinge_torsion_row(model, data, f, h, s1, s2, chain.is_some(), &mut j_psi);
    if wt > 0.0 {
        for r in 0..9 {
            for c in 0..9 {
                k_out[9 * r + c] += wt * j_psi[r] * j_psi[c];
            }
        }
    }
    Some(n)
}

/// Matrix-free application `res += K_rod * vec` for 1D rod bending of flex `f` (`flexRodMul`).
fn flex_rod_mul(
    model: &MjModel,
    data: &MjData,
    f: usize,
    res: &mut [Real],
    vec: &[Real],
    s1: Real,
    s2: Real,
    sc: &mut FlexMulScratch,
) {
    let nvert = idx(model.flex_vertnum[f]);
    let badr = idx(model.flex_bendingadr[f]);
    let nhinge_i = real_to_i32(model.flex_bending[badr]);
    if nhinge_i <= 0 {
        return;
    }
    let nhinge = idx(nhinge_i);

    reuse_zero(&mut sc.wvec, 3 * nvert);
    reuse_zero(&mut sc.wres, 3 * nvert);
    flex_gather_with_scratch(model, data, f, &mut sc.wvec, vec, &mut sc.node_buf);

    let has_chain = rod_chain_weights_into(model, data, f, s1, s2, &mut sc.rod_w, &mut sc.rod_work);
    let chain = has_chain.then_some(sc.rod_w.as_slice());
    let has_twist = has_chain || rod_has_twist(model, f);

    for h in 0..nhinge {
        let mut v = [0_usize; 4];
        let mut j_mat = [0.0 as Real; 48];
        let mut w_mat = [0.0 as Real; 16];
        let Some(n) = rod_hinge_weight(
            model, data, f, h, s1, s2, chain, has_twist, &mut v, &mut j_mat, &mut w_mat,
        ) else {
            continue;
        };

        let mut u = [0.0 as Real; 4];
        let mut w = [0.0 as Real; 4];
        for r in 0..n {
            for i in 0..n {
                u[r] += dot3(
                    &slice3(&j_mat, 3 * n * r + 3 * i),
                    &slice3(&sc.wvec, 3 * v[i]),
                );
            }
        }
        mul_mat_vec(&mut w[..n], &w_mat[..n * n], &u[..n], n, n);

        for i in 0..n {
            for c in 0..3 {
                let mut sum: Real = 0.0;
                for r in 0..n {
                    sum += j_mat[3 * n * r + 3 * i + c] * w[r];
                }
                sc.wres[3 * v[i] + c] += sum;
            }
        }

        let mut j_psi = [0.0 as Real; 9];
        let wt = rod_hinge_torsion_row(model, data, f, h, s1, s2, has_chain, &mut j_psi);
        if wt > 0.0 {
            let mut dot_val: Real = 0.0;
            for i in 0..3 {
                dot_val += dot3(&slice3(&j_psi, 3 * i), &slice3(&sc.wvec, 3 * v[i]));
            }
            dot_val *= wt;
            for i in 0..3 {
                let base = 3 * v[i];
                sc.wres[base] += j_psi[3 * i] * dot_val;
                sc.wres[base + 1] += j_psi[3 * i + 1] * dot_val;
                sc.wres[base + 2] += j_psi[3 * i + 2] * dot_val;
            }
        }
    }

    flex_scatter_with_scratch(model, data, f, res, &sc.wres, 1.0, &mut sc.node_buf);
}

/// True when flex `f` carries 1D rod bending stiffness (`flexRod_active`).
#[inline]
fn flex_rod_active(model: &MjModel, f: usize) -> bool {
    model.flex_dim[f] == 1 && !model.flex_rigid[f] && model.flex_bendingadr[f] >= 0
}

fn flex_stretch_mul_range_with_scratch(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    s1: Real,
    s2: Real,
    first: usize,
    last: usize,
    sc: &mut FlexMulScratch,
) {
    let nflex = mjsize_usize(model.nflex);
    let end_flex = last.min(nflex);
    for f in first..end_flex {
        if flex_rod_active(model, f) {
            flex_rod_mul(model, data, f, res, vec, s1, s2, sc);
            continue;
        }

        let is_cage = model.flex_interp[f] < 0;
        if model.flex_interp[f] > 0
            || model.flex_rigid[f]
            || (!is_cage && model.flex_dim[f] < 2)
            || !flex_has_stiffness(model, f)
        {
            continue;
        }

        let scale = s1 + s2 * eff_flex_damping(model, f);
        if scale == 0.0 {
            continue;
        }

        if is_cage {
            let nnode = idx(model.flex_nodenum[f]);
            let ncg = flex_cage_edge_num(model, f);
            let _ = flex_cage_topo_model_into(model, f, true, &mut sc.cage_topo);
            reuse_zero(&mut sc.rest, ncg);
            flex_cage_edge_len0(model, f, &sc.cage_topo.topo.edge, ncg, &mut sc.rest);
            reuse_zero(&mut sc.xpos, 3 * nnode);
            reuse_zero(&mut sc.diag, 6 * nnode);
            reuse_zero(&mut sc.offdiag, 9 * ncg);
            reuse_zero(&mut sc.wvec, 3 * nnode);
            reuse_zero(&mut sc.wres, 3 * nnode);
            flex_gather_state(model, data, f, &mut sc.xpos, None);
            flex_node_gather(model, data, f, &mut sc.wvec, vec);
            flex_cage_hessian(
                model,
                data,
                f,
                &sc.xpos,
                &sc.cage_topo.topo,
                &sc.rest,
                &mut sc.diag,
                &mut sc.offdiag,
            );
            flex_cage_hessian_mul(
                model,
                f,
                &sc.cage_topo.topo.edge,
                ncg,
                &sc.diag,
                &sc.offdiag,
                &mut sc.wres,
                &sc.wvec,
                scale,
            );
            flex_node_scatter(model, data, f, res, &sc.wres, 1.0);
            continue;
        }

        let nvert = idx(model.flex_vertnum[f]);
        reuse_zero(&mut sc.wvec, 3 * nvert);
        reuse_zero(&mut sc.wres, 3 * nvert);
        flex_gather_with_scratch(model, data, f, &mut sc.wvec, vec, &mut sc.node_buf);
        flex_hessian(model, data, f);
        flex_hessian_mul(model, data, f, &mut sc.wres, &sc.wvec, scale);
        flex_scatter_with_scratch(model, data, f, res, &sc.wres, 1.0, &mut sc.node_buf);
    }
}

/// Accumulate `res += (s1 + s2 * damping) * K_stretch * vec` for standard and shrink-wrapped cage
/// flexes (and 1D rod bending) in `[first, last)` (`mjd_flexStretch_mulRange`).
pub fn flex_stretch_mul_range(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    s1: Real,
    s2: Real,
    first: usize,
    last: usize,
) {
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        flex_stretch_mul_range_with_scratch(
            model,
            data,
            res,
            vec,
            s1,
            s2,
            first,
            last,
            &mut sc.flex_mul,
        );
    });
}

/// Accumulate `res += (s1 + s2 * damping) * K_stretch * vec` across all standard and
/// shrink-wrapped cage flexes (`mjd_flexStretch_mul`).
pub fn flex_stretch_mul(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    vec: &[Real],
    s1: Real,
    s2: Real,
) {
    flex_stretch_mul_range(model, data, res, vec, s1, s2, 0, mjsize_usize(model.nflex));
}

// ------------------------- Flex predicates & passive flex contact law -------------------------

/// Return `true` when volumetric interpolated flex `f` is processed by [`flex_interp_mul`]
/// (`mjd_flexInterp_processed`).
#[must_use]
pub fn flex_interp_processed(model: &MjModel, f: usize) -> bool {
    if model.flex_interp[f] <= 0 {
        return false;
    }
    if model.flex_edgeequality[f] == 3 {
        return false;
    }
    !model.flex_rigid[f] && flex_has_stiffness(model, f)
}

/// Return `true` when every operator-processed volumetric interpolated flex can be assembled into
/// the simple `3`-`DoF` slider `CSR` fast path (`mjd_flexInterpAssemblable`).
#[must_use]
pub fn flex_interp_assemblable(model: &MjModel) -> bool {
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if !flex_interp_processed(model, f) {
            continue;
        }
        let nadr = idx(model.flex_nodeadr[f]);
        let nnum = idx(model.flex_nodenum[f]);
        for &bid_raw in &model.flex_nodebodyid[nadr..nadr + nnum] {
            let b = idx(model.body_weldid[idx(bid_raw)]);
            let dofnum = model.body_dofnum[b];
            if dofnum == 0 {
                continue;
            }
            if model.body_simple[b] != 2 || dofnum != 3 {
                return false;
            }
        }
    }
    true
}

/// Return `true` if any flex in `model` uses the passive contact path
/// (`mjd_flexPassiveContact_any`).
#[must_use]
pub fn flex_passive_contact_any(model: &MjModel) -> bool {
    let nflex = mjsize_usize(model.nflex);
    (0..nflex).any(|f| eff_flex_contact_possible(model, f))
}

/// Return `true` if any flex contributes assemblable implicit stiffness (`mjd_flexStiff_any`).
#[must_use]
pub fn flex_stiff_any(model: &MjModel, flg_interp: bool) -> bool {
    let nflex = mjsize_usize(model.nflex);
    for f in 0..nflex {
        if flg_interp && flex_interp_processed(model, f) {
            return true;
        }
        if flex_stiff_active_gen(model, f, true, true, false) {
            return true;
        }
    }
    false
}

/// Return `true` if flex `f` contributes implicit stiffness under `(flg_bend, flg_stretch,
/// flg_general)` (`mjd_flexStiff_activeGen`).
#[must_use]
pub fn flex_stiff_active_gen(
    model: &MjModel,
    f: usize,
    flg_bend: bool,
    flg_stretch: bool,
    flg_general: bool,
) -> bool {
    if flex_rod_active(model, f) {
        return flg_stretch && (flg_general || flex_simple(model, f));
    }
    if model.flex_interp[f] > 0
        || model.flex_rigid[f]
        || (model.flex_interp[f] == 0 && model.flex_dim[f] < 2)
        || (!flg_general && !flex_simple(model, f))
    {
        return false;
    }
    let bend = flg_bend && model.flex_bendingadr[f] >= 0;
    let stretch = flg_stretch && flex_has_stiffness(model, f);
    bend || stretch
}

/// Return `true` if simple standard flex `f` contributes implicit stiffness under `(flg_bend,
/// flg_stretch)` (`mjd_flexStiff_active`).
#[must_use]
pub fn flex_stiff_active(model: &MjModel, f: usize, flg_bend: bool, flg_stretch: bool) -> bool {
    flex_stiff_active_gen(model, f, flg_bend, flg_stretch, false)
}

/// Optimal slack variable `s = max(0, gap - lam / k)` of the passive flex contact law
/// (`mjd_flexContactSlack`).
///
/// Evaluates `lam / k` as `0` when `lam == 0` so massless pairs (`k == 0`) produce zero force
/// rather than `NaN`.
#[inline]
#[must_use]
pub fn flex_contact_slack(k: Real, gap: Real, lam: Real) -> Real {
    let t = gap - if lam == 0.0 { 0.0 } else { lam / k };
    if t > 0.0 { t } else { 0.0 }
}

/// Residual `gap - s - lam / k` of the passive flex contact law (`mjd_flexContactResidual`).
#[inline]
#[must_use]
pub fn flex_contact_residual(k: Real, gap: Real, s: Real, lam: Real) -> Real {
    gap - s - if lam == 0.0 { 0.0 } else { lam / k }
}

/// Lagged Coulomb friction coefficient `min(mu * fn_val / max(vt, MJ_FLEXCONTACT_VSLIP), cmax)` of
/// the passive flex contact law (`mjd_flexContactFriction`).
#[inline]
#[must_use]
pub fn flex_contact_friction(mu: Real, fn_val: Real, vt: Real, cmax: Real) -> Real {
    if mu <= 0.0 || fn_val <= 0.0 {
        return 0.0;
    }
    mju_min(mu * fn_val / mju_max(vt, MJ_FLEXCONTACT_VSLIP), cmax)
}

/// Point mass of `body` when welded to a `3`-`DoF` body, or `0` otherwise (`flexBodyMass`).
#[inline]
fn flex_body_mass(model: &MjModel, data: &MjData, body: i32) -> Real {
    if body < 0 {
        return 0.0;
    }
    let b = idx(model.body_weldid[idx(body)]);
    if model.body_dofnum[b] != 3 {
        return 0.0;
    }
    let da = idx(model.body_dofadr[b]);
    let diag_idx = idx(model.M_rowadr[da]) + idx(model.M_rownnz[da]) - 1;
    data.M[diag_idx]
}

/// Point mass of global flex vertex `gv`, or `0` when pinned (`mjd_flexVertMass`).
#[inline]
#[must_use]
pub fn flex_vert_mass(model: &MjModel, data: &MjData, gv: usize) -> Real {
    flex_body_mass(model, data, model.flex_vertbodyid[gv])
}

/// Per-flex passive contact stiffness scale: dynamic `3`-`DoF` node count for interpolated flexes,
/// or total dynamic `3`-`DoF` vertex mass for standard flexes (`mjd_flexContactScale`).
#[must_use]
pub fn flex_contact_scale(model: &MjModel, data: &MjData, f: usize) -> Real {
    if model.flex_interp[f] != 0 {
        let nstart = idx(model.flex_nodeadr[f]);
        let nnum = idx(model.flex_nodenum[f]);
        let mut ndyn = 0_usize;
        for &b in &model.flex_nodebodyid[nstart..nstart + nnum] {
            if b >= 0 && model.body_dofnum[idx(model.body_weldid[idx(b)])] == 3 {
                ndyn += 1;
            }
        }
        return usize_to_real(ndyn);
    }

    let vstart = idx(model.flex_vertadr[f]);
    let vnum = idx(model.flex_vertnum[f]);
    let mut mass: Real = 0.0;
    for j in 0..vnum {
        mass += flex_vert_mass(model, data, vstart + j);
    }
    mass
}

/// Return `true` when contacts `a` and `b` belong to the same colliding pair/entity
/// (`sameContactPair`).
#[inline]
fn same_contact_pair(a: &MjContact, b: &MjContact) -> bool {
    a.geom[0] == b.geom[0]
        && a.geom[1] == b.geom[1]
        && a.flex[0] == b.flex[0]
        && a.flex[1] == b.flex[1]
        && a.elem[0] == b.elem[0]
        && a.elem[1] == b.elem[1]
        && a.vert[0] == b.vert[0]
        && a.vert[1] == b.vert[1]
}

/// Count contacts in `data.contact[..ncon]` sharing `con`'s pair and `exclude` state
/// (`contactPairMultiplicity`).
fn contact_pair_multiplicity(data: &MjData, con: &MjContact) -> usize {
    let ncon = usize::try_from(data.ncon.max(0)).unwrap_or(0);
    if ncon <= 1 || data.contact.len() < ncon {
        return 1;
    }
    let contacts = &data.contact[..ncon];
    let Some(con_idx) = contacts
        .iter()
        .position(|c| core::ptr::eq(c, con))
        .or_else(|| contacts.iter().position(|c| c == con))
    else {
        return 1;
    };

    let mut count = 1_usize;
    let mut j = con_idx;
    while j > 0 {
        j -= 1;
        if !same_contact_pair(&contacts[j], con) {
            break;
        }
        if contacts[j].exclude == con.exclude {
            count += 1;
        }
    }
    for item in &contacts[con_idx + 1..] {
        if !same_contact_pair(item, con) {
            break;
        }
        if item.exclude == con.exclude {
            count += 1;
        }
    }
    count
}

/// Contact quadrature weight of flex `f` at `side` (`0` or `1`) of `con` (`flexContactWeight`).
fn flex_contact_weight(model: &MjModel, con: &MjContact, side: usize, f: usize) -> Real {
    if con.vert[side] >= 0 {
        let w = model.flexvert_weight0[idx(model.flex_vertadr[f]) + idx(con.vert[side])];
        if w > 0.0 {
            return w;
        }
    } else if con.elem[side] >= 0 {
        let w = model.flexelem_weight0[idx(model.flex_elemadr[f]) + idx(con.elem[side])];
        if w > 0.0 {
            return w;
        }
    }
    let vnum = idx(model.flex_vertnum[f]);
    if vnum > 0 {
        1.0 / usize_to_real(vnum)
    } else {
        1.0
    }
}

/// Compute the passive flex contact stiffness `k = MJ_FLEXCONTACT_OMEGA2 * m_min / mult` for
/// contact `con` (`mjd_flexContactStiffness`).
#[must_use]
pub fn flex_contact_stiffness(
    model: &MjModel,
    data: &MjData,
    con: &MjContact,
    flex_scale: Option<&[Real]>,
    side_nb: Option<&[i32; 2]>,
    side_bid: Option<[&[i32]; 2]>,
    side_bw: Option<[&[Real]; 2]>,
) -> Real {
    let mut mmin: Real = 0.0;
    for side in 0..2 {
        let f_raw = con.flex[side];
        if f_raw < 0 {
            let g_raw = con.geom[side];
            if g_raw >= 0 {
                let g = idx(g_raw);
                let b = idx(model.geom_bodyid[g]);
                let bw = idx(model.body_weldid[b]);
                if model.body_dofnum[bw] > 0 {
                    let invw = model.body_invweight0[2 * b];
                    let mb = if invw > 0.0 {
                        1.0 / invw
                    } else {
                        model.body_subtreemass[bw]
                    };
                    if mb > 0.0 && (mmin == 0.0 || mb < mmin) {
                        mmin = mb;
                    }
                }
            }
            continue;
        }

        let f = idx(f_raw);
        if model.flex_interp[f] != 0 {
            let mut body_buf = [0_i32; MJ_MAX_FLEX_INTERP_W];
            let mut weight_buf = [0.0 as Real; MJ_MAX_FLEX_INTERP_W];
            let (nb, body, weight): (usize, &[i32], &[Real]) = match (side_nb, side_bid, side_bw) {
                (Some(snb), Some(sbid), Some(sbw)) if snb[side] >= 0 => {
                    (idx(snb[side]), sbid[side], sbw[side])
                }
                _ => {
                    let n = contact_body_weight(
                        model,
                        data,
                        con,
                        side,
                        &mut body_buf,
                        Some(&mut weight_buf),
                    );
                    (n, &body_buf, &weight_buf)
                }
            };
            let mut inv_m: Real = 0.0;
            for j in 0..nb {
                let mb = flex_body_mass(model, data, body[j]);
                if mb > 0.0 {
                    inv_m += weight[j] * weight[j] / mb;
                }
            }
            if inv_m > 0.0 {
                let ndyn =
                    flex_scale.map_or_else(|| flex_contact_scale(model, data, f), |fs| fs[f]);
                let w = flex_contact_weight(model, con, side, f);
                let meff = (ndyn * w) / inv_m;
                if meff > 0.0 && (mmin == 0.0 || meff < mmin) {
                    mmin = meff;
                }
            }
            continue;
        }

        let vadr = idx(model.flex_vertadr[f]);
        let mut has_dyn = false;
        if con.vert[side] >= 0 {
            has_dyn = flex_vert_mass(model, data, vadr + idx(con.vert[side])) > 0.0;
        } else if con.elem[side] >= 0 {
            let nvrt = idx(model.flex_dim[f]) + 1;
            let ebase = idx(model.flex_elemdataadr[f]) + nvrt * idx(con.elem[side]);
            for &ev in &model.flex_elem[ebase..ebase + nvrt] {
                if flex_vert_mass(model, data, vadr + idx(ev)) > 0.0 {
                    has_dyn = true;
                    break;
                }
            }
        }
        if has_dyn {
            let mdyn = flex_scale.map_or_else(|| flex_contact_scale(model, data, f), |fs| fs[f]);
            let w = flex_contact_weight(model, con, side, f);
            let meff = mdyn * w;
            if meff > 0.0 && (mmin == 0.0 || meff < mmin) {
                mmin = meff;
            }
        }
    }

    if mmin > 0.0 {
        let mult = contact_pair_multiplicity(data, con);
        if mult > 1 {
            mmin /= usize_to_real(mult);
        }
    }
    MJ_FLEXCONTACT_OMEGA2 * mmin
}

// ------------------------- Flex implicit stiffness CSR assemblers -------------------------

/// Output buffer mode for two-phase caller slices vs single-pass arena-backed `CSR` assembly.
enum StiffCsrOut<'a> {
    Caller {
        colind: Option<&'a mut [i32]>,
        val: Option<&'a mut [Real]>,
    },
    Arena {
        colind: &'a mut Vec<i32>,
        val: &'a mut Vec<Real>,
    },
}

/// Branchless binary search for neighbor slot `sj` in sorted `neigh[nadr[si]..nadr[si + 1]]`
/// (`flexStiffFindBlock`).
#[inline]
fn flex_stiff_find_block(neigh: &[i32], nadr: &[usize], si: usize, sj: i32) -> usize {
    let start = nadr[si];
    let mut base = start;
    let mut len = nadr[si + 1] - start;
    while len > 1 {
        let half = len >> 1;
        if neigh[base + half] <= sj {
            base += half;
        }
        len -= half;
    }
    base - start
}

/// Accumulate scaled `3x3` block `h` (or `h^T` when `trans` is `true`), optionally rotated via
/// `R_i^T * h * R_j`, into three `CSR` row offsets `off0`, `off1`, `off2` of `val`
/// (`flexAddRotBlock3x3`).
#[inline]
#[allow(clippy::float_cmp)]
fn flex_add_rot_block_3x3(
    val: &mut [Real],
    off0: usize,
    off1: usize,
    off2: usize,
    h: &[Real; 9],
    r_i: &[Real; 9],
    r_j: &[Real; 9],
    eye: bool,
    scale: Real,
    trans: bool,
) {
    if eye {
        if trans {
            if scale == 1.0 {
                val[off0] += h[0];
                val[off0 + 1] += h[3];
                val[off0 + 2] += h[6];
                val[off1] += h[1];
                val[off1 + 1] += h[4];
                val[off1 + 2] += h[7];
                val[off2] += h[2];
                val[off2 + 1] += h[5];
                val[off2 + 2] += h[8];
            } else {
                val[off0] += scale * h[0];
                val[off0 + 1] += scale * h[3];
                val[off0 + 2] += scale * h[6];
                val[off1] += scale * h[1];
                val[off1 + 1] += scale * h[4];
                val[off1 + 2] += scale * h[7];
                val[off2] += scale * h[2];
                val[off2 + 1] += scale * h[5];
                val[off2 + 2] += scale * h[8];
            }
        } else if scale == 1.0 {
            val[off0] += h[0];
            val[off0 + 1] += h[1];
            val[off0 + 2] += h[2];
            val[off1] += h[3];
            val[off1 + 1] += h[4];
            val[off1 + 2] += h[5];
            val[off2] += h[6];
            val[off2 + 1] += h[7];
            val[off2 + 2] += h[8];
        } else {
            val[off0] += scale * h[0];
            val[off0 + 1] += scale * h[1];
            val[off0 + 2] += scale * h[2];
            val[off1] += scale * h[3];
            val[off1 + 1] += scale * h[4];
            val[off1 + 2] += scale * h[5];
            val[off2] += scale * h[6];
            val[off2 + 1] += scale * h[7];
            val[off2 + 2] += scale * h[8];
        }
        return;
    }

    let src: [Real; 9] = if trans {
        [h[0], h[3], h[6], h[1], h[4], h[7], h[2], h[5], h[8]]
    } else {
        *h
    };
    let tmp = mul_mat_mat3(&src, r_j);
    let blkd = mul_mat_t_mat3(r_i, &tmp);
    if scale == 1.0 {
        val[off0] += blkd[0];
        val[off0 + 1] += blkd[1];
        val[off0 + 2] += blkd[2];
        val[off1] += blkd[3];
        val[off1 + 1] += blkd[4];
        val[off1 + 2] += blkd[5];
        val[off2] += blkd[6];
        val[off2 + 1] += blkd[7];
        val[off2 + 2] += blkd[8];
    } else {
        val[off0] += blkd[0] * scale;
        val[off0 + 1] += blkd[1] * scale;
        val[off0 + 2] += blkd[2] * scale;
        val[off1] += blkd[3] * scale;
        val[off1 + 1] += blkd[4] * scale;
        val[off1 + 2] += blkd[5] * scale;
        val[off2] += blkd[6] * scale;
        val[off2 + 1] += blkd[7] * scale;
        val[off2 + 2] += blkd[8] * scale;
    }
}

/// Scatter one volumetric interpolated element's `K_rot` blocks into simple `3`-`DoF` `CSR`
/// (`flexScatterInterpElemSimple`).
fn flex_scatter_interp_elem_simple(
    data: &MjData,
    val: &mut [Real],
    rowadr: &[i32],
    nadr: &[usize],
    neigh: &[i32],
    vdof: &[usize],
    slot_eye: &[bool],
    nslot: &[i32],
    kb: &[Real],
    iscale: Real,
    npe: usize,
    gindices: &[usize; FLEX_MAX_NPE],
    na: usize,
) {
    let dim_e = 3 * npe;
    let mut sidx = [-1_i32; FLEX_MAX_NPE];
    let mut cell_eye = true;
    let mut sorted = true;
    let mut prev_s = -1_i32;
    for n in 0..npe {
        let s = nslot[na + gindices[n]];
        sidx[n] = s;
        if s >= 0 {
            if !slot_eye[idx(s)] {
                cell_eye = false;
            }
            if s < prev_s {
                sorted = false;
            }
            prev_s = s;
        }
    }

    if cell_eye {
        for i in 0..npe {
            let si_raw = sidx[i];
            if si_raw < 0 {
                continue;
            }
            let si = idx(si_raw);
            let dsi = vdof[si];
            let r0 = idx(rowadr[dsi]);
            let r1 = idx(rowadr[dsi + 1]);
            let r2 = idx(rowadr[dsi + 2]);
            let k0 = &kb[(3 * i) * dim_e..(3 * i + 1) * dim_e];
            let k1 = &kb[(3 * i + 1) * dim_e..(3 * i + 2) * dim_e];
            let k2 = &kb[(3 * i + 2) * dim_e..(3 * i + 3) * dim_e];
            if sorted {
                let nb = &neigh[nadr[si]..nadr[si + 1]];
                let mut pos = 0_usize;
                for j in 0..npe {
                    let sj = sidx[j];
                    if sj < 0 {
                        continue;
                    }
                    while nb[pos] < sj {
                        pos += 1;
                    }
                    let p3 = 3 * pos;
                    let c = 3 * j;
                    val[r0 + p3] += iscale * k0[c];
                    val[r0 + p3 + 1] += iscale * k0[c + 1];
                    val[r0 + p3 + 2] += iscale * k0[c + 2];
                    val[r1 + p3] += iscale * k1[c];
                    val[r1 + p3 + 1] += iscale * k1[c + 1];
                    val[r1 + p3 + 2] += iscale * k1[c + 2];
                    val[r2 + p3] += iscale * k2[c];
                    val[r2 + p3 + 1] += iscale * k2[c + 1];
                    val[r2 + p3 + 2] += iscale * k2[c + 2];
                }
            } else {
                for j in 0..npe {
                    let sj = sidx[j];
                    if sj < 0 {
                        continue;
                    }
                    let p3 = 3 * flex_stiff_find_block(neigh, nadr, si, sj);
                    let c = 3 * j;
                    val[r0 + p3] += iscale * k0[c];
                    val[r0 + p3 + 1] += iscale * k0[c + 1];
                    val[r0 + p3 + 2] += iscale * k0[c + 2];
                    val[r1 + p3] += iscale * k1[c];
                    val[r1 + p3 + 1] += iscale * k1[c + 1];
                    val[r1 + p3 + 2] += iscale * k1[c + 2];
                    val[r2 + p3] += iscale * k2[c];
                    val[r2 + p3 + 1] += iscale * k2[c + 1];
                    val[r2 + p3 + 2] += iscale * k2[c + 2];
                }
            }
        }
        return;
    }

    for i in 0..npe {
        let si_raw = sidx[i];
        if si_raw < 0 {
            continue;
        }
        let si = idx(si_raw);
        let eye_i = slot_eye[si];
        let dsi = vdof[si];
        let r0 = idx(rowadr[dsi]);
        let r1 = idx(rowadr[dsi + 1]);
        let r2 = idx(rowadr[dsi + 2]);
        let k0 = &kb[(3 * i) * dim_e..(3 * i + 1) * dim_e];
        let k1 = &kb[(3 * i + 1) * dim_e..(3 * i + 2) * dim_e];
        let k2 = &kb[(3 * i + 2) * dim_e..(3 * i + 3) * dim_e];
        let ci0 = slice3(&data.cdof, 6 * dsi + 3);
        let ci1 = slice3(&data.cdof, 6 * (dsi + 1) + 3);
        let ci2 = slice3(&data.cdof, 6 * (dsi + 2) + 3);
        let nb = &neigh[nadr[si]..nadr[si + 1]];
        let mut pos = 0_usize;
        for j in 0..npe {
            let sj_raw = sidx[j];
            if sj_raw < 0 {
                continue;
            }
            let sj = idx(sj_raw);
            let p3 = if sorted {
                while nb[pos] < sj_raw {
                    pos += 1;
                }
                3 * pos
            } else {
                3 * flex_stiff_find_block(neigh, nadr, si, sj_raw)
            };
            let c = 3 * j;
            if eye_i && slot_eye[sj] {
                val[r0 + p3] += k0[c] * iscale;
                val[r0 + p3 + 1] += k0[c + 1] * iscale;
                val[r0 + p3 + 2] += k0[c + 2] * iscale;
                val[r1 + p3] += k1[c] * iscale;
                val[r1 + p3 + 1] += k1[c + 1] * iscale;
                val[r1 + p3 + 2] += k1[c + 2] * iscale;
                val[r2 + p3] += k2[c] * iscale;
                val[r2 + p3 + 1] += k2[c + 1] * iscale;
                val[r2 + p3 + 2] += k2[c + 2] * iscale;
            } else {
                let dsj = vdof[sj];
                let cj0 = slice3(&data.cdof, 6 * dsj + 3);
                let cj1 = slice3(&data.cdof, 6 * (dsj + 1) + 3);
                let cj2 = slice3(&data.cdof, 6 * (dsj + 2) + 3);
                let jj: [Real; 9] = [
                    cj0[0], cj1[0], cj2[0], cj0[1], cj1[1], cj2[1], cj0[2], cj1[2], cj2[2],
                ];
                let sk00 = iscale * k0[c];
                let sk01 = iscale * k0[c + 1];
                let sk02 = iscale * k0[c + 2];
                let sk10 = iscale * k1[c];
                let sk11 = iscale * k1[c + 1];
                let sk12 = iscale * k1[c + 2];
                let sk20 = iscale * k2[c];
                let sk21 = iscale * k2[c + 1];
                let sk22 = iscale * k2[c + 2];

                let mut t0 = [0.0 as Real; 3];
                let mut t1 = [0.0 as Real; 3];
                let mut t2 = [0.0 as Real; 3];
                for col in 0..3 {
                    t0[col] = (sk00 * jj[col] + sk01 * jj[3 + col]) + sk02 * jj[6 + col];
                    t1[col] = (sk10 * jj[col] + sk11 * jj[3 + col]) + sk12 * jj[6 + col];
                    t2[col] = (sk20 * jj[col] + sk21 * jj[3 + col]) + sk22 * jj[6 + col];
                }
                for col in 0..3 {
                    val[r0 + p3 + col] += (ci0[0] * t0[col] + ci0[1] * t1[col]) + ci0[2] * t2[col];
                    val[r1 + p3 + col] += (ci1[0] * t0[col] + ci1[1] * t1[col]) + ci1[2] * t2[col];
                    val[r2 + p3 + col] += (ci2[0] * t0[col] + ci2[1] * t1[col]) + ci2[2] * t2[col];
                }
            }
        }
    }
}

/// Assemble simple `3`-`DoF` flex implicit stiffness into `DoF`-level `CSR`
/// (`flexStiffAssembleSimple`).
fn flex_stiff_assemble_simple(
    model: &MjModel,
    data: &mut MjData,
    rownnz: &mut [i32],
    mut rowadr: Option<&mut [i32]>,
    out: StiffCsrOut<'_>,
    s1: Real,
    s2: Real,
    flg_bend: bool,
    flg_stretch: bool,
    krot: Option<&[Real]>,
    pat: &mut StiffPatternScratch,
    val_sc: &mut StiffValScratch,
) -> Option<usize> {
    let nv = mjsize_usize(model.nv);
    let nflex = mjsize_usize(model.nflex);
    let nbody = mjsize_usize(model.nbody);

    reuse_fill(&mut pat.active, nflex, false);
    reuse_fill(
        &mut pat.interp_proc,
        if krot.is_some() { nflex } else { 0 },
        false,
    );
    let mut any_std = false;
    let mut any_cage = false;
    for f in 0..nflex {
        pat.active[f] = flex_stiff_active(model, f, flg_bend, flg_stretch);
        if pat.active[f] && model.flex_interp[f] == 0 {
            any_std = true;
        }
        if pat.active[f] && model.flex_interp[f] < 0 {
            any_cage = true;
        }
        if krot.is_some() {
            pat.interp_proc[f] = flex_interp_processed(model, f);
        }
    }

    reuse_fill(&mut pat.bodyslot, nbody, -1);
    for f in 0..nflex {
        if !pat.active[f] {
            continue;
        }
        if model.flex_interp[f] < 0 {
            let nstart = idx(model.flex_nodeadr[f]);
            let nnum = idx(model.flex_nodenum[f]);
            for &raw_b in &model.flex_nodebodyid[nstart..nstart + nnum] {
                if raw_b >= 0 {
                    let b = idx(model.body_weldid[idx(raw_b)]);
                    if model.body_dofnum[b] == 3 {
                        pat.bodyslot[b] = 1;
                    }
                }
            }
            continue;
        }
        let vstart = idx(model.flex_vertadr[f]);
        let vnum = idx(model.flex_vertnum[f]);
        for &raw_b in &model.flex_vertbodyid[vstart..vstart + vnum] {
            if raw_b >= 0 {
                let b = idx(model.body_weldid[idx(raw_b)]);
                if model.body_dofnum[b] == 3 {
                    pat.bodyslot[b] = 1;
                }
            }
        }
    }

    if krot.is_some() {
        for f in 0..nflex {
            if !pat.interp_proc[f] {
                continue;
            }
            let nstart = idx(model.flex_nodeadr[f]);
            let nnum = idx(model.flex_nodenum[f]);
            for &raw_b in &model.flex_nodebodyid[nstart..nstart + nnum] {
                if raw_b >= 0 {
                    let b = idx(model.body_weldid[idx(raw_b)]);
                    if model.body_dofnum[b] == 3 {
                        pat.bodyslot[b] = 1;
                    }
                }
            }
        }
    }

    let mut nvert = 0_usize;
    for slot in &mut pat.bodyslot {
        if *slot > 0 {
            *slot = to_i32(nvert);
            nvert += 1;
        }
    }

    if nvert == 0 {
        rownnz[..nv].fill(0);
        if let Some(ra) = rowadr {
            ra[..nv].fill(0);
        }
        if let StiffCsrOut::Arena { colind, val } = out {
            colind.clear();
            val.clear();
        }
        return Some(0);
    }

    let nflexvert = mjsize_usize(model.nflexvert);
    if any_std {
        reuse_fill(&mut pat.vslot, nflexvert, -1);
        for i in 0..nflexvert {
            let b = model.flex_vertbodyid[i];
            if b >= 0 {
                pat.vslot[i] = pat.bodyslot[idx(model.body_weldid[idx(b)])];
            }
        }
    }

    let nflexnode = mjsize_usize(model.nflexnode);
    if krot.is_some() || any_cage {
        reuse_fill(&mut pat.nslot, nflexnode, -1);
        for i in 0..nflexnode {
            let b = model.flex_nodebodyid[i];
            if b >= 0 {
                pat.nslot[i] = pat.bodyslot[idx(model.body_weldid[idx(b)])];
            }
        }
    }

    reuse_zero(&mut pat.vdof, nvert);
    reuse_zero(&mut pat.slotbody, nvert);
    for (b, &s_raw) in pat.bodyslot.iter().enumerate() {
        if s_raw >= 0 {
            let s = idx(s_raw);
            pat.slotbody[s] = b;
            pat.vdof[s] = idx(model.body_dofadr[b]);
        }
    }

    reuse_zero(&mut pat.ncand, nvert);
    reuse_fill(&mut pat.mark, nvert, -1);
    for f in 0..nflex {
        if !pat.active[f] {
            continue;
        }
        let is_cage = model.flex_interp[f] < 0;
        let dim = if is_cage { 2 } else { idx(model.flex_dim[f]) };
        let nvrt = dim + 1;
        let fslot: &[i32] = if is_cage {
            &pat.nslot[idx(model.flex_nodeadr[f])..]
        } else {
            &pat.vslot[idx(model.flex_vertadr[f])..]
        };

        if flex_rod_active(model, f) {
            let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
            let nhinge = idx(real_to_i32(b[0]).max(0));
            for h in 0..nhinge {
                let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..];
                let nr = rod_hinge_vert(hinge);
                for i in 0..nr {
                    let si = fslot[idx(real_to_i32(hinge[i]))];
                    if si >= 0 {
                        pat.ncand[idx(si)] += nr;
                    }
                }
            }
            continue;
        }

        let need_bend = flg_bend && dim == 2 && model.flex_bendingadr[f] >= 0;
        let need_stretch = flg_stretch && flex_has_stiffness(model, f);
        let has_cage_topo = is_cage
            && (need_bend || need_stretch)
            && flex_cage_topo_model_into(model, f, need_bend, &mut val_sc.cage_topo);

        if need_bend {
            let nt = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            let (elems, eedges, fflap): (&[i32], &[i32], &[i32]) = if has_cage_topo {
                (
                    &val_sc.cage_topo.topo.elem,
                    &val_sc.cage_topo.topo.elemedge,
                    &val_sc.cage_topo.topo.edgeflap,
                )
            } else {
                (
                    &model.flex_elem[idx(model.flex_elemdataadr[f])..],
                    &model.flex_elemedge[idx(model.flex_elemedgeadr[f])..],
                    &model.flex_edgeflap[2 * idx(model.flex_edgeadr[f])..],
                )
            };
            for t in 0..nt {
                let mut patch = [0_i32; 6];
                let np = shell_bend_patch(
                    &slice3_i32(elems, 3 * t),
                    &slice3_i32(eedges, 3 * t),
                    fflap,
                    &mut patch,
                );
                for &pv in &patch[..np] {
                    let si = fslot[idx(pv)];
                    if si >= 0 {
                        pat.ncand[idx(si)] += np;
                    }
                }
            }
        }

        if need_stretch {
            if has_cage_topo {
                let nelem = flex_cage_elem_num(model, f);
                for t in 0..nelem {
                    for i in 0..nvrt {
                        let si = fslot[idx(val_sc.cage_topo.topo.elem[3 * t + i])];
                        if si >= 0 {
                            pat.ncand[idx(si)] += nvrt;
                        }
                    }
                }
            } else {
                let ne_f = idx(model.flex_edgenum[f]);
                let fedge = &model.flex_edge[2 * idx(model.flex_edgeadr[f])..];
                let f_tag = to_i32(f);
                for e in 0..ne_f {
                    let sa = fslot[idx(fedge[2 * e])];
                    let sb = fslot[idx(fedge[2 * e + 1])];
                    if sa >= 0 && pat.mark[idx(sa)] != f_tag {
                        pat.mark[idx(sa)] = f_tag;
                        pat.ncand[idx(sa)] += 1;
                    }
                    if sb >= 0 && pat.mark[idx(sb)] != f_tag {
                        pat.mark[idx(sb)] = f_tag;
                        pat.ncand[idx(sb)] += 1;
                    }
                    if sa >= 0 && sb >= 0 && sa != sb {
                        pat.ncand[idx(sa)] += 1;
                        pat.ncand[idx(sb)] += 1;
                    }
                }
            }
        }
    }

    if krot.is_some() {
        for f in 0..nflex {
            if !pat.interp_proc[f] {
                continue;
            }
            let order_u = idx(model.flex_interp[f]);
            let cx = idx(model.flex_cellnum[3 * f]);
            let cy = idx(model.flex_cellnum[3 * f + 1]);
            let cz = idx(model.flex_cellnum[3 * f + 2]);
            let ny_g = cy * order_u + 1;
            let nz_g = cz * order_u + 1;
            let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
            let nelem_fe = cx * cy * cz;
            let elem_stride = 9 * npe * npe;
            let k_flex = &model.flex_stiffness[idx(model.flex_stiffnessadr[f])..];
            let na = idx(model.flex_nodeadr[f]);
            let mut gindices = [0_usize; FLEX_MAX_NPE];
            for fe in 0..nelem_fe {
                if k_flex[fe * elem_stride] == 0.0 {
                    continue;
                }
                flex_cell_node_indices(&mut gindices, order_u, cy, cz, ny_g, nz_g, fe);
                for &gn in &gindices[..npe] {
                    let si = pat.nslot[na + gn];
                    if si >= 0 {
                        pat.ncand[idx(si)] += npe;
                    }
                }
            }
        }
    }

    reuse_zero(&mut pat.cadr, nvert + 1);
    for s in 0..nvert {
        pat.cadr[s + 1] = pat.cadr[s] + pat.ncand[s];
    }
    reuse_zero(&mut pat.cand, pat.cadr[nvert].max(1));
    pat.ncand.fill(0);

    for f in 0..nflex {
        if !pat.active[f] {
            continue;
        }
        let is_cage = model.flex_interp[f] < 0;
        let dim = if is_cage { 2 } else { idx(model.flex_dim[f]) };
        let nvrt = dim + 1;
        let fslot: &[i32] = if is_cage {
            &pat.nslot[idx(model.flex_nodeadr[f])..]
        } else {
            &pat.vslot[idx(model.flex_vertadr[f])..]
        };

        if flex_rod_active(model, f) {
            let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
            let nhinge = idx(real_to_i32(b[0]).max(0));
            for h in 0..nhinge {
                let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..];
                let nr = rod_hinge_vert(hinge);
                for i in 0..nr {
                    let si = fslot[idx(real_to_i32(hinge[i]))];
                    if si < 0 {
                        continue;
                    }
                    let si_u = idx(si);
                    for j in 0..nr {
                        let sj = fslot[idx(real_to_i32(hinge[j]))];
                        if sj >= 0 {
                            pat.cand[pat.cadr[si_u] + pat.ncand[si_u]] = sj;
                            pat.ncand[si_u] += 1;
                        }
                    }
                }
            }
            continue;
        }

        let need_bend = flg_bend && dim == 2 && model.flex_bendingadr[f] >= 0;
        let need_stretch = flg_stretch && flex_has_stiffness(model, f);
        let has_cage_topo = is_cage
            && (need_bend || need_stretch)
            && flex_cage_topo_model_into(model, f, need_bend, &mut val_sc.cage_topo);

        if need_bend {
            let nt = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            let (elems, eedges, fflap): (&[i32], &[i32], &[i32]) = if has_cage_topo {
                (
                    &val_sc.cage_topo.topo.elem,
                    &val_sc.cage_topo.topo.elemedge,
                    &val_sc.cage_topo.topo.edgeflap,
                )
            } else {
                (
                    &model.flex_elem[idx(model.flex_elemdataadr[f])..],
                    &model.flex_elemedge[idx(model.flex_elemedgeadr[f])..],
                    &model.flex_edgeflap[2 * idx(model.flex_edgeadr[f])..],
                )
            };
            for t in 0..nt {
                let mut patch = [0_i32; 6];
                let mut ps = [0_i32; 6];
                let mut na = 0_usize;
                let np = shell_bend_patch(
                    &slice3_i32(elems, 3 * t),
                    &slice3_i32(eedges, 3 * t),
                    fflap,
                    &mut patch,
                );
                for &pv in &patch[..np] {
                    let s = fslot[idx(pv)];
                    if s >= 0 {
                        ps[na] = s;
                        na += 1;
                    }
                }
                for &si_raw in &ps[..na] {
                    let si = idx(si_raw);
                    let dst_start = pat.cadr[si] + pat.ncand[si];
                    pat.cand[dst_start..dst_start + na].copy_from_slice(&ps[..na]);
                    pat.ncand[si] += na;
                }
            }
        }

        if need_stretch {
            if has_cage_topo {
                let nelem = flex_cage_elem_num(model, f);
                for t in 0..nelem {
                    let vert = &val_sc.cage_topo.topo.elem[3 * t..3 * t + 3];
                    for i in 0..nvrt {
                        let si = fslot[idx(vert[i])];
                        if si < 0 {
                            continue;
                        }
                        let si_u = idx(si);
                        for j in 0..nvrt {
                            let sj = fslot[idx(vert[j])];
                            if sj >= 0 {
                                pat.cand[pat.cadr[si_u] + pat.ncand[si_u]] = sj;
                                pat.ncand[si_u] += 1;
                            }
                        }
                    }
                }
            } else {
                let ne_f = idx(model.flex_edgenum[f]);
                let tag = to_i32(f + nflex);
                let fedge = &model.flex_edge[2 * idx(model.flex_edgeadr[f])..];
                for e in 0..ne_f {
                    let sa = fslot[idx(fedge[2 * e])];
                    let sb = fslot[idx(fedge[2 * e + 1])];
                    if sa >= 0 && pat.mark[idx(sa)] != tag {
                        let sa_u = idx(sa);
                        pat.mark[sa_u] = tag;
                        pat.cand[pat.cadr[sa_u] + pat.ncand[sa_u]] = sa;
                        pat.ncand[sa_u] += 1;
                    }
                    if sb >= 0 && pat.mark[idx(sb)] != tag {
                        let sb_u = idx(sb);
                        pat.mark[sb_u] = tag;
                        pat.cand[pat.cadr[sb_u] + pat.ncand[sb_u]] = sb;
                        pat.ncand[sb_u] += 1;
                    }
                    if sa >= 0 && sb >= 0 && sa != sb {
                        let sa_u = idx(sa);
                        let sb_u = idx(sb);
                        pat.cand[pat.cadr[sa_u] + pat.ncand[sa_u]] = sb;
                        pat.ncand[sa_u] += 1;
                        pat.cand[pat.cadr[sb_u] + pat.ncand[sb_u]] = sa;
                        pat.ncand[sb_u] += 1;
                    }
                }
            }
        }
    }

    if krot.is_some() {
        for f in 0..nflex {
            if !pat.interp_proc[f] {
                continue;
            }
            let order_u = idx(model.flex_interp[f]);
            let cx = idx(model.flex_cellnum[3 * f]);
            let cy = idx(model.flex_cellnum[3 * f + 1]);
            let cz = idx(model.flex_cellnum[3 * f + 2]);
            let ny_g = cy * order_u + 1;
            let nz_g = cz * order_u + 1;
            let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
            let nelem_fe = cx * cy * cz;
            let elem_stride = 9 * npe * npe;
            let k_flex = &model.flex_stiffness[idx(model.flex_stiffnessadr[f])..];
            let na = idx(model.flex_nodeadr[f]);
            let mut gindices = [0_usize; FLEX_MAX_NPE];
            for fe in 0..nelem_fe {
                if k_flex[fe * elem_stride] == 0.0 {
                    continue;
                }
                flex_cell_node_indices(&mut gindices, order_u, cy, cz, ny_g, nz_g, fe);
                for i in 0..npe {
                    let si = pat.nslot[na + gindices[i]];
                    if si < 0 {
                        continue;
                    }
                    let si_u = idx(si);
                    for j in 0..npe {
                        let sj = pat.nslot[na + gindices[j]];
                        if sj >= 0 {
                            pat.cand[pat.cadr[si_u] + pat.ncand[si_u]] = sj;
                            pat.ncand[si_u] += 1;
                        }
                    }
                }
            }
        }
    }

    reuse_zero(&mut pat.nadr, nvert + 1);
    reuse_zero(&mut pat.neigh, pat.cadr[nvert].max(1));
    pat.mark.fill(-1);
    for s in 0..nvert {
        let s_tag = to_i32(s);
        let c = &pat.cand[pat.cadr[s]..pat.cadr[s] + pat.ncand[s]];
        let row_start = pat.nadr[s];
        let mut nn = 0_usize;
        for &v in c {
            let vu = idx(v);
            if pat.mark[vu] != s_tag {
                pat.mark[vu] = s_tag;
                pat.neigh[row_start + nn] = v;
                nn += 1;
            }
        }
        let nb_row = &mut pat.neigh[row_start..row_start + nn];
        for i in 1..nn {
            let key = nb_row[i];
            let mut j = i;
            while j > 0 && nb_row[j - 1] > key {
                nb_row[j] = nb_row[j - 1];
                j -= 1;
            }
            nb_row[j] = key;
        }
        pat.nadr[s + 1] = row_start + nn;
    }

    rownnz[..nv].fill(0);
    let mut nnz = 0_usize;
    for s in 0..nvert {
        let nn = pat.nadr[s + 1] - pat.nadr[s];
        let row_entries = to_i32(3 * nn);
        for k in 0..3 {
            rownnz[pat.vdof[s] + k] = row_entries;
        }
        nnz += 9 * nn;
    }
    let rowadr_ref: &[i32] = if let Some(ref mut ra) = rowadr {
        if nv > 0 {
            ra[0] = 0;
            for i in 1..nv {
                ra[i] = ra[i - 1] + rownnz[i - 1];
            }
        }
        &ra[..nv]
    } else {
        reuse_zero(&mut pat.local_rowadr, nv);
        for i in 1..nv {
            pat.local_rowadr[i] = pat.local_rowadr[i - 1] + rownnz[i - 1];
        }
        &pat.local_rowadr[..nv]
    };

    let (colind_slice, val_opt): (&mut [i32], Option<&mut [Real]>) = match out {
        StiffCsrOut::Caller { colind, val } => {
            let Some(ci) = colind else {
                return Some(nnz);
            };
            (ci, val)
        }
        StiffCsrOut::Arena { colind, val } => {
            colind.clear();
            val.clear();
            if nnz == 0 {
                return Some(0);
            }
            let saved_parena = data.arena.parena();
            let col_bytes = nnz.checked_mul(core::mem::size_of::<i32>())?;
            let val_bytes = nnz.checked_mul(core::mem::size_of::<Real>())?;
            if data
                .arena
                .alloc_arena(col_bytes, core::mem::align_of::<i32>())
                .is_err()
            {
                data.arena.truncate_arena(saved_parena);
                return None;
            }
            if data
                .arena
                .alloc_arena(val_bytes, core::mem::align_of::<Real>())
                .is_err()
            {
                data.arena.truncate_arena(saved_parena);
                return None;
            }
            colind.resize(nnz, 0);
            val.resize(nnz, 0.0);
            (&mut colind[..nnz], Some(&mut val[..nnz]))
        }
    };

    for s in 0..nvert {
        let nn = pat.nadr[s + 1] - pat.nadr[s];
        if nn == 0 {
            continue;
        }
        let d0 = pat.vdof[s];
        let a0 = idx(rowadr_ref[d0]);
        let a1 = idx(rowadr_ref[d0 + 1]);
        let a2 = idx(rowadr_ref[d0 + 2]);
        let nb_row = &pat.neigh[pat.nadr[s]..pat.nadr[s + 1]];
        for (j, &nb_s) in nb_row.iter().enumerate() {
            let cd = to_i32(pat.vdof[idx(nb_s)]);
            colind_slice[a0 + 3 * j] = cd;
            colind_slice[a0 + 3 * j + 1] = cd + 1;
            colind_slice[a0 + 3 * j + 2] = cd + 2;
        }
        colind_slice.copy_within(a0..a0 + 3 * nn, a1);
        colind_slice.copy_within(a0..a0 + 3 * nn, a2);
    }

    let Some(val_slice) = val_opt else {
        return Some(nnz);
    };
    val_slice[..nnz].fill(0.0);

    reuse_fill(&mut pat.slot_eye, nvert, false);
    for s in 0..nvert {
        pat.slot_eye[s] = cdof_slide_is_eye(&data.cdof, pat.vdof[s]);
    }
    let eye_mat: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    for f in 0..nflex {
        if !pat.active[f] {
            continue;
        }
        let scale = s1 + s2 * eff_flex_damping(model, f);
        if scale == 0.0 {
            continue;
        }

        if flex_rod_active(model, f) {
            let va = idx(model.flex_vertadr[f]);
            let has_chain = rod_chain_weights_into(
                model,
                data,
                f,
                s1,
                s2,
                &mut val_sc.rod_w,
                &mut val_sc.rod_work,
            );
            let chain = has_chain.then_some(val_sc.rod_w.as_slice());
            let has_twist = has_chain || rod_has_twist(model, f);
            let nhinge = idx(real_to_i32(model.flex_bending[idx(model.flex_bendingadr[f])]).max(0));
            for h in 0..nhinge {
                let mut v = [0_usize; 4];
                let mut k_mat = [0.0 as Real; 144];
                let Some(nr) = rod_hinge_stiffness(
                    model, data, f, h, s1, s2, chain, has_twist, &mut v, &mut k_mat,
                ) else {
                    continue;
                };
                let ndof = 3 * nr;
                for i in 0..nr {
                    let si_raw = pat.vslot[va + v[i]];
                    if si_raw < 0 {
                        continue;
                    }
                    let si = idx(si_raw);
                    let dsi = pat.vdof[si];
                    let bi = pat.slotbody[si];
                    let eye_i = pat.slot_eye[si];
                    let r0 = idx(rowadr_ref[dsi]);
                    let r1 = idx(rowadr_ref[dsi + 1]);
                    let r2 = idx(rowadr_ref[dsi + 2]);
                    let ri = slice9(&data.xmat, 9 * bi);
                    for j in i..nr {
                        let sj_raw = pat.vslot[va + v[j]];
                        if sj_raw < 0 {
                            continue;
                        }
                        let sj = idx(sj_raw);
                        let mut block = [0.0 as Real; 9];
                        for r in 0..3 {
                            block[3 * r..3 * r + 3].copy_from_slice(
                                &k_mat[ndof * (3 * i + r) + 3 * j..ndof * (3 * i + r) + 3 * j + 3],
                            );
                        }
                        let src = if eye_i && pat.slot_eye[sj] {
                            block
                        } else {
                            let rj = slice9(&data.xmat, 9 * pat.slotbody[sj]);
                            let tmp = mul_mat_mat3(&block, &rj);
                            mul_mat_t_mat3(&ri, &tmp)
                        };
                        let p3 = 3 * flex_stiff_find_block(&pat.neigh, &pat.nadr, si, sj_raw);
                        flex_add_rot_block_3x3(
                            val_slice,
                            r0 + p3,
                            r1 + p3,
                            r2 + p3,
                            &src,
                            &eye_mat,
                            &eye_mat,
                            true,
                            1.0,
                            false,
                        );
                        if j > i {
                            let dsj = pat.vdof[sj];
                            let q3 = 3 * flex_stiff_find_block(&pat.neigh, &pat.nadr, sj, si_raw);
                            flex_add_rot_block_3x3(
                                val_slice,
                                idx(rowadr_ref[dsj]) + q3,
                                idx(rowadr_ref[dsj + 1]) + q3,
                                idx(rowadr_ref[dsj + 2]) + q3,
                                &src,
                                &eye_mat,
                                &eye_mat,
                                true,
                                1.0,
                                true,
                            );
                        }
                    }
                }
            }
            continue;
        }

        let is_cage = model.flex_interp[f] < 0;
        let fslot: &[i32] = if is_cage {
            &pat.nslot[idx(model.flex_nodeadr[f])..]
        } else {
            &pat.vslot[idx(model.flex_vertadr[f])..]
        };

        if flg_bend && (is_cage || model.flex_dim[f] == 2) && model.flex_bendingadr[f] >= 0 {
            let ne = if is_cage {
                flex_cage_edge_num(model, f)
            } else {
                idx(model.flex_edgenum[f])
            };
            let elemnum = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            let m_base = &model.flex_bending[idx(model.flex_bendingadr[f]) + ne..];

            let has_cage_topo =
                is_cage && flex_cage_topo_model_into(model, f, true, &mut val_sc.cage_topo);
            #[allow(clippy::type_complexity)]
            let (elems, eedges, fedge, fflap, xpos): (
                &[i32],
                &[i32],
                &[i32],
                &[i32],
                &[Real],
            ) = if has_cage_topo {
                reuse_zero(&mut val_sc.xpos, 3 * idx(model.flex_nodenum[f]));
                flex_gather_state(model, data, f, &mut val_sc.xpos, None);
                (
                    &val_sc.cage_topo.topo.elem,
                    &val_sc.cage_topo.topo.elemedge,
                    &val_sc.cage_topo.topo.edge,
                    &val_sc.cage_topo.topo.edgeflap,
                    &val_sc.xpos,
                )
            } else {
                let eadr = idx(model.flex_edgeadr[f]);
                let vadr = idx(model.flex_vertadr[f]);
                (
                    &model.flex_elem[idx(model.flex_elemdataadr[f])..],
                    &model.flex_elemedge[idx(model.flex_elemedgeadr[f])..],
                    &model.flex_edge[2 * eadr..],
                    &model.flex_edgeflap[2 * eadr..],
                    &data.flexvert_xpos[3 * vadr..],
                )
            };

            reuse_zero(&mut val_sc.grads, ne);
            reuse_fill(&mut val_sc.valid, ne, false);
            shell_bend_edge_grads(xpos, ne, fedge, fflap, &mut val_sc.grads, &mut val_sc.valid);

            for t in 0..elemnum {
                let mut patch = [0_i32; 6];
                let mut g_mat = [[[0.0 as Real; 3]; 6]; 3];
                let mut mg_mat = [[[0.0 as Real; 3]; 6]; 3];
                let np = shell_bend_tri_patch(
                    &slice3_i32(elems, 3 * t),
                    &slice3_i32(eedges, 3 * t),
                    fedge,
                    fflap,
                    &val_sc.grads,
                    &val_sc.valid,
                    &m_base[MJ_SHELL_BEND_SIZE * t..MJ_SHELL_BEND_SIZE * (t + 1)],
                    &mut patch,
                    &mut g_mat,
                    &mut mg_mat,
                );
                if np == 0 {
                    continue;
                }

                let mut act = [0_usize; 6];
                let mut aslot = [0_i32; 6];
                let mut na = 0_usize;
                for i in 0..np {
                    let si = fslot[idx(patch[i])];
                    if si < 0 {
                        continue;
                    }
                    let mut k = na;
                    na += 1;
                    while k > 0 && aslot[k - 1] > si {
                        aslot[k] = aslot[k - 1];
                        act[k] = act[k - 1];
                        k -= 1;
                    }
                    aslot[k] = si;
                    act[k] = i;
                }
                if na == 0 {
                    continue;
                }

                let mut p3 = [[0_usize; 6]; 6];
                for u in 0..na {
                    let su = idx(aslot[u]);
                    let nb = &pat.neigh[pat.nadr[su]..pat.nadr[su + 1]];
                    let mut pos = 0_usize;
                    for v in 0..na {
                        let sj = aslot[v];
                        while nb[pos] < sj {
                            pos += 1;
                        }
                        p3[u][v] = 3 * pos;
                    }
                }

                for u in 0..na {
                    let i = act[u];
                    let si = idx(aslot[u]);
                    let dsi = pat.vdof[si];
                    if rownnz[dsi] == 0 {
                        continue;
                    }
                    let bi = pat.slotbody[si];
                    let eye_i = pat.slot_eye[si];
                    let r0 = idx(rowadr_ref[dsi]);
                    let r1 = idx(rowadr_ref[dsi + 1]);
                    let r2 = idx(rowadr_ref[dsi + 2]);
                    let ri = slice9(&data.xmat, 9 * bi);
                    for v in u..na {
                        let j = act[v];
                        let sj = idx(aslot[v]);
                        let mut block = [0.0 as Real; 9];
                        for r in 0..3 {
                            let (g0, g1, g2) = (g_mat[0][i][r], g_mat[1][i][r], g_mat[2][i][r]);
                            block[3 * r] = (g0 * mg_mat[0][j][0] + g1 * mg_mat[1][j][0])
                                + g2 * mg_mat[2][j][0];
                            block[3 * r + 1] = (g0 * mg_mat[0][j][1] + g1 * mg_mat[1][j][1])
                                + g2 * mg_mat[2][j][1];
                            block[3 * r + 2] = (g0 * mg_mat[0][j][2] + g1 * mg_mat[1][j][2])
                                + g2 * mg_mat[2][j][2];
                        }
                        let src = if eye_i && pat.slot_eye[sj] {
                            block
                        } else {
                            let rj = slice9(&data.xmat, 9 * pat.slotbody[sj]);
                            let tmp = mul_mat_mat3(&block, &rj);
                            mul_mat_t_mat3(&ri, &tmp)
                        };
                        let puv = p3[u][v];
                        flex_add_rot_block_3x3(
                            val_slice,
                            r0 + puv,
                            r1 + puv,
                            r2 + puv,
                            &src,
                            &eye_mat,
                            &eye_mat,
                            true,
                            scale,
                            false,
                        );
                        if v > u {
                            let dsj = pat.vdof[sj];
                            let pvu = p3[v][u];
                            flex_add_rot_block_3x3(
                                val_slice,
                                idx(rowadr_ref[dsj]) + pvu,
                                idx(rowadr_ref[dsj + 1]) + pvu,
                                idx(rowadr_ref[dsj + 2]) + pvu,
                                &src,
                                &eye_mat,
                                &eye_mat,
                                true,
                                scale,
                                true,
                            );
                        }
                    }
                }
            }
        }

        if flg_stretch && flex_has_stiffness(model, f) {
            let nv_f = if is_cage {
                idx(model.flex_nodenum[f])
            } else {
                idx(model.flex_vertnum[f])
            };
            let ne_f = if is_cage {
                flex_cage_edge_num(model, f)
            } else {
                idx(model.flex_edgenum[f])
            };
            let has_cage_topo = if is_cage {
                let ok = flex_cage_topo_model_into(model, f, true, &mut val_sc.cage_topo);
                reuse_zero(&mut val_sc.rest, ne_f);
                flex_cage_edge_len0(
                    model,
                    f,
                    &val_sc.cage_topo.topo.edge,
                    ne_f,
                    &mut val_sc.rest,
                );
                reuse_zero(&mut val_sc.xpos, 3 * nv_f);
                reuse_zero(&mut val_sc.cage_dh, 6 * nv_f);
                reuse_zero(&mut val_sc.cage_oh, 9 * ne_f);
                flex_gather_state(model, data, f, &mut val_sc.xpos, None);
                flex_cage_hessian(
                    model,
                    data,
                    f,
                    &val_sc.xpos,
                    &val_sc.cage_topo.topo,
                    &val_sc.rest,
                    &mut val_sc.cage_dh,
                    &mut val_sc.cage_oh,
                );
                ok
            } else {
                flex_hessian(model, data, f);
                false
            };

            let (fedge, diag_h, off_h): (&[i32], &[Real], &[Real]) = if has_cage_topo {
                (
                    &val_sc.cage_topo.topo.edge,
                    &val_sc.cage_dh,
                    &val_sc.cage_oh,
                )
            } else {
                let vadr = idx(model.flex_vertadr[f]);
                let eadr = idx(model.flex_edgeadr[f]);
                (
                    &model.flex_edge[2 * eadr..2 * (eadr + ne_f)],
                    &data.flexvert_hessian[6 * vadr..6 * (vadr + nv_f)],
                    &data.flexedge_hessian[9 * eadr..9 * (eadr + ne_f)],
                )
            };

            for vi in 0..nv_f {
                let si_raw = fslot[vi];
                if si_raw < 0 {
                    continue;
                }
                let si = idx(si_raw);
                let dsi = pat.vdof[si];
                if rownnz[dsi] == 0 {
                    continue;
                }
                let h = &diag_h[6 * vi..6 * (vi + 1)];
                let p3 = 3 * flex_stiff_find_block(&pat.neigh, &pat.nadr, si, si_raw);
                let block: [Real; 9] = [h[0], h[1], h[2], h[1], h[3], h[4], h[2], h[4], h[5]];
                let r_mat = slice9(&data.xmat, 9 * pat.slotbody[si]);
                flex_add_rot_block_3x3(
                    val_slice,
                    idx(rowadr_ref[dsi]) + p3,
                    idx(rowadr_ref[dsi + 1]) + p3,
                    idx(rowadr_ref[dsi + 2]) + p3,
                    &block,
                    &r_mat,
                    &r_mat,
                    pat.slot_eye[si],
                    scale,
                    false,
                );
            }

            for e in 0..ne_f {
                let sa_raw = fslot[idx(fedge[2 * e])];
                let sb_raw = fslot[idx(fedge[2 * e + 1])];
                if sa_raw < 0 || sb_raw < 0 {
                    continue;
                }
                let sa = idx(sa_raw);
                let sb = idx(sb_raw);
                let h = slice9(off_h, 9 * e);
                let eye = pat.slot_eye[sa] && pat.slot_eye[sb];
                let ra = slice9(&data.xmat, 9 * pat.slotbody[sa]);
                let rb = slice9(&data.xmat, 9 * pat.slotbody[sb]);
                let da = pat.vdof[sa];
                if rownnz[da] != 0 {
                    let p3 = 3 * flex_stiff_find_block(&pat.neigh, &pat.nadr, sa, sb_raw);
                    flex_add_rot_block_3x3(
                        val_slice,
                        idx(rowadr_ref[da]) + p3,
                        idx(rowadr_ref[da + 1]) + p3,
                        idx(rowadr_ref[da + 2]) + p3,
                        &h,
                        &ra,
                        &rb,
                        eye,
                        scale,
                        false,
                    );
                }
                let db = pat.vdof[sb];
                if rownnz[db] != 0 {
                    let p3 = 3 * flex_stiff_find_block(&pat.neigh, &pat.nadr, sb, sa_raw);
                    flex_add_rot_block_3x3(
                        val_slice,
                        idx(rowadr_ref[db]) + p3,
                        idx(rowadr_ref[db + 1]) + p3,
                        idx(rowadr_ref[db + 2]) + p3,
                        &h,
                        &rb,
                        &ra,
                        eye,
                        scale,
                        true,
                    );
                }
            }
        }
    }

    if let Some(krot_cache) = krot {
        for f in 0..nflex {
            if !pat.interp_proc[f] {
                continue;
            }
            let iscale = -(s1 + s2 * eff_flex_damping(model, f));
            if iscale == 0.0 {
                continue;
            }
            let order_u = idx(model.flex_interp[f]);
            let cx = idx(model.flex_cellnum[3 * f]);
            let cy = idx(model.flex_cellnum[3 * f + 1]);
            let cz = idx(model.flex_cellnum[3 * f + 2]);
            let ny_g = cy * order_u + 1;
            let nz_g = cz * order_u + 1;
            let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
            let nelem_fe = cx * cy * cz;
            let elem_stride = 9 * npe * npe;
            let stiff_adr = idx(model.flex_stiffnessadr[f]);
            let k_flex = &model.flex_stiffness[stiff_adr..];
            let na = idx(model.flex_nodeadr[f]);
            let mut gindices = [0_usize; FLEX_MAX_NPE];
            for fe in 0..nelem_fe {
                if k_flex[fe * elem_stride] == 0.0 {
                    continue;
                }
                flex_cell_node_indices(&mut gindices, order_u, cy, cz, ny_g, nz_g, fe);
                let kb =
                    &krot_cache[stiff_adr + fe * elem_stride..stiff_adr + (fe + 1) * elem_stride];
                flex_scatter_interp_elem_simple(
                    data,
                    val_slice,
                    rowadr_ref,
                    &pat.nadr,
                    &pat.neigh,
                    &pat.vdof,
                    &pat.slot_eye,
                    &pat.nslot,
                    kb,
                    iscale,
                    npe,
                    &gindices,
                    na,
                );
            }
        }
    }

    Some(nnz)
}

/// Assemble simple `3`-`DoF` flex implicit stiffness `K = (s1 + s2*damping) * (K_bend + K_stretch)`
/// (and negated corotated `K_rot` when `krot` is `Some`) into `DoF`-level `CSR`, returning `nnz`
/// (`mjd_flexStiff_assemble`).
pub fn flex_stiff_assemble(
    model: &MjModel,
    data: &mut MjData,
    rownnz: &mut [i32],
    rowadr: Option<&mut [i32]>,
    colind: Option<&mut [i32]>,
    val: Option<&mut [Real]>,
    s1: Real,
    s2: Real,
    flg_bend: bool,
    flg_stretch: bool,
    krot: Option<&[Real]>,
) -> usize {
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        flex_stiff_assemble_simple(
            model,
            data,
            rownnz,
            rowadr,
            StiffCsrOut::Caller { colind, val },
            s1,
            s2,
            flg_bend,
            flg_stretch,
            krot,
            &mut sc.stiff_pat,
            &mut sc.stiff_val,
        )
    })
    .unwrap_or(0)
}

/// Scatter `J_i^T * B * J_j` (`Li x Lj`) into sorted `CSR` rows (`flexScatterBlockGen`).
fn flex_scatter_block_gen(
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    val: &mut [Real],
    dof_bodyid: &[i32],
    ci: &[i32],
    li: usize,
    ji: &[Real],
    cj: &[i32],
    lj: usize,
    jj: &[Real],
    b_mat: &[Real; 9],
    tmp_bj: &mut [Real],
    cpos: &mut [i32],
) {
    if li == 0 || lj == 0 {
        return;
    }
    let jj0 = &jj[..lj];
    let jj1 = &jj[lj..2 * lj];
    let jj2 = &jj[2 * lj..3 * lj];
    for r in 0..3 {
        let (b0, b1, b2) = (b_mat[3 * r], b_mat[3 * r + 1], b_mat[3 * r + 2]);
        let tr = &mut tmp_bj[r * lj..(r + 1) * lj];
        for b in 0..lj {
            tr[b] = (b0 * jj0[b] + b1 * jj1[b]) + b2 * jj2[b];
        }
    }
    let ji0 = &ji[..li];
    let ji1 = &ji[li..2 * li];
    let ji2 = &ji[2 * li..3 * li];
    let t0 = &tmp_bj[..lj];
    let t1 = &tmp_bj[lj..2 * lj];
    let t2 = &tmp_bj[2 * lj..3 * lj];

    let mut last_body = -1_i32;
    for a in 0..li {
        let row = idx(ci[a]);
        let rn = idx(rownnz[row]);
        if rn == 0 {
            continue;
        }
        let rstart = idx(rowadr[row]);
        let rc = &colind[rstart..rstart + rn];
        let rv = &mut val[rstart..rstart + rn];
        let (g0, g1, g2) = (ji0[a], ji1[a], ji2[a]);

        if idx(rc[rn - 1] - rc[0]) + 1 == rn {
            let c0 = rc[0];
            for b in 0..lj {
                let off_i32 = cj[b] - c0;
                if off_i32 >= 0 {
                    let off = idx(off_i32);
                    if off < rn {
                        rv[off] += (g0 * t0[b] + g1 * t1[b]) + g2 * t2[b];
                    }
                }
            }
            continue;
        }

        let body = dof_bodyid[row];
        if body != last_body {
            last_body = body;
            let mut pos = 0_usize;
            for b in 0..lj {
                let col = cj[b];
                let mut hi = rn;
                while pos < hi {
                    let mid = (pos + hi) >> 1;
                    if rc[mid] < col {
                        pos = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                cpos[b] = if pos < rn && rc[pos] == col {
                    to_i32(pos)
                } else {
                    -1
                };
            }
        }
        for b in 0..lj {
            let p_raw = cpos[b];
            if p_raw >= 0 {
                rv[idx(p_raw)] += (g0 * t0[b] + g1 * t1[b]) + g2 * t2[b];
            }
        }
    }
}

/// Scatter one volumetric interpolated element's `K_rot` stiffness block into general articulated
/// `CSR` (`flexScatterInterpElemGen`).
fn flex_scatter_interp_elem_gen(
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    val: &mut [Real],
    dof_bodyid: &[i32],
    kb: &[Real],
    iscale: Real,
    npe: usize,
    gindices: &[usize; FLEX_MAX_NPE],
    na: usize,
    nslot: &[i32],
    njadr: &[i32],
    badr: &[usize],
    bchain: &[i32],
    njac: &[Real],
    tmp_all: &mut [Real],
    colpos: &mut [usize],
) {
    let dim_e = 3 * npe;
    let mut act_idx = [0_usize; FLEX_MAX_NPE];
    let mut act_l = [0_usize; FLEX_MAX_NPE];
    let mut act_c_start = [0_usize; FLEX_MAX_NPE];
    let mut act_j_start = [0_usize; FLEX_MAX_NPE];
    let mut act_off = [0_usize; FLEX_MAX_NPE];
    let mut nact = 0_usize;
    let mut off = 0_usize;

    for i in 0..npe {
        let ln = gindices[i];
        let s_raw = nslot[na + ln];
        if s_raw < 0 || njadr[ln] < 0 {
            continue;
        }
        let s = idx(s_raw);
        let l = badr[s + 1] - badr[s];
        if l == 0 {
            continue;
        }
        act_idx[nact] = i;
        act_l[nact] = l;
        act_c_start[nact] = badr[s];
        act_j_start[nact] = 3 * idx(njadr[ln]);
        act_off[nact] = off;
        off += 3 * l;
        nact += 1;
    }

    for u in 0..nact {
        let i = act_idx[u];
        let li = act_l[u];
        let ci = &bchain[act_c_start[u]..act_c_start[u] + li];
        let ji = &njac[act_j_start[u]..act_j_start[u] + 3 * li];

        for v in 0..nact {
            let j = act_idx[v];
            let lj = act_l[v];
            let jj = &njac[act_j_start[v]..act_j_start[v] + 3 * lj];
            let jj0 = &jj[..lj];
            let jj1 = &jj[lj..2 * lj];
            let jj2 = &jj[2 * lj..3 * lj];
            let tb = &mut tmp_all[act_off[v]..act_off[v] + 3 * lj];
            for r in 0..3 {
                let kr = &kb[(3 * i + r) * dim_e + 3 * j..(3 * i + r) * dim_e + 3 * j + 3];
                let (b0, b1, b2) = (iscale * kr[0], iscale * kr[1], iscale * kr[2]);
                let tr = &mut tb[r * lj..(r + 1) * lj];
                for b in 0..lj {
                    tr[b] = (b0 * jj0[b] + b1 * jj1[b]) + b2 * jj2[b];
                }
            }
        }

        let ji0 = &ji[..li];
        let ji1 = &ji[li..2 * li];
        let ji2 = &ji[2 * li..3 * li];
        let mut last_body = -1_i32;
        for a in 0..li {
            let row = idx(ci[a]);
            let rn = idx(rownnz[row]);
            if rn == 0 {
                continue;
            }
            let rstart = idx(rowadr[row]);
            let rc = &colind[rstart..rstart + rn];
            let rv = &mut val[rstart..rstart + rn];
            let (g0, g1, g2) = (ji0[a], ji1[a], ji2[a]);

            if idx(rc[rn - 1] - rc[0]) + 1 == rn {
                let c0 = rc[0];
                for v in 0..nact {
                    let lj = act_l[v];
                    let cj = &bchain[act_c_start[v]..act_c_start[v] + lj];
                    let tb = &tmp_all[act_off[v]..act_off[v] + 3 * lj];
                    let t0 = &tb[..lj];
                    let t1 = &tb[lj..2 * lj];
                    let t2 = &tb[2 * lj..3 * lj];
                    for b in 0..lj {
                        rv[idx(cj[b] - c0)] += (g0 * t0[b] + g1 * t1[b]) + g2 * t2[b];
                    }
                }
            } else {
                let body = dof_bodyid[row];
                if body != last_body {
                    last_body = body;
                    for (p, &col) in rc.iter().enumerate() {
                        colpos[idx(col)] = p;
                    }
                }
                for v in 0..nact {
                    let lj = act_l[v];
                    let cj = &bchain[act_c_start[v]..act_c_start[v] + lj];
                    let tb = &tmp_all[act_off[v]..act_off[v] + 3 * lj];
                    let t0 = &tb[..lj];
                    let t1 = &tb[lj..2 * lj];
                    let t2 = &tb[2 * lj..3 * lj];
                    for b in 0..lj {
                        rv[colpos[idx(cj[b])]] += (g0 * t0[b] + g1 * t1[b]) + g2 * t2[b];
                    }
                }
            }
        }
    }
}

/// Accumulate general articulated flex stiffness values into prebuilt `CSR`
/// (`flexStiff_valuesGeneral`).
fn flex_stiff_values_general(
    model: &MjModel,
    data: &mut MjData,
    rownnz: &[i32],
    rowadr: &[i32],
    colind: &[i32],
    val: &mut [Real],
    s1: Real,
    s2: Real,
    flg_bend: bool,
    flg_stretch: bool,
    krot: Option<&[Real]>,
    active: &[bool],
    interp_proc: &[bool],
    vslot: Option<&[i32]>,
    nslot: Option<&[i32]>,
    nadr: &[usize],
    badr: &[usize],
    bchain: &[i32],
    max_chain: usize,
    sc: &mut StiffValScratch,
) {
    let nflex = mjsize_usize(model.nflex);
    let nflexvert = mjsize_usize(model.nflexvert);
    reuse_zero(&mut sc.tmp_bj, 3 * max_chain);
    reuse_zero(&mut sc.cpos, max_chain);

    if let Some(vs) = vslot {
        reuse_fill(&mut sc.vjadr, nflexvert, -1);
        let mut total_vchain = 0_usize;
        for f in 0..nflex {
            if !active[f]
                || model.flex_interp[f] < 0
                || (s1 + s2 * eff_flex_damping(model, f)) == 0.0
            {
                continue;
            }
            let va = idx(model.flex_vertadr[f]);
            let vnum = idx(model.flex_vertnum[f]);
            for lv in 0..vnum {
                let gv = va + lv;
                let si_raw = vs[gv];
                if si_raw >= 0 {
                    let si = idx(si_raw);
                    sc.vjadr[gv] = to_i32(total_vchain);
                    total_vchain += badr[si + 1] - badr[si];
                }
            }
        }
        reuse_zero(&mut sc.vjac, (3 * total_vchain).max(1));
        for gv in 0..nflexvert {
            if sc.vjadr[gv] < 0 {
                continue;
            }
            let si = idx(vs[gv]);
            let li = badr[si + 1] - badr[si];
            let jstart = 3 * idx(sc.vjadr[gv]);
            let pt = slice3(&data.flexvert_xpos, 3 * gv);
            jac_sparse(
                model,
                data,
                Some(&mut sc.vjac[jstart..jstart + 3 * li]),
                None,
                &pt,
                idx(model.flex_vertbodyid[gv]),
                li,
                &bchain[badr[si]..badr[si + 1]],
                false,
            );
        }
    }

    for f in 0..nflex {
        if !active[f] {
            continue;
        }
        let scale = s1 + s2 * eff_flex_damping(model, f);
        if scale == 0.0 {
            continue;
        }
        let is_cage = model.flex_interp[f] < 0;
        let va = if is_cage {
            idx(model.flex_nodeadr[f])
        } else {
            idx(model.flex_vertadr[f])
        };

        if flex_rod_active(model, f) {
            let Some(vs) = vslot else {
                continue;
            };
            let has_chain =
                rod_chain_weights_into(model, data, f, s1, s2, &mut sc.rod_w, &mut sc.rod_work);
            let chain = has_chain.then_some(sc.rod_w.as_slice());
            let has_twist = has_chain || rod_has_twist(model, f);
            let nhinge = idx(real_to_i32(model.flex_bending[idx(model.flex_bendingadr[f])]).max(0));
            for h in 0..nhinge {
                let mut v = [0_usize; 4];
                let mut k_mat = [0.0 as Real; 144];
                let Some(nr) = rod_hinge_stiffness(
                    model, data, f, h, s1, s2, chain, has_twist, &mut v, &mut k_mat,
                ) else {
                    continue;
                };
                let ndof = 3 * nr;
                for i in 0..nr {
                    let gvi = va + v[i];
                    let si_raw = vs[gvi];
                    if si_raw < 0 || sc.vjadr[gvi] < 0 {
                        continue;
                    }
                    let si = idx(si_raw);
                    let li = badr[si + 1] - badr[si];
                    let ci = &bchain[badr[si]..badr[si + 1]];
                    let ji_start = 3 * idx(sc.vjadr[gvi]);
                    let ji = &sc.vjac[ji_start..ji_start + 3 * li];
                    for j in 0..nr {
                        let gvj = va + v[j];
                        let sj_raw = vs[gvj];
                        if sj_raw < 0 || sc.vjadr[gvj] < 0 {
                            continue;
                        }
                        let sj = idx(sj_raw);
                        let lj = badr[sj + 1] - badr[sj];
                        let cj = &bchain[badr[sj]..badr[sj + 1]];
                        let jj_start = 3 * idx(sc.vjadr[gvj]);
                        let jj = &sc.vjac[jj_start..jj_start + 3 * lj];
                        let mut block = [0.0 as Real; 9];
                        for r in 0..3 {
                            block[3 * r..3 * r + 3].copy_from_slice(
                                &k_mat[ndof * (3 * i + r) + 3 * j..ndof * (3 * i + r) + 3 * j + 3],
                            );
                        }
                        flex_scatter_block_gen(
                            rownnz,
                            rowadr,
                            colind,
                            val,
                            &model.dof_bodyid,
                            ci,
                            li,
                            ji,
                            cj,
                            lj,
                            jj,
                            &block,
                            &mut sc.tmp_bj,
                            &mut sc.cpos,
                        );
                    }
                }
            }
            continue;
        }

        let fslot: &[i32] = if is_cage {
            let Some(ns) = nslot else {
                continue;
            };
            &ns[va..]
        } else {
            let Some(vs) = vslot else {
                continue;
            };
            &vs[va..]
        };

        let has_cage_topo = if is_cage {
            let nodenum = idx(model.flex_nodenum[f]);
            let need_bend = flg_bend && model.flex_bendingadr[f] >= 0;
            let need_stretch = flg_stretch && flex_has_stiffness(model, f);
            let topo_ok = (need_bend || need_stretch)
                && flex_cage_topo_model_into(model, f, true, &mut sc.cage_topo);
            reuse_zero(&mut sc.xpos, (3 * nodenum).max(1));
            flex_gather_state(model, data, f, &mut sc.xpos, None);
            reuse_fill(&mut sc.njadr, nodenum.max(1), -1);
            let mut total_nchain = 0_usize;
            for ln in 0..nodenum {
                let si_raw = fslot[ln];
                if si_raw >= 0 {
                    let si = idx(si_raw);
                    if nadr[si] < nadr[si + 1] {
                        sc.njadr[ln] = to_i32(total_nchain);
                        total_nchain += badr[si + 1] - badr[si];
                    }
                }
            }
            reuse_zero(&mut sc.njac, (3 * total_nchain).max(1));
            for ln in 0..nodenum {
                if sc.njadr[ln] < 0 {
                    continue;
                }
                let si = idx(fslot[ln]);
                let li = badr[si + 1] - badr[si];
                let jstart = 3 * idx(sc.njadr[ln]);
                let pt = slice3(&sc.xpos, 3 * ln);
                jac_sparse(
                    model,
                    data,
                    Some(&mut sc.njac[jstart..jstart + 3 * li]),
                    None,
                    &pt,
                    idx(model.flex_nodebodyid[va + ln]),
                    li,
                    &bchain[badr[si]..badr[si + 1]],
                    false,
                );
            }
            topo_ok
        } else {
            false
        };

        let fjadr: &[i32] = if is_cage { &sc.njadr } else { &sc.vjadr[va..] };
        let fjac: &[Real] = if is_cage { &sc.njac } else { &sc.vjac };

        if flg_bend && (is_cage || model.flex_dim[f] == 2) && model.flex_bendingadr[f] >= 0 {
            let ne = if is_cage {
                flex_cage_edge_num(model, f)
            } else {
                idx(model.flex_edgenum[f])
            };
            let elemnum = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            let m_base = &model.flex_bending[idx(model.flex_bendingadr[f]) + ne..];
            #[allow(clippy::type_complexity)]
            let (fedge, fflap, elems, eedges, xpos): (
                &[i32],
                &[i32],
                &[i32],
                &[i32],
                &[Real],
            ) = if has_cage_topo {
                (
                    &sc.cage_topo.topo.edge,
                    &sc.cage_topo.topo.edgeflap,
                    &sc.cage_topo.topo.elem,
                    &sc.cage_topo.topo.elemedge,
                    &sc.xpos,
                )
            } else {
                let eadr = idx(model.flex_edgeadr[f]);
                (
                    &model.flex_edge[2 * eadr..],
                    &model.flex_edgeflap[2 * eadr..],
                    &model.flex_elem[idx(model.flex_elemdataadr[f])..],
                    &model.flex_elemedge[idx(model.flex_elemedgeadr[f])..],
                    &data.flexvert_xpos[3 * va..],
                )
            };

            reuse_zero(&mut sc.grads, ne);
            reuse_fill(&mut sc.valid, ne, false);
            shell_bend_edge_grads(xpos, ne, fedge, fflap, &mut sc.grads, &mut sc.valid);

            for t in 0..elemnum {
                let mut patch = [0_i32; 6];
                let mut g_mat = [[[0.0 as Real; 3]; 6]; 3];
                let mut mg_mat = [[[0.0 as Real; 3]; 6]; 3];
                let np = shell_bend_tri_patch(
                    &slice3_i32(elems, 3 * t),
                    &slice3_i32(eedges, 3 * t),
                    fedge,
                    fflap,
                    &sc.grads,
                    &sc.valid,
                    &m_base[MJ_SHELL_BEND_SIZE * t..MJ_SHELL_BEND_SIZE * (t + 1)],
                    &mut patch,
                    &mut g_mat,
                    &mut mg_mat,
                );
                if np == 0 {
                    continue;
                }
                for i in 0..np {
                    let pi = idx(patch[i]);
                    let si_raw = fslot[pi];
                    if si_raw < 0 || fjadr[pi] < 0 {
                        continue;
                    }
                    let si = idx(si_raw);
                    let li = badr[si + 1] - badr[si];
                    let ci = &bchain[badr[si]..badr[si + 1]];
                    let ji_start = 3 * idx(fjadr[pi]);
                    let ji = &fjac[ji_start..ji_start + 3 * li];
                    for j in 0..np {
                        let pj = idx(patch[j]);
                        let sj_raw = fslot[pj];
                        if sj_raw < 0 || fjadr[pj] < 0 {
                            continue;
                        }
                        let mut block = [0.0 as Real; 9];
                        for r in 0..3 {
                            for c in 0..3 {
                                block[3 * r + c] = scale
                                    * ((g_mat[0][i][r] * mg_mat[0][j][c]
                                        + g_mat[1][i][r] * mg_mat[1][j][c])
                                        + g_mat[2][i][r] * mg_mat[2][j][c]);
                            }
                        }
                        let sj = idx(sj_raw);
                        let lj = badr[sj + 1] - badr[sj];
                        let cj = &bchain[badr[sj]..badr[sj + 1]];
                        let jj_start = 3 * idx(fjadr[pj]);
                        let jj = &fjac[jj_start..jj_start + 3 * lj];
                        flex_scatter_block_gen(
                            rownnz,
                            rowadr,
                            colind,
                            val,
                            &model.dof_bodyid,
                            ci,
                            li,
                            ji,
                            cj,
                            lj,
                            jj,
                            &block,
                            &mut sc.tmp_bj,
                            &mut sc.cpos,
                        );
                    }
                }
            }
        }

        if flg_stretch && (is_cage || model.flex_dim[f] >= 2) && flex_has_stiffness(model, f) {
            let nv_f = if is_cage {
                idx(model.flex_nodenum[f])
            } else {
                idx(model.flex_vertnum[f])
            };
            let ne_f = if is_cage {
                flex_cage_edge_num(model, f)
            } else {
                idx(model.flex_edgenum[f])
            };
            if has_cage_topo {
                reuse_zero(&mut sc.rest, ne_f);
                flex_cage_edge_len0(model, f, &sc.cage_topo.topo.edge, ne_f, &mut sc.rest);
                reuse_zero(&mut sc.cage_dh, 6 * nv_f);
                reuse_zero(&mut sc.cage_oh, 9 * ne_f);
                flex_cage_hessian(
                    model,
                    data,
                    f,
                    &sc.xpos,
                    &sc.cage_topo.topo,
                    &sc.rest,
                    &mut sc.cage_dh,
                    &mut sc.cage_oh,
                );
            } else {
                flex_hessian(model, data, f);
            }

            let (eb, diag_h, off_h): (&[i32], &[Real], &[Real]) = if has_cage_topo {
                (&sc.cage_topo.topo.edge, &sc.cage_dh, &sc.cage_oh)
            } else {
                let eadr = idx(model.flex_edgeadr[f]);
                (
                    &model.flex_edge[2 * eadr..2 * (eadr + ne_f)],
                    &data.flexvert_hessian[6 * va..6 * (va + nv_f)],
                    &data.flexedge_hessian[9 * eadr..9 * (eadr + ne_f)],
                )
            };

            let count = nv_f + 2 * ne_f;
            for b in 0..count {
                let (vi, vj, block) = if b < nv_f {
                    let h = &diag_h[6 * b..6 * (b + 1)];
                    let s01 = scale * h[1];
                    let s02 = scale * h[2];
                    let s12 = scale * h[4];
                    (
                        b,
                        b,
                        [
                            scale * h[0],
                            s01,
                            s02,
                            s01,
                            scale * h[3],
                            s12,
                            s02,
                            s12,
                            scale * h[5],
                        ],
                    )
                } else {
                    let id = b - nv_f;
                    let e = id >> 1;
                    let trans = id & 1;
                    let vi_e = idx(eb[2 * e + trans]);
                    let vj_e = idx(eb[2 * e + 1 - trans]);
                    let h = &off_h[9 * e..9 * (e + 1)];
                    let mut blk = [0.0 as Real; 9];
                    for r in 0..3 {
                        for c in 0..3 {
                            blk[3 * r + c] = scale
                                * if trans != 0 {
                                    h[3 * c + r]
                                } else {
                                    h[3 * r + c]
                                };
                        }
                    }
                    (vi_e, vj_e, blk)
                };

                let si_raw = fslot[vi];
                let sj_raw = fslot[vj];
                if si_raw < 0 || sj_raw < 0 || fjadr[vi] < 0 || fjadr[vj] < 0 {
                    continue;
                }
                let si = idx(si_raw);
                let sj = idx(sj_raw);
                if nadr[si] == nadr[si + 1] || nadr[sj] == nadr[sj + 1] {
                    continue;
                }
                let li = badr[si + 1] - badr[si];
                let lj = badr[sj + 1] - badr[sj];
                let ji_start = 3 * idx(fjadr[vi]);
                let jj_start = 3 * idx(fjadr[vj]);
                flex_scatter_block_gen(
                    rownnz,
                    rowadr,
                    colind,
                    val,
                    &model.dof_bodyid,
                    &bchain[badr[si]..badr[si + 1]],
                    li,
                    &fjac[ji_start..ji_start + 3 * li],
                    &bchain[badr[sj]..badr[sj + 1]],
                    lj,
                    &fjac[jj_start..jj_start + 3 * lj],
                    &block,
                    &mut sc.tmp_bj,
                    &mut sc.cpos,
                );
            }
        }
    }

    if let (Some(krot_cache), Some(ns)) = (krot, nslot) {
        reuse_zero(&mut sc.colpos, mjsize_usize(model.nv).max(1));
        for f in 0..nflex {
            if !interp_proc[f] {
                continue;
            }
            let iscale = -(s1 + s2 * eff_flex_damping(model, f));
            if iscale == 0.0 {
                continue;
            }
            let nodenum = idx(model.flex_nodenum[f]);
            let na = idx(model.flex_nodeadr[f]);
            reuse_zero(&mut sc.xpos, (3 * nodenum).max(1));
            flex_gather_state(model, data, f, &mut sc.xpos, None);
            reuse_fill(&mut sc.njadr, nodenum.max(1), -1);
            let mut total_nchain = 0_usize;
            for ln in 0..nodenum {
                let si_raw = ns[na + ln];
                if si_raw >= 0 {
                    let si = idx(si_raw);
                    if nadr[si] < nadr[si + 1] {
                        sc.njadr[ln] = to_i32(total_nchain);
                        total_nchain += badr[si + 1] - badr[si];
                    }
                }
            }
            reuse_zero(&mut sc.njac, (3 * total_nchain).max(1));
            for ln in 0..nodenum {
                if sc.njadr[ln] < 0 {
                    continue;
                }
                let si = idx(ns[na + ln]);
                let li = badr[si + 1] - badr[si];
                let jstart = 3 * idx(sc.njadr[ln]);
                let pt = slice3(&sc.xpos, 3 * ln);
                jac_sparse(
                    model,
                    data,
                    Some(&mut sc.njac[jstart..jstart + 3 * li]),
                    None,
                    &pt,
                    idx(model.flex_nodebodyid[na + ln]),
                    li,
                    &bchain[badr[si]..badr[si + 1]],
                    false,
                );
            }

            let ord_u = idx(model.flex_interp[f]);
            let cx = idx(model.flex_cellnum[3 * f]);
            let cy = idx(model.flex_cellnum[3 * f + 1]);
            let cz = idx(model.flex_cellnum[3 * f + 2]);
            let ny_g = cy * ord_u + 1;
            let nz_g = cz * ord_u + 1;
            let npe = (ord_u + 1) * (ord_u + 1) * (ord_u + 1);
            let nelem_fe = cx * cy * cz;
            let dim_e = 3 * npe;
            let elem_stride = dim_e * dim_e;
            let stiff_adr = idx(model.flex_stiffnessadr[f]);
            let k_flex = &model.flex_stiffness[stiff_adr..];
            reuse_zero(&mut sc.tmp_all, 3 * npe * max_chain);
            let mut gindices = [0_usize; FLEX_MAX_NPE];

            for fe in 0..nelem_fe {
                if k_flex[fe * elem_stride] == 0.0 {
                    continue;
                }
                flex_cell_node_indices(&mut gindices, ord_u, cy, cz, ny_g, nz_g, fe);
                let kb =
                    &krot_cache[stiff_adr + fe * elem_stride..stiff_adr + (fe + 1) * elem_stride];
                flex_scatter_interp_elem_gen(
                    rownnz,
                    rowadr,
                    colind,
                    val,
                    &model.dof_bodyid,
                    kb,
                    iscale,
                    npe,
                    &gindices,
                    na,
                    ns,
                    &sc.njadr,
                    badr,
                    bchain,
                    &sc.njac,
                    &mut sc.tmp_all,
                    &mut sc.colpos,
                );
            }
        }
    }
}

/// Sort `a` in place in ascending order using Shell sort (`flexSortInts`).
fn flex_sort_ints(a: &mut [i32]) {
    let n = a.len();
    let mut gap = n >> 1;
    while gap > 0 {
        for i in gap..n {
            let key = a[i];
            let mut j = i;
            while j >= gap && a[j - gap] > key {
                a[j] = a[j - gap];
                j -= gap;
            }
            a[j] = key;
        }
        gap >>= 1;
    }
}

/// Number of `DoFs` in the kinematic ancestor chain of welded body `b` (`flexChainLength`).
#[inline]
fn flex_chain_length(model: &MjModel, b: usize) -> usize {
    let mut len = 0_usize;
    let mut j = model.body_dofadr[b] + model.body_dofnum[b] - 1;
    while j >= 0 {
        len += 1;
        j = model.dof_parentid[idx(j)];
    }
    len
}

/// Assemble general articulated flex implicit stiffness into `DoF`-level `CSR`
/// (`flexStiffAssembleGeneral`).
fn flex_stiff_assemble_general(
    model: &MjModel,
    data: &mut MjData,
    rownnz: &mut [i32],
    mut rowadr: Option<&mut [i32]>,
    out: StiffCsrOut<'_>,
    s1: Real,
    s2: Real,
    flg_bend: bool,
    flg_stretch: bool,
    krot: Option<&[Real]>,
    pat: &mut StiffPatternScratch,
    val_sc: &mut StiffValScratch,
) -> Option<usize> {
    let nv = mjsize_usize(model.nv);
    let nflex = mjsize_usize(model.nflex);
    let nbody = mjsize_usize(model.nbody);

    reuse_fill(&mut pat.active, nflex, false);
    reuse_fill(
        &mut pat.interp_proc,
        if krot.is_some() { nflex } else { 0 },
        false,
    );
    let mut any_std = false;
    let mut any_cage = false;
    for f in 0..nflex {
        pat.active[f] = flex_stiff_active_gen(model, f, flg_bend, flg_stretch, true);
        if pat.active[f] && model.flex_interp[f] == 0 {
            any_std = true;
        }
        if pat.active[f] && model.flex_interp[f] < 0 {
            any_cage = true;
        }
        if krot.is_some() {
            pat.interp_proc[f] = flex_interp_processed(model, f);
        }
    }

    reuse_fill(&mut pat.bodyslot, nbody, -1);
    for f in 0..nflex {
        if !pat.active[f] {
            continue;
        }
        if model.flex_interp[f] < 0 {
            let nstart = idx(model.flex_nodeadr[f]);
            let nnum = idx(model.flex_nodenum[f]);
            for &raw_b in &model.flex_nodebodyid[nstart..nstart + nnum] {
                if raw_b >= 0 {
                    let b = idx(model.body_weldid[idx(raw_b)]);
                    if model.body_dofnum[b] > 0 {
                        pat.bodyslot[b] = 1;
                    }
                }
            }
            continue;
        }
        let vstart = idx(model.flex_vertadr[f]);
        let vnum = idx(model.flex_vertnum[f]);
        for &raw_b in &model.flex_vertbodyid[vstart..vstart + vnum] {
            if raw_b >= 0 {
                let b = idx(model.body_weldid[idx(raw_b)]);
                if model.body_dofnum[b] > 0 {
                    pat.bodyslot[b] = 1;
                }
            }
        }
    }
    if krot.is_some() {
        for f in 0..nflex {
            if !pat.interp_proc[f] {
                continue;
            }
            let nstart = idx(model.flex_nodeadr[f]);
            let nnum = idx(model.flex_nodenum[f]);
            for &raw_b in &model.flex_nodebodyid[nstart..nstart + nnum] {
                if raw_b >= 0 {
                    let b = idx(model.body_weldid[idx(raw_b)]);
                    if model.body_dofnum[b] > 0 {
                        pat.bodyslot[b] = 1;
                    }
                }
            }
        }
    }

    let mut nbod = 0_usize;
    for slot in &mut pat.bodyslot {
        if *slot > 0 {
            *slot = to_i32(nbod);
            nbod += 1;
        }
    }
    if nbod == 0 {
        rownnz[..nv].fill(0);
        if let Some(ra) = rowadr {
            ra[..nv].fill(0);
        }
        if let StiffCsrOut::Arena { colind, val } = out {
            colind.clear();
            val.clear();
        }
        return Some(0);
    }

    reuse_zero(&mut pat.slotbody, nbod);
    for (b, &s_raw) in pat.bodyslot.iter().enumerate() {
        if s_raw >= 0 {
            pat.slotbody[idx(s_raw)] = b;
        }
    }

    let nflexvert = mjsize_usize(model.nflexvert);
    if any_std {
        reuse_fill(&mut pat.vslot, nflexvert, -1);
        for i in 0..nflexvert {
            let raw_b = model.flex_vertbodyid[i];
            if raw_b >= 0 {
                pat.vslot[i] = pat.bodyslot[idx(model.body_weldid[idx(raw_b)])];
            }
        }
    }

    let nflexnode = mjsize_usize(model.nflexnode);
    let has_nslot = krot.is_some() || any_cage;
    if has_nslot {
        reuse_fill(&mut pat.nslot, nflexnode, -1);
        for i in 0..nflexnode {
            let raw_b = model.flex_nodebodyid[i];
            if raw_b >= 0 {
                pat.nslot[i] = pat.bodyslot[idx(model.body_weldid[idx(raw_b)])];
            }
        }
    }

    reuse_zero(&mut pat.ncand, nbod);
    for f in 0..nflex {
        if !pat.active[f] {
            continue;
        }
        let is_cage = model.flex_interp[f] < 0;
        let dim = if is_cage { 2 } else { idx(model.flex_dim[f]) };
        let nvrt = dim + 1;
        let fslot: &[i32] = if is_cage {
            if has_nslot {
                &pat.nslot[idx(model.flex_nodeadr[f])..]
            } else {
                &[]
            }
        } else if any_std {
            &pat.vslot[idx(model.flex_vertadr[f])..]
        } else {
            &[]
        };

        if flex_rod_active(model, f) {
            let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
            let nhinge = idx(real_to_i32(b[0]).max(0));
            for h in 0..nhinge {
                let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..];
                let nr = rod_hinge_vert(hinge);
                for i in 0..nr {
                    let si = fslot[idx(real_to_i32(hinge[i]))];
                    if si >= 0 {
                        pat.ncand[idx(si)] += nr;
                    }
                }
            }
            continue;
        }

        let need_bend = flg_bend && (is_cage || dim == 2) && model.flex_bendingadr[f] >= 0;
        let need_stretch = flg_stretch && (is_cage || dim >= 2) && flex_has_stiffness(model, f);
        let has_cage_topo = is_cage
            && (need_bend || need_stretch)
            && flex_cage_topo_model_into(model, f, need_bend, &mut val_sc.cage_topo);

        if need_bend {
            let nt = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            let (elems, eedges, fflap): (&[i32], &[i32], &[i32]) = if has_cage_topo {
                (
                    &val_sc.cage_topo.topo.elem,
                    &val_sc.cage_topo.topo.elemedge,
                    &val_sc.cage_topo.topo.edgeflap,
                )
            } else {
                (
                    &model.flex_elem[idx(model.flex_elemdataadr[f])..],
                    &model.flex_elemedge[idx(model.flex_elemedgeadr[f])..],
                    &model.flex_edgeflap[2 * idx(model.flex_edgeadr[f])..],
                )
            };
            for t in 0..nt {
                let mut patch = [0_i32; 6];
                let np = shell_bend_patch(
                    &slice3_i32(elems, 3 * t),
                    &slice3_i32(eedges, 3 * t),
                    fflap,
                    &mut patch,
                );
                for &pv in &patch[..np] {
                    let si = fslot[idx(pv)];
                    if si >= 0 {
                        pat.ncand[idx(si)] += np;
                    }
                }
            }
        }

        if need_stretch {
            let nelem = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            let elem: &[i32] = if has_cage_topo {
                &val_sc.cage_topo.topo.elem
            } else {
                &model.flex_elem[idx(model.flex_elemdataadr[f])..]
            };
            for t in 0..nelem {
                for i in 0..nvrt {
                    let si = fslot[idx(elem[nvrt * t + i])];
                    if si >= 0 {
                        pat.ncand[idx(si)] += nvrt;
                    }
                }
            }
        }
    }

    if has_nslot && krot.is_some() {
        for f in 0..nflex {
            if !pat.interp_proc[f] {
                continue;
            }
            let order_u = idx(model.flex_interp[f]);
            let cx = idx(model.flex_cellnum[3 * f]);
            let cy = idx(model.flex_cellnum[3 * f + 1]);
            let cz = idx(model.flex_cellnum[3 * f + 2]);
            let ny_g = cy * order_u + 1;
            let nz_g = cz * order_u + 1;
            let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
            let nelem_fe = cx * cy * cz;
            let elem_stride = 9 * npe * npe;
            let k_flex = &model.flex_stiffness[idx(model.flex_stiffnessadr[f])..];
            let na = idx(model.flex_nodeadr[f]);
            let mut gindices = [0_usize; FLEX_MAX_NPE];
            for fe in 0..nelem_fe {
                if k_flex[fe * elem_stride] == 0.0 {
                    continue;
                }
                flex_cell_node_indices(&mut gindices, order_u, cy, cz, ny_g, nz_g, fe);
                for &gn in &gindices[..npe] {
                    let si = pat.nslot[na + gn];
                    if si >= 0 {
                        pat.ncand[idx(si)] += npe;
                    }
                }
            }
        }
    }

    reuse_zero(&mut pat.cadr, nbod + 1);
    for s in 0..nbod {
        pat.cadr[s + 1] = pat.cadr[s] + pat.ncand[s];
    }
    reuse_zero(&mut pat.cand, pat.cadr[nbod].max(1));
    pat.ncand.fill(0);

    for f in 0..nflex {
        if !pat.active[f] {
            continue;
        }
        let is_cage = model.flex_interp[f] < 0;
        let dim = if is_cage { 2 } else { idx(model.flex_dim[f]) };
        let nvrt = dim + 1;
        let fslot: &[i32] = if is_cage {
            if has_nslot {
                &pat.nslot[idx(model.flex_nodeadr[f])..]
            } else {
                &[]
            }
        } else if any_std {
            &pat.vslot[idx(model.flex_vertadr[f])..]
        } else {
            &[]
        };

        if flex_rod_active(model, f) {
            let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
            let nhinge = idx(real_to_i32(b[0]).max(0));
            for h in 0..nhinge {
                let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..];
                let nr = rod_hinge_vert(hinge);
                for i in 0..nr {
                    let si = fslot[idx(real_to_i32(hinge[i]))];
                    if si < 0 {
                        continue;
                    }
                    let si_u = idx(si);
                    for j in 0..nr {
                        let sj = fslot[idx(real_to_i32(hinge[j]))];
                        if sj >= 0 {
                            pat.cand[pat.cadr[si_u] + pat.ncand[si_u]] = sj;
                            pat.ncand[si_u] += 1;
                        }
                    }
                }
            }
            continue;
        }

        let need_bend = flg_bend && (is_cage || dim == 2) && model.flex_bendingadr[f] >= 0;
        let need_stretch = flg_stretch && (is_cage || dim >= 2) && flex_has_stiffness(model, f);
        let has_cage_topo = is_cage
            && (need_bend || need_stretch)
            && flex_cage_topo_model_into(model, f, need_bend, &mut val_sc.cage_topo);

        if need_bend {
            let nt = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            let (elems, eedges, fflap): (&[i32], &[i32], &[i32]) = if has_cage_topo {
                (
                    &val_sc.cage_topo.topo.elem,
                    &val_sc.cage_topo.topo.elemedge,
                    &val_sc.cage_topo.topo.edgeflap,
                )
            } else {
                (
                    &model.flex_elem[idx(model.flex_elemdataadr[f])..],
                    &model.flex_elemedge[idx(model.flex_elemedgeadr[f])..],
                    &model.flex_edgeflap[2 * idx(model.flex_edgeadr[f])..],
                )
            };
            for t in 0..nt {
                let mut patch = [0_i32; 6];
                let mut ps = [0_i32; 6];
                let mut na = 0_usize;
                let np = shell_bend_patch(
                    &slice3_i32(elems, 3 * t),
                    &slice3_i32(eedges, 3 * t),
                    fflap,
                    &mut patch,
                );
                for &pv in &patch[..np] {
                    let s = fslot[idx(pv)];
                    if s >= 0 {
                        ps[na] = s;
                        na += 1;
                    }
                }
                for &si_raw in &ps[..na] {
                    let si = idx(si_raw);
                    let dst_start = pat.cadr[si] + pat.ncand[si];
                    pat.cand[dst_start..dst_start + na].copy_from_slice(&ps[..na]);
                    pat.ncand[si] += na;
                }
            }
        }

        if need_stretch {
            let nelem = if is_cage {
                flex_cage_elem_num(model, f)
            } else {
                idx(model.flex_elemnum[f])
            };
            let elem: &[i32] = if has_cage_topo {
                &val_sc.cage_topo.topo.elem
            } else {
                &model.flex_elem[idx(model.flex_elemdataadr[f])..]
            };
            for t in 0..nelem {
                let vert = &elem[nvrt * t..nvrt * (t + 1)];
                for i in 0..nvrt {
                    let si = fslot[idx(vert[i])];
                    if si < 0 {
                        continue;
                    }
                    let si_u = idx(si);
                    for j in 0..nvrt {
                        let sj = fslot[idx(vert[j])];
                        if sj >= 0 {
                            pat.cand[pat.cadr[si_u] + pat.ncand[si_u]] = sj;
                            pat.ncand[si_u] += 1;
                        }
                    }
                }
            }
        }
    }

    if has_nslot && krot.is_some() {
        for f in 0..nflex {
            if !pat.interp_proc[f] {
                continue;
            }
            let order_u = idx(model.flex_interp[f]);
            let cx = idx(model.flex_cellnum[3 * f]);
            let cy = idx(model.flex_cellnum[3 * f + 1]);
            let cz = idx(model.flex_cellnum[3 * f + 2]);
            let ny_g = cy * order_u + 1;
            let nz_g = cz * order_u + 1;
            let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
            let nelem_fe = cx * cy * cz;
            let elem_stride = 9 * npe * npe;
            let k_flex = &model.flex_stiffness[idx(model.flex_stiffnessadr[f])..];
            let na = idx(model.flex_nodeadr[f]);
            let mut gindices = [0_usize; FLEX_MAX_NPE];
            for fe in 0..nelem_fe {
                if k_flex[fe * elem_stride] == 0.0 {
                    continue;
                }
                flex_cell_node_indices(&mut gindices, order_u, cy, cz, ny_g, nz_g, fe);
                for i in 0..npe {
                    let si = pat.nslot[na + gindices[i]];
                    if si < 0 {
                        continue;
                    }
                    let si_u = idx(si);
                    for j in 0..npe {
                        let sj = pat.nslot[na + gindices[j]];
                        if sj >= 0 {
                            pat.cand[pat.cadr[si_u] + pat.ncand[si_u]] = sj;
                            pat.ncand[si_u] += 1;
                        }
                    }
                }
            }
        }
    }

    reuse_zero(&mut pat.nadr, nbod + 1);
    reuse_zero(&mut pat.neigh, pat.cadr[nbod].max(1));
    reuse_fill(&mut pat.mark, nbod, -1);
    for s in 0..nbod {
        let s_tag = to_i32(s);
        let c = &pat.cand[pat.cadr[s]..pat.cadr[s] + pat.ncand[s]];
        let row_start = pat.nadr[s];
        let mut nn = 0_usize;
        for &v in c {
            let vu = idx(v);
            if pat.mark[vu] != s_tag {
                pat.mark[vu] = s_tag;
                pat.neigh[row_start + nn] = v;
                nn += 1;
            }
        }
        flex_sort_ints(&mut pat.neigh[row_start..row_start + nn]);
        pat.nadr[s + 1] = row_start + nn;
    }

    reuse_zero(&mut pat.badr, nbod + 1);
    let mut max_chain = 1_usize;
    for s in 0..nbod {
        let len = flex_chain_length(model, pat.slotbody[s]);
        pat.badr[s + 1] = pat.badr[s] + len;
        if len > max_chain {
            max_chain = len;
        }
    }
    reuse_zero(&mut pat.bchain, pat.badr[nbod].max(1));
    reuse_zero(&mut pat.rbadr, nv + 1);
    for s in 0..nbod {
        let _ = body_chain(
            model,
            pat.slotbody[s],
            &mut pat.bchain[pat.badr[s]..pat.badr[s + 1]],
        );
        if pat.nadr[s] == pat.nadr[s + 1] {
            continue;
        }
        for &dof_c in &pat.bchain[pat.badr[s]..pat.badr[s + 1]] {
            pat.rbadr[idx(dof_c) + 1] += 1;
        }
    }
    for r in 0..nv {
        pat.rbadr[r + 1] += pat.rbadr[r];
    }
    reuse_slice(&mut pat.rbcur, &pat.rbadr[..nv]);
    reuse_zero(&mut pat.rbody, pat.rbadr[nv].max(1));
    for s in 0..nbod {
        if pat.nadr[s] == pat.nadr[s + 1] {
            continue;
        }
        for &dof_c in &pat.bchain[pat.badr[s]..pat.badr[s + 1]] {
            let ru = idx(dof_c);
            pat.rbody[pat.rbcur[ru]] = s;
            pat.rbcur[ru] += 1;
        }
    }

    reuse_fill(&mut pat.cmark, nv.max(1), -1);
    pat.mark.fill(-1);
    let mut nnz = 0_usize;
    for r in 0..nv {
        if r > 0 && model.dof_bodyid[r] == model.dof_bodyid[r - 1] {
            rownnz[r] = rownnz[r - 1];
            nnz += idx(rownnz[r]);
            continue;
        }
        let r_tag = to_i32(r);
        let mut cnt = 0_usize;
        for &si in &pat.rbody[pat.rbadr[r]..pat.rbadr[r + 1]] {
            for &sj_raw in &pat.neigh[pat.nadr[si]..pat.nadr[si + 1]] {
                let sj = idx(sj_raw);
                if pat.mark[sj] == r_tag {
                    continue;
                }
                pat.mark[sj] = r_tag;
                for &col_raw in &pat.bchain[pat.badr[sj]..pat.badr[sj + 1]] {
                    let col = idx(col_raw);
                    if pat.cmark[col] == r_tag {
                        continue;
                    }
                    pat.cmark[col] = r_tag;
                    cnt += 1;
                }
            }
        }
        rownnz[r] = to_i32(cnt);
        nnz += cnt;
    }

    let rowadr_ref: &[i32] = if let Some(ref mut ra) = rowadr {
        if nv > 0 {
            ra[0] = 0;
            for r in 1..nv {
                ra[r] = ra[r - 1] + rownnz[r - 1];
            }
        }
        &ra[..nv]
    } else {
        reuse_zero(&mut pat.local_rowadr, nv);
        for r in 1..nv {
            pat.local_rowadr[r] = pat.local_rowadr[r - 1] + rownnz[r - 1];
        }
        &pat.local_rowadr[..nv]
    };

    let (colind_slice, val_opt): (&mut [i32], Option<&mut [Real]>) = match out {
        StiffCsrOut::Caller { colind, val } => {
            let Some(ci) = colind else {
                return Some(nnz);
            };
            (ci, val)
        }
        StiffCsrOut::Arena { colind, val } => {
            colind.clear();
            val.clear();
            if nnz == 0 {
                return Some(0);
            }
            let saved_parena = data.arena.parena();
            let col_bytes = nnz.checked_mul(core::mem::size_of::<i32>())?;
            let val_bytes = nnz.checked_mul(core::mem::size_of::<Real>())?;
            if data
                .arena
                .alloc_arena(col_bytes, core::mem::align_of::<i32>())
                .is_err()
            {
                data.arena.truncate_arena(saved_parena);
                return None;
            }
            if data
                .arena
                .alloc_arena(val_bytes, core::mem::align_of::<Real>())
                .is_err()
            {
                data.arena.truncate_arena(saved_parena);
                return None;
            }
            colind.resize(nnz, 0);
            val.resize(nnz, 0.0);
            (&mut colind[..nnz], Some(&mut val[..nnz]))
        }
    };

    pat.mark.fill(-1);
    pat.cmark.fill(-1);
    for r in 0..nv {
        let rn = idx(rownnz[r]);
        if rn == 0 {
            continue;
        }
        if r > 0 && model.dof_bodyid[r] == model.dof_bodyid[r - 1] {
            let src = idx(rowadr_ref[r - 1]);
            let dst = idx(rowadr_ref[r]);
            colind_slice.copy_within(src..src + rn, dst);
            continue;
        }
        let rstart = idx(rowadr_ref[r]);
        let rc = &mut colind_slice[rstart..rstart + rn];
        let r_tag = to_i32(r);
        let mut cnt = 0_usize;
        for &si in &pat.rbody[pat.rbadr[r]..pat.rbadr[r + 1]] {
            for &sj_raw in &pat.neigh[pat.nadr[si]..pat.nadr[si + 1]] {
                let sj = idx(sj_raw);
                if pat.mark[sj] == r_tag {
                    continue;
                }
                pat.mark[sj] = r_tag;
                for &col_raw in &pat.bchain[pat.badr[sj]..pat.badr[sj + 1]] {
                    let col = idx(col_raw);
                    if pat.cmark[col] == r_tag {
                        continue;
                    }
                    pat.cmark[col] = r_tag;
                    rc[cnt] = col_raw;
                    cnt += 1;
                }
            }
        }
        flex_sort_ints(&mut rc[..cnt]);
    }

    let Some(val_slice) = val_opt else {
        return Some(nnz);
    };
    val_slice[..nnz].fill(0.0);

    flex_stiff_values_general(
        model,
        data,
        &rownnz[..nv],
        rowadr_ref,
        &colind_slice[..nnz],
        &mut val_slice[..nnz],
        s1,
        s2,
        flg_bend,
        flg_stretch,
        krot,
        &pat.active,
        &pat.interp_proc,
        any_std.then_some(pat.vslot.as_slice()),
        has_nslot.then_some(pat.nslot.as_slice()),
        &pat.nadr,
        &pat.badr,
        &pat.bchain,
        max_chain,
        val_sc,
    );

    Some(nnz)
}

/// Assemble flex implicit stiffness (simple `3`-`DoF` fast path when `flg_general == false`, or
/// general articulated Jacobian pullback when `flg_general == true`) into `DoF`-level `CSR`,
/// returning `nnz` (`mjd_flexStiff_assembleGen`).
pub fn flex_stiff_assemble_gen(
    model: &MjModel,
    data: &mut MjData,
    rownnz: &mut [i32],
    rowadr: Option<&mut [i32]>,
    colind: Option<&mut [i32]>,
    val: Option<&mut [Real]>,
    s1: Real,
    s2: Real,
    flg_bend: bool,
    flg_stretch: bool,
    krot: Option<&[Real]>,
    flg_general: bool,
) -> usize {
    let out = StiffCsrOut::Caller { colind, val };
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        if flg_general {
            flex_stiff_assemble_general(
                model,
                data,
                rownnz,
                rowadr,
                out,
                s1,
                s2,
                flg_bend,
                flg_stretch,
                krot,
                &mut sc.stiff_pat,
                &mut sc.stiff_val,
            )
        } else {
            flex_stiff_assemble_simple(
                model,
                data,
                rownnz,
                rowadr,
                out,
                s1,
                s2,
                flg_bend,
                flg_stretch,
                krot,
                &mut sc.stiff_pat,
                &mut sc.stiff_val,
            )
        }
    })
    .unwrap_or(0)
}

/// Single-pass flex implicit stiffness assembly reserving exact `nnz * size_of::<i32>()` and
/// `nnz * size_of::<Real>()` bytes on `data.arena` via `alloc_arena` and populating `colind` and
/// `val`, returning `None` on arena overflow (`mjd_flexStiff_assembleGenArena`).
pub fn flex_stiff_assemble_gen_arena(
    model: &MjModel,
    data: &mut MjData,
    rownnz: &mut [i32],
    rowadr: &mut [i32],
    colind: &mut Vec<i32>,
    val: &mut Vec<Real>,
    s1: Real,
    s2: Real,
    flg_bend: bool,
    flg_stretch: bool,
    krot: Option<&[Real]>,
    flg_general: bool,
) -> Option<usize> {
    let out = StiffCsrOut::Arena { colind, val };
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        if flg_general {
            flex_stiff_assemble_general(
                model,
                data,
                rownnz,
                Some(rowadr),
                out,
                s1,
                s2,
                flg_bend,
                flg_stretch,
                krot,
                &mut sc.stiff_pat,
                &mut sc.stiff_val,
            )
        } else {
            flex_stiff_assemble_simple(
                model,
                data,
                rownnz,
                Some(rowadr),
                out,
                s1,
                s2,
                flg_bend,
                flg_stretch,
                krot,
                &mut sc.stiff_pat,
                &mut sc.stiff_val,
            )
        }
    })
}

/// Upper bound in bytes on the `mjData` scratch stack required by the general flex stiffness
/// pattern passes (`mjd_flexStiff_assembleGenStack`).
#[must_use]
pub fn flex_stiff_assemble_gen_stack(
    model: &MjModel,
    flg_bend: bool,
    flg_stretch: bool,
    flg_interp: bool,
) -> usize {
    let nflex = mjsize_usize(model.nflex);
    let nbody = mjsize_usize(model.nbody);
    let nv = mjsize_usize(model.nv);

    let mut ncand = 0_usize;
    let mut any_cage = false;
    for f in 0..nflex {
        if !flex_stiff_active_gen(model, f, flg_bend, flg_stretch, true) {
            continue;
        }
        if flex_rod_active(model, f) {
            let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
            let nhinge = idx(real_to_i32(b[0]).max(0));
            for h in 0..nhinge {
                let nr = rod_hinge_vert(&b[1 + MJ_ROD_HINGE_SIZE * h..]);
                ncand += nr * nr;
            }
            continue;
        }
        let is_cage = model.flex_interp[f] < 0;
        if is_cage {
            any_cage = true;
        }
        let dim = if is_cage { 2 } else { idx(model.flex_dim[f]) };
        let nvrt = dim + 1;
        let elemnum = if is_cage {
            flex_cage_elem_num(model, f)
        } else {
            idx(model.flex_elemnum[f])
        };
        if flg_bend && (is_cage || dim == 2) && model.flex_bendingadr[f] >= 0 {
            ncand += 36 * elemnum;
        }
        if flg_stretch && (is_cage || dim >= 2) && flex_has_stiffness(model, f) {
            ncand += nvrt * nvrt * elemnum;
        }
    }

    if flg_interp {
        for f in 0..nflex {
            if !flex_interp_processed(model, f) {
                continue;
            }
            let order_u = idx(model.flex_interp[f]);
            let cx = idx(model.flex_cellnum[3 * f]);
            let cy = idx(model.flex_cellnum[3 * f + 1]);
            let cz = idx(model.flex_cellnum[3 * f + 2]);
            let npe = (order_u + 1) * (order_u + 1) * (order_u + 1);
            let nelem = cx * cy * cz;
            ncand += npe * npe * nelem;
        }
    }

    let mut nchain = 0_usize;
    for b in 1..nbody {
        if idx(model.body_weldid[b]) == b && model.body_dofnum[b] > 0 {
            nchain += flex_chain_length(model, b);
        }
    }

    let nf = nflex.max(1);
    let nflexvert = mjsize_usize(model.nflexvert);
    let nflexnode = if flg_interp || any_cage {
        mjsize_usize(model.nflexnode)
    } else {
        0
    };
    let sizes = [
        nbody,
        nbody,
        nflexvert,
        nflexnode,
        nbody,
        nbody + 1,
        ncand,
        nbody + 1,
        ncand,
        nbody,
        nbody + 1,
        nchain,
        nv + 1,
        nv,
        nchain,
        nv,
    ];

    let sb_u8 = core::mem::size_of::<u8>();
    let ab_u8 = core::mem::align_of::<u8>();
    let si = core::mem::size_of::<i32>();
    let ai = core::mem::align_of::<i32>();
    let mut bytes = stack_frame_bytes()
        + stack_bytes(sb_u8 * nf, ab_u8)
        + if flg_interp {
            stack_bytes(sb_u8 * nf, ab_u8)
        } else {
            0
        };
    for &sz in &sizes {
        bytes += stack_bytes(si * sz.max(1), ai);
    }

    let mut max_cage_bytes = 0_usize;
    for f in 0..nflex {
        if model.flex_interp[f] < 0 {
            let nce = flex_cage_elem_num(model, f);
            let ncg = flex_cage_edge_num(model, f);
            let nn = idx(model.flex_nodenum[f]);
            let cb = 2 * stack_frame_bytes()
                + 2 * stack_bytes(si * 3 * nce, ai)
                + stack_bytes(si * 2 * ncg, ai)
                + stack_bytes(si * 17 * nn, ai);
            if cb > max_cage_bytes {
                max_cage_bytes = cb;
            }
        }
    }
    bytes + max_cage_bytes
}

// ------------------------- DC motor & actuator derivatives -------------------------

/// Unpack effective `DC` motor control inputs `[pos, vel, ff, voltage]` after delay, `ctrlrange`
/// clamping, and slew-rate limiting (`dcmotorInputs`).
fn dcmotor_inputs(model: &MjModel, data: &MjData, i: usize) -> [Real; 4] {
    let ctrlnum = idx(model.actuator_ctrlnum[i].max(0));
    let mut u = [0.0 as Real; 4];
    if ctrlnum > 0 {
        let uadr = idx(model.actuator_ctrladr[i]);
        if model.actuator_delay[i] == 0.0 {
            u[..ctrlnum].copy_from_slice(&data.ctrl[uadr..uadr + ctrlnum]);
        } else {
            let mut ctrl_buf = [0.0 as Real; 4];
            if let Ok(slice) = read_ctrl(model, data, i, data.time, &mut ctrl_buf, -1)
                && slice.len() >= ctrlnum
            {
                u[..ctrlnum].copy_from_slice(&slice[..ctrlnum]);
            }
        }

        if !model_disabled(model, DisableFlags::CLAMPCTRL) {
            for (k, uk) in u.iter_mut().take(ctrlnum).enumerate() {
                if model.actuator_ctrllimited[uadr + k] {
                    *uk = mju_clip(
                        *uk,
                        model.actuator_ctrlrange[2 * (uadr + k)],
                        model.actuator_ctrlrange[2 * (uadr + k) + 1],
                    );
                }
            }
        }

        let slew_s = model.actuator_dynprm[MJ_NDYN * i + 7];
        if slew_s > 0.0 && model.actuator_actadr[i] >= 0 {
            let u_prev = data.act[idx(model.actuator_actadr[i])];
            let slew = slew_s * model.opt.timestep;
            u[0] = mju_clip(u[0], u_prev - slew, u_prev + slew);
        }
    }

    let spec = model.actuator_ctrlspec[i];
    let mut adr = 0_usize;
    let u0 = if (spec & ctrl_input::POS) != 0 {
        let v = u[adr];
        adr += 1;
        v
    } else {
        0.0
    };
    let u1 = if (spec & ctrl_input::VEL) != 0 {
        let v = u[adr];
        adr += 1;
        v
    } else {
        0.0
    };
    let u2 = if (spec & ctrl_input::FF) != 0 {
        let v = u[adr];
        adr += 1;
        v
    } else {
        0.0
    };
    let u3 = if (spec & ctrl_input::VOLTAGE) != 0 {
        u[adr]
    } else {
        0.0
    };
    [u0, u1, u2, u3]
}

/// Compute `DC` motor terminal voltage and whether the `Vmax` controller clamped
/// (`dcmotorVoltage`).
fn dcmotor_voltage(model: &MjModel, data: &MjData, i: usize) -> (Real, bool) {
    let u4 = dcmotor_inputs(model, data, i);
    let mut v_clamped = false;
    let spec = model.actuator_ctrlspec[i];
    let mut voltage: Real = 0.0;
    if model.actuator_ctrlnum[i] > 0
        && (spec & (ctrl_input::POS | ctrl_input::VEL | ctrl_input::FF)) != 0
    {
        let dynprm = &model.actuator_dynprm[MJ_NDYN * i..MJ_NDYN * (i + 1)];
        let gainprm = &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)];
        let slots = dcmotor_slots(dynprm, gainprm);
        let oadr = idx(model.actuator_outadr[i]);
        let x_i = if slots.integral >= 0 {
            data.act[idx(model.actuator_actadr[i] + slots.integral)]
        } else {
            0.0
        };
        let torque = (gainprm[4] * (u4[0] - data.actuator_length[oadr])
            + gainprm[6] * (u4[1] - data.actuator_velocity[oadr]))
            + gainprm[5] * x_i
            + u4[2];
        voltage = (gainprm[0] / gainprm[1]) * torque + gainprm[1] * data.actuator_velocity[oadr];
        let vmax = gainprm[7];
        if vmax > 0.0 && voltage.abs() >= vmax {
            v_clamped = true;
            voltage = mju_clip(voltage, -vmax, vmax);
        }
    }
    (voltage + u4[3], v_clamped)
}

/// Post-scaling pre-mechanical force of `DC` motor `i` for tendon `actfrcrange` summation
/// (`dcmotorPreMechForce`).
fn dcmotor_pre_mech_force(model: &MjModel, data: &MjData, i: usize) -> Real {
    let oadr = idx(model.actuator_outadr[i]);
    let biasprm = &model.actuator_biasprm[MJ_NBIAS * i..MJ_NBIAS * (i + 1)];
    let dynprm = &model.actuator_dynprm[MJ_NDYN * i..MJ_NDYN * (i + 1)];
    let mut f = data.actuator_force[oadr];

    if actuator_disabled(model, i)
        || model.actuator_plugin[i] >= 0
        || (model_enabled(model, EnableFlags::SLEEP)
            && actuator_sleep_state(model, data, i) == SleepState::Asleep)
    {
        return f;
    }
    if biasprm[0] != 0.0 {
        f -= biasprm[0] * (biasprm[1] * data.actuator_length[oadr] + biasprm[2]).sin();
    }
    if dynprm[5] > 0.0 {
        let gainprm = &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)];
        let slots = dcmotor_slots(dynprm, gainprm);
        let adr = idx(model.actuator_actadr[i] + slots.bristle);
        f += dynprm[5] * data.act[adr] + dynprm[6] * data.act_dot[adr];
    }
    f
}

/// Return `true` when tendon `tendon_id`'s total actuator force is clamped by `tendon_actfrcrange`
/// (`tendonActFrcClamped`).
fn tendon_act_frc_clamped(model: &MjModel, data: &MjData, tendon_id: usize) -> bool {
    if !model.tendon_actfrclimited[tendon_id] {
        return false;
    }
    let range = &model.tendon_actfrcrange[2 * tendon_id..2 * tendon_id + 2];
    let mut tendon_force: Real = 0.0;
    let nactuator = mjsize_usize(model.nactuator);
    let tid_i32 = to_i32(tendon_id);
    for j in 0..nactuator {
        if model.actuator_trntype[j] == (TrnType::Tendon as i32)
            && model.actuator_trnid[2 * j] == tid_i32
        {
            tendon_force += if model.actuator_biastype[j] == (BiasType::DcMotor as i32) {
                dcmotor_pre_mech_force(model, data, j)
            } else {
                data.actuator_force[idx(model.actuator_outadr[j])]
            };
        }
    }

    #[cfg(feature = "single-precision")]
    let tol: Real = 1e-5;
    #[cfg(not(feature = "single-precision"))]
    let tol: Real = 1e-10;

    tendon_force <= range[0] + tol * range[0].abs()
        || tendon_force >= range[1] - tol * range[1].abs()
}

/// Compute `DC` motor saturation bitmask (`DCMOTOR_SAT_*`, `dcmotorSaturation`).
fn dcmotor_saturation(model: &MjModel, data: &MjData, i: usize) -> u8 {
    let mut flags = 0_u8;
    let (v_term, v_clamped) = dcmotor_voltage(model, data, i);
    if v_clamped {
        flags |= DCMOTOR_SAT_VOLT;
    }

    let dynprm = &model.actuator_dynprm[MJ_NDYN * i..MJ_NDYN * (i + 1)];
    let gainprm = &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)];
    let k_motor = gainprm[1];
    let f_elec = if dynprm[0] > 0.0 {
        let act_adr = idx(model.actuator_actadr[i] + model.actuator_actnum[i] - 1);
        let act = if model.actuator_actearly[i] {
            next_activation(model, data, i, act_adr, data.act_dot[act_adr])
        } else {
            data.act[act_adr]
        };
        k_motor * act
    } else {
        let oadr = idx(model.actuator_outadr[i]);
        let r_motor = dcmotor_resistance(model, data, i);
        (k_motor / r_motor) * (v_term - k_motor * data.actuator_velocity[oadr])
    };

    if model.actuator_forcelimited[i] {
        let range = &model.actuator_forcerange[2 * i..2 * i + 2];
        if f_elec <= range[0] || f_elec >= range[1] {
            flags |= DCMOTOR_SAT_FORCE;
        }
    }
    if (flags & DCMOTOR_SAT_FORCE) == 0
        && model.actuator_trntype[i] == (TrnType::Tendon as i32)
        && tendon_act_frc_clamped(model, data, idx(model.actuator_trnid[2 * i]))
    {
        flags |= DCMOTOR_SAT_FORCE;
    }

    if dynprm[0] > 0.0 && dynprm[1] > 0.0 {
        let act_last = idx(model.actuator_actadr[i] + model.actuator_actnum[i] - 1);
        if data.act_dot[act_last].abs() >= dynprm[1] {
            flags |= DCMOTOR_SAT_DIMAX;
        }
    }

    flags
}

/// Return `true` if `DC` motor `i`'s electrical force is clamped (`dcmotorElecClamped`).
#[inline]
fn dcmotor_elec_clamped(model: &MjModel, data: &MjData, i: usize) -> bool {
    (dcmotor_saturation(model, data, i) & DCMOTOR_SAT_FORCE) != 0
}

/// Return `true` when actuator `i` should be skipped during `qDeriv` and discrete-metric assembly
/// because it is disabled, sleeping, or force-clamped (`mjd_actuatorDerivSkip`).
#[must_use]
pub fn actuator_deriv_skip(model: &MjModel, data: &MjData, i: usize, sleep_filter: bool) -> bool {
    if actuator_disabled(model, i) {
        return true;
    }
    if sleep_filter && actuator_sleep_state(model, data, i) == SleepState::Asleep {
        return true;
    }

    if model.actuator_biastype[i] == (BiasType::DcMotor as i32) {
        let has_mech = model.actuator_biasprm[MJ_NBIAS * i] != 0.0
            || model.actuator_dynprm[MJ_NDYN * i + 6] > 0.0;
        if !has_mech && dcmotor_elec_clamped(model, data, i) {
            return true;
        }
    } else {
        if model.actuator_forcelimited[i] {
            let oadr = idx(model.actuator_outadr[i]);
            let range = &model.actuator_forcerange[2 * i..2 * i + 2];
            if model.actuator_gaintype[i] == (GainType::So3 as i32) {
                if norm3(&slice3(&data.actuator_force, oadr)) >= range[1] {
                    return true;
                }
            } else {
                let force = data.actuator_force[oadr];
                if force <= range[0] || force >= range[1] {
                    return true;
                }
            }
        }
        if model.actuator_trntype[i] == (TrnType::Tendon as i32)
            && tendon_act_frc_clamped(model, data, idx(model.actuator_trnid[2 * i]))
        {
            return true;
        }
    }

    let trntype = model.actuator_trntype[i];
    if trntype == (TrnType::Joint as i32) || trntype == (TrnType::JointInParent as i32) {
        let jnt_id = idx(model.actuator_trnid[2 * i]);
        if model.jnt_actfrclimited[jnt_id] {
            let range = &model.jnt_actfrcrange[2 * jnt_id..2 * jnt_id + 2];
            let jnt_force = data.qfrc_actuator[idx(model.jnt_dofadr[jnt_id])];
            if jnt_force <= range[0] || jnt_force >= range[1] {
                return true;
            }
        }
    }

    false
}

/// Scalar control or `(next-)`activation input of actuator `i` (`actuatorInput`).
fn actuator_input(model: &MjModel, data: &MjData, i: usize) -> Real {
    if model.actuator_dyntype[i] == (DynType::None as i32) {
        if model.actuator_ctrlnum[i] <= 0 || model.actuator_ctrladr[i] < 0 {
            return 0.0;
        }
        let adr = idx(model.actuator_ctrladr[i]);
        let mut ctrl = if model.actuator_delay[i] == 0.0 {
            data.ctrl[adr]
        } else {
            let mut ctrl_buf = [0.0 as Real; 4];
            match read_ctrl(model, data, i, data.time, &mut ctrl_buf, -1) {
                Ok(slice) if !slice.is_empty() => slice[0],
                _ => ctrl_buf[0],
            }
        };
        if !model_disabled(model, DisableFlags::CLAMPCTRL) && model.actuator_ctrllimited[adr] {
            ctrl = mju_clip(
                ctrl,
                model.actuator_ctrlrange[2 * adr],
                model.actuator_ctrlrange[2 * adr + 1],
            );
        }
        return ctrl;
    }

    let act_adr = idx(model.actuator_actadr[i] + model.actuator_actnum[i] - 1);
    let mut act = data.act[act_adr];
    if model.actuator_actearly[i] {
        act = next_activation(model, data, i, act_adr, data.act_dot[act_adr]);
    }
    act
}

/// Scalar derivative `d(force) / d(length)` of actuator `i` across all gain and bias models
/// (`mjd_actuatorLenDeriv`).
#[must_use]
pub fn actuator_len_deriv(model: &MjModel, data: &MjData, i: usize) -> Real {
    let oadr = idx(model.actuator_outadr[i]);
    let mut bias_len: Real = 0.0;
    let mut gain_len: Real = 0.0;

    let biastype = model.actuator_biastype[i];
    if biastype == (BiasType::Affine as i32) || biastype == (BiasType::So3 as i32) {
        bias_len = model.actuator_biasprm[MJ_NBIAS * i + 1];
    } else if biastype == (BiasType::Muscle as i32) {
        bias_len = muscle_bias_len_deriv(
            data.actuator_length[oadr],
            &model.actuator_lengthrange[2 * oadr..2 * oadr + 2],
            model.actuator_acc0[oadr],
            &model.actuator_biasprm[MJ_NBIAS * i..MJ_NBIAS * (i + 1)],
        );
    } else if biastype == (BiasType::DcMotor as i32) {
        let biasprm = &model.actuator_biasprm[MJ_NBIAS * i..MJ_NBIAS * (i + 1)];
        let amp = biasprm[0];
        if amp != 0.0 {
            let np = biasprm[1];
            let phi = biasprm[2];
            bias_len = amp * np * (np * data.actuator_length[oadr] + phi).cos();
        }
    }

    let gaintype = model.actuator_gaintype[i];
    if gaintype == (GainType::Affine as i32) {
        gain_len = model.actuator_gainprm[MJ_NGAIN * i + 1];
    } else if gaintype == (GainType::Muscle as i32) {
        gain_len = muscle_gain_len_deriv(
            data.actuator_length[oadr],
            data.actuator_velocity[oadr],
            &model.actuator_lengthrange[2 * oadr..2 * oadr + 2],
            model.actuator_acc0[oadr],
            &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)],
        );
    } else if gaintype == (GainType::DcMotor as i32) {
        let sat = dcmotor_saturation(model, data, i);
        if (sat & DCMOTOR_SAT_FORCE) == 0 {
            let dynprm = &model.actuator_dynprm[MJ_NDYN * i..MJ_NDYN * (i + 1)];
            let gainprm = &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)];
            let te = dynprm[0];
            let v_clamped = (sat & DCMOTOR_SAT_VOLT) != 0;

            let mut dv_dl: Real = 0.0;
            if !v_clamped
                && (model.actuator_ctrlspec[i]
                    & (ctrl_input::POS | ctrl_input::VEL | ctrl_input::FF))
                    != 0
            {
                let r0 = mju_max(MJ_MINVAL, gainprm[0]);
                let k_motor = gainprm[1];
                dv_dl = -gainprm[4] * r0 / k_motor;
            }

            if te > 0.0 {
                if model.actuator_actearly[i] && dv_dl != 0.0 && (sat & DCMOTOR_SAT_DIMAX) == 0 {
                    let r_motor = dcmotor_resistance(model, data, i);
                    let k_motor = gainprm[1];
                    let s = 1.0 - (-model.opt.timestep / te).exp();
                    bias_len += k_motor * dv_dl * s / r_motor;
                }
            } else if dv_dl != 0.0 {
                let r_motor = dcmotor_resistance(model, data, i);
                let k_motor = gainprm[1];
                bias_len += k_motor * dv_dl / r_motor;
            }
        }
    }

    if gain_len != 0.0 {
        bias_len += gain_len * actuator_input(model, data, i);
    }

    bias_len
}

/// Scalar derivative `d(force) / d(velocity)` of actuator `i` across all gain and bias models
/// (`mjd_actuatorVelDeriv`).
#[must_use]
pub fn actuator_vel_deriv(model: &MjModel, data: &MjData, i: usize) -> Real {
    let oadr = idx(model.actuator_outadr[i]);
    let mut bias_vel: Real = 0.0;
    let mut gain_vel: Real = 0.0;

    let biastype = model.actuator_biastype[i];
    let gaintype = model.actuator_gaintype[i];
    let sat_dc = if biastype == (BiasType::DcMotor as i32) || gaintype == (GainType::DcMotor as i32)
    {
        dcmotor_saturation(model, data, i)
    } else {
        0
    };

    if biastype == (BiasType::Affine as i32) || biastype == (BiasType::So3 as i32) {
        bias_vel = model.actuator_biasprm[MJ_NBIAS * i + 2];
    } else if biastype == (BiasType::DcMotor as i32) {
        let dynprm = &model.actuator_dynprm[MJ_NDYN * i..MJ_NDYN * (i + 1)];
        let gainprm = &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)];
        if dynprm[0] <= 0.0 && (sat_dc & DCMOTOR_SAT_FORCE) == 0 {
            let r_motor = dcmotor_resistance(model, data, i);
            let k_motor = gainprm[1];
            bias_vel -= k_motor * k_motor / r_motor;
        }
    }

    if gaintype == (GainType::Affine as i32) {
        gain_vel = model.actuator_gainprm[MJ_NGAIN * i + 2];
    } else if gaintype == (GainType::Muscle as i32) {
        gain_vel = muscle_gain_vel_deriv(
            data.actuator_length[oadr],
            data.actuator_velocity[oadr],
            &model.actuator_lengthrange[2 * oadr..2 * oadr + 2],
            model.actuator_acc0[oadr],
            &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)],
        );
    } else if gaintype == (GainType::DcMotor as i32) {
        let dynprm = &model.actuator_dynprm[MJ_NDYN * i..MJ_NDYN * (i + 1)];
        let gainprm = &model.actuator_gainprm[MJ_NGAIN * i..MJ_NGAIN * (i + 1)];
        let te = dynprm[0];

        if (sat_dc & DCMOTOR_SAT_FORCE) == 0 {
            let v_clamped = (sat_dc & DCMOTOR_SAT_VOLT) != 0;
            let mut dv_dw: Real = 0.0;
            if !v_clamped
                && (model.actuator_ctrlspec[i]
                    & (ctrl_input::POS | ctrl_input::VEL | ctrl_input::FF))
                    != 0
            {
                let r0 = mju_max(MJ_MINVAL, gainprm[0]);
                let k_motor = gainprm[1];
                dv_dw = -gainprm[6] * r0 / k_motor + k_motor;
            }

            if te > 0.0 {
                if model.actuator_actearly[i] && (sat_dc & DCMOTOR_SAT_DIMAX) == 0 {
                    let r_motor = dcmotor_resistance(model, data, i);
                    let k_motor = gainprm[1];
                    let s = 1.0 - (-model.opt.timestep / te).exp();
                    bias_vel += k_motor * (dv_dw - k_motor) * s / r_motor;
                }
            } else if dv_dw != 0.0 {
                let r_motor = dcmotor_resistance(model, data, i);
                let k_motor = gainprm[1];
                bias_vel += k_motor * dv_dw / r_motor;
            }
        }

        let sigma1 = dynprm[6];
        if sigma1 > 0.0 {
            bias_vel -= sigma1;
        }
    }

    if gain_vel != 0.0 {
        bias_vel += gain_vel * actuator_input(model, data, i);
    }

    bias_vel
}

/// Return `true` when sorted `colind` all lie along a single `DoF` ancestor chain
/// (`isSingleChain`).
fn is_single_chain(dof_parentid: &[i32], colind: &[i32]) -> bool {
    let nnz = colind.len();
    if nnz <= 1 {
        return true;
    }
    let mut dof = colind[nnz - 1];
    for &ck in colind[..nnz - 1].iter().rev() {
        while dof > ck {
            dof = dof_parentid[idx(dof)];
        }
        if dof < ck {
            return false;
        }
    }
    true
}

/// Return `true` when welded bodies of `b0` and `b1` share a single kinematic chain
/// (`isSameBodyChain`).
fn is_same_body_chain(model: &MjModel, b0: usize, b1: usize) -> bool {
    let w0 = idx(model.body_weldid[b0]);
    let w1 = idx(model.body_weldid[b1]);
    let mut d0 = if model.body_dofnum[w0] != 0 {
        model.body_dofadr[w0] + model.body_dofnum[w0] - 1
    } else {
        -1
    };
    let mut d1 = if model.body_dofnum[w1] != 0 {
        model.body_dofadr[w1] + model.body_dofnum[w1] - 1
    } else {
        -1
    };
    if d0 < 0 || d1 < 0 {
        return true;
    }
    if d0 < d1 {
        core::mem::swap(&mut d0, &mut d1);
    }
    while d0 > d1 {
        d0 = model.dof_parentid[idx(d0)];
    }
    d0 == d1
}

/// Return `true` when actuator `i`'s transmission acts along a single kinematic ancestor chain
/// (`actuatorIsSingleChain`).
fn actuator_is_single_chain(model: &MjModel, data: &MjData, i: usize) -> bool {
    let id_raw = model.actuator_trnid[2 * i];
    match TrnType::try_from(model.actuator_trntype[i]) {
        Ok(TrnType::Joint | TrnType::JointInParent) => true,
        Ok(TrnType::Tendon) => {
            let tid = idx(id_raw);
            let start = idx(model.ten_J_rowadr[tid]);
            let end = start + idx(model.ten_J_rownnz[tid]);
            is_single_chain(&model.dof_parentid, &model.ten_J_colind[start..end])
        }
        Ok(TrnType::SliderCrank) => is_same_body_chain(
            model,
            idx(model.site_bodyid[idx(id_raw)]),
            idx(model.site_bodyid[idx(model.actuator_trnid[2 * i + 1])]),
        ),
        Ok(TrnType::Site | TrnType::So3) => {
            let refid = model.actuator_trnid[2 * i + 1];
            refid < 0
                || is_same_body_chain(
                    model,
                    idx(model.site_bodyid[idx(id_raw)]),
                    idx(model.site_bodyid[idx(refid)]),
                )
        }
        Ok(TrnType::Body) => {
            let oadr = idx(model.actuator_outadr[i]);
            let start = idx(data.moment_rowadr[oadr]);
            let end = start + idx(data.moment_rownnz[oadr]);
            is_single_chain(&model.dof_parentid, &data.moment_colind[start..end])
        }
        _ => false,
    }
}

/// Add `d(qfrc_actuator) / d(qvel)` into `data.qDeriv` (`mjd_actuator_vel`).
pub fn actuator_vel(model: &MjModel, data: &mut MjData) {
    if model_disabled(model, DisableFlags::ACTUATION) {
        return;
    }

    let nactuator = mjsize_usize(model.nactuator);
    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.ntree_awake) < model.ntree;

    for i in 0..nactuator {
        if actuator_deriv_skip(model, data, i, sleep_filter) {
            continue;
        }
        if !actuator_is_single_chain(model, data, i) {
            continue;
        }

        let bias_vel = actuator_vel_deriv(model, data, i);
        if bias_vel != 0.0 {
            let oadr = idx(model.actuator_outadr[i]);
            let onum = idx(model.actuator_outnum[i]);
            let b_mat = [bias_vel];
            for k in 0..onum {
                add_jtbj_sparse(
                    model,
                    &mut data.qDeriv,
                    &data.actuator_moment,
                    &b_mat,
                    1,
                    oadr + k,
                    &data.moment_rownnz,
                    &data.moment_rowadr,
                    &data.moment_colind,
                );
            }
        }
    }
}

// ------------------------- Ellipsoid & inertia-box fluid derivatives -------------------------

#[inline]
fn pow2(val: Real) -> Real {
    val * val
}

#[inline]
fn ellipsoid_max_moment(size: &[Real; 3], dir: usize) -> Real {
    let d0 = size[dir];
    let d1 = size[(dir + 1) % 3];
    let d2 = size[(dir + 2) % 3];
    (8.0 / 15.0) * MJ_PI * d0 * pow2(pow2(mju_max(d1, d2)))
}

/// Add `3x3` block `d_blk` into quadrant `(row_quad, col_quad)` (`0` or `1`) of `6x6` matrix
/// `b_mat` (`addToQuadrant`).
#[inline]
fn add_to_quadrant(b_mat: &mut [Real; 36], d_blk: &[Real; 9], row_quad: usize, col_quad: usize) {
    let r = 3 * row_quad;
    let c = 3 * col_quad;
    b_mat[6 * r + c] += d_blk[0];
    b_mat[6 * r + c + 1] += d_blk[1];
    b_mat[6 * r + c + 2] += d_blk[2];
    b_mat[6 * (r + 1) + c] += d_blk[3];
    b_mat[6 * (r + 1) + c + 1] += d_blk[4];
    b_mat[6 * (r + 1) + c + 2] += d_blk[5];
    b_mat[6 * (r + 2) + c] += d_blk[6];
    b_mat[6 * (r + 2) + c + 1] += d_blk[7];
    b_mat[6 * (r + 2) + c + 2] += d_blk[8];
}

/// Added-mass spatial force velocity derivative into `6x6` `b_mat` (`mjd_addedMassForces`).
fn added_mass_forces_deriv(
    b_mat: &mut [Real; 36],
    local_vels: &[Real; 6],
    fluid_density: Real,
    virtual_mass: &[Real; 3],
    virtual_inertia: &[Real; 3],
) {
    let lin_vel = [local_vels[3], local_vels[4], local_vels[5]];
    let ang_vel = [local_vels[0], local_vels[1], local_vels[2]];
    let virtual_lin_mom = [
        fluid_density * virtual_mass[0] * lin_vel[0],
        fluid_density * virtual_mass[1] * lin_vel[1],
        fluid_density * virtual_mass[2] * lin_vel[2],
    ];
    let virtual_ang_mom = [
        fluid_density * virtual_inertia[0] * ang_vel[0],
        fluid_density * virtual_inertia[1] * ang_vel[1],
        fluid_density * virtual_inertia[2] * ang_vel[2],
    ];
    let mut da = [0.0 as Real; 9];
    let mut db = [0.0 as Real; 9];

    cross_deriv(&virtual_ang_mom, &ang_vel, Some(&mut da), Some(&mut db));
    add_to_quadrant(b_mat, &db, 0, 0);
    for i in 0..9 {
        da[i] *= fluid_density * virtual_inertia[i % 3];
    }
    add_to_quadrant(b_mat, &da, 0, 0);

    cross_deriv(&virtual_lin_mom, &lin_vel, Some(&mut da), Some(&mut db));
    add_to_quadrant(b_mat, &db, 0, 1);
    for i in 0..9 {
        da[i] *= fluid_density * virtual_mass[i % 3];
    }
    add_to_quadrant(b_mat, &da, 0, 1);

    cross_deriv(&virtual_lin_mom, &ang_vel, Some(&mut da), Some(&mut db));
    add_to_quadrant(b_mat, &db, 1, 0);
    for i in 0..9 {
        da[i] *= fluid_density * virtual_mass[i % 3];
    }
    add_to_quadrant(b_mat, &da, 1, 1);
}

/// Viscous and quadratic rotational drag torque `3x3` derivative (`mjd_viscous_torque`).
fn viscous_torque_deriv(
    d_out: &mut [Real; 9],
    lvel: &[Real; 6],
    fluid_density: Real,
    fluid_viscosity: Real,
    size: &[Real; 3],
    slender_drag_coef: Real,
    ang_drag_coef: Real,
) {
    let d_max = mju_max(mju_max(size[0], size[1]), size[2]);
    let d_min = mju_min(mju_min(size[0], size[1]), size[2]);
    let d_mid = ((size[0] + size[1]) + size[2]) - d_max - d_min;
    let pi = MJ_PI;
    let eq_sphere_d = (2.0 / 3.0) * ((size[0] + size[1]) + size[2]);
    let lin_visc_torq_coef = pi * eq_sphere_d * eq_sphere_d * eq_sphere_d;

    let i_max = (8.0 / 15.0) * pi * d_mid * (d_max * d_max) * (d_max * d_max);
    let ii = [
        ellipsoid_max_moment(size, 0),
        ellipsoid_max_moment(size, 1),
        ellipsoid_max_moment(size, 2),
    ];
    let (x, y, z) = (lvel[0], lvel[1], lvel[2]);
    let mom_coef = [
        ang_drag_coef * ii[0] + slender_drag_coef * (i_max - ii[0]),
        ang_drag_coef * ii[1] + slender_drag_coef * (i_max - ii[1]),
        ang_drag_coef * ii[2] + slender_drag_coef * (i_max - ii[2]),
    ];
    let mom_visc = [x * mom_coef[0], y * mom_coef[1], z * mom_coef[2]];
    let density = fluid_density / mju_max(MJ_MINVAL, norm3(&mom_visc));

    let mom_sq = [
        -density * x * mom_coef[0] * mom_coef[0],
        -density * y * mom_coef[1] * mom_coef[1],
        -density * z * mom_coef[2] * mom_coef[2],
    ];
    let lin_coef = fluid_viscosity * lin_visc_torq_coef;

    *d_out = [0.0; 9];
    let diag = ((x * mom_sq[0] + y * mom_sq[1]) + z * mom_sq[2]) - lin_coef;
    d_out[0] = diag;
    d_out[4] = diag;
    d_out[8] = diag;

    d_out[0] += mom_sq[0] * x;
    d_out[1] += mom_sq[1] * x;
    d_out[2] += mom_sq[2] * x;
    d_out[3] += mom_sq[0] * y;
    d_out[4] += mom_sq[1] * y;
    d_out[5] += mom_sq[2] * y;
    d_out[6] += mom_sq[0] * z;
    d_out[7] += mom_sq[1] * z;
    d_out[8] += mom_sq[2] * z;
}

/// Viscous Stokes and projected quadratic translational drag `3x3` derivative
/// (`mjd_viscous_drag`).
fn viscous_drag_deriv(
    d_out: &mut [Real; 9],
    lvel: &[Real; 6],
    fluid_density: Real,
    fluid_viscosity: Real,
    size: &[Real; 3],
    blunt_drag_coef: Real,
    slender_drag_coef: Real,
) {
    let d_max = mju_max(mju_max(size[0], size[1]), size[2]);
    let d_min = mju_min(mju_min(size[0], size[1]), size[2]);
    let d_mid = ((size[0] + size[1]) + size[2]) - d_max - d_min;
    let pi = MJ_PI;
    let eq_sphere_d = (2.0 / 3.0) * ((size[0] + size[1]) + size[2]);
    let a_max = pi * d_max * d_mid;

    let inv_dmax = if d_max > MJ_MINVAL { 1.0 / d_max } else { 0.0 };
    let s0 = size[0] * inv_dmax;
    let s1 = size[1] * inv_dmax;
    let s2 = size[2] * inv_dmax;

    let norm = norm3(&[lvel[3], lvel[4], lvel[5]]);
    let inv_norm = if norm > MJ_MINVAL { 1.0 / norm } else { 0.0 };
    let x = lvel[3] * inv_norm;
    let y = lvel[4] * inv_norm;
    let z = lvel[5] * inv_norm;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, yz, xz) = (x * y, y * z, x * z);

    let a_raw = pow2(s1 * s2);
    let b_raw = pow2(s2 * s0);
    let c_raw = pow2(s0 * s1);
    let proj_num = (a_raw * xx + b_raw * yy) + c_raw * zz;
    let inv_proj_num = if proj_num > MJ_MINVAL {
        1.0 / proj_num
    } else {
        0.0
    };
    let a = a_raw * inv_proj_num;
    let b = b_raw * inv_proj_num;
    let c = c_raw * inv_proj_num;
    let (aa, bb, cc) = (a * a, b * b, c * c);

    let proj_denom = (aa * xx + bb * yy) + cc * zz;
    let area_scale = d_max * d_max * proj_num.sqrt();
    let da_coef = if proj_denom > MJ_MINVAL {
        pi * area_scale / proj_denom.sqrt()
    } else {
        0.0
    };

    let a_proj = pi * area_scale * proj_denom.sqrt();

    let lin_coef = fluid_viscosity * 3.0 * pi * eq_sphere_d;
    let quad_coef =
        fluid_density * (a_proj * blunt_drag_coef + slender_drag_coef * (a_max - a_proj));
    let aproj_coef = fluid_density * norm * (blunt_drag_coef - slender_drag_coef);

    let daproj_dv = [
        aproj_coef * da_coef * a * x * (b * yy * (a - b) + c * zz * (a - c)),
        aproj_coef * da_coef * b * y * (a * xx * (b - a) + c * zz * (b - c)),
        aproj_coef * da_coef * c * z * (a * xx * (c - a) + b * yy * (c - b)),
    ];

    *d_out = [xx, xy, xz, xy, yy, yz, xz, yz, zz];
    let inner = (xx + yy) + zz;
    d_out[0] += inner;
    d_out[4] += inner;
    d_out[8] += inner;

    scl_in_place(d_out, -quad_coef * norm);

    d_out[0] += daproj_dv[0] * (-x);
    d_out[1] += daproj_dv[1] * (-x);
    d_out[2] += daproj_dv[2] * (-x);
    d_out[3] += daproj_dv[0] * (-y);
    d_out[4] += daproj_dv[1] * (-y);
    d_out[5] += daproj_dv[2] * (-y);
    d_out[6] += daproj_dv[0] * (-z);
    d_out[7] += daproj_dv[1] * (-z);
    d_out[8] += daproj_dv[2] * (-z);

    d_out[0] -= lin_coef;
    d_out[4] -= lin_coef;
    d_out[8] -= lin_coef;
}

/// Kutta circulation lift `3x3` translational derivative (`mjd_kutta_lift`).
fn kutta_lift_deriv(
    d_out: &mut [Real; 9],
    lvel: &[Real; 6],
    fluid_density: Real,
    size: &[Real; 3],
    kutta_lift_coef: Real,
) {
    let d_max = mju_max(mju_max(size[0], size[1]), size[2]);
    let inv_dmax = if d_max > MJ_MINVAL { 1.0 / d_max } else { 0.0 };
    let s0 = size[0] * inv_dmax;
    let s1 = size[1] * inv_dmax;
    let s2 = size[2] * inv_dmax;

    let norm = norm3(&[lvel[3], lvel[4], lvel[5]]);
    let inv_norm = if norm > MJ_MINVAL { 1.0 / norm } else { 0.0 };
    let x = lvel[3] * inv_norm;
    let y = lvel[4] * inv_norm;
    let z = lvel[5] * inv_norm;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, yz, xz) = (x * y, y * z, x * z);

    let a_raw = pow2(s1 * s2);
    let b_raw = pow2(s2 * s0);
    let c_raw = pow2(s0 * s1);
    let proj_num = (a_raw * xx + b_raw * yy) + c_raw * zz;
    let inv_proj_num = if proj_num > MJ_MINVAL {
        1.0 / proj_num
    } else {
        0.0
    };
    let a = a_raw * inv_proj_num;
    let b = b_raw * inv_proj_num;
    let c = c_raw * inv_proj_num;
    let (aa, bb, cc) = (a * a, b * b, c * c);

    let proj_denom = (aa * xx + bb * yy) + cc * zz;
    let area_scale = d_max * d_max * proj_num.sqrt();
    let df_denom = if proj_denom > MJ_MINVAL {
        MJ_PI * kutta_lift_coef * fluid_density * area_scale * norm / proj_denom.sqrt()
    } else {
        0.0
    };

    let dfx_coef = yy * (a - b) + zz * (a - c);
    let dfy_coef = xx * (b - a) + zz * (b - c);
    let dfz_coef = xx * (c - a) + yy * (c - b);
    let proj_term = if proj_denom > MJ_MINVAL {
        1.0 / proj_denom
    } else {
        0.0
    };
    let cos_term: Real = 1.0;

    *d_out = [0.0, b - a, c - a, a - b, 0.0, c - b, a - c, b - c, 0.0];
    scl_in_place(d_out, 2.0);

    let inner_term = [
        aa * proj_term - a + cos_term,
        bb * proj_term - b + cos_term,
        cc * proj_term - c + cos_term,
    ];
    d_out[0] += inner_term[0] * dfx_coef;
    d_out[1] += inner_term[1] * dfx_coef;
    d_out[2] += inner_term[2] * dfx_coef;
    d_out[3] += inner_term[0] * dfy_coef;
    d_out[4] += inner_term[1] * dfy_coef;
    d_out[5] += inner_term[2] * dfy_coef;
    d_out[6] += inner_term[0] * dfz_coef;
    d_out[7] += inner_term[1] * dfz_coef;
    d_out[8] += inner_term[2] * dfz_coef;

    d_out[0] *= xx;
    d_out[1] *= xy;
    d_out[2] *= xz;
    d_out[3] *= xy;
    d_out[4] *= yy;
    d_out[5] *= yz;
    d_out[6] *= xz;
    d_out[7] *= yz;
    d_out[8] *= zz;

    d_out[0] -= dfx_coef;
    d_out[4] -= dfy_coef;
    d_out[8] -= dfz_coef;

    scl_in_place(d_out, df_denom);
}

/// Magnus rotational lift spatial derivative into `6x6` `b_mat` (`mjd_magnus_force`).
fn magnus_force_deriv(
    b_mat: &mut [Real; 36],
    lvel: &[Real; 6],
    fluid_density: Real,
    size: &[Real; 3],
    magnus_lift_coef: Real,
) {
    let volume = (4.0 / 3.0) * MJ_PI * size[0] * size[1] * size[2];
    let magnus_coef = magnus_lift_coef * fluid_density * volume;

    let lin_vel = [
        magnus_coef * lvel[3],
        magnus_coef * lvel[4],
        magnus_coef * lvel[5],
    ];
    let ang_vel = [
        magnus_coef * lvel[0],
        magnus_coef * lvel[1],
        magnus_coef * lvel[2],
    ];

    let mut d_ang = [0.0 as Real; 9];
    let mut d_lin = [0.0 as Real; 9];
    cross_deriv(&ang_vel, &lin_vel, Some(&mut d_ang), Some(&mut d_lin));

    add_to_quadrant(b_mat, &d_ang, 1, 0);
    add_to_quadrant(b_mat, &d_lin, 1, 1);
}

/// Project `3x3` drag derivative `d_mat` to the nearest symmetric negative-semidefinite matrix by
/// clamping positive eigenvalues of its symmetric part to `0` (`dragDissipative`).
fn drag_dissipative(d_mat: &mut [Real; 9]) {
    let d_orig = *d_mat;
    symmetrize(d_mat, &d_orig, 3);

    let (a00, a01, a02) = (-d_mat[0], -d_mat[1], -d_mat[2]);
    let (a11, a12, a22) = (-d_mat[4], -d_mat[5], -d_mat[8]);
    let trace = (a00 + a11) + a22;
    if trace > 0.0 {
        #[cfg(feature = "single-precision")]
        let tol: Real = trace * 1e-4;
        #[cfg(not(feature = "single-precision"))]
        let tol: Real = trace * 1e-12;

        let b00 = a00 - tol;
        if b00 > 0.0 {
            let l10 = a01 / b00;
            let p1 = (a11 - tol) - l10 * a01;
            if p1 > 0.0 {
                let l20 = a02 / b00;
                let s21 = a12 - l20 * a01;
                let p2 = (a22 - tol) - l20 * a02 - (s21 / p1) * s21;
                if p2 > 0.0 {
                    return;
                }
            }
        }
    }

    let mut eigval = [0.0 as Real; 3];
    let mut eigvec = [0.0 as Real; 9];
    let mut quat = [0.0 as Real; 4];
    let d_sym = *d_mat;
    let _ = eig3(&mut eigval, &mut eigvec, &mut quat, &d_sym);

    if eigval[0] <= 0.0 {
        return;
    }

    *d_mat = [0.0; 9];
    for e in 0..3 {
        let value = mju_min(0.0, eigval[e]);
        for i in 0..3 {
            for j in 0..3 {
                d_mat[3 * i + j] += value * eigvec[3 * i + e] * eigvec[3 * j + e];
            }
        }
    }
}

#[allow(clippy::float_cmp)]
fn ellipsoid_fluid_with_scratch(
    model: &MjModel,
    data: &MjData,
    res: &mut [Real],
    bodyid: usize,
    flg_dragonly: bool,
    sc: &mut FluidScratch,
) {
    let geom_num = idx(model.body_geomnum[bodyid]);
    if geom_num == 0 {
        return;
    }
    let nv = mjsize_usize(model.nv);
    if nv == 0 {
        return;
    }

    let sparse = is_sparse(model);
    let mut nnz = nv;
    let mut rownnz = [0_i32; 6];
    let mut rowadr = [0_i32; 6];
    reuse_zero(&mut sc.j_mat, 6 * nv);
    reuse_zero(&mut sc.tmp, 3 * nv);
    reuse_zero(&mut sc.colind, 6 * nv);

    if sparse {
        nnz = body_chain(model, bodyid, &mut sc.colind[..nv]);
        if nnz == 0 {
            return;
        }
        let nnz_i32 = to_i32(nnz);
        rownnz[0] = nnz_i32;
        rowadr[0] = 0;
        for i in 1..6 {
            rownnz[i] = nnz_i32;
            rowadr[i] = rowadr[i - 1] + nnz_i32;
            sc.colind.copy_within(0..nnz, i * nnz);
        }
    }

    let geom_start = idx(model.body_geomadr[bodyid]);
    let root_id = idx(model.body_rootid[bodyid]);
    let root_com = slice3(&data.subtree_com, 3 * root_id);

    for j in 0..geom_num {
        let geomid = geom_start + j;
        let gtype = GeomType::try_from(model.geom_type[geomid]).unwrap_or(GeomType::Box);
        let semiaxes = geom_semi_axes(&slice3(&model.geom_size, 3 * geomid), gtype);
        let inter = read_fluid_geom_interaction(
            &model.geom_fluid[MJ_NFLUID * geomid..MJ_NFLUID * (geomid + 1)],
        );
        if inter.interaction_coef == 0.0 {
            continue;
        }

        let mut lvel =
            object_velocity(model, data, ObjType::Geom, geomid, true).unwrap_or([0.0; 6]);
        let wind = [
            0.0,
            0.0,
            0.0,
            model.opt.wind[0],
            model.opt.wind[1],
            model.opt.wind[2],
        ];
        let gpos = slice3(&data.geom_xpos, 3 * geomid);
        let gmat = slice9(&data.geom_xmat, 9 * geomid);
        let lwind = transform_spatial(&wind, false, &gpos, &root_com, Some(&gmat));

        let mut lvel_lin = [lvel[3], lvel[4], lvel[5]];
        sub_from3(&mut lvel_lin, &[lwind[3], lwind[4], lwind[5]]);
        lvel[3] = lvel_lin[0];
        lvel[4] = lvel_lin[1];
        lvel[5] = lvel_lin[2];

        {
            let (j_rot, j_trn) = sc.j_mat[..6 * nnz].split_at_mut(3 * nnz);
            if sparse {
                jac_sparse(
                    model,
                    data,
                    Some(j_trn),
                    Some(j_rot),
                    &gpos,
                    idx(model.geom_bodyid[geomid]),
                    nnz,
                    &sc.colind[..nnz],
                    false,
                );
            } else {
                jac_geom(model, data, Some(j_trn), Some(j_rot), geomid);
            }
        }

        mul_mat_t_mat(
            &mut sc.tmp[..3 * nnz],
            &gmat,
            &sc.j_mat[..3 * nnz],
            3,
            3,
            nnz,
        );
        sc.j_mat[..3 * nnz].copy_from_slice(&sc.tmp[..3 * nnz]);
        mul_mat_t_mat(
            &mut sc.tmp[..3 * nnz],
            &gmat,
            &sc.j_mat[3 * nnz..6 * nnz],
            3,
            3,
            nnz,
        );
        sc.j_mat[3 * nnz..6 * nnz].copy_from_slice(&sc.tmp[..3 * nnz]);

        let mut b_mat = [0.0 as Real; 36];
        let mut d_blk = [0.0 as Real; 9];

        if !flg_dragonly {
            magnus_force_deriv(
                &mut b_mat,
                &lvel,
                model.opt.density,
                &semiaxes,
                inter.magnus_lift_coef,
            );

            kutta_lift_deriv(
                &mut d_blk,
                &lvel,
                model.opt.density,
                &semiaxes,
                inter.kutta_lift_coef,
            );
            add_to_quadrant(&mut b_mat, &d_blk, 1, 1);
        }

        viscous_drag_deriv(
            &mut d_blk,
            &lvel,
            model.opt.density,
            model.opt.viscosity,
            &semiaxes,
            inter.blunt_drag_coef,
            inter.slender_drag_coef,
        );
        if flg_dragonly {
            drag_dissipative(&mut d_blk);
        }
        add_to_quadrant(&mut b_mat, &d_blk, 1, 1);

        viscous_torque_deriv(
            &mut d_blk,
            &lvel,
            model.opt.density,
            model.opt.viscosity,
            &semiaxes,
            inter.slender_drag_coef,
            inter.ang_drag_coef,
        );
        if flg_dragonly {
            drag_dissipative(&mut d_blk);
        }
        add_to_quadrant(&mut b_mat, &d_blk, 0, 0);

        if !flg_dragonly {
            added_mass_forces_deriv(
                &mut b_mat,
                &lvel,
                model.opt.density,
                &inter.virtual_mass,
                &inter.virtual_inertia,
            );
        }

        if !flg_dragonly
            && model.opt.integrator == (Integrator::ImplicitFast as i32)
            && !is_free_body(model, root_id)
        {
            let b_copy = b_mat;
            symmetrize(&mut b_mat, &b_copy, 6);
        }

        if inter.interaction_coef != 1.0 {
            scl_in_place(&mut b_mat, inter.interaction_coef);
        }

        if sparse {
            add_jtbj_sparse(
                model,
                res,
                &sc.j_mat[..6 * nnz],
                &b_mat,
                6,
                0,
                &rownnz,
                &rowadr,
                &sc.colind[..6 * nnz],
            );
        } else {
            add_jtbj(model, res, &sc.j_mat[..6 * nv], &b_mat, 6, &mut sc.row);
        }
    }
}

/// Accumulate geom-level ellipsoid fluid velocity derivatives of `bodyid` into `res` in `D`
/// sparsity layout (`mjd_ellipsoidFluid`).
///
/// When `flg_dragonly` is `true`, retains only the symmetric negative-semidefinite dissipative
/// drag blocks for the discrete effective metric. Scales each geom's `6x6` spatial derivative
/// matrix `B` by `geom_fluid[0]` (`interaction_coef`) to match [`crate::passive::fluid`].
pub fn ellipsoid_fluid(
    model: &MjModel,
    data: &mut MjData,
    res: &mut [Real],
    bodyid: usize,
    flg_dragonly: bool,
) {
    if idx(model.body_geomnum[bodyid]) == 0 || mjsize_usize(model.nv) == 0 {
        return;
    }
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        ellipsoid_fluid_with_scratch(model, data, res, bodyid, flg_dragonly, &mut sc.fluid);
    });
}

fn inertia_box_fluid_with_scratch(
    model: &MjModel,
    data: &MjData,
    res: &mut [Real],
    bodyid: usize,
    sc: &mut FluidScratch,
) {
    let nv = mjsize_usize(model.nv);
    if nv == 0 {
        return;
    }

    let inertia = &model.body_inertia[3 * bodyid..3 * bodyid + 3];
    let mass = model.body_mass[bodyid];
    let bx = [
        (mju_max(MJ_MINVAL, (inertia[1] + inertia[2]) - inertia[0]) / mass * 6.0).sqrt(),
        (mju_max(MJ_MINVAL, (inertia[0] + inertia[2]) - inertia[1]) / mass * 6.0).sqrt(),
        (mju_max(MJ_MINVAL, (inertia[0] + inertia[1]) - inertia[2]) / mass * 6.0).sqrt(),
    ];

    let mut lvel = object_velocity(model, data, ObjType::Body, bodyid, true).unwrap_or([0.0; 6]);
    let wind = [
        0.0,
        0.0,
        0.0,
        model.opt.wind[0],
        model.opt.wind[1],
        model.opt.wind[2],
    ];
    let xipos = slice3(&data.xipos, 3 * bodyid);
    let ximat = slice9(&data.ximat, 9 * bodyid);
    let root_com = slice3(&data.subtree_com, 3 * idx(model.body_rootid[bodyid]));
    let lwind = transform_spatial(&wind, false, &xipos, &root_com, Some(&ximat));

    let mut lvel_lin = [lvel[3], lvel[4], lvel[5]];
    sub_from3(&mut lvel_lin, &[lwind[3], lwind[4], lwind[5]]);
    lvel[3] = lvel_lin[0];
    lvel[4] = lvel_lin[1];
    lvel[5] = lvel_lin[2];

    let sparse = is_sparse(model);
    let mut nnz = nv;
    let mut rownnz = [0_i32; 6];
    let mut rowadr = [0_i32; 6];
    reuse_zero(&mut sc.j_mat, 6 * nv);
    reuse_zero(&mut sc.tmp, 3 * nv);
    reuse_zero(&mut sc.colind, 6 * nv);

    if sparse {
        nnz = body_chain(model, bodyid, &mut sc.colind[..nv]);
        if nnz == 0 {
            return;
        }
        {
            let (j_rot, j_trn) = sc.j_mat[..6 * nnz].split_at_mut(3 * nnz);
            jac_sparse(
                model,
                data,
                Some(j_trn),
                Some(j_rot),
                &xipos,
                bodyid,
                nnz,
                &sc.colind[..nnz],
                false,
            );
        }
        let nnz_i32 = to_i32(nnz);
        rownnz[0] = nnz_i32;
        rowadr[0] = 0;
        for j in 1..6 {
            rownnz[j] = nnz_i32;
            rowadr[j] = rowadr[j - 1] + nnz_i32;
            sc.colind.copy_within(0..nnz, j * nnz);
        }
    } else {
        let (j_rot, j_trn) = sc.j_mat[..6 * nv].split_at_mut(3 * nv);
        jac_body_com(model, data, Some(j_trn), Some(j_rot), bodyid);
    }

    mul_mat_t_mat(
        &mut sc.tmp[..3 * nnz],
        &ximat,
        &sc.j_mat[..3 * nnz],
        3,
        3,
        nnz,
    );
    sc.j_mat[..3 * nnz].copy_from_slice(&sc.tmp[..3 * nnz]);
    mul_mat_t_mat(
        &mut sc.tmp[..3 * nnz],
        &ximat,
        &sc.j_mat[3 * nnz..6 * nnz],
        3,
        3,
        nnz,
    );
    sc.j_mat[3 * nnz..6 * nnz].copy_from_slice(&sc.tmp[..3 * nnz]);

    if model.opt.viscosity > 0.0 {
        let diam = ((bx[0] + bx[1]) + bx[2]) / 3.0;

        let b_rot = [-MJ_PI * diam * diam * diam * model.opt.viscosity];
        for j in 0..3 {
            if sparse {
                add_jtbj_sparse(
                    model,
                    res,
                    &sc.j_mat[..6 * nnz],
                    &b_rot,
                    1,
                    j,
                    &rownnz,
                    &rowadr,
                    &sc.colind[..6 * nnz],
                );
            } else {
                add_jtbj(
                    model,
                    res,
                    &sc.j_mat[j * nv..(j + 1) * nv],
                    &b_rot,
                    1,
                    &mut sc.row,
                );
            }
        }

        let b_trn = [-3.0 * MJ_PI * diam * model.opt.viscosity];
        for j in 0..3 {
            if sparse {
                add_jtbj_sparse(
                    model,
                    res,
                    &sc.j_mat[..6 * nnz],
                    &b_trn,
                    1,
                    3 + j,
                    &rownnz,
                    &rowadr,
                    &sc.colind[..6 * nnz],
                );
            } else {
                add_jtbj(
                    model,
                    res,
                    &sc.j_mat[(3 + j) * nv..(4 + j) * nv],
                    &b_trn,
                    1,
                    &mut sc.row,
                );
            }
        }
    }

    if model.opt.density > 0.0 {
        let bx0_4 = bx[0] * bx[0] * bx[0] * bx[0];
        let bx1_4 = bx[1] * bx[1] * bx[1] * bx[1];
        let bx2_4 = bx[2] * bx[2] * bx[2] * bx[2];

        let b_vals = [
            -model.opt.density * bx[0] * (bx1_4 + bx2_4) * 2.0 * lvel[0].abs() / 64.0,
            -model.opt.density * bx[1] * (bx0_4 + bx2_4) * 2.0 * lvel[1].abs() / 64.0,
            -model.opt.density * bx[2] * (bx0_4 + bx1_4) * 2.0 * lvel[2].abs() / 64.0,
            -model.opt.density * bx[1] * bx[2] * lvel[3].abs(),
            -model.opt.density * bx[0] * bx[2] * lvel[4].abs(),
            -model.opt.density * bx[0] * bx[1] * lvel[5].abs(),
        ];

        for (j, &b_scalar) in b_vals.iter().enumerate() {
            let b_arr = [b_scalar];
            if sparse {
                add_jtbj_sparse(
                    model,
                    res,
                    &sc.j_mat[..6 * nnz],
                    &b_arr,
                    1,
                    j,
                    &rownnz,
                    &rowadr,
                    &sc.colind[..6 * nnz],
                );
            } else {
                add_jtbj(
                    model,
                    res,
                    &sc.j_mat[j * nv..(j + 1) * nv],
                    &b_arr,
                    1,
                    &mut sc.row,
                );
            }
        }
    }
}

/// Accumulate body-level inertia-box fluid velocity derivatives of `bodyid` into `res` in `D`
/// sparsity layout (`mjd_inertiaBoxFluid`).
pub fn inertia_box_fluid(model: &MjModel, data: &mut MjData, res: &mut [Real], bodyid: usize) {
    if mjsize_usize(model.nv) == 0 {
        return;
    }
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        inertia_box_fluid_with_scratch(model, data, res, bodyid, &mut sc.fluid);
    });
}

// ------------------------- Passive & smooth velocity derivatives -------------------------

fn passive_vel_with_scratch(model: &MjModel, data: &mut MjData, sc: &mut FluidScratch) {
    if model_disabled(model, DisableFlags::SPRING) && model_disabled(model, DisableFlags::DAMPER) {
        return;
    }

    let sleep_filter =
        model_enabled(model, EnableFlags::SLEEP) && MjSize::from(data.ntree_awake) < model.ntree;
    let nbody = if sleep_filter {
        idx(data.nbody_awake)
    } else {
        mjsize_usize(model.nbody)
    };

    // Gate on nonzero, matching `mj_fluid`; C gates on positive here (`D-FLUID-ELLIPSOID-DERIV`).
    if model.opt.viscosity != 0.0 || model.opt.density != 0.0 {
        let mut qderiv = core::mem::take(&mut data.qDeriv);
        for b in 0..nbody {
            let i = if sleep_filter {
                idx(data.body_awake_ind[b])
            } else {
                b
            };
            if model.body_mass[i] < MJ_MINVAL {
                continue;
            }
            let geom_num = idx(model.body_geomnum[i]);
            let use_ellipsoid = if geom_num > 0 {
                let geom_start = idx(model.body_geomadr[i]);
                (0..geom_num).any(|j| model.geom_fluid[MJ_NFLUID * (geom_start + j)] > 0.0)
            } else {
                false
            };
            if use_ellipsoid {
                ellipsoid_fluid_with_scratch(model, data, &mut qderiv, i, false, sc);
            } else {
                inertia_box_fluid_with_scratch(model, data, &mut qderiv, i, sc);
            }
        }
        data.qDeriv = qderiv;
    }

    if model_disabled(model, DisableFlags::DAMPER) {
        return;
    }

    let nv = mjsize_usize(model.nv);
    let nv_awake = if sleep_filter { idx(data.nv_awake) } else { nv };
    for j in 0..nv_awake {
        let i = if sleep_filter {
            idx(data.dof_awake_ind[j])
        } else {
            j
        };
        let v = data.qvel[i];
        let mut poly = [0.0 as Real; MJ_NPOLY];
        poly.copy_from_slice(&model.dof_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)]);
        let damping = model.dof_damping[i]
            + actuator_damping(model, ObjType::Joint, idx(model.dof_jntid[i]), &mut poly);
        let adr = idx(model.D_rowadr[i]) + idx(model.D_diag[i]);
        data.qDeriv[adr] -= x_poly_force(damping, &poly, v, true);
    }

    let ntendon = mjsize_usize(model.ntendon);
    for i in 0..ntendon {
        if sleep_filter {
            let treenum = model.tendon_treenum[i];
            let id1 = model.tendon_treeid[2 * i];
            if treenum == 1 && data.tree_awake[idx(id1)] == 0 {
                continue;
            }
            let id2 = model.tendon_treeid[2 * i + 1];
            if treenum == 2 && data.tree_awake[idx(id1)] == 0 && data.tree_awake[idx(id2)] == 0 {
                continue;
            }
        }

        let start = idx(model.ten_J_rowadr[i]);
        let end = start + idx(model.ten_J_rownnz[i]);
        if !is_single_chain(&model.dof_parentid, &model.ten_J_colind[start..end]) {
            continue;
        }

        let mut dt_dv: Real = 0.0;
        let b_scalar = if tendon_cable(model, data, i, None, None, None, None, Some(&mut dt_dv)) {
            -dt_dv
        } else {
            let v = data.ten_velocity[i];
            let mut poly = [0.0 as Real; MJ_NPOLY];
            poly.copy_from_slice(&model.tendon_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)]);
            let damping =
                model.tendon_damping[i] + actuator_damping(model, ObjType::Tendon, i, &mut poly);
            -x_poly_force(damping, &poly, v, true)
        };

        if b_scalar == 0.0 {
            continue;
        }

        let b_arr = [b_scalar];
        add_jtbj_sparse(
            model,
            &mut data.qDeriv,
            &data.ten_J,
            &b_arr,
            1,
            i,
            &model.ten_J_rownnz,
            &model.ten_J_rowadr,
            &model.ten_J_colind,
        );
    }
}

/// Add `d(qfrc_passive) / d(qvel)` (fluid drag/lift/added-mass, joint `DoF` damping, and
/// single-chain tendon damping) into `data.qDeriv` (`mjd_passive_vel`).
pub fn passive_vel(model: &MjModel, data: &mut MjData) {
    if model_disabled(model, DisableFlags::SPRING) && model_disabled(model, DisableFlags::DAMPER) {
        return;
    }
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        passive_vel_with_scratch(model, data, &mut sc.fluid);
    });
}

/// Evaluate analytical velocity derivative of smooth generalized forces into `data.qDeriv`:
/// `d(qfrc_actuator + qfrc_passive - [qfrc_bias]) / d(qvel)` (`mjd_smooth_vel`).
///
/// Always zeroes `data.qDeriv[..nD]` in full before accumulating awake contributions so trees that
/// transition to sleep mid-run never retain stale non-zero derivative rows.
pub fn smooth_vel(model: &MjModel, data: &mut MjData, flg_bias: bool) {
    let n_d = mjsize_usize(model.nD);
    data.qDeriv[..n_d].fill(0.0);

    actuator_vel(model, data);
    with_slot::<DerivScratch, _>(data, SLOT_DERIV, |data, sc| {
        passive_vel_with_scratch(model, data, &mut sc.fluid);
        if flg_bias {
            rne_vel(model, data, &mut sc.rne);
        }
    });
}

#[cfg(test)]
mod tests {
    use mujoco_types::MjModelSizes;

    use super::*;
    use crate::forward::forward;
    use crate::math::normalize4;
    use crate::passive::fluid;
    use crate::setconst::set_const;
    use crate::spatial::{axis_angle_2_quat, quat_integrate};
    use crate::support::make_data;

    #[cfg(feature = "single-precision")]
    const FD_EPS: Real = 5e-4;
    #[cfg(not(feature = "single-precision"))]
    const FD_EPS: Real = 1e-6;

    #[cfg(feature = "single-precision")]
    const FD_TOL: Real = 5e-3;
    #[cfg(not(feature = "single-precision"))]
    const FD_TOL: Real = 1e-5;

    #[test]
    fn sub_quat_deriv_matches_central_finite_differences() {
        let mut a_axis: [Real; 3] = [0.6, -0.3, 0.75];
        let _ = normalize3(&mut a_axis);
        let qa = axis_angle_2_quat(&a_axis, 1.15);

        let mut b_axis: [Real; 3] = [-0.25, 0.8, 0.4];
        let _ = normalize3(&mut b_axis);
        let qb = axis_angle_2_quat(&b_axis, 0.72);

        let mut da = [0.0 as Real; 9];
        let mut db = [0.0 as Real; 9];
        sub_quat_deriv(&qa, &qb, Some(&mut da), Some(&mut db));

        for k in 0..3 {
            let mut ek = [0.0 as Real; 3];
            ek[k] = 1.0;

            let mut qa_p = qa;
            quat_integrate(&mut qa_p, &ek, FD_EPS);
            let mut qa_m = qa;
            quat_integrate(&mut qa_m, &ek, -FD_EPS);
            let fa_p = sub_quat(&qa_p, &qb);
            let fa_m = sub_quat(&qa_m, &qb);
            for r in 0..3 {
                let fd = (fa_p[r] - fa_m[r]) / (2.0 * FD_EPS);
                assert!(
                    (da[3 * r + k] - fd).abs() < FD_TOL,
                    "da[{r},{k}] = {}, fd = {fd}",
                    da[3 * r + k]
                );
            }

            let mut qb_p = qb;
            quat_integrate(&mut qb_p, &ek, FD_EPS);
            let mut qb_m = qb;
            quat_integrate(&mut qb_m, &ek, -FD_EPS);
            let fb_p = sub_quat(&qa, &qb_p);
            let fb_m = sub_quat(&qa, &qb_m);
            for r in 0..3 {
                let fd = (fb_p[r] - fb_m[r]) / (2.0 * FD_EPS);
                assert!(
                    (db[3 * r + k] - fd).abs() < FD_TOL,
                    "db[{r},{k}] = {}, fd = {fd}",
                    db[3 * r + k]
                );
            }
        }

        // Near-zero relative angle branch (`half_angle < 6e-8` -> identity / negative identity).
        let mut da_zero = [0.0 as Real; 9];
        let mut db_zero = [0.0 as Real; 9];
        sub_quat_deriv(&qa, &qa, Some(&mut da_zero), Some(&mut db_zero));
        let eye: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        for i in 0..9 {
            assert!((da_zero[i] - eye[i]).abs() < 1e-6);
            assert!((db_zero[i] + eye[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn quat_integrate_deriv_matches_central_finite_differences_both_branches() {
        let mut q0: [Real; 4] = [0.7, -0.3, 0.5, 0.4];
        let _ = normalize4(&mut q0);

        // Test both the Horner Taylor branch (`|scale * vel| <= 1/32`) and full trig branch.
        let cases: [([Real; 3], Real); 2] = [([0.05, -0.04, 0.03], 0.1), ([1.8, -1.2, 0.95], 0.45)];

        for (vel, scale) in cases {
            let mut dquat = [0.0 as Real; 9];
            let mut dvel = [0.0 as Real; 9];
            let mut dscale = [0.0 as Real; 3];
            quat_integrate_deriv(&vel, scale, &mut dquat, &mut dvel, &mut dscale);

            let mut q_nom = q0;
            quat_integrate(&mut q_nom, &vel, scale);

            for k in 0..3 {
                let mut ek = [0.0 as Real; 3];
                ek[k] = 1.0;

                // Perturb initial quaternion in right-tangent space.
                let mut q_p = q0;
                quat_integrate(&mut q_p, &ek, FD_EPS);
                quat_integrate(&mut q_p, &vel, scale);
                let mut q_m = q0;
                quat_integrate(&mut q_m, &ek, -FD_EPS);
                quat_integrate(&mut q_m, &vel, scale);
                let dq_p = sub_quat(&q_p, &q_nom);
                let dq_m = sub_quat(&q_m, &q_nom);
                for r in 0..3 {
                    let fd = (dq_p[r] - dq_m[r]) / (2.0 * FD_EPS);
                    assert!(
                        (dquat[3 * r + k] - fd).abs() < FD_TOL,
                        "dquat[{r},{k}] = {}, fd = {fd}",
                        dquat[3 * r + k]
                    );
                }

                // Perturb velocity (`dvel` is w.r.t. `scale * vel`, so scale * dvel matches d/dvel).
                let mut vp = vel;
                vp[k] += FD_EPS;
                let mut q_vp = q0;
                quat_integrate(&mut q_vp, &vp, scale);

                let mut vm = vel;
                vm[k] -= FD_EPS;
                let mut q_vm = q0;
                quat_integrate(&mut q_vm, &vm, scale);

                let dv_p = sub_quat(&q_vp, &q_nom);
                let dv_m = sub_quat(&q_vm, &q_nom);
                for r in 0..3 {
                    let fd = (dv_p[r] - dv_m[r]) / (2.0 * FD_EPS);
                    assert!(
                        (scale * dvel[3 * r + k] - fd).abs() < FD_TOL,
                        "scale*dvel[{r},{k}] = {}, fd = {fd}",
                        scale * dvel[3 * r + k]
                    );
                }
            }

            // Perturb `scale`.
            let mut q_sp = q0;
            quat_integrate(&mut q_sp, &vel, scale + FD_EPS);
            let mut q_sm = q0;
            quat_integrate(&mut q_sm, &vel, scale - FD_EPS);
            let ds_p = sub_quat(&q_sp, &q_nom);
            let ds_m = sub_quat(&q_sm, &q_nom);
            for r in 0..3 {
                let fd = (ds_p[r] - ds_m[r]) / (2.0 * FD_EPS);
                assert!(
                    (dscale[r] - fd).abs() < FD_TOL,
                    "dscale[{r}] = {}, fd = {fd}",
                    dscale[r]
                );
            }
        }
    }

    /// Build a 2-tree (`Free` `6-DoF` rigid body + 2-link `Hinge` chain with velocity actuator and
    /// ellipsoid fluid geom) model with exact `B`/`C`/`D` kinematic-tree sparsity.
    fn build_two_tree_test_model() -> (MjModel, MjData) {
        // Bodies: 0 = world, 1 = free body (6 DoFs: 0..6), 2 = hinge root (DoF 6), 3 = hinge child (DoF 7).
        // B nonzeros: body 0 -> 0, body 1 -> 6, body 2 -> 1, body 3 -> 2 => nB = 9.
        // M (lower-tri) nonzeros: rows 0..6 -> 1+2+3+4+5+6 = 21, row 6 -> 1, row 7 -> 2 => nM = nC = 24.
        // D (full tree block) nonzeros: 6*6 + 2*2 = 40 => nD = 40.
        let sizes = MjModelSizes {
            nq: 9,
            nv: 8,
            nu: 1,
            nactuator: 1,
            nout: 1,
            nbody: 4,
            njnt: 3,
            ntree: 2,
            nM: 24,
            nB: 10,
            nC: 24,
            nD: 40,
            ngeom: 1,
            nJmom: 1,
            narena: 16_384,
            ..MjModelSizes::default()
        };
        let mut m = MjModel::make_from_sizes(&sizes).expect("valid two-tree model sizes");
        m.opt.timestep = 0.01;
        m.opt.integrator = Integrator::Implicit as i32;
        m.opt.gravity = [0.0, 0.0, -9.81];

        m.qpos0
            .copy_from_slice(&[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.2, -0.35]);
        m.qpos_spring.copy_from_slice(&m.qpos0);

        m.body_parentid.copy_from_slice(&[0, 0, 0, 2]);
        m.body_rootid.copy_from_slice(&[0, 1, 2, 2]);
        m.body_weldid.copy_from_slice(&[0, 1, 2, 3]);
        m.body_mocapid.fill(-1);
        m.body_jntnum.copy_from_slice(&[0, 1, 1, 1]);
        m.body_jntadr.copy_from_slice(&[-1, 0, 1, 2]);
        m.body_dofnum.copy_from_slice(&[0, 6, 1, 1]);
        m.body_dofadr.copy_from_slice(&[-1, 0, 6, 7]);
        m.body_treeid.copy_from_slice(&[-1, 0, 1, 1]);
        m.body_geomnum.copy_from_slice(&[0, 1, 0, 0]);
        m.body_geomadr.copy_from_slice(&[-1, 0, -1, -1]);
        m.body_pos.copy_from_slice(&[
            0.0, 0.0, 0.0, // world
            0.0, 0.0, 0.0, // free
            1.0, 0.0, 0.0, // hinge1
            0.0, 0.6, 0.1, // hinge2
        ]);
        m.body_quat.copy_from_slice(&[
            1.0, 0.0, 0.0, 0.0, // world
            1.0, 0.0, 0.0, 0.0, // free
            1.0, 0.0, 0.0, 0.0, // hinge1
            1.0, 0.0, 0.0, 0.0, // hinge2
        ]);
        m.body_ipos.copy_from_slice(&[
            0.0, 0.0, 0.0, // world
            0.12, -0.08, 0.05, // off-center CoM on free body!
            0.0, 0.25, 0.0, // hinge1
            0.05, 0.2, -0.04, // hinge2
        ]);
        m.body_iquat.copy_from_slice(&[
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ]);
        m.body_mass.copy_from_slice(&[0.0, 2.4, 1.5, 1.1]);
        m.body_inertia.copy_from_slice(&[
            0.0, 0.0, 0.0, 0.08, 0.14, 0.19, 0.05, 0.07, 0.09, 0.03, 0.04, 0.06,
        ]);
        m.body_plugin.fill(-1);
        m.body_bvhadr.fill(-1);

        // Tree table
        m.tree_bodyadr.copy_from_slice(&[1, 2]);
        m.tree_bodynum.copy_from_slice(&[1, 2]);
        m.tree_dofadr.copy_from_slice(&[0, 6]);
        m.tree_dofnum.copy_from_slice(&[6, 2]);

        // Joints: 0 = Free on body 1, 1 = Hinge on body 2, 2 = Hinge on body 3
        m.jnt_type.copy_from_slice(&[
            JointType::Free as i32,
            JointType::Hinge as i32,
            JointType::Hinge as i32,
        ]);
        m.jnt_qposadr.copy_from_slice(&[0, 7, 8]);
        m.jnt_dofadr.copy_from_slice(&[0, 6, 7]);
        m.jnt_bodyid.copy_from_slice(&[1, 2, 3]);
        m.jnt_actuatorid.fill(-1);
        m.jnt_plasticadr.fill(-1);
        m.jnt_axis
            .copy_from_slice(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0]);

        // DoFs
        m.dof_bodyid.copy_from_slice(&[1, 1, 1, 1, 1, 1, 2, 3]);
        m.dof_jntid.copy_from_slice(&[0, 0, 0, 0, 0, 0, 1, 2]);
        m.dof_parentid.copy_from_slice(&[-1, 0, 1, 2, 3, 4, -1, 6]);
        m.dof_treeid.copy_from_slice(&[0, 0, 0, 0, 0, 0, 1, 1]);
        // `dof_Madr` in C `qM` (reverse-ancestor per row: 1, 2, 3, 4, 5, 6, 1, 2 -> starts 0, 1, 3, 6, 10, 15, 21, 22)
        m.dof_Madr.copy_from_slice(&[0, 1, 3, 6, 10, 15, 21, 22]);
        m.dof_damping
            .copy_from_slice(&[0.2, 0.3, 0.25, 0.15, 0.1, 0.12, 0.45, 0.35]);

        // B sparsity (body x tree DoFs matching `D_rownnz` of body's DoFs)
        m.B_rownnz.copy_from_slice(&[0, 6, 2, 2]);
        m.B_rowadr.copy_from_slice(&[0, 0, 6, 8]);
        m.B_colind.copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 6, 7]);

        // M (lower-triangular CSR)
        m.M_rownnz.copy_from_slice(&[1, 2, 3, 4, 5, 6, 1, 2]);
        m.M_rowadr.copy_from_slice(&[0, 1, 3, 6, 10, 15, 21, 22]);
        m.M_colind.copy_from_slice(&[
            0, 0, 1, 0, 1, 2, 0, 1, 2, 3, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6, 6, 7,
        ]);
        for r in 0..8 {
            let start = idx(m.M_rowadr[r]);
            let rn = idx(m.M_rownnz[r]);
            let madr = idx(m.dof_Madr[r]);
            for k in 0..rn {
                // `qM` stores diagonal at `madr` followed by ancestors in descending order.
                m.mapM2M[start + k] = to_i32(madr + (rn - 1 - k));
            }
        }

        // D (full symmetric tree-block CSR)
        m.D_rownnz.copy_from_slice(&[6, 6, 6, 6, 6, 6, 2, 2]);
        m.D_rowadr.copy_from_slice(&[0, 6, 12, 18, 24, 30, 36, 38]);
        m.D_diag.copy_from_slice(&[0, 1, 2, 3, 4, 5, 0, 1]);
        for r in 0..6 {
            for c in 0..6 {
                m.D_colind[6 * r + c] = to_i32(c);
            }
        }
        m.D_colind[36..40].copy_from_slice(&[6, 7, 6, 7]);
        for r in 0..8 {
            let d_start = idx(m.D_rowadr[r]);
            let d_nnz = idx(m.D_rownnz[r]);
            for k in 0..d_nnz {
                let d_idx = d_start + k;
                let c = idx(m.D_colind[d_idx]);
                let (hi, lo) = if r >= c { (r, c) } else { (c, r) };
                let m_start = idx(m.M_rowadr[hi]);
                let m_end = m_start + idx(m.M_rownnz[hi]);
                let m_idx = (m_start..m_end)
                    .find(|&mi| idx(m.M_colind[mi]) == lo)
                    .expect("matching M slot for D entry");
                m.mapM2D[d_idx] = to_i32(m_idx);
                if r >= c {
                    m.mapD2M[m_idx] = to_i32(d_idx);
                }
            }
        }

        // Ellipsoid geom on body 1 (initially disabled fluid: geom_fluid[0] == 0)
        m.geom_type[0] = GeomType::Ellipsoid as i32;
        m.geom_bodyid[0] = 1;
        m.geom_size.copy_from_slice(&[0.25, 0.12, 0.07]);
        m.geom_pos.copy_from_slice(&[0.05, -0.03, 0.04]);
        m.geom_quat.copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
        m.geom_dataid[0] = -1;
        m.geom_matid[0] = -1;
        m.geom_plugin[0] = -1;

        // Affine velocity-damping actuator on joint 2 (DoF 7)
        m.actuator_trntype[0] = TrnType::Joint as i32;
        m.actuator_dyntype[0] = DynType::None as i32;
        m.actuator_gaintype[0] = GainType::Affine as i32;
        m.actuator_biastype[0] = BiasType::Affine as i32;
        m.actuator_ctrladr[0] = 0;
        m.actuator_ctrlnum[0] = 1;
        m.actuator_outadr[0] = 0;
        m.actuator_outnum[0] = 1;
        m.actuator_actadr[0] = -1;
        m.actuator_trnid[0] = 2;
        m.actuator_trnid[1] = -1;
        m.actuator_plugin[0] = -1;
        m.actuator_historyadr[0] = -1;
        m.actuator_gear[0] = 1.5;
        m.actuator_gainprm[0] = 1.0;
        m.actuator_gainprm[2] = -0.4;
        m.actuator_biasprm[1] = -2.0;
        m.actuator_biasprm[2] = -0.65;

        let mut d = make_data(&m);
        d.qpos.copy_from_slice(&m.qpos0);
        set_const(&mut m, &mut d);
        (m, d)
    }

    /// Unpack `D`-pattern sparse vector `qderiv` into dense `nv x nv` row-major matrix.
    fn unpack_d_dense(model: &MjModel, qderiv: &[Real]) -> Vec<Real> {
        let nv = mjsize_usize(model.nv);
        let mut dense = vec![0.0 as Real; nv * nv];
        for r in 0..nv {
            let start = idx(model.D_rowadr[r]);
            let end = start + idx(model.D_rownnz[r]);
            for adr in start..end {
                let c = idx(model.D_colind[adr]);
                dense[r * nv + c] = qderiv[adr];
            }
        }
        dense
    }

    #[test]
    fn smooth_vel_matches_rne_vel_dense_free_mhat_and_finite_differences() {
        let (m, mut d) = build_two_tree_test_model();
        let mut q = axis_angle_2_quat(&[0.0, 1.0, 0.0], 0.45);
        let _ = normalize4(&mut q);
        d.qpos[3..7].copy_from_slice(&q);
        d.qpos[7] = 0.55;
        d.qpos[8] = -0.4;
        d.qvel
            .copy_from_slice(&[0.4, -0.3, 0.2, 1.2, -0.85, 0.65, 0.9, -1.1]);
        d.ctrl[0] = 0.7;

        forward(&m, &mut d);

        // 1. Sparse `smooth_vel(..., true)` must match `smooth_vel(..., false) + rne_vel_dense`.
        smooth_vel(&m, &mut d, true);
        let qderiv_sparse = d.qDeriv.clone();

        smooth_vel(&m, &mut d, false);
        let qderiv_no_bias = d.qDeriv.clone();
        rne_vel_dense(&m, &mut d);
        for (a, b) in qderiv_sparse.iter().zip(d.qDeriv.iter()) {
            assert!((a - b).abs() < FD_TOL, "sparse={a}, dense={b}");
        }

        // 2. Compare full `qDeriv` against central finite differences of smooth generalized forces.
        let nv = mjsize_usize(m.nv);
        let analytical = unpack_d_dense(&m, &qderiv_sparse);
        let qvel0 = d.qvel.clone();
        for col in 0..nv {
            d.qvel.copy_from_slice(&qvel0);
            d.qvel[col] += FD_EPS;
            forward(&m, &mut d);
            let fp: Vec<Real> = (0..nv)
                .map(|r| (d.qfrc_actuator[r] + d.qfrc_passive[r]) - d.qfrc_bias[r])
                .collect();

            d.qvel.copy_from_slice(&qvel0);
            d.qvel[col] -= FD_EPS;
            forward(&m, &mut d);
            let fm: Vec<Real> = (0..nv)
                .map(|r| (d.qfrc_actuator[r] + d.qfrc_passive[r]) - d.qfrc_bias[r])
                .collect();

            for row in 0..nv {
                let fd = (fp[row] - fm[row]) / (2.0 * FD_EPS);
                assert!(
                    (analytical[row * nv + col] - fd).abs() < FD_TOL,
                    "qDeriv[{row},{col}] = {}, fd = {fd}",
                    analytical[row * nv + col]
                );
            }
        }

        // 3. Verify `free_bias_vel` and `free_mhat` on joint 0 (the 6-DoF free rigid subtree).
        d.qvel.copy_from_slice(&qvel0);
        forward(&m, &mut d);
        d.qDeriv.copy_from_slice(&qderiv_no_bias);

        let mut b_free = [0.0 as Real; 36];
        free_bias_vel(&m, &d, 0, &mut b_free);
        let no_bias_dense = unpack_d_dense(&m, &qderiv_no_bias);
        for r in 0..6 {
            for c in 0..6 {
                let rne_block = no_bias_dense[r * nv + c] - analytical[r * nv + c];
                assert!(
                    (b_free[6 * r + c] - rne_block).abs() < FD_TOL,
                    "free_bias_vel[{r},{c}] = {}, rne = {rne_block}",
                    b_free[6 * r + c]
                );
            }
        }

        let mut a_mhat = [0.0 as Real; 36];
        assert!(free_mhat(&m, &d, 0, m.opt.timestep, &mut a_mhat, false));
        assert!(a_mhat.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn smooth_vel_zeroes_sleeping_tree_rows_and_ellipsoid_fluid_scales_by_interaction_coef() {
        let (mut m, mut d) = build_two_tree_test_model();

        // Enable ellipsoid fluid with non-unit `interaction_coef = 0.35` (`D-FLUID-DERIV`).
        m.opt.density = 1.225;
        m.opt.viscosity = 1.8e-3;
        m.opt.wind = [0.3, -0.2, 0.1];
        m.geom_fluid[..MJ_NFLUID].copy_from_slice(&[
            0.35, // interaction_coef != 1.0!
            0.5,  // blunt_drag_coef
            0.25, // slender_drag_coef
            1.1,  // ang_drag_coef
            0.8,  // kutta_lift_coef
            0.6,  // magnus_lift_coef
            0.04, 0.06, 0.05, // virtual_mass
            0.002, 0.003, 0.004, // virtual_inertia
        ]);

        d.qvel
            .copy_from_slice(&[0.7, -0.5, 0.35, 1.4, -0.9, 0.6, 0.5, -0.4]);
        forward(&m, &mut d);

        let n_d = mjsize_usize(m.nD);
        let mut res_fluid = vec![0.0 as Real; n_d];
        ellipsoid_fluid(&m, &mut d, &mut res_fluid, 1, false);
        let fluid_dense = unpack_d_dense(&m, &res_fluid);

        let nv = mjsize_usize(m.nv);
        let qvel0 = d.qvel.clone();
        for col in 0..6 {
            d.qvel.copy_from_slice(&qvel0);
            d.qvel[col] += FD_EPS;
            forward(&m, &mut d);
            d.qfrc_fluid.fill(0.0);
            assert!(fluid(&m, &mut d));
            let fp = d.qfrc_fluid[..6].to_vec();

            d.qvel.copy_from_slice(&qvel0);
            d.qvel[col] -= FD_EPS;
            forward(&m, &mut d);
            d.qfrc_fluid.fill(0.0);
            assert!(fluid(&m, &mut d));
            let fm = d.qfrc_fluid[..6].to_vec();

            for row in 0..6 {
                let fd = (fp[row] - fm[row]) / (2.0 * FD_EPS);
                assert!(
                    (fluid_dense[row * nv + col] - fd).abs() < FD_TOL,
                    "ellipsoid_fluid[{row},{col}] = {}, fd = {fd}",
                    fluid_dense[row * nv + col]
                );
            }
        }

        // Drag-only variant must be symmetric negative-semidefinite.
        d.qvel.copy_from_slice(&qvel0);
        forward(&m, &mut d);
        let mut res_drag = vec![0.0 as Real; n_d];
        ellipsoid_fluid(&m, &mut d, &mut res_drag, 1, true);
        let drag_dense = unpack_d_dense(&m, &res_drag);
        let test_v: [Real; 6] = [0.6, -0.4, 0.8, -1.1, 0.7, -0.5];
        let mut quad_form: Real = 0.0;
        for r in 0..6 {
            for c in 0..6 {
                assert!(
                    (drag_dense[r * nv + c] - drag_dense[c * nv + r]).abs() < FD_TOL,
                    "drag_only not symmetric at ({r},{c})"
                );
                quad_form += test_v[r] * drag_dense[r * nv + c] * test_v[c];
            }
        }
        assert!(
            quad_form <= 0.0,
            "drag_only quadratic form must be <= 0, got {quad_form}"
        );

        // Verify `D-QDERIV-SLEEP`: sleeping tree 0 rows (`0..36`) must be zeroed even if stale
        // nonzero derivatives were present in `data.qDeriv` from a prior awake step.
        m.opt.enableflags |= EnableFlags::SLEEP.bits().cast_signed();
        d.qDeriv.fill(99.0);
        d.ntree_awake = 1;
        d.tree_awake[0] = 0;
        d.tree_awake[1] = 1;
        d.nbody_awake = 3;
        d.body_awake_ind[..3].copy_from_slice(&[0, 2, 3]);
        d.nparent_awake = 3;
        d.parent_awake_ind[..3].copy_from_slice(&[0, 2, 3]);
        d.nv_awake = 2;
        d.dof_awake_ind[..2].copy_from_slice(&[6, 7]);

        smooth_vel(&m, &mut d, true);
        assert!(
            d.qDeriv[..36].iter().all(|&x| x == 0.0),
            "sleeping tree qDeriv rows retained stale values: {:?}",
            &d.qDeriv[..36]
        );
        assert!(
            d.qDeriv[36..40].iter().any(|&x| x != 0.0),
            "awake tree qDeriv rows should be populated"
        );
    }

    #[test]
    fn flex_contact_law_and_empty_stiff_arena_behave_safely() {
        // Massless pair (`k == 0`, `lam == 0`) produces zero slack/residual without `NaN`.
        assert_eq!(flex_contact_slack(0.0, -0.01, 0.0), 0.0);
        assert!((flex_contact_slack(0.0, 0.02, 0.0) - 0.02).abs() < 1e-6);
        assert!((flex_contact_residual(100.0, 0.01, 0.0, 5.0) - (-0.04)).abs() < 1e-6);
        assert_eq!(flex_contact_friction(0.0, 10.0, 0.1, 50.0), 0.0);
        assert_eq!(flex_contact_friction(0.5, 0.0, 0.1, 50.0), 0.0);
        assert!((flex_contact_friction(0.5, 10.0, 0.0, 100.0) - 100.0).abs() < 1e-5);

        let (m, mut d) = build_two_tree_test_model();
        assert_eq!(flex_interp_mul_bytes(&m), 0);
        assert!(flex_interp_assemblable(&m));
        assert!(!flex_stiff_any(&m, true));
        assert!(!flex_passive_contact_any(&m));

        let nv = mjsize_usize(m.nv);
        let mut rownnz = vec![-1_i32; nv];
        let mut rowadr = vec![-1_i32; nv];
        let mut colind = vec![1_i32; 4];
        let mut val = vec![1.0 as Real; 4];
        let nnz = flex_stiff_assemble_gen_arena(
            &m,
            &mut d,
            &mut rownnz,
            &mut rowadr,
            &mut colind,
            &mut val,
            1.0,
            0.0,
            true,
            true,
            None,
            true,
        );
        assert_eq!(nnz, Some(0));
        assert!(rownnz.iter().all(|&x| x == 0));
        assert!(colind.is_empty() && val.is_empty());
    }
}

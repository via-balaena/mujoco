// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Quaternion, `SE(3)` pose, and 6D Featherstone spatial algebra (`src/engine/engine_util_spatial.c` port).

use core::fmt;

use mujoco_types::{MJ_MINVAL, MJ_PI, Real, f64_to_real, real_to_f64};

use crate::math::{
    add3, dot3, mul_mat_mat3, mul_mat_t_mat3, mul_mat_t_vec, mul_mat_t_vec3, normalize3,
    normalize4, scl, scl3, sub3,
};

/// Error returned by fallible spatial utilities (`try_make_frame`, `euler_2_quat`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpatialError {
    /// Contact/coordinate frame x-axis had length below `0.5`.
    DegenerateFrameXAxis,
    /// Euler rotation sequence was not a 3-character string over `xyzXYZ`.
    InvalidEulerSequence(String),
}

impl fmt::Display for SpatialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::DegenerateFrameXAxis => f.write_str("x-axis of coordinate frame is undefined"),
            Self::InvalidEulerSequence(ref seq) => write!(
                f,
                "invalid Euler sequence `{seq}` (expected 3 characters from `xyzXYZ`)"
            ),
        }
    }
}

impl std::error::Error for SpatialError {}

// ------------------------------ Quaternion operations ------------------------------

/// Rotate 3D vector `vec` by unit quaternion `quat = [w, x, y, z]` (`mju_rotVecQuat`).
#[inline]
#[must_use]
pub fn rot_vec_quat(vec: &[Real; 3], quat: &[Real; 4]) -> [Real; 3] {
    let (v0, v1, v2) = (vec[0], vec[1], vec[2]);
    let (q0, q1, q2, q3) = (quat[0], quat[1], quat[2], quat[3]);

    let t0 = q0 * v0 + q2 * v2 - q3 * v1;
    let t1 = q0 * v1 + q3 * v0 - q1 * v2;
    let t2 = q0 * v2 + q1 * v1 - q2 * v0;

    [
        v0 + 2.0 * (q2 * t2 - q3 * t1),
        v1 + 2.0 * (q3 * t0 - q1 * t2),
        v2 + 2.0 * (q1 * t1 - q2 * t0),
    ]
}

/// Conjugate unit quaternion `[w, -x, -y, -z]` matching `v4_xorsign` sign-bit semantics (`mju_negQuat`).
#[inline]
#[must_use]
pub fn neg_quat(quat: &[Real; 4]) -> [Real; 4] {
    [quat[0], -quat[1], -quat[2], -quat[3]]
}

/// Hamilton product `qa * qb` matching MuJoCo's `(t0 + t1) + (t2 + t3)` grouping (`mju_mulQuat`).
#[inline]
#[must_use]
pub fn mul_quat(qa: &[Real; 4], qb: &[Real; 4]) -> [Real; 4] {
    let (a0, a1, a2, a3) = (qa[0], qa[1], qa[2], qa[3]);
    let (b0, b1, b2, b3) = (qb[0], qb[1], qb[2], qb[3]);

    let r0 = (a0 * b0 + (-a1) * b1) + ((-a2) * b2 + (-a3) * b3);
    let r1 = (a0 * b1 + a1 * b0) + (a2 * b3 + (-a3) * b2);
    let r2 = (a0 * b2 + (-a1) * b3) + (a2 * b0 + a3 * b1);
    let r3 = (a0 * b3 + a1 * b2) + ((-a2) * b1 + a3 * b0);
    [r0, r1, r2, r3]
}

/// Multiply quaternion `quat` by pure imaginary axis `[0, axis]` (`mju_mulQuatAxis`).
#[inline]
#[must_use]
pub fn mul_quat_axis(quat: &[Real; 4], axis: &[Real; 3]) -> [Real; 4] {
    let (q0, q1, q2, q3) = (quat[0], quat[1], quat[2], quat[3]);
    let (x0, x1, x2) = (axis[0], axis[1], axis[2]);

    [
        ((-q1) * x0 + (-q2) * x1) + (-q3) * x2,
        (q0 * x0 + (-q3) * x1) + q2 * x2,
        (q3 * x0 + q0 * x1) + (-q1) * x2,
        ((-q2) * x0 + q1 * x1) + q0 * x2,
    ]
}

/// Convert unit `axis` and rotation `angle` (radians) to quaternion (`mju_axisAngle2Quat`).
#[inline]
#[must_use]
pub fn axis_angle_2_quat(axis: &[Real; 3], angle: Real) -> [Real; 4] {
    if angle == 0.0 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        let half = 0.5 * angle;
        let s = half.sin();
        let c = half.cos();
        [c, axis[0] * s, axis[1] * s, axis[2] * s]
    }
}

/// Convert orientation-difference quaternion to 3D angular velocity over `dt` (`mju_quat2Vel`).
#[inline]
#[must_use]
pub fn quat_2_vel(quat: &[Real; 4], dt: Real) -> [Real; 3] {
    let mut axis = [quat[1], quat[2], quat[3]];
    let sin_a_2 = normalize3(&mut axis);
    let mut speed = 2.0 * sin_a_2.atan2(quat[0]);
    if speed > MJ_PI {
        speed -= 2.0 * MJ_PI;
    }
    speed /= dt;
    scl3(&axis, speed)
}

/// Relative rotation vector `res` satisfying `qb * exp(res) = qa` (`mju_subQuat`).
#[inline]
#[must_use]
pub fn sub_quat(qa: &[Real; 4], qb: &[Real; 4]) -> [Real; 3] {
    let qneg = neg_quat(qb);
    let qdif = mul_quat(&qneg, qa);
    quat_2_vel(&qdif, 1.0)
}

/// Convert unit quaternion to 3x3 row-major rotation matrix matching `mji_quat2Mat` grouping (`mju_quat2Mat`).
#[inline]
#[must_use]
pub fn quat_2_mat(quat: &[Real; 4]) -> [Real; 9] {
    let (q0, q1, q2, q3) = (quat[0], quat[1], quat[2], quat[3]);
    let q00 = q0 * q0;
    let q11 = q1 * q1;
    let q22 = q2 * q2;
    let q33 = q3 * q3;
    let d02 = q00 - q22;
    let d13 = q11 - q33;
    let d0 = d02 + d13;
    let d4 = (q00 + q22) - (q11 + q33);
    let d8 = d02 - d13;

    let h01 = q1 * q2 + (-q0) * q3;
    let h02 = q1 * q3 + q0 * q2;
    let h03 = q1 * q2 + q0 * q3;

    let h15 = q3 * q2 + (-q0) * q1;
    let h16 = q3 * q1 + (-q0) * q2;
    let h17 = q3 * q2 + q0 * q1;

    [
        d0,
        h01 + h01,
        h02 + h02,
        h03 + h03,
        d4,
        h15 + h15,
        h16 + h16,
        h17 + h17,
        d8,
    ]
}

/// Convert 3x3 row-major rotation matrix to normalized unit quaternion (`mju_mat2Quat`).
#[must_use]
pub fn mat_2_quat(mat: &[Real; 9]) -> [Real; 4] {
    let mut quat: [Real; 4] = [0.0; 4];
    if mat[0] + mat[4] + mat[8] > 0.0 {
        quat[0] = (1.0 + mat[0] + mat[4] + mat[8]).sqrt() / 2.0;
        let denom = 4.0 * quat[0];
        quat[1] = (mat[7] - mat[5]) / denom;
        quat[2] = (mat[2] - mat[6]) / denom;
        quat[3] = (mat[3] - mat[1]) / denom;
    } else if mat[0] > mat[4] && mat[0] > mat[8] {
        quat[1] = (1.0 + mat[0] - mat[4] - mat[8]).sqrt() / 2.0;
        let denom = 4.0 * quat[1];
        quat[0] = (mat[7] - mat[5]) / denom;
        quat[2] = (mat[1] + mat[3]) / denom;
        quat[3] = (mat[2] + mat[6]) / denom;
    } else if mat[4] > mat[8] {
        quat[2] = (1.0 - mat[0] + mat[4] - mat[8]).sqrt() / 2.0;
        let denom = 4.0 * quat[2];
        quat[0] = (mat[2] - mat[6]) / denom;
        quat[1] = (mat[1] + mat[3]) / denom;
        quat[3] = (mat[5] + mat[7]) / denom;
    } else {
        quat[3] = (1.0 - mat[0] - mat[4] + mat[8]).sqrt() / 2.0;
        let denom = 4.0 * quat[3];
        quat[0] = (mat[3] - mat[1]) / denom;
        quat[1] = (mat[2] + mat[6]) / denom;
        quat[2] = (mat[5] + mat[7]) / denom;
    }
    let _ = normalize4(&mut quat);
    quat
}

/// Time derivative of `quat` under body-frame 3D angular velocity `vel` (`mju_derivQuat`).
#[inline]
#[must_use]
pub fn deriv_quat(quat: &[Real; 4], vel: &[Real; 3]) -> [Real; 4] {
    [
        0.5 * (-vel[0] * quat[1] - vel[1] * quat[2] - vel[2] * quat[3]),
        0.5 * (vel[0] * quat[0] + vel[1] * quat[3] - vel[2] * quat[2]),
        0.5 * (-vel[0] * quat[3] + vel[1] * quat[0] + vel[2] * quat[1]),
        0.5 * (vel[0] * quat[2] - vel[1] * quat[1] + vel[2] * quat[0]),
    ]
}

#[inline]
#[allow(clippy::excessive_precision)]
fn bortz_coef(xx: Real) -> Real {
    #[cfg(feature = "single-precision")]
    const K: [Real; 9] = [
        0.083_333_335_8,
        0.001_388_849_81,
        3.324_809_22e-05,
        4.575_485_66e-07,
        4.237_589_62e-07,
        -2.487_917_36e-07,
        8.785_857_37e-08,
        -1.641_868_69e-08,
        1.263_396_61e-09,
    ];
    #[cfg(not(feature = "single-precision"))]
    const K: [Real; 9] = [
        0.083_333_333_333_333_384,
        0.001_388_888_888_885_975_5,
        3.306_878_309_443_320_1e-05,
        8.267_194_907_152_073_4e-07,
        2.087_690_064_203_914_2e-08,
        5.282_849_430_384_458_8e-10,
        1.345_548_595_105_788_8e-11,
        3.161_551_550_077_821_9e-13,
        1.230_313_397_310_169e-14,
    ];

    if xx < 1.75 * 1.75 {
        let mut res = K[8];
        for i in (0..8).rev() {
            res = K[i] + xx * res;
        }
        return res;
    }
    let x = xx.sqrt();
    (1.0 - x / (2.0 * (0.5 * x).tan())) / xx
}

/// Time derivative of exponential-map rotation vector `expmap` given rotated-frame velocity `vel` (`mju_derivExpmap`).
#[must_use]
pub fn deriv_expmap(expmap: &[Real; 3], vel: &[Real; 3]) -> [Real; 3] {
    let mut r = *expmap;
    let mut xx = dot3(&r, &r);
    let pi = MJ_PI;
    if xx > pi * pi {
        let x = xx.sqrt();
        let scale = (x - 2.0 * pi * (x / (2.0 * pi) + 0.5).floor()) / x;
        for elem in &mut r {
            *elem *= scale;
        }
        xx = dot3(&r, &r);
    }
    let c = bortz_coef(xx);
    let rxv = cross(&r, vel);
    let rxrxv = cross(&r, &rxv);
    [
        vel[0] + 0.5 * rxv[0] + c * rxrxv[0],
        vel[1] + 0.5 * rxv[1] + c * rxrxv[1],
        vel[2] + 0.5 * rxv[2] + c * rxrxv[2],
    ]
}

/// Integrate unit quaternion `quat` in place over step `scale` with body angular velocity `vel` (`mju_quatIntegrate`).
pub fn quat_integrate(quat: &mut [Real; 4], vel: &[Real; 3], scale: Real) {
    let mut axis = *vel;
    let angle = scale * normalize3(&mut axis);
    let qrot = axis_angle_2_quat(&axis, angle);
    let _ = normalize4(quat);
    *quat = mul_quat(quat, &qrot);
}

/// Shortest-arc quaternion rotating `+Z` (`[0, 0, 1]`) onto `vec` (`mju_quatZ2Vec`).
#[must_use]
pub fn quat_z_2_vec(vec: &[Real; 3]) -> [Real; 4] {
    let z = [0.0, 0.0, 1.0];
    let mut vn = *vec;
    if normalize3(&mut vn) < MJ_MINVAL {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let mut axis = cross(&z, &vn);
    let a = normalize3(&mut axis);
    if a.abs() < MJ_MINVAL {
        if dot3(&vn, &z) < 0.0 {
            return [0.0, 1.0, 0.0, 0.0];
        }
        return [1.0, 0.0, 0.0, 0.0];
    }
    let angle = a.atan2(dot3(&vn, &z));
    axis_angle_2_quat(&axis, angle)
}

/// Jacobi eigenvalue decomposition of symmetric 3x3 matrix `mat` with relative tolerance `reltol` (`mju_eig3Tol`).
///
/// Writes descending `eigval`, column-eigenvector rotation matrix `eigvec`, and eigenvector quaternion `quat`,
/// returning the Jacobi iteration count.
#[allow(clippy::approx_constant, clippy::excessive_precision)]
pub fn eig3_tol(
    eigval: &mut [Real; 3],
    eigvec: &mut [Real; 9],
    quat: &mut [Real; 4],
    mat: &[Real; 9],
    reltol: Real,
) -> usize {
    #[cfg(feature = "single-precision")]
    const EIG_TOL: Real = 2e-6;
    #[cfg(feature = "single-precision")]
    const EIG_EPS: Real = 1e-5;
    #[cfg(not(feature = "single-precision"))]
    const EIG_TOL: Real = 4e-15;
    #[cfg(not(feature = "single-precision"))]
    const EIG_EPS: Real = 1e-12;

    let mut scale: Real = 0.0;
    for &elem in mat {
        let a = elem.abs();
        if a > scale {
            scale = a;
        }
    }
    let eff_reltol = if reltol > EIG_TOL { reltol } else { EIG_TOL };
    let tol = scale * eff_reltol;

    *quat = [1.0, 0.0, 0.0, 0.0];
    let mut iter = 0;
    while iter < 500 {
        *eigvec = quat_2_mat(quat);
        let tmp = mul_mat_t_mat3(eigvec, mat);
        let d = mul_mat_mat3(&tmp, eigvec);

        eigval[0] = d[0];
        eigval[1] = d[4];
        eigval[2] = d[8];

        let (rk, ck, rotk) = if d[1].abs() > d[2].abs() && d[1].abs() > d[5].abs() {
            (0_usize, 1_usize, 2_usize)
        } else if d[2].abs() > d[5].abs() {
            (0, 2, 1)
        } else {
            (1, 2, 0)
        };

        if d[3 * rk + ck].abs() <= tol {
            break;
        }

        let tau = (d[4 * ck] - d[4 * rk]) / (2.0 * d[3 * rk + ck]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };

        let h = t / (1.0 + (1.0 + t * t).sqrt());
        let q0 = 1.0 / (1.0 + h * h).sqrt();
        let mut qrot = [q0, 0.0, 0.0, 0.0];
        qrot[rotk + 1] = (if rotk == 1 { h } else { -h }) * q0;

        *quat = mul_quat(quat, &qrot);
        let _ = normalize4(quat);
        iter += 1;
    }

    let eps = scale * EIG_EPS;
    for j in 0..3_usize {
        let j1 = j % 2;
        if eigval[j1] + eps < eigval[j1 + 1] {
            eigval.swap(j1, j1 + 1);
            let s: Real = 0.707_106_781_186_548;
            let mut qrot = [s, 0.0, 0.0, 0.0];
            qrot[(j1 + 2) % 3 + 1] = s;
            *quat = mul_quat(quat, &qrot);
            let _ = normalize4(quat);
        }
    }
    *eigvec = quat_2_mat(quat);
    iter
}

/// Jacobi eigenvalue decomposition of symmetric 3x3 matrix `mat` using default tolerance (`mju_eig3`).
#[inline]
pub fn eig3(
    eigval: &mut [Real; 3],
    eigvec: &mut [Real; 9],
    quat: &mut [Real; 4],
    mat: &[Real; 9],
) -> usize {
    eig3_tol(eigval, eigvec, quat, mat, 0.0)
}

#[inline]
fn mat2rot_quat2mat(q: &[f64; 4]) -> [f64; 9] {
    let (q00, q01, q02, q03) = (q[0] * q[0], q[0] * q[1], q[0] * q[2], q[0] * q[3]);
    let (q11, q12, q13) = (q[1] * q[1], q[1] * q[2], q[1] * q[3]);
    let (q22, q23, q33) = (q[2] * q[2], q[2] * q[3], q[3] * q[3]);
    [
        q00 + q11 - q22 - q33,
        2.0 * (q12 - q03),
        2.0 * (q13 + q02),
        2.0 * (q12 + q03),
        q00 - q11 + q22 - q33,
        2.0 * (q23 - q01),
        2.0 * (q13 - q02),
        2.0 * (q23 + q01),
        q00 - q11 - q22 + q33,
    ]
}

#[inline]
fn mat2rot_mul_t(r: &[f64; 9], m: &[f64; 9]) -> [f64; 9] {
    let mut a = [0.0_f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            a[3 * i + j] = r[i] * m[j] + r[3 + i] * m[3 + j] + r[6 + i] * m[6 + j];
        }
    }
    a
}

#[inline]
fn mat2rot_mul_quat_norm(q: &mut [f64; 4], r0: f64, r1: f64, r2: f64, r3: f64) {
    let n0 = q[0] * r0 - q[1] * r1 - q[2] * r2 - q[3] * r3;
    let n1 = q[0] * r1 + q[1] * r0 + q[2] * r3 - q[3] * r2;
    let n2 = q[0] * r2 - q[1] * r3 + q[2] * r0 + q[3] * r1;
    let n3 = q[0] * r3 + q[1] * r2 - q[2] * r1 + q[3] * r0;
    let inv = 1.0 / (n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3).sqrt();
    q[0] = n0 * inv;
    q[1] = n1 * inv;
    q[2] = n2 * inv;
    q[3] = n3 * inv;
}

#[inline]
fn mat2rot_solve_spd3(s: &[f64; 6], g: &[f64; 3], eps: f64, min_val: f64) -> Option<[f64; 3]> {
    let (h00, h11, h22) = (s[1] + s[2], s[0] + s[2], s[0] + s[1]);
    let (h01, h02, h12) = (-s[3], -s[4], -s[5]);
    let c00 = h11 * h22 - h12 * h12;
    let c01 = h02 * h12 - h01 * h22;
    let c02 = h01 * h12 - h02 * h11;
    let det = h00 * c00 + h01 * c01 + h02 * c02;

    let scale = s[0].abs() + s[1].abs() + s[2].abs() + min_val;
    let tol = eps * scale;
    let tol2 = tol * scale;
    let tol3 = tol2 * scale;
    if !(h00 > tol && (h00 * h11 - h01 * h01) > tol2 && det > tol3) {
        return None;
    }

    let c11 = h00 * h22 - h02 * h02;
    let c12 = h01 * h02 - h00 * h12;
    let c22 = h00 * h11 - h01 * h01;
    let inv_det = 1.0 / det;
    Some([
        (c00 * g[0] + c01 * g[1] + c02 * g[2]) * inv_det,
        (c01 * g[0] + c11 * g[1] + c12 * g[2]) * inv_det,
        (c02 * g[0] + c12 * g[1] + c22 * g[2]) * inv_det,
    ])
}

/// Extract the closest `SO(3)` rotation from arbitrary 3x3 deformation gradient `mat` (`mju_mat2Rot`).
///
/// Refines `quat` in place using `f64` Riemannian Newton + Muller polar iteration, returning iterations used.
#[allow(
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub fn mat_2_rot(quat: &mut [Real; 4], mat: &[Real; 9]) -> usize {
    const ROT_EPS: f64 = 1e-9;
    const MAX_NEWTON_ANGLE: f64 = 1.5;
    const TAYLOR_ANGLE: f64 = 0.2;
    #[cfg(feature = "single-precision")]
    const EIG_EPS: f64 = 1e-6;
    #[cfg(not(feature = "single-precision"))]
    const EIG_EPS: f64 = 1e-9;
    let min_val = real_to_f64(MJ_MINVAL);

    let mut q = [
        real_to_f64(quat[0]),
        real_to_f64(quat[1]),
        real_to_f64(quat[2]),
        real_to_f64(quat[3]),
    ];
    let m = [
        real_to_f64(mat[0]),
        real_to_f64(mat[1]),
        real_to_f64(mat[2]),
        real_to_f64(mat[3]),
        real_to_f64(mat[4]),
        real_to_f64(mat[5]),
        real_to_f64(mat[6]),
        real_to_f64(mat[7]),
        real_to_f64(mat[8]),
    ];

    let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if qn < min_val {
        q = [1.0, 0.0, 0.0, 0.0];
    } else {
        let inv = 1.0 / qn;
        for slot in &mut q {
            *slot *= inv;
        }
    }

    let mut iter = 0;
    while iter < 500 {
        let r = mat2rot_quat2mat(&q);
        let a = mat2rot_mul_t(&r, &m);

        let g = [a[7] - a[5], a[2] - a[6], a[3] - a[1]];
        let s = [
            a[0],
            a[4],
            a[8],
            0.5 * (a[1] + a[3]),
            0.5 * (a[2] + a[6]),
            0.5 * (a[5] + a[7]),
        ];
        let trace = s[0] + s[1] + s[2];
        let inv_tr = 1.0 / (trace.abs() + min_val);

        let (w, w2) = if let Some(mut wn_step) = mat2rot_solve_spd3(&s, &g, ROT_EPS, min_val) {
            let mut sq =
                wn_step[0] * wn_step[0] + wn_step[1] * wn_step[1] + wn_step[2] * wn_step[2];
            if sq < ROT_EPS * ROT_EPS {
                if sq > 0.0 {
                    mat2rot_mul_quat_norm(
                        &mut q,
                        1.0,
                        0.5 * wn_step[0],
                        0.5 * wn_step[1],
                        0.5 * wn_step[2],
                    );
                }
                break;
            }
            if sq > MAX_NEWTON_ANGLE * MAX_NEWTON_ANGLE {
                wn_step = [g[0] * inv_tr, g[1] * inv_tr, g[2] * inv_tr];
                sq = wn_step[0] * wn_step[0] + wn_step[1] * wn_step[1] + wn_step[2] * wn_step[2];
            }
            (wn_step, sq)
        } else {
            let wn_step = [g[0] * inv_tr, g[1] * inv_tr, g[2] * inv_tr];
            let sq = wn_step[0] * wn_step[0] + wn_step[1] * wn_step[1] + wn_step[2] * wn_step[2];
            if sq < ROT_EPS * ROT_EPS {
                let sym = [
                    f64_to_real(s[0]),
                    f64_to_real(s[3]),
                    f64_to_real(s[4]),
                    f64_to_real(s[3]),
                    f64_to_real(s[1]),
                    f64_to_real(s[5]),
                    f64_to_real(s[4]),
                    f64_to_real(s[5]),
                    f64_to_real(s[2]),
                ];
                let mut eval: [Real; 3] = [0.0; 3];
                let mut evec: [Real; 9] = [0.0; 9];
                let mut qtmp: [Real; 4] = [0.0; 4];
                let _ = eig3(&mut eval, &mut evec, &mut qtmp, &sym);
                let e0 = real_to_f64(eval[0]);
                if e0 <= trace + EIG_EPS * (e0.abs() + trace.abs() + min_val) {
                    break;
                }
                mat2rot_mul_quat_norm(
                    &mut q,
                    0.0,
                    real_to_f64(evec[0]),
                    real_to_f64(evec[3]),
                    real_to_f64(evec[6]),
                );
                iter += 1;
                continue;
            }
            (wn_step, sq)
        };

        let (cw, sw) = if w2 < TAYLOR_ANGLE * TAYLOR_ANGLE {
            (
                1.0 - w2 * (0.125 - w2 * ((1.0 / 384.0) - w2 * (1.0 / 46080.0))),
                0.5 - w2 * ((1.0 / 48.0) - w2 * ((1.0 / 3840.0) - w2 * (1.0 / 645_120.0))),
            )
        } else {
            let wn = w2.sqrt();
            let (s, c) = (0.5 * wn).sin_cos();
            (c, s / wn)
        };
        mat2rot_mul_quat_norm(&mut q, cw, w[0] * sw, w[1] * sw, w[2] * sw);
        iter += 1;
    }

    *quat = [
        f64_to_real(q[0]),
        f64_to_real(q[1]),
        f64_to_real(q[2]),
        f64_to_real(q[3]),
    ];
    iter
}

/// Convert 3-angle Euler sequence (`seq` of length 3 over `xyzXYZ`) in radians to quaternion (`mju_euler2Quat`).
///
/// # Errors
/// Returns [`SpatialError::InvalidEulerSequence`] if `seq` is not 3 ASCII characters from `xyzXYZ`.
pub fn euler_2_quat(euler: &[Real; 3], seq: &str) -> Result<[Real; 4], SpatialError> {
    let bytes = seq.as_bytes();
    if bytes.len() != 3 {
        return Err(SpatialError::InvalidEulerSequence(seq.to_owned()));
    }
    let mut tmp: [Real; 4] = [1.0, 0.0, 0.0, 0.0];
    for i in 0..3 {
        let half = 0.5 * euler[i];
        let mut rot = [half.cos(), 0.0, 0.0, 0.0];
        let sa = half.sin();
        let ch = bytes[i];
        match ch {
            b'x' | b'X' => rot[1] = sa,
            b'y' | b'Y' => rot[2] = sa,
            b'z' | b'Z' => rot[3] = sa,
            _ => return Err(SpatialError::InvalidEulerSequence(seq.to_owned())),
        }
        if ch.is_ascii_lowercase() {
            tmp = mul_quat(&tmp, &rot);
        } else {
            tmp = mul_quat(&rot, &tmp);
        }
    }
    Ok(tmp)
}

// ------------------------------ SE(3) pose operations ------------------------------

/// Compose two `SE(3)` poses `(pos1, quat1) * (pos2, quat2)` (`mju_mulPose`).
#[inline]
#[must_use]
pub fn mul_pose(
    pos1: &[Real; 3],
    quat1: &[Real; 4],
    pos2: &[Real; 3],
    quat2: &[Real; 4],
) -> ([Real; 3], [Real; 4]) {
    let rotated = rot_vec_quat(pos2, quat1);
    let pos_out = add3(&rotated, pos1);
    let mut quat_out = mul_quat(quat1, quat2);
    let _ = normalize4(&mut quat_out);
    (pos_out, quat_out)
}

/// Invert `SE(3)` pose `(pos, quat)` (`mju_negPose`).
#[inline]
#[must_use]
pub fn neg_pose(pos: &[Real; 3], quat: &[Real; 4]) -> ([Real; 3], [Real; 4]) {
    let q_inv = neg_quat(quat);
    let p_rot = rot_vec_quat(pos, &q_inv);
    (scl3(&p_rot, -1.0), q_inv)
}

/// Transform 3D point `vec` by `SE(3)` pose `(pos, quat)` (`mju_trnVecPose`).
#[inline]
#[must_use]
pub fn trn_vec_pose(pos: &[Real; 3], quat: &[Real; 4], vec: &[Real; 3]) -> [Real; 3] {
    let rot = rot_vec_quat(vec, quat);
    add3(&rot, pos)
}

// ------------------------------ 6D spatial algebra ------------------------------

/// 3D vector cross product `a x b` (`mju_cross`).
#[inline]
#[must_use]
pub fn cross(a: &[Real; 3], b: &[Real; 3]) -> [Real; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Spatial motion cross product `vel x_m v` in `[rot; lin]` 6D ordering (`mju_crossMotion`).
#[inline]
#[must_use]
pub fn cross_motion(vel: &[Real; 6], v: &[Real; 6]) -> [Real; 6] {
    let r0 = -vel[2] * v[1] + vel[1] * v[2];
    let r1 = vel[2] * v[0] - vel[0] * v[2];
    let r2 = -vel[1] * v[0] + vel[0] * v[1];
    let mut r3 = -vel[2] * v[4] + vel[1] * v[5];
    let mut r4 = vel[2] * v[3] - vel[0] * v[5];
    let mut r5 = -vel[1] * v[3] + vel[0] * v[4];

    r3 += -vel[5] * v[1] + vel[4] * v[2];
    r4 += vel[5] * v[0] - vel[3] * v[2];
    r5 += -vel[4] * v[0] + vel[3] * v[1];

    [r0, r1, r2, r3, r4, r5]
}

/// Spatial dual force cross product `vel x_f^* f` in `[rot; lin]` 6D ordering (`mju_crossForce`).
#[inline]
#[must_use]
pub fn cross_force(vel: &[Real; 6], f: &[Real; 6]) -> [Real; 6] {
    let mut r0 = -vel[2] * f[1] + vel[1] * f[2];
    let mut r1 = vel[2] * f[0] - vel[0] * f[2];
    let mut r2 = -vel[1] * f[0] + vel[0] * f[1];
    let r3 = -vel[2] * f[4] + vel[1] * f[5];
    let r4 = vel[2] * f[3] - vel[0] * f[5];
    let r5 = -vel[1] * f[3] + vel[0] * f[4];

    r0 += -vel[5] * f[4] + vel[4] * f[5];
    r1 += vel[5] * f[3] - vel[3] * f[5];
    r2 += -vel[4] * f[3] + vel[3] * f[4];

    [r0, r1, r2, r3, r4, r5]
}

/// Express principal body inertia `(inert, mat, dif, mass)` as 10D CoM-based spatial inertia (`mju_inertCom`).
#[must_use]
pub fn inert_com(inert: &[Real; 3], mat: &[Real; 9], dif: &[Real; 3], mass: Real) -> [Real; 10] {
    let tmp = [
        mat[0] * inert[0],
        mat[3] * inert[0],
        mat[6] * inert[0],
        mat[1] * inert[1],
        mat[4] * inert[1],
        mat[7] * inert[1],
        mat[2] * inert[2],
        mat[5] * inert[2],
        mat[8] * inert[2],
    ];

    let mut res: [Real; 10] = [0.0; 10];
    res[0] = mat[0] * tmp[0] + mat[1] * tmp[3] + mat[2] * tmp[6];
    res[1] = mat[3] * tmp[1] + mat[4] * tmp[4] + mat[5] * tmp[7];
    res[2] = mat[6] * tmp[2] + mat[7] * tmp[5] + mat[8] * tmp[8];
    res[3] = mat[0] * tmp[1] + mat[1] * tmp[4] + mat[2] * tmp[7];
    res[4] = mat[0] * tmp[2] + mat[1] * tmp[5] + mat[2] * tmp[8];
    res[5] = mat[3] * tmp[2] + mat[4] * tmp[5] + mat[5] * tmp[8];

    res[0] += mass * (dif[1] * dif[1] + dif[2] * dif[2]);
    res[1] += mass * (dif[0] * dif[0] + dif[2] * dif[2]);
    res[2] += mass * (dif[0] * dif[0] + dif[1] * dif[1]);
    res[3] -= mass * dif[0] * dif[1];
    res[4] -= mass * dif[0] * dif[2];
    res[5] -= mass * dif[1] * dif[2];

    res[6] = mass * dif[0];
    res[7] = mass * dif[1];
    res[8] = mass * dif[2];
    res[9] = mass;
    res
}

/// Multiply 10D spatial inertia `i` by 6D `[rot; lin]` motion vector `v` (`mju_mulInertVec`).
#[inline]
#[must_use]
pub fn mul_inert_vec(i: &[Real; 10], v: &[Real; 6]) -> [Real; 6] {
    [
        i[0] * v[0] + i[3] * v[1] + i[4] * v[2] - i[8] * v[4] + i[7] * v[5],
        i[3] * v[0] + i[1] * v[1] + i[5] * v[2] + i[8] * v[3] - i[6] * v[5],
        i[4] * v[0] + i[5] * v[1] + i[2] * v[2] - i[7] * v[3] + i[6] * v[4],
        i[8] * v[1] - i[7] * v[2] + i[9] * v[3],
        i[6] * v[2] - i[8] * v[0] + i[9] * v[4],
        i[7] * v[0] - i[6] * v[1] + i[9] * v[5],
    ]
}

/// Express joint motion `axis` in CoM-based frame (`offset == Some` for hinge, `None` for slide, `mju_dofCom`).
#[inline]
#[must_use]
pub fn dof_com(axis: &[Real; 3], offset: Option<&[Real; 3]>) -> [Real; 6] {
    if let Some(off) = offset {
        let lin = cross(axis, off);
        [axis[0], axis[1], axis[2], lin[0], lin[1], lin[2]]
    } else {
        [0.0, 0.0, 0.0, axis[0], axis[1], axis[2]]
    }
}

/// Multiply `n x 6` DoF motion subspace matrix transposed by `n`-vector (`mju_mulDofVec`).
pub fn mul_dof_vec(res: &mut [Real; 6], dof: &[Real], vec: &[Real], n: usize) {
    if n == 1 {
        scl(res, &dof[..6], vec[0]);
    } else if n == 0 {
        *res = [0.0; 6];
    } else {
        mul_mat_t_vec(res, &dof[..6 * n], &vec[..n], n, 6);
    }
}

/// Transform 6D spatial motion (`flg_force == false`) or wrench (`flg_force == true`) between frames (`mju_transformSpatial`).
#[must_use]
pub fn transform_spatial(
    vec: &[Real; 6],
    flg_force: bool,
    newpos: &[Real; 3],
    oldpos: &[Real; 3],
    rot_new2old: Option<&[Real; 9]>,
) -> [Real; 6] {
    let mut tran = *vec;
    let dif = sub3(newpos, oldpos);
    if flg_force {
        let lin = [vec[3], vec[4], vec[5]];
        let cros = cross(&dif, &lin);
        let top = sub3(&[vec[0], vec[1], vec[2]], &cros);
        tran[0] = top[0];
        tran[1] = top[1];
        tran[2] = top[2];
    } else {
        let rot = [vec[0], vec[1], vec[2]];
        let cros = cross(&dif, &rot);
        let bot = sub3(&[vec[3], vec[4], vec[5]], &cros);
        tran[3] = bot[0];
        tran[4] = bot[1];
        tran[5] = bot[2];
    }

    if let Some(rmat) = rot_new2old {
        let top = mul_mat_t_vec3(rmat, &[tran[0], tran[1], tran[2]]);
        let bot = mul_mat_t_vec3(rmat, &[tran[3], tran[4], tran[5]]);
        [top[0], top[1], top[2], bot[0], bot[1], bot[2]]
    } else {
        tran
    }
}

/// Complete an orthonormal 3x3 row-major frame `[xaxis; yaxis; zaxis]` from `frame[0..3]` (and optional `frame[3..6]`, `mju_makeFrame`).
///
/// # Errors
/// Returns [`SpatialError::DegenerateFrameXAxis`] if `||frame[0..3]|| < 0.5`.
pub fn try_make_frame(frame: &mut [Real; 9]) -> Result<(), SpatialError> {
    let mut xaxis = [frame[0], frame[1], frame[2]];
    if normalize3(&mut xaxis) < 0.5 {
        return Err(SpatialError::DegenerateFrameXAxis);
    }
    frame[0..3].copy_from_slice(&xaxis);

    let mut yaxis = [frame[3], frame[4], frame[5]];
    if dot3(&yaxis, &yaxis) < 0.25 {
        yaxis = if xaxis[1] < 0.5 && xaxis[1] > -0.5 {
            [0.0, 1.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
    }

    #[cfg(feature = "single-precision")]
    let eps_sqr: Real = 1e-12;
    #[cfg(not(feature = "single-precision"))]
    let eps_sqr: Real = MJ_MINVAL * MJ_MINVAL;

    let tmp = cross(&xaxis, &yaxis);
    if dot3(&tmp, &tmp) < eps_sqr {
        let mut norm2 = xaxis[1] * xaxis[1] + xaxis[2] * xaxis[2];
        let mut zaxis = if norm2 >= eps_sqr {
            [0.0, xaxis[2], -xaxis[1]]
        } else {
            norm2 = xaxis[0] * xaxis[0] + xaxis[2] * xaxis[2];
            [-xaxis[2], 0.0, xaxis[0]]
        };
        let inv = 1.0 / norm2.sqrt();
        zaxis[0] *= inv;
        zaxis[1] *= inv;
        zaxis[2] *= inv;
        let y_orth = cross(&zaxis, &xaxis);
        frame[3..6].copy_from_slice(&y_orth);
        frame[6..9].copy_from_slice(&zaxis);
    } else {
        let mut y_orth = cross(&tmp, &xaxis);
        let inv = 1.0 / dot3(&y_orth, &y_orth).sqrt();
        y_orth[0] *= inv;
        y_orth[1] *= inv;
        y_orth[2] *= inv;
        let zaxis = cross(&xaxis, &y_orth);
        frame[3..6].copy_from_slice(&y_orth);
        frame[6..9].copy_from_slice(&zaxis);
    }
    Ok(())
}

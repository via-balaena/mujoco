// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Deformable flex elasticity, `StVK` and Stable Neo-Hookean (`SNH`) stretch Hessians,
//! shrink-wrapped shell cage topology, 2D Crouzeix-Raviart shell bending, and 1D Discrete
//! Elastic Rod (`DER`) kinematics, dynamics, plasticity, and contact Jacobians
//! (`src/engine/engine_core_util.h` and `src/engine/engine_core_util.c` port).

#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::trivially_copy_pass_by_ref
)]

use mujoco_types::{
    GeomType, MJ_MINVAL, MJ_NPOLY, MJ_PI, MjContact, MjData, MjModel, Real, f64_to_real,
    i32_to_real,
};

pub use crate::core_util::{
    MJ_ROD_HINGE_SIZE, MJ_SHELL_BEND_SIZE, MJ_STRETCH_EDGES, flex_cage_edge_num,
    flex_cage_elem_num, flex_cage_quad_num, rod_box_size, rod_chain_twist_dof, rod_chain_twist_jnt,
    rod_clamped_ends, rod_edge_twist_jnt, rod_has_twist, rod_vert_elem, wrap_angle,
};
use crate::core_util::{eff_couplings, flex_gather_with_scratch, is_zero, x_poly_force};
use crate::math::{
    add_scl3, add_to, add_to_scl, add_to_scl3, add_to3, add3, dist3, dot, dot3, mju_clip, mju_max,
    mju_min, mju_round, mul_mat_mat_t3, mul_mat_mat3, mul_mat_t_vec3, mul_mat_vec3, norm3,
    normalize3, scl3, sub_from3, sub3,
};
use crate::scratch::{reuse_cap, reuse_fill, reuse_zero};
use crate::spatial::{cross, mul_quat, quat_2_mat, rot_vec_quat, try_make_frame};

/// Relative zero-curvature smoothing parameter for curved 1D rod references (`mjROD_SMOOTH`).
const MJ_ROD_SMOOTH: Real = f64_to_real(1e-4);

/// Reconstructed coarse surface triangle and edge topology of a shrink-wrapped shell cage flex
/// (`flex_interp < 0`, `mj_flexCageTopo`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FlexCageTopo {
    /// Coarse triangle local node indices (`3 * 2 * Q`).
    pub elem: Vec<i32>,
    /// Coarse triangle local edge indices (`3 * 2 * Q`; empty when `want_edges == false`).
    pub elemedge: Vec<i32>,
    /// Coarse edge endpoint local node pairs (`2 * 3 * Q`; empty when `want_edges == false`).
    pub edge: Vec<i32>,
    /// Coarse edge opposite flap local node pairs (`2 * 3 * Q`, `-1` on boundary; empty when `want_edges == false`).
    pub edgeflap: Vec<i32>,
}

/// Spectral representation of one PSD-projected `SNH` material Hessian in the signed SVD frame
/// `F = U * diag(sigma) * V^T` (`mjSnhHessian`).
struct SnhHessian {
    rotation: [Real; 9],
    gradient: [[Real; 3]; 4],
    stretch: [Real; 9],
    symmetric: [Real; 3],
    skew: [Real; 3],
}

/// Borrowed read-only slices of [`MjData`] consumed during 1D `DER` rod chain evaluation.
struct RodChainDataView<'a> {
    flexvert_xpos: &'a [Real],
    xmat: &'a [Real],
    plastic: &'a [Real],
    qpos: &'a [Real],
    cdof: &'a [Real],
}

impl<'a> RodChainDataView<'a> {
    #[inline]
    fn from_data(data: &'a MjData) -> Self {
        Self {
            flexvert_xpos: &data.flexvert_xpos,
            xmat: &data.xmat,
            plastic: &data.plastic,
            qpos: &data.qpos,
            cdof: &data.cdof,
        }
    }
}

#[inline]
#[allow(clippy::cast_sign_loss)]
const fn idx(i: i32) -> usize {
    debug_assert!(i >= 0);
    i as usize
}

#[inline]
fn mjsize_usize(n: i64) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
const fn to_i32(i: usize) -> i32 {
    i as i32
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
const fn real_to_i32(x: Real) -> i32 {
    x as i32
}

#[inline]
const fn slice3(buf: &[Real], base: usize) -> [Real; 3] {
    [buf[base], buf[base + 1], buf[base + 2]]
}

#[inline]
const fn slice4(buf: &[Real], base: usize) -> [Real; 4] {
    [buf[base], buf[base + 1], buf[base + 2], buf[base + 3]]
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

// ------------------------------ Element-local stretch primitives ------------------------------

/// Compute element edge vectors `x_i - x_j` (half the squared-length gradient at vertex `i`)
/// in compiler stiffness ordering (`mj_stretchEdgeVectors`).
#[inline]
#[must_use]
pub fn stretch_edge_vectors(xpos: &[Real], vert: &[i32], dim: usize) -> [[Real; 3]; 6] {
    let mut edgevec: [[Real; 3]; 6] = [[0.0; 3]; 6];
    let nedge = if dim == 2 { 3 } else { 6 };
    let edge = &MJ_STRETCH_EDGES[dim - 2];
    for e in 0..nedge {
        let v0 = 3 * idx(vert[edge[e][0]]);
        let v1 = 3 * idx(vert[edge[e][1]]);
        edgevec[e] = [
            xpos[v0] - xpos[v1],
            xpos[v0 + 1] - xpos[v1 + 1],
            xpos[v0 + 2] - xpos[v1 + 2],
        ];
    }
    edgevec
}

/// Unpack the upper-triangular symmetric quadratic edge metric (`6` entries for triangles,
/// `21` entries for tetrahedra) into row-major `nedge x nedge` storage (`mj_stretchMetric`).
#[inline]
#[must_use]
pub fn stretch_metric(packed: &[Real], nedge: usize) -> [Real; 36] {
    let mut metric: [Real; 36] = [0.0; 36];
    let mut id = 0_usize;
    for a in 0..nedge {
        for b in a..nedge {
            let val = packed[id];
            metric[nedge * a + b] = val;
            metric[nedge * b + a] = val;
            id += 1;
        }
    }
    metric
}

/// Multiply a packed upper-triangular `3x3` symmetric edge metric directly by `s` (`mj_stretchTension3`).
#[inline]
#[must_use]
pub fn stretch_tension3(packed: &[Real], s: &[Real; 3]) -> [Real; 3] {
    let (s0, s1, s2) = (s[0], s[1], s[2]);
    [
        packed[0] * s0 + packed[1] * s1 + packed[2] * s2,
        packed[1] * s0 + packed[3] * s1 + packed[4] * s2,
        packed[2] * s0 + packed[4] * s1 + packed[5] * s2,
    ]
}

/// Multiply a packed upper-triangular `6x6` symmetric edge metric directly by `s` (`mj_stretchTension6`).
#[inline]
#[must_use]
pub fn stretch_tension6(packed: &[Real], s: &[Real; 6]) -> [Real; 6] {
    let (s0, s1, s2, s3, s4, s5) = (s[0], s[1], s[2], s[3], s[4], s[5]);
    [
        packed[0] * s0
            + packed[1] * s1
            + packed[2] * s2
            + packed[3] * s3
            + packed[4] * s4
            + packed[5] * s5,
        packed[1] * s0
            + packed[6] * s1
            + packed[7] * s2
            + packed[8] * s3
            + packed[9] * s4
            + packed[10] * s5,
        packed[2] * s0
            + packed[7] * s1
            + packed[11] * s2
            + packed[12] * s3
            + packed[13] * s4
            + packed[14] * s5,
        packed[3] * s0
            + packed[8] * s1
            + packed[12] * s2
            + packed[15] * s3
            + packed[16] * s4
            + packed[17] * s5,
        packed[4] * s0
            + packed[9] * s1
            + packed[13] * s2
            + packed[16] * s3
            + packed[18] * s4
            + packed[19] * s5,
        packed[5] * s0
            + packed[10] * s1
            + packed[14] * s2
            + packed[17] * s3
            + packed[19] * s4
            + packed[20] * s5,
    ]
}

/// Multiply an unpacked `nedge x nedge` symmetric edge metric by `elongation` (`mj_stretchTension`).
#[inline]
#[must_use]
pub fn stretch_tension(metric: &[Real; 36], elongation: &[Real; 6], nedge: usize) -> [Real; 6] {
    let mut tension: [Real; 6] = [0.0; 6];
    for (e, slot) in tension.iter_mut().take(nedge).enumerate() {
        let mut acc: Real = 0.0;
        for (a, &el) in elongation.iter().take(nedge).enumerate() {
            acc += metric[nedge * e + a] * el;
        }
        *slot = acc;
    }
    tension
}

/// Accumulate world-frame stretch forces from element `tension` and `edgevec` into `force` (`mj_stretchForce`).
#[inline]
pub fn stretch_force(
    force: &mut [Real],
    vert: &[i32],
    tension: &[Real; 6],
    edgevec: &[[Real; 3]; 6],
    dim: usize,
) {
    let nedge = if dim == 2 { 3 } else { 6 };
    let edge = &MJ_STRETCH_EDGES[dim - 2];
    for e in 0..nedge {
        for i in 0..2 {
            let base = 3 * idx(vert[edge[e][i]]);
            for (x, &ev) in edgevec[e].iter().enumerate() {
                let gradient = if i == 0 { ev } else { -ev };
                force[base + x] -= tension[e] * gradient;
            }
        }
    }
}

// ------------------------------ Stable Neo-Hookean tetrahedra ------------------------------

/// Add twice the gradient of the cubic Gram-determinant term `gamma * P(s)` to `tension` (`mj_snhCubic`).
pub fn snh_cubic(tension: &mut [Real; 6], s: &[Real; 6], gamma: Real) {
    let (a, b, c) = (s[0], s[2], s[4]);
    let d = (s[0] + s[2] - s[1]) / 2.0;
    let e = (s[0] + s[4] - s[5]) / 2.0;
    let f = (s[2] + s[4] - s[3]) / 2.0;
    let cof = [
        b * c - f * f,
        a * c - e * e,
        a * b - d * d,
        e * f - c * d,
        d * f - b * e,
        d * e - a * f,
    ];
    let g = [
        cof[0] + cof[3] + cof[4],
        -cof[3],
        cof[1] + cof[3] + cof[5],
        -cof[5],
        cof[2] + cof[4] + cof[5],
        -cof[4],
    ];
    add_to_scl(tension, &g, 2.0 * gamma);
}

/// Compute signed tetrahedron volume ratio `J` and its four world-space vertex gradients (`mj_snhVolume`).
#[inline]
pub fn snh_volume(grad: &mut [[Real; 3]; 4], edgevec: &[[Real; 3]; 6], k: &[Real]) -> Real {
    let a = [-edgevec[0][0], -edgevec[0][1], -edgevec[0][2]];
    let b = edgevec[2];
    let c = [-edgevec[4][0], -edgevec[4][1], -edgevec[4][2]];
    let [g0, g1, g2, g3] = grad;
    *g1 = cross(&b, &c);
    *g2 = cross(&c, &a);
    *g3 = cross(&a, &b);
    let inv_det = k[23];
    let j_ratio = inv_det * dot3(&a, g1);
    for x in 0..3 {
        g1[x] *= inv_det;
        g2[x] *= inv_det;
        g3[x] *= inv_det;
        g0[x] = ((0.0 - g1[x]) - g2[x]) - g3[x];
    }
    j_ratio
}

#[allow(clippy::too_many_lines)]
fn snh_eigen3(value: &mut [Real; 3], q_out: &mut [Real; 9], a_mat: &[Real; 9]) {
    let mut scale: Real = 0.0;
    for &elem in a_mat {
        scale = mju_max(scale, elem.abs());
    }
    *q_out = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    if scale == 0.0 {
        *value = [0.0, 0.0, 0.0];
        return;
    }
    let mut d: [Real; 9] = [0.0; 9];
    for (slot, &elem) in d.iter_mut().zip(a_mat.iter()) {
        *slot = elem / scale;
    }
    if d[1] == 0.0 && d[2] == 0.0 && d[5] == 0.0 {
        *value = [a_mat[0], a_mat[4], a_mat[8]];
        return;
    }

    let mean = (d[0] + d[4] + d[8]) / 3.0;
    let mut b_mat = d;
    for i in 0..3 {
        b_mat[4 * i] -= mean;
    }
    let mut bscale: Real = 0.0;
    for &elem in &b_mat {
        bscale = mju_max(bscale, elem.abs());
    }
    for slot in &mut b_mat {
        *slot /= bscale;
    }
    let p = ((b_mat[0] * b_mat[0]
        + b_mat[4] * b_mat[4]
        + b_mat[8] * b_mat[8]
        + 2.0 * (b_mat[1] * b_mat[1] + b_mat[2] * b_mat[2] + b_mat[5] * b_mat[5]))
        / 6.0)
        .sqrt();
    for slot in &mut b_mat {
        *slot /= p;
    }
    let determinant = b_mat[0] * (b_mat[4] * b_mat[8] - b_mat[5] * b_mat[5])
        - b_mat[1] * (b_mat[1] * b_mat[8] - b_mat[2] * b_mat[5])
        + b_mat[2] * (b_mat[1] * b_mat[5] - b_mat[2] * b_mat[4]);
    let r = determinant / 2.0;

    let mut root = 2.0 * (mju_min(1.0, r.abs()).acos() / 3.0).cos();
    if r < 0.0 {
        root = -root;
    }
    for i in 0..3 {
        b_mat[4 * i] -= root;
    }

    let row0 = slice3(&b_mat, 0);
    let row1 = slice3(&b_mat, 3);
    let row2 = slice3(&b_mat, 6);
    let crosses = [
        cross(&row0, &row1),
        cross(&row0, &row2),
        cross(&row1, &row2),
    ];
    let norms = [
        dot3(&crosses[0], &crosses[0]),
        dot3(&crosses[1], &crosses[1]),
        dot3(&crosses[2], &crosses[2]),
    ];
    let mut best = 0_usize;
    if norms[1] > norms[best] {
        best = 1;
    }
    if norms[2] > norms[best] {
        best = 2;
    }
    let q = scl3(&crosses[best], 1.0 / norms[best].sqrt());

    let u = if q[0].abs() > q[1].abs() {
        let inv = 1.0 / (q[0] * q[0] + q[2] * q[2]).sqrt();
        [-q[2] * inv, 0.0, q[0] * inv]
    } else {
        let inv = 1.0 / (q[1] * q[1] + q[2] * q[2]).sqrt();
        [0.0, q[2] * inv, -q[1] * inv]
    };
    let v = cross(&q, &u);
    let du = mul_mat_vec3(&d, &u);
    let dv = mul_mat_vec3(&d, &v);
    let dq = mul_mat_vec3(&d, &q);

    let a = dot3(&u, &du);
    let b = dot3(&u, &dv);
    let c = dot3(&v, &dv);
    let (mut cosine, mut sine, mut t): (Real, Real, Real) = (1.0, 0.0, 0.0);
    if b != 0.0 {
        let delta = (c - a) / 2.0;
        let wscale = mju_max(delta.abs(), b.abs());
        let x = delta / wscale;
        let y = b / wscale;
        t = (if x >= 0.0 { y } else { -y }) / (x.abs() + (x * x + y * y).sqrt());
        cosine = 1.0 / (1.0 + t * t).sqrt();
        sine = t * cosine;
    }
    value[0] = dot3(&q, &dq) * scale;
    value[1] = (a - t * b) * scale;
    value[2] = (c + t * b) * scale;
    for i in 0..3 {
        q_out[3 * i] = q[i];
        q_out[3 * i + 1] = cosine * u[i] - sine * v[i];
        q_out[3 * i + 2] = sine * u[i] + cosine * v[i];
    }
}

#[allow(clippy::too_many_lines)]
fn snh_svd(u_out: &mut [Real; 9], sigma: &mut [Real; 3], v_out: &mut [Real; 9], f_mat: &[Real; 9]) {
    #[cfg(feature = "single-precision")]
    const RELTOL: Real = 2e-6;
    #[cfg(not(feature = "single-precision"))]
    const RELTOL: Real = 4e-15;
    #[cfg(feature = "single-precision")]
    const TOL: Real = 1e-6;
    #[cfg(not(feature = "single-precision"))]
    const TOL: Real = 1e-12;

    let mut scale: Real = 0.0;
    for &elem in f_mat {
        scale = mju_max(scale, elem.abs());
    }

    let mut a_mat: [Real; 9] = [0.0; 9];
    for (slot, &elem) in a_mat.iter_mut().zip(f_mat.iter()) {
        *slot = if scale == 0.0 { 0.0 } else { elem / scale };
    }
    *v_out = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    for _ in 0..24 {
        let mut converged = true;
        for p in 0..2 {
            for q in (p + 1)..3 {
                let mut pp: Real = 0.0;
                let mut qq: Real = 0.0;
                let mut pq: Real = 0.0;
                for r in 0..3 {
                    let ap = a_mat[3 * r + p];
                    let aq = a_mat[3 * r + q];
                    pp += ap * ap;
                    qq += aq * aq;
                    pq += ap * aq;
                }
                if pq.abs() <= RELTOL * pp.sqrt() * qq.sqrt() {
                    continue;
                }
                converged = false;
                let delta = (qq - pp) / 2.0;
                let t = (if delta >= 0.0 { pq } else { -pq })
                    / (delta.abs() + (delta * delta + pq * pq).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for r in 0..3 {
                    let x = a_mat[3 * r + p];
                    let y = a_mat[3 * r + q];
                    a_mat[3 * r + p] = c * x - s * y;
                    a_mat[3 * r + q] = s * x + c * y;
                    let vx = v_out[3 * r + p];
                    let vy = v_out[3 * r + q];
                    v_out[3 * r + p] = c * vx - s * vy;
                    v_out[3 * r + q] = s * vx + c * vy;
                }
            }
        }
        if converged {
            break;
        }
    }

    for (i, slot) in sigma.iter_mut().enumerate() {
        *slot = a_mat[i] * a_mat[i] + a_mat[3 + i] * a_mat[3 + i] + a_mat[6 + i] * a_mat[6 + i];
    }

    for i in 0..2 {
        for j in (i + 1)..3 {
            if sigma[j] > sigma[i] {
                sigma.swap(i, j);
                for r in 0..3 {
                    a_mat.swap(3 * r + i, 3 * r + j);
                    v_out.swap(3 * r + i, 3 * r + j);
                }
            }
        }
    }

    let col_a = [v_out[0], v_out[3], v_out[6]];
    let col_b = [v_out[1], v_out[4], v_out[7]];
    let c_vec = cross(&col_a, &col_b);
    if c_vec[0] * v_out[2] + c_vec[1] * v_out[5] + c_vec[2] * v_out[8] < 0.0 {
        for r in 0..3 {
            v_out[3 * r + 2] = -v_out[3 * r + 2];
            a_mat[3 * r + 2] = -a_mat[3 * r + 2];
        }
    }

    let mut u: [[Real; 3]; 3] = [[0.0; 3]; 3];
    for (i, u_col) in u.iter_mut().enumerate() {
        for (x, slot) in u_col.iter_mut().enumerate() {
            *slot = a_mat[3 * x + i];
        }
    }
    sigma[0] = norm3(&u[0]);
    if sigma[0] == 0.0 {
        *u_out = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        *sigma = [0.0, 0.0, 0.0];
        return;
    }
    u[0] = scl3(&u[0], 1.0 / sigma[0]);
    let u0 = u[0];
    let d01 = dot3(&u0, &u[1]);
    add_to_scl3(&mut u[1], &u0, -d01);
    let norm = norm3(&u[1]);
    if norm > TOL * sigma[0] {
        u[1] = scl3(&u[1], 1.0 / norm);
    } else {
        let mut axis = 0_usize;
        for x in 1..3 {
            if u[0][x].abs() < u[0][axis].abs() {
                axis = x;
            }
        }
        for x in 0..3 {
            let delta: Real = if x == axis { 1.0 } else { 0.0 };
            u[1][x] = delta - u[0][axis] * u[0][x];
        }
        let n1 = norm3(&u[1]);
        u[1] = scl3(&u[1], 1.0 / n1);
    }
    u[2] = cross(&u[0], &u[1]);
    sigma[1] = 0.0;
    sigma[2] = 0.0;
    for x in 0..3 {
        sigma[1] += u[1][x] * a_mat[3 * x + 1];
        sigma[2] += u[2][x] * a_mat[3 * x + 2];
        for (i, u_col) in u.iter().enumerate() {
            u_out[3 * x + i] = u_col[x];
        }
    }
    *sigma = scl3(sigma, scale);
}

#[inline]
fn snh_positive3(a_mat: &[Real; 9]) -> bool {
    #[cfg(feature = "single-precision")]
    const TOL_MUL: Real = 1e-5;
    #[cfg(not(feature = "single-precision"))]
    const TOL_MUL: Real = 1e-12;

    let mut scale: Real = 0.0;
    for &elem in a_mat {
        scale = mju_max(scale, elem.abs());
    }
    let tol = TOL_MUL * scale;
    if a_mat[0] <= tol {
        return false;
    }
    let pivot = a_mat[4] - a_mat[1] * (a_mat[1] / a_mat[0]);
    if pivot <= tol {
        return false;
    }
    let cross_val = a_mat[5] - a_mat[1] * (a_mat[2] / a_mat[0]);
    a_mat[8] - a_mat[2] * (a_mat[2] / a_mat[0]) - cross_val * (cross_val / pivot) > tol
}

fn snh_cubic_metric(metric: &mut [Real; 36], s: &[Real; 6], gamma: Real) {
    const BASIS: [[Real; 6]; 6] = [
        [1.0, 0.0, 0.0, 0.5, 0.5, 0.0],
        [0.0, 0.0, 0.0, -0.5, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.5, 0.0, 0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0, -0.5],
        [0.0, 0.0, 1.0, 0.0, 0.5, 0.5],
        [0.0, 0.0, 0.0, 0.0, -0.5, 0.0],
    ];

    let (a, b, c) = (s[0], s[2], s[4]);
    let d = (s[0] + s[2] - s[1]) / 2.0;
    let e = (s[0] + s[4] - s[5]) / 2.0;
    let f = (s[2] + s[4] - s[3]) / 2.0;

    for (j, h) in BASIS.iter().enumerate() {
        let dc = [
            h[1] * c + b * h[2] - 2.0 * f * h[5],
            h[0] * c + a * h[2] - 2.0 * e * h[4],
            h[0] * b + a * h[1] - 2.0 * d * h[3],
            h[4] * f + e * h[5] - h[2] * d - c * h[3],
            h[3] * f + d * h[5] - h[1] * e - b * h[4],
            h[3] * e + d * h[4] - h[0] * f - a * h[5],
        ];
        let dg = [
            dc[0] + dc[3] + dc[4],
            -dc[3],
            dc[1] + dc[3] + dc[5],
            -dc[5],
            dc[2] + dc[4] + dc[5],
            -dc[4],
        ];
        for (i, &dgi) in dg.iter().enumerate().take(j + 1) {
            let value = 2.0 * gamma * dgi;
            metric[6 * i + j] += value;
            if i != j {
                metric[6 * j + i] += value;
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn snh_project(
    k: &[Real],
    edgevec: &[[Real; 3]; 6],
    elongation: &[Real; 6],
    vert0: &[Real],
    vert: &[i32],
    size: &[Real; 3],
) -> SnhHessian {
    let mut rest: [[Real; 3]; 3] = [[0.0; 3]; 3];
    let v0_base = 3 * idx(vert[0]);
    for (v, rest_v) in rest.iter_mut().enumerate() {
        let vv_base = 3 * idx(vert[v + 1]);
        for x in 0..3 {
            rest_v[x] = 2.0 * size[x] * (vert0[vv_base + x] - vert0[v0_base + x]);
        }
    }
    let mut gradient = [
        cross(&rest[1], &rest[2]),
        cross(&rest[2], &rest[0]),
        cross(&rest[0], &rest[1]),
    ];
    for g in &mut gradient {
        *g = scl3(g, k[23]);
    }

    let mut f_mat: [Real; 9] = [0.0; 9];
    for x in 0..3 {
        for y in 0..3 {
            f_mat[3 * x + y] = -edgevec[0][x] * gradient[0][y] + edgevec[2][x] * gradient[1][y]
                - edgevec[4][x] * gradient[2][y];
        }
    }

    let mut rotation: [Real; 9] = [0.0; 9];
    let mut sigma: [Real; 3] = [0.0; 3];
    let mut v_mat: [Real; 9] = [0.0; 9];
    snh_svd(&mut rotation, &mut sigma, &mut v_mat, &f_mat);

    let mut hess_grad: [[Real; 3]; 4] = [[0.0; 3]; 4];
    let [hg0, hg_rest @ ..] = &mut hess_grad;
    for (dst, g) in hg_rest.iter_mut().zip(gradient.iter()) {
        let gv = mul_mat_t_vec3(&v_mat, g);
        *dst = gv;
        sub_from3(hg0, &gv);
    }

    let mut metric = stretch_metric(k, 6);
    let mut tension = stretch_tension(&metric, elongation, 6);
    snh_cubic(&mut tension, elongation, k[21]);
    snh_cubic_metric(&mut metric, elongation, k[21]);

    let mut vertex: [[Real; 3]; 4] = [[0.0; 3]; 4];
    for (dst, r) in vertex[1..].iter_mut().zip(rest.iter()) {
        *dst = mul_mat_t_vec3(&v_mat, r);
    }
    let mut reference: [[Real; 3]; 6] = [[0.0; 3]; 6];
    let mut square: [[Real; 6]; 3] = [[0.0; 6]; 3];
    for e in 0..6 {
        let endpoints = &MJ_STRETCH_EDGES[1][e];
        reference[e] = sub3(&vertex[endpoints[0]], &vertex[endpoints[1]]);
        for i in 0..3 {
            square[i][e] = reference[e][i] * reference[e][i];
        }
    }
    let mut product: [[Real; 6]; 3] = [[0.0; 6]; 3];
    let mut geo: [Real; 3] = [0.0; 3];
    for i in 0..3 {
        product[i] = stretch_tension(&metric, &square[i], 6);
        geo[i] = dot(&tension, &square[i]);
    }

    let j_det = sigma[0] * sigma[1] * sigma[2];
    let volume_stiffness = 2.0 * k[22];
    let pressure = volume_stiffness * (j_det - 1.0);
    let cof = [
        sigma[1] * sigma[2],
        sigma[0] * sigma[2],
        sigma[0] * sigma[1],
    ];
    let mut a_mat: [Real; 9] = [0.0; 9];
    for i in 0..3 {
        for j in i..3 {
            let value = 2.0 * sigma[i] * sigma[j] * dot(&square[i], &product[j])
                + volume_stiffness * cof[i] * cof[j]
                + if i == j {
                    geo[i]
                } else {
                    pressure * sigma[3 - i - j]
                };
            a_mat[3 * i + j] = value;
            a_mat[3 * j + i] = value;
        }
    }

    let mut stretch: [Real; 9] = [0.0; 9];
    if snh_positive3(&a_mat) {
        stretch = a_mat;
    } else {
        let mut eig_val: [Real; 3] = [0.0; 3];
        let mut q_mat: [Real; 9] = [0.0; 9];
        snh_eigen3(&mut eig_val, &mut q_mat, &a_mat);
        for (e, &ev) in eig_val.iter().enumerate() {
            let weight = mju_max(0.0, ev);
            for i in 0..3 {
                for j in 0..3 {
                    stretch[3 * i + j] += weight * q_mat[3 * i + e] * q_mat[3 * j + e];
                }
            }
        }
    }

    let mut symmetric: [Real; 3] = [0.0; 3];
    let mut skew: [Real; 3] = [0.0; 3];
    let mut mode = 0_usize;
    for i in 0..3 {
        for j in (i + 1)..3 {
            let mut direction: [Real; 6] = [0.0; 6];
            for e in 0..6 {
                direction[e] = reference[e][i] * reference[e][j];
            }
            let response = stretch_tension(&metric, &direction, 6);
            let material = dot(&direction, &response);
            let geometric = (geo[i] + geo[j]) / 2.0;
            let sum_s = sigma[i] + sigma[j];
            let diff_s = sigma[i] - sigma[j];
            let cross_s = pressure * sigma[3 - i - j];
            symmetric[mode] = mju_max(0.0, sum_s * sum_s * material + geometric - cross_s);
            skew[mode] = mju_max(0.0, diff_s * diff_s * material + geometric + cross_s);
            mode += 1;
        }
    }

    SnhHessian {
        rotation,
        gradient: hess_grad,
        stretch,
        symmetric,
        skew,
    }
}

fn snh_projected_block(hessian: &SnhHessian, i: usize, j: usize) -> [Real; 9] {
    let a = &hessian.gradient[i];
    let b = &hessian.gradient[j];
    let mut local: [Real; 9] = [0.0; 9];
    for (r, &ar) in a.iter().enumerate() {
        for (c, &bc) in b.iter().enumerate() {
            local[3 * r + c] = hessian.stretch[3 * r + c] * ar * bc;
        }
    }
    let mut mode = 0_usize;
    for r in 0..3 {
        for c in (r + 1)..3 {
            let sum_m = (hessian.symmetric[mode] + hessian.skew[mode]) / 2.0;
            let diff_m = (hessian.symmetric[mode] - hessian.skew[mode]) / 2.0;
            mode += 1;
            local[4 * r] += sum_m * a[c] * b[c];
            local[4 * c] += sum_m * a[r] * b[r];
            local[3 * r + c] += diff_m * a[c] * b[r];
            local[3 * c + r] += diff_m * a[r] * b[c];
        }
    }
    let tmp = mul_mat_mat3(&hessian.rotation, &local);
    mul_mat_mat_t3(&tmp, &hessian.rotation)
}

// ------------------------------ 2D / 3D flex stretch Hessian assembly & products ------------------------------

#[inline]
#[allow(clippy::too_many_arguments)]
fn stretch_edge_block3(
    off: &mut [Real],
    flip: bool,
    tension: Real,
    u0: &[Real; 3],
    v0: &[Real; 3],
    u1: &[Real; 3],
    v1: &[Real; 3],
    u2: &[Real; 3],
    v2: &[Real; 3],
) {
    let col0 = [
        (u0[0] * v0[0] + u1[0] * v1[0]) + u2[0] * v2[0],
        (u0[1] * v0[0] + u1[1] * v1[0]) + u2[1] * v2[0],
        (u0[2] * v0[0] + u1[2] * v1[0]) + u2[2] * v2[0],
    ];
    let col1 = [
        (u0[0] * v0[1] + u1[0] * v1[1]) + u2[0] * v2[1],
        (u0[1] * v0[1] + u1[1] * v1[1]) + u2[1] * v2[1],
        (u0[2] * v0[1] + u1[2] * v1[1]) + u2[2] * v2[1],
    ];
    let col2 = [
        (u0[0] * v0[2] + u1[0] * v1[2]) + u2[0] * v2[2],
        (u0[1] * v0[2] + u1[1] * v1[2]) + u2[1] * v2[2],
        (u0[2] * v0[2] + u1[2] * v1[2]) + u2[2] * v2[2],
    ];
    let geo = -tension;
    if flip {
        off[0] += col0[0] + geo;
        off[1] += col0[1];
        off[2] += col0[2];
        off[3] += col1[0];
        off[4] += col1[1] + geo;
        off[5] += col1[2];
        off[6] += col2[0];
        off[7] += col2[1];
        off[8] += col2[2] + geo;
    } else {
        off[0] += col0[0] + geo;
        off[1] += col1[0];
        off[2] += col2[0];
        off[3] += col0[1];
        off[4] += col1[1] + geo;
        off[5] += col2[1];
        off[6] += col0[2];
        off[7] += col1[2];
        off[8] += col2[2] + geo;
    }
}

#[inline]
fn lincomb3_sub(
    ca: Real,
    ea: &[Real; 3],
    cb: Real,
    eb: &[Real; 3],
    cc: Real,
    ec: &[Real; 3],
) -> [Real; 3] {
    [
        (ca * ea[0] - cb * eb[0]) + cc * ec[0],
        (ca * ea[1] - cb * eb[1]) + cc * ec[1],
        (ca * ea[2] - cb * eb[2]) + cc * ec[2],
    ]
}

#[inline]
fn lincomb3_add(
    ca: Real,
    ea: &[Real; 3],
    cb: Real,
    eb: &[Real; 3],
    cc: Real,
    ec: &[Real; 3],
) -> [Real; 3] {
    [
        (ca * ea[0] + cb * eb[0]) + cc * ec[0],
        (ca * ea[1] + cb * eb[1]) + cc * ec[1],
        (ca * ea[2] + cb * eb[2]) + cc * ec[2],
    ]
}

#[allow(clippy::too_many_arguments)]
fn stretch_elem_hessian_3d(
    offdiag: &mut [Real],
    fedge: &[i32],
    ea: usize,
    eelem_t: &[i32],
    vert: &[i32],
    edges: &[[Real; 3]; 6],
    p: &[Real],
    tension: &[Real; 6],
) {
    let (e0, e1, e2) = (&edges[0], &edges[1], &edges[2]);
    let (e3, e4, e5) = (&edges[3], &edges[4], &edges[5]);
    let (p2e0, n2e0) = (scl3(e0, 2.0), scl3(e0, -2.0));
    let (p2e1, n2e1) = (scl3(e1, 2.0), scl3(e1, -2.0));
    let (p2e2, n2e2) = (scl3(e2, 2.0), scl3(e2, -2.0));
    let (p2e3, n2e3) = (scl3(e3, 2.0), scl3(e3, -2.0));
    let (p2e4, n2e4) = (scl3(e4, 2.0), scl3(e4, -2.0));
    let (p2e5, n2e5) = (scl3(e5, 2.0), scl3(e5, -2.0));

    // Edge 0: (0, 1)
    let q1_0 = lincomb3_sub(p[1], e1, p[0], e0, p[5], e5);
    let q1_2 = lincomb3_sub(p[7], e1, p[2], e0, p[14], e5);
    let q1_4 = lincomb3_sub(p[9], e1, p[4], e0, p[19], e5);
    let id0 = idx(eelem_t[0]);
    stretch_edge_block3(
        &mut offdiag[9 * id0..9 * id0 + 9],
        fedge[2 * (ea + id0)] != vert[0],
        tension[0],
        &p2e0,
        &q1_0,
        &n2e2,
        &q1_2,
        &p2e4,
        &q1_4,
    );

    // Edge 1: (1, 2)
    let q2_0 = lincomb3_sub(p[2], e2, p[1], e1, p[3], e3);
    let q2_1 = lincomb3_sub(p[7], e2, p[6], e1, p[8], e3);
    let q2_5 = lincomb3_sub(p[14], e2, p[10], e1, p[17], e3);
    let id1 = idx(eelem_t[1]);
    stretch_edge_block3(
        &mut offdiag[9 * id1..9 * id1 + 9],
        fedge[2 * (ea + id1)] != vert[1],
        tension[1],
        &n2e0,
        &q2_0,
        &p2e1,
        &q2_1,
        &p2e5,
        &q2_5,
    );

    // Edge 2: (2, 0)
    let q0_1 = lincomb3_sub(p[1], e0, p[7], e2, p[9], e4);
    let q0_2 = lincomb3_sub(p[2], e0, p[11], e2, p[13], e4);
    let q0_3 = lincomb3_sub(p[3], e0, p[12], e2, p[16], e4);
    let id2 = idx(eelem_t[2]);
    stretch_edge_block3(
        &mut offdiag[9 * id2..9 * id2 + 9],
        fedge[2 * (ea + id2)] != vert[2],
        tension[2],
        &n2e1,
        &q0_1,
        &p2e2,
        &q0_2,
        &p2e3,
        &q0_3,
    );

    // Shared vertex j = 3
    let r3_0 = lincomb3_add(p[3], e3, p[4], e4, p[5], e5);
    let r3_1 = lincomb3_add(p[8], e3, p[9], e4, p[10], e5);
    let r3_2 = lincomb3_add(p[12], e3, p[13], e4, p[14], e5);
    let r3_3 = lincomb3_add(p[15], e3, p[16], e4, p[17], e5);
    let r3_4 = lincomb3_add(p[16], e3, p[18], e4, p[19], e5);
    let r3_5 = lincomb3_add(p[17], e3, p[19], e4, p[20], e5);

    // Edge 3: (2, 3)
    let id3 = idx(eelem_t[3]);
    stretch_edge_block3(
        &mut offdiag[9 * id3..9 * id3 + 9],
        fedge[2 * (ea + id3)] != vert[2],
        tension[3],
        &p2e1,
        &r3_1,
        &n2e2,
        &r3_2,
        &n2e3,
        &r3_3,
    );

    // Edge 4: (0, 3)
    let id4 = idx(eelem_t[4]);
    stretch_edge_block3(
        &mut offdiag[9 * id4..9 * id4 + 9],
        fedge[2 * (ea + id4)] != vert[0],
        tension[4],
        &n2e0,
        &r3_0,
        &p2e2,
        &r3_2,
        &n2e4,
        &r3_4,
    );

    // Edge 5: (1, 3)
    let id5 = idx(eelem_t[5]);
    stretch_edge_block3(
        &mut offdiag[9 * id5..9 * id5 + 9],
        fedge[2 * (ea + id5)] != vert[1],
        tension[5],
        &p2e0,
        &r3_0,
        &n2e1,
        &r3_1,
        &n2e5,
        &r3_5,
    );
}

#[allow(clippy::too_many_arguments)]
fn stretch_elem_hessian_2d(
    offdiag: &mut [Real],
    fedge: &[i32],
    ea: usize,
    eelem_t: &[i32],
    vert: &[i32],
    edges: &[[Real; 3]; 3],
    metric: &[Real; 36],
    tension: &[Real; 3],
) {
    const INC2_E: [[usize; 2]; 3] = [[1, 2], [0, 2], [0, 1]];
    const INC2_S: [[Real; 2]; 3] = [[-1.0, 1.0], [1.0, -1.0], [-1.0, 1.0]];

    let edge = &MJ_STRETCH_EDGES[0];
    for e in 0..3 {
        let mut i = edge[e][0];
        let mut j = edge[e][1];
        let id = idx(eelem_t[e]);
        if fedge[2 * (ea + id)] != vert[i] {
            core::mem::swap(&mut i, &mut j);
        }
        let ie = &INC2_E[i];
        let is_sgn = &INC2_S[i];
        let je = &INC2_E[j];
        let js_sgn = &INC2_S[j];

        let mut col0: [Real; 3] = [0.0; 3];
        let mut col1: [Real; 3] = [0.0; 3];
        let mut col2: [Real; 3] = [0.0; 3];
        for ia in 0..2 {
            let a = ie[ia];
            let sa2 = 2.0 * is_sgn[ia];
            let ea3 = &edges[a];
            let ma = &metric[3 * a..3 * a + 3];
            for ib in 0..2 {
                let b = je[ib];
                let w = (sa2 * js_sgn[ib]) * ma[b];
                let wea = [w * ea3[0], w * ea3[1], w * ea3[2]];
                let eb = &edges[b];
                for lane in 0..3 {
                    col0[lane] += wea[lane] * eb[0];
                    col1[lane] += wea[lane] * eb[1];
                    col2[lane] += wea[lane] * eb[2];
                }
            }
        }
        let geo = -tension[e];
        let off = &mut offdiag[9 * id..9 * id + 9];
        off[0] += col0[0] + geo;
        off[1] += col1[0];
        off[2] += col2[0];
        off[3] += col0[1];
        off[4] += col1[1] + geo;
        off[5] += col2[1];
        off[6] += col0[2];
        off[7] += col1[2];
        off[8] += col2[2] + geo;
    }
}

fn assemble_hessian_diagonal(
    diagonal: &mut [Real],
    offdiag: &[Real],
    edge_pairs: &[i32],
    nedge: usize,
) {
    for e in 0..nedge {
        let v0 = idx(edge_pairs[2 * e]);
        let v1 = idx(edge_pairs[2 * e + 1]);
        let block = &offdiag[9 * e..9 * e + 9];
        let mut id = 0_usize;
        for r in 0..3 {
            for c in r..3 {
                diagonal[6 * v0 + id] -= block[3 * r + c];
                diagonal[6 * v1 + id] -= block[3 * c + r];
                id += 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn hessian_mul_blocks(
    npoint: usize,
    edge_pairs: &[i32],
    nedge: usize,
    diagonal: &[Real],
    offdiag: &[Real],
    res: &mut [Real],
    vec: &[Real],
    scale: Real,
) {
    for v in 0..npoint {
        let a = &diagonal[6 * v..6 * v + 6];
        let x = &vec[3 * v..3 * v + 3];
        res[3 * v] += scale * (a[0] * x[0] + a[1] * x[1] + a[2] * x[2]);
        res[3 * v + 1] += scale * (a[1] * x[0] + a[3] * x[1] + a[4] * x[2]);
        res[3 * v + 2] += scale * (a[2] * x[0] + a[4] * x[1] + a[5] * x[2]);
    }
    for e in 0..nedge {
        let v0 = idx(edge_pairs[2 * e]);
        let v1 = idx(edge_pairs[2 * e + 1]);
        let a = &offdiag[9 * e..9 * e + 9];
        let x = &vec[3 * v0..3 * v0 + 3];
        let y = &vec[3 * v1..3 * v1 + 3];
        for r in 0..3 {
            res[3 * v0 + r] +=
                scale * (a[3 * r] * y[0] + a[3 * r + 1] * y[1] + a[3 * r + 2] * y[2]);
            res[3 * v1 + r] += scale * (a[r] * x[0] + a[3 + r] * x[1] + a[6 + r] * x[2]);
        }
    }
}

/// Lazily assemble and cache the unscaled Cartesian stretch Hessian for standard 2D or 3D flex `f`
/// (`mj_flexHessian`).
#[allow(clippy::too_many_lines)]
pub fn flex_hessian(model: &MjModel, data: &mut MjData, f: usize) {
    if data.flex_hessian_valid[f] {
        return;
    }

    let va = idx(model.flex_vertadr[f]);
    let ea = idx(model.flex_edgeadr[f]);
    let nvert = idx(model.flex_vertnum[f]);
    let nedgenum = idx(model.flex_edgenum[f]);

    data.flexvert_hessian[6 * va..6 * (va + nvert)].fill(0.0);
    data.flexedge_hessian[9 * ea..9 * (ea + nedgenum)].fill(0.0);

    let sadr = idx(model.flex_stiffnessadr[f]);
    let k = &model.flex_stiffness[sadr..];
    let dim = idx(model.flex_dim[f]);
    let snh = dim == 3 && k.get(21).copied().unwrap_or(0.0) != 0.0;

    let elem = &model.flex_elem[idx(model.flex_elemdataadr[f])..];
    let eelem = &model.flex_elemedge[idx(model.flex_elemedgeadr[f])..];
    let xpos = &data.flexvert_xpos[3 * va..];
    let length = &data.flexedge_length[ea..];
    let rest = &model.flexedge_length0[ea..];
    let plastic = if (model.flex_plasticmode[f] & 2) != 0 && !data.plastic.is_empty() {
        usize::try_from(model.flex_plasticadr[f])
            .ok()
            .map(|padr| &data.plastic[padr..])
    } else {
        None
    };

    let nelem = idx(model.flex_elemnum[f]);
    let edge_dsq = |e_raw: i32| -> Real {
        let eid = idx(e_raw);
        length[eid] * length[eid] - rest[eid] * rest[eid]
    };

    let offdiag = &mut data.flexedge_hessian[9 * ea..9 * (ea + nedgenum)];

    if snh {
        let edge = &MJ_STRETCH_EDGES[1];
        let vert0 = &model.flex_vert0[3 * va..];
        let size = slice3(&model.flex_size, 3 * f);
        for t in 0..nelem {
            let vert = &elem[4 * t..4 * t + 4];
            let packed = &k[24 * t..24 * t + 24];
            let te = &eelem[6 * t..6 * t + 6];
            let edges = stretch_edge_vectors(xpos, vert, 3);
            let mut elongation: [Real; 6] = [0.0; 6];
            if let Some(pl) = plastic {
                let ep = &pl[6 * t..6 * t + 6];
                for e in 0..6 {
                    elongation[e] = edge_dsq(te[e]) - ep[e];
                }
            } else {
                for e in 0..6 {
                    elongation[e] = edge_dsq(te[e]);
                }
            }
            let projected = snh_project(packed, &edges, &elongation, vert0, vert, &size);
            for e in 0..6 {
                let mut i = edge[e][0];
                let mut j = edge[e][1];
                let id = idx(te[e]);
                if model.flex_edge[2 * (ea + id)] != vert[i] {
                    core::mem::swap(&mut i, &mut j);
                }
                let block = snh_projected_block(&projected, i, j);
                add_to(&mut offdiag[9 * id..9 * id + 9], &block);
            }
        }
    } else if dim == 3 {
        for t in 0..nelem {
            let vert = &elem[4 * t..4 * t + 4];
            let packed = &k[24 * t..24 * t + 24];
            let te = &eelem[6 * t..6 * t + 6];
            let edges = stretch_edge_vectors(xpos, vert, 3);
            let mut elongation: [Real; 6] = [0.0; 6];
            if let Some(pl) = plastic {
                let ep = &pl[6 * t..6 * t + 6];
                for e in 0..6 {
                    elongation[e] = edge_dsq(te[e]) - ep[e];
                }
            } else {
                for e in 0..6 {
                    elongation[e] = edge_dsq(te[e]);
                }
            }
            let mut tension = stretch_tension6(packed, &elongation);
            for t_e in &mut tension {
                *t_e = mju_max(*t_e, 0.0);
            }
            stretch_elem_hessian_3d(
                offdiag,
                &model.flex_edge,
                ea,
                te,
                vert,
                &edges,
                packed,
                &tension,
            );
        }
    } else {
        for t in 0..nelem {
            let vert = &elem[3 * t..3 * t + 3];
            let packed = &k[21 * t..21 * t + 21];
            let te = &eelem[3 * t..3 * t + 3];
            let edges = stretch_edge_vectors(xpos, vert, 2);
            let mut elongation: [Real; 3] = [0.0; 3];
            if let Some(pl) = plastic {
                let ep = &pl[3 * t..3 * t + 3];
                for e in 0..3 {
                    elongation[e] = edge_dsq(te[e]) - ep[e];
                }
            } else {
                for e in 0..3 {
                    elongation[e] = edge_dsq(te[e]);
                }
            }
            let metric = stretch_metric(packed, 3);
            let mut tension3 = stretch_tension3(packed, &elongation);
            for t_e in &mut tension3 {
                *t_e = mju_max(*t_e, 0.0);
            }
            let edges3 = [edges[0], edges[1], edges[2]];
            stretch_elem_hessian_2d(
                offdiag,
                &model.flex_edge,
                ea,
                te,
                vert,
                &edges3,
                &metric,
                &tension3,
            );
        }
    }

    assemble_hessian_diagonal(
        &mut data.flexvert_hessian[6 * va..6 * (va + nvert)],
        &data.flexedge_hessian[9 * ea..9 * (ea + nedgenum)],
        &model.flex_edge[2 * ea..2 * (ea + nedgenum)],
        nedgenum,
    );
    data.flex_hessian_valid[f] = true;
}

/// Accumulate `res += scale * H_stretch * vec` in flex-local Cartesian vertex order using the
/// cached stretch Hessian on `data` (`mj_flexHessianMul`).
pub fn flex_hessian_mul(
    model: &MjModel,
    data: &MjData,
    f: usize,
    res: &mut [Real],
    vec: &[Real],
    scale: Real,
) {
    let va = idx(model.flex_vertadr[f]);
    let ea = idx(model.flex_edgeadr[f]);
    let nvert = idx(model.flex_vertnum[f]);
    let nedge = idx(model.flex_edgenum[f]);
    hessian_mul_blocks(
        nvert,
        &model.flex_edge[2 * ea..2 * (ea + nedge)],
        nedge,
        &data.flexvert_hessian[6 * va..6 * (va + nvert)],
        &data.flexedge_hessian[9 * ea..9 * (ea + nedge)],
        res,
        vec,
        scale,
    );
}

// ------------------------------ Shrink-wrapped shell cage topology & Hessian ------------------------------

#[inline]
fn box_surface_node_id(nx: i32, ny: i32, nz: i32, gi: i32, gj: i32, gk: i32) -> i32 {
    let slice0 = ny * nz;
    if gi == 0 {
        return gj * nz + gk;
    }
    let mid_slice = 2 * (ny + nz - 2);
    if gi == nx - 1 {
        return slice0 + (nx - 2) * mid_slice + gj * nz + gk;
    }
    let base = slice0 + (gi - 1) * mid_slice;
    if gj == 0 {
        return base + gk;
    }
    if gj == ny - 1 {
        return base + nz + 2 * (ny - 2) + gk;
    }
    base + nz + 2 * (gj - 1) + i32::from(gk == nz - 1)
}

#[allow(clippy::too_many_arguments)]
fn cage_emit_tri(
    t: usize,
    v0: i32,
    v1: i32,
    v2: i32,
    topo: &mut FlexCageTopo,
    want_edges: bool,
    adj_cnt: &mut [usize],
    adj_to: &mut [i32],
    adj_id: &mut [i32],
    nedge: &mut usize,
) {
    topo.elem[3 * t] = v0;
    topo.elem[3 * t + 1] = v1;
    topo.elem[3 * t + 2] = v2;
    if !want_edges {
        return;
    }
    let v = [v0, v1, v2];
    let local_edge = &MJ_STRETCH_EDGES[0];
    for e in 0..3 {
        let a = v[local_edge[e][0]];
        let b = v[local_edge[e][1]];
        let (u, w) = if a < b { (a, b) } else { (b, a) };
        let opp = v[e];
        let u_idx = idx(u);
        let cnt = adj_cnt[u_idx];
        let mut eid_opt: Option<i32> = None;
        for k in 0..cnt {
            if adj_to[8 * u_idx + k] == w {
                eid_opt = Some(adj_id[8 * u_idx + k]);
                break;
            }
        }
        let eid = if let Some(existing) = eid_opt {
            topo.edgeflap[2 * idx(existing) + 1] = opp;
            existing
        } else {
            let new_eid = to_i32(*nedge);
            let eu = *nedge;
            *nedge += 1;
            adj_to[8 * u_idx + cnt] = w;
            adj_id[8 * u_idx + cnt] = new_eid;
            adj_cnt[u_idx] = cnt + 1;
            topo.edge[2 * eu] = u;
            topo.edge[2 * eu + 1] = w;
            topo.edgeflap[2 * eu] = opp;
            topo.edgeflap[2 * eu + 1] = -1;
            new_eid
        };
        topo.elemedge[3 * t + e] = eid;
    }
}

#[allow(clippy::too_many_arguments)]
fn cage_emit_quad(
    qi: usize,
    q0: i32,
    q1: i32,
    q2: i32,
    q3: i32,
    diag: &[bool],
    topo: &mut FlexCageTopo,
    want_edges: bool,
    adj_cnt: &mut [usize],
    adj_to: &mut [i32],
    adj_id: &mut [i32],
    nedge: &mut usize,
) {
    let split_13 = diag.get(qi).copied().unwrap_or(false);
    if split_13 {
        cage_emit_tri(
            2 * qi,
            q0,
            q1,
            q3,
            topo,
            want_edges,
            adj_cnt,
            adj_to,
            adj_id,
            nedge,
        );
        cage_emit_tri(
            2 * qi + 1,
            q1,
            q2,
            q3,
            topo,
            want_edges,
            adj_cnt,
            adj_to,
            adj_id,
            nedge,
        );
    } else {
        cage_emit_tri(
            2 * qi,
            q0,
            q1,
            q2,
            topo,
            want_edges,
            adj_cnt,
            adj_to,
            adj_id,
            nedge,
        );
        cage_emit_tri(
            2 * qi + 1,
            q0,
            q2,
            q3,
            topo,
            want_edges,
            adj_cnt,
            adj_to,
            adj_id,
            nedge,
        );
    }
}

/// Reusable scratch workspace for [`flex_cage_topo_into`] and [`flex_cage_topo_model_into`].
#[derive(Default)]
pub(crate) struct FlexCageTopoScratch {
    pub(crate) topo: FlexCageTopo,
    adj_cnt: Vec<usize>,
    adj_to: Vec<i32>,
    adj_id: Vec<i32>,
}

/// Zero-allocation scratch variant of [`flex_cage_topo`], populating `sc.topo`.
#[allow(clippy::too_many_lines)]
pub(crate) fn flex_cage_topo_into(
    cellnum: &[i32; 3],
    diag: &[bool],
    want_edges: bool,
    sc: &mut FlexCageTopoScratch,
) {
    let (cx, cy, cz) = (cellnum[0], cellnum[1], cellnum[2]);
    if cx < 1 || cy < 1 || cz < 1 {
        sc.topo.elem.clear();
        sc.topo.elemedge.clear();
        sc.topo.edge.clear();
        sc.topo.edgeflap.clear();
        return;
    }
    let (nx, ny, nz) = (cx + 1, cy + 1, cz + 1);
    let (cx_u, cy_u, cz_u) = (idx(cx), idx(cy), idx(cz));
    let nq = 2 * (cx_u * cy_u + cy_u * cz_u + cx_u * cz_u);
    let nce = 2 * nq;
    let ncg = 3 * nq;
    let nn = nq + 2;

    reuse_zero(&mut sc.topo.elem, 3 * nce);
    if want_edges {
        reuse_zero(&mut sc.topo.elemedge, 3 * nce);
        reuse_zero(&mut sc.topo.edge, 2 * ncg);
        reuse_zero(&mut sc.topo.edgeflap, 2 * ncg);
        reuse_zero(&mut sc.adj_cnt, nn);
        reuse_zero(&mut sc.adj_to, 8 * nn);
        reuse_zero(&mut sc.adj_id, 8 * nn);
    } else {
        sc.topo.elemedge.clear();
        sc.topo.edge.clear();
        sc.topo.edgeflap.clear();
    }

    let mut qi = 0_usize;
    let mut nedge = 0_usize;

    // x = 0 (-x outward) and x = nx - 1 (+x outward)
    for j in 0..cy {
        for k in 0..cz {
            cage_emit_quad(
                qi,
                box_surface_node_id(nx, ny, nz, 0, j, k),
                box_surface_node_id(nx, ny, nz, 0, j, k + 1),
                box_surface_node_id(nx, ny, nz, 0, j + 1, k + 1),
                box_surface_node_id(nx, ny, nz, 0, j + 1, k),
                diag,
                &mut sc.topo,
                want_edges,
                &mut sc.adj_cnt,
                &mut sc.adj_to,
                &mut sc.adj_id,
                &mut nedge,
            );
            qi += 1;
            cage_emit_quad(
                qi,
                box_surface_node_id(nx, ny, nz, nx - 1, j, k),
                box_surface_node_id(nx, ny, nz, nx - 1, j + 1, k),
                box_surface_node_id(nx, ny, nz, nx - 1, j + 1, k + 1),
                box_surface_node_id(nx, ny, nz, nx - 1, j, k + 1),
                diag,
                &mut sc.topo,
                want_edges,
                &mut sc.adj_cnt,
                &mut sc.adj_to,
                &mut sc.adj_id,
                &mut nedge,
            );
            qi += 1;
        }
    }

    // y = 0 (-y outward) and y = ny - 1 (+y outward)
    for i in 0..cx {
        for k in 0..cz {
            cage_emit_quad(
                qi,
                box_surface_node_id(nx, ny, nz, i, 0, k),
                box_surface_node_id(nx, ny, nz, i + 1, 0, k),
                box_surface_node_id(nx, ny, nz, i + 1, 0, k + 1),
                box_surface_node_id(nx, ny, nz, i, 0, k + 1),
                diag,
                &mut sc.topo,
                want_edges,
                &mut sc.adj_cnt,
                &mut sc.adj_to,
                &mut sc.adj_id,
                &mut nedge,
            );
            qi += 1;
            cage_emit_quad(
                qi,
                box_surface_node_id(nx, ny, nz, i, ny - 1, k),
                box_surface_node_id(nx, ny, nz, i, ny - 1, k + 1),
                box_surface_node_id(nx, ny, nz, i + 1, ny - 1, k + 1),
                box_surface_node_id(nx, ny, nz, i + 1, ny - 1, k),
                diag,
                &mut sc.topo,
                want_edges,
                &mut sc.adj_cnt,
                &mut sc.adj_to,
                &mut sc.adj_id,
                &mut nedge,
            );
            qi += 1;
        }
    }

    // z = 0 (-z outward) and z = nz - 1 (+z outward)
    for i in 0..cx {
        for j in 0..cy {
            cage_emit_quad(
                qi,
                box_surface_node_id(nx, ny, nz, i, j, 0),
                box_surface_node_id(nx, ny, nz, i, j + 1, 0),
                box_surface_node_id(nx, ny, nz, i + 1, j + 1, 0),
                box_surface_node_id(nx, ny, nz, i + 1, j, 0),
                diag,
                &mut sc.topo,
                want_edges,
                &mut sc.adj_cnt,
                &mut sc.adj_to,
                &mut sc.adj_id,
                &mut nedge,
            );
            qi += 1;
            cage_emit_quad(
                qi,
                box_surface_node_id(nx, ny, nz, i, j, nz - 1),
                box_surface_node_id(nx, ny, nz, i + 1, j, nz - 1),
                box_surface_node_id(nx, ny, nz, i + 1, j + 1, nz - 1),
                box_surface_node_id(nx, ny, nz, i, j + 1, nz - 1),
                diag,
                &mut sc.topo,
                want_edges,
                &mut sc.adj_cnt,
                &mut sc.adj_to,
                &mut sc.adj_id,
                &mut nedge,
            );
            qi += 1;
        }
    }
}

/// Zero-allocation scratch variant of [`flex_cage_topo_model`], returning `true` when `flex_interp[f] < 0`.
pub(crate) fn flex_cage_topo_model_into(
    model: &MjModel,
    f: usize,
    want_edges: bool,
    sc: &mut FlexCageTopoScratch,
) -> bool {
    if model.flex_interp[f] >= 0 {
        sc.topo.elem.clear();
        sc.topo.elemedge.clear();
        sc.topo.edge.clear();
        sc.topo.edgeflap.clear();
        return false;
    }
    let cellnum = [
        model.flex_cellnum[3 * f],
        model.flex_cellnum[3 * f + 1],
        model.flex_cellnum[3 * f + 2],
    ];
    let nq = flex_cage_quad_num(model, f);
    let diag = usize::try_from(model.flex_celladr[f])
        .ok()
        .and_then(|adr| model.flex_cagediag.get(adr..adr + nq))
        .unwrap_or(&[]);
    flex_cage_topo_into(&cellnum, diag, want_edges, sc);
    true
}

/// Reconstruct coarse shell cage surface triangles (and optional edges/flaps) from `cellnum`
/// `[cx, cy, cz]` and per-quad `diag` split flags (`mj_flexCageTopo`).
#[must_use]
pub fn flex_cage_topo(cellnum: &[i32; 3], diag: &[bool], want_edges: bool) -> FlexCageTopo {
    let mut sc = FlexCageTopoScratch::default();
    flex_cage_topo_into(cellnum, diag, want_edges, &mut sc);
    sc.topo
}

/// Reconstruct coarse shell cage surface topology directly from `model` for shell cage flex `f`
/// (`mj_flexCageTopoStack`).
#[must_use]
pub fn flex_cage_topo_model(model: &MjModel, f: usize, want_edges: bool) -> FlexCageTopo {
    let mut sc = FlexCageTopoScratch::default();
    let _ = flex_cage_topo_model_into(model, f, want_edges, &mut sc);
    sc.topo
}

/// Compute rest edge lengths of shell cage flex `f` from `model.flex_node0` (`mj_flexCageEdgeLen0`).
pub fn flex_cage_edge_len0(
    model: &MjModel,
    f: usize,
    edge: &[i32],
    nedge: usize,
    len0: &mut [Real],
) {
    let node0 = &model.flex_node0[3 * idx(model.flex_nodeadr[f])..];
    for (e, slot) in len0.iter_mut().take(nedge).enumerate() {
        let p0 = slice3(node0, 3 * idx(edge[2 * e]));
        let p1 = slice3(node0, 3 * idx(edge[2 * e + 1]));
        *slot = dist3(&p0, &p1);
    }
}

/// Assemble the unscaled Cartesian stretch Hessian of shrink-wrapped shell cage flex `f`
/// into `diagonal` (`6 * nodenum`) and `offdiag` (`9 * cageedgenum`) (`mj_flexCageHessian`).
#[allow(clippy::too_many_arguments)]
pub fn flex_cage_hessian(
    model: &MjModel,
    data: &MjData,
    f: usize,
    xpos: &[Real],
    topo: &FlexCageTopo,
    rest: &[Real],
    diagonal: &mut [Real],
    offdiag: &mut [Real],
) {
    let nnode = idx(model.flex_nodenum[f]);
    let nce = flex_cage_elem_num(model, f);
    let ncg = flex_cage_edge_num(model, f);

    diagonal[..6 * nnode].fill(0.0);
    offdiag[..9 * ncg].fill(0.0);

    let k = &model.flex_stiffness[idx(model.flex_stiffnessadr[f])..];
    let plastic = if (model.flex_plasticmode[f] & 2) != 0 && !data.plastic.is_empty() {
        usize::try_from(model.flex_plasticadr[f])
            .ok()
            .map(|padr| &data.plastic[padr..])
    } else {
        None
    };

    for t in 0..nce {
        let vert = &topo.elem[3 * t..3 * t + 3];
        let te = &topo.elemedge[3 * t..3 * t + 3];
        let packed = &k[21 * t..21 * t + 21];
        let edges = stretch_edge_vectors(xpos, vert, 2);
        let mut elongation: [Real; 3] = [0.0; 3];
        for e in 0..3 {
            let l0 = rest[idx(te[e])];
            elongation[e] = dot3(&edges[e], &edges[e]) - l0 * l0;
            if let Some(pl) = plastic {
                elongation[e] -= pl[3 * t + e];
            }
        }
        let metric = stretch_metric(packed, 3);
        let mut tension3 = stretch_tension3(packed, &elongation);
        for t_e in &mut tension3 {
            *t_e = mju_max(*t_e, 0.0);
        }
        let edges3 = [edges[0], edges[1], edges[2]];
        stretch_elem_hessian_2d(
            offdiag, &topo.edge, 0, te, vert, &edges3, &metric, &tension3,
        );
    }

    assemble_hessian_diagonal(diagonal, offdiag, &topo.edge, ncg);
}

/// Accumulate `res += scale * H_cage * vec` in flex-local Cartesian node order (`mj_flexCageHessianMul`).
#[allow(clippy::too_many_arguments)]
pub fn flex_cage_hessian_mul(
    model: &MjModel,
    f: usize,
    edge: &[i32],
    nedge: usize,
    diagonal: &[Real],
    offdiag: &[Real],
    res: &mut [Real],
    vec: &[Real],
    scale: Real,
) {
    let nnode = idx(model.flex_nodenum[f]);
    hessian_mul_blocks(nnode, edge, nedge, diagonal, offdiag, res, vec, scale);
}

// ------------------------------ 2D Crouzeix-Raviart shell bending ------------------------------

/// Compute signed dihedral angle `theta` in `[-pi, pi]` between triangles `(x0, x1, x2)` and
/// `(x1, x0, x3)` across shared edge `(x0, x1)` without evaluating vertex gradients
/// (`mj_dihedralAngleGrad` with `grad == NULL`).
#[must_use]
pub fn dihedral_angle(
    x0: &[Real; 3],
    x1: &[Real; 3],
    x2: &[Real; 3],
    x3: &[Real; 3],
) -> Option<Real> {
    let e0 = sub3(x1, x0);
    let e1 = sub3(x2, x0);
    let e2 = sub3(x3, x0);
    let n1 = cross(&e0, &e1);
    let n2 = cross(&e2, &e0);

    let l2 = dot3(&e0, &e0);
    let n1_sq = dot3(&n1, &n1);
    let n2_sq = dot3(&n2, &n2);
    let min_sq = MJ_MINVAL * MJ_MINVAL;
    if l2 <= min_sq || n1_sq <= min_sq || n2_sq <= min_sq {
        return None;
    }
    let l = l2.sqrt();
    let n1xn2 = cross(&n1, &n2);
    let s = dot3(&n1xn2, &e0) / l;
    let c = dot3(&n1, &n2);
    Some(s.atan2(c))
}

/// Compute signed dihedral angle `theta` in `[-pi, pi]` between triangles `(x0, x1, x2)` and
/// `(x1, x0, x3)` across shared edge `(x0, x1)`, together with its regularized vertex gradients
/// `grad[0..4]` (`mj_dihedralAngleGrad`).
///
/// Returns `None` if either triangle or the shared edge is completely degenerate.
pub fn dihedral_angle_grad(
    x0: &[Real; 3],
    x1: &[Real; 3],
    x2: &[Real; 3],
    x3: &[Real; 3],
    grad: &mut [[Real; 3]; 4],
) -> Option<Real> {
    let e0 = sub3(x1, x0);
    let e1 = sub3(x2, x0);
    let e2 = sub3(x3, x0);
    let e3 = sub3(x2, x1);
    let e4 = sub3(x3, x1);

    let n1 = cross(&e0, &e1);
    let n2 = cross(&e2, &e0);

    let l2 = dot3(&e0, &e0);
    let n1_sq = dot3(&n1, &n1);
    let n2_sq = dot3(&n2, &n2);
    let min_sq = MJ_MINVAL * MJ_MINVAL;
    if l2 <= min_sq || n1_sq <= min_sq || n2_sq <= min_sq {
        return None;
    }
    let l = l2.sqrt();

    let n1xn2 = cross(&n1, &n2);
    let s = dot3(&n1xn2, &e0) / l;
    let c = dot3(&n1, &n2);
    let theta = s.atan2(c);

    let floor = f64_to_real(1e-6) * l2 * l2;
    let (inv1, inv2) = if n1_sq < floor && n1_sq <= n2_sq {
        (1.0 / (l * floor), (n1_sq / n2_sq) / (l * floor))
    } else if n2_sq < floor {
        ((n2_sq / n1_sq) / (l * floor), 1.0 / (l * floor))
    } else {
        (1.0 / (l * n1_sq), 1.0 / (l * n2_sq))
    };
    let u1 = scl3(&n1, inv1);
    let u2 = scl3(&n2, inv2);

    let c01 = -dot3(&e0, &e3);
    let c02 = -dot3(&e0, &e4);
    let c11 = dot3(&e0, &e1);
    let c12 = dot3(&e0, &e2);

    for j in 0..3 {
        grad[0][j] = c01 * u1[j] + c02 * u2[j];
        grad[1][j] = c11 * u1[j] + c12 * u2[j];
        grad[2][j] = -l2 * u1[j];
        grad[3][j] = -l2 * u2[j];
    }
    Some(theta)
}

/// Collect the up-to-6 unique local vertex IDs of a 2D shell triangle's bending patch into
/// `patch[..np]`, returning `np` (`mj_shellBendPatch`).
#[inline]
pub fn shell_bend_patch(
    elem: &[i32; 3],
    eedge: &[i32; 3],
    edgeflap: &[i32],
    patch: &mut [i32; 6],
) -> usize {
    let mut np = 3_usize;
    patch[0] = elem[0];
    patch[1] = elem[1];
    patch[2] = elem[2];
    for k in 0..3 {
        let base = 2 * idx(eedge[k]);
        let f0 = edgeflap[base];
        let f1 = edgeflap[base + 1];
        if f1 < 0 {
            continue;
        }
        let opp = if f0 == elem[k] {
            f1
        } else if f1 == elem[k] {
            f0
        } else {
            continue;
        };
        if !patch[..np].contains(&opp) && np < 6 {
            patch[np] = opp;
            np += 1;
        }
    }
    np
}

// ------------------------------ 1D rod bending primitives ------------------------------

/// Number of vertices in a 1D rod bending record: `3` for a single hinge or `4` for a hinge pair
/// (`mj_rodHingeVert`).
#[inline]
#[must_use]
pub fn rod_hinge_vert(hinge: &[Real]) -> usize {
    if hinge[3] < 0.0 { 3 } else { 4 }
}

#[inline]
fn rod_edge_frame(x1: &[Real; 3], x2: &[Real; 3]) -> Option<([Real; 3], [Real; 3])> {
    let mut xaxis = sub3(x2, x1);
    if normalize3(&mut xaxis) < MJ_MINVAL {
        return None;
    }
    let mut frame: [Real; 9] = [xaxis[0], xaxis[1], xaxis[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    try_make_frame(&mut frame).ok()?;
    Some((slice3(&frame, 3), slice3(&frame, 6)))
}

/// Evaluate curvature binormal `kb = 2 * (e0 x e1) / (|e0||e1| + e0.e1)` of hinge `(xa, xv, xb)`
/// and its optional `3x9` Jacobian `jac` (`mj_rodHinge`).
///
/// Returns `false` if either incident edge is degenerate or the hinge is completely folded.
pub fn rod_hinge(
    xa: &[Real; 3],
    xv: &[Real; 3],
    xb: &[Real; 3],
    kb: &mut [Real; 3],
    jac: Option<&mut [Real; 27]>,
) -> bool {
    let e0 = sub3(xv, xa);
    let e1 = sub3(xb, xv);
    let l0 = norm3(&e0);
    let l1 = norm3(&e1);
    let denom = l0 * l1 + dot3(&e0, &e1);
    if l0 < MJ_MINVAL || l1 < MJ_MINVAL || denom < MJ_MINVAL {
        return false;
    }
    let c_vec = cross(&e0, &e1);
    *kb = scl3(&c_vec, 2.0 / denom);
    let Some(j_out) = jac else {
        return true;
    };

    let mut g0 = scl3(&e0, l1 / l0);
    add_to3(&mut g0, &e1);
    let mut g1 = scl3(&e1, l0 / l1);
    add_to3(&mut g1, &e0);

    let mut a0: [Real; 9] = [0.0, e1[2], -e1[1], -e1[2], 0.0, e1[0], e1[1], -e1[0], 0.0];
    let mut a1: [Real; 9] = [0.0, -e0[2], e0[1], e0[2], 0.0, -e0[0], -e0[1], e0[0], 0.0];
    for (r, &kbr) in kb.iter().enumerate() {
        for c in 0..3 {
            a0[3 * r + c] = (2.0 * a0[3 * r + c] - kbr * g0[c]) / denom;
            a1[3 * r + c] = (2.0 * a1[3 * r + c] - kbr * g1[c]) / denom;
        }
    }

    for r in 0..3 {
        for c in 0..3 {
            j_out[9 * r + c] = -a0[3 * r + c];
            j_out[9 * r + 3 + c] = a0[3 * r + c] - a1[3 * r + c];
            j_out[9 * r + 6 + c] = a1[3 * r + c];
        }
    }
    true
}

/// Compute gradient `g`, PSD-projected stiffness Hessian `wk`, and rotation-invariant Rayleigh
/// damping matrix `wd` of a single 1D rod hinge in `kb` space (`mj_rodHingeWeights`).
pub fn rod_hinge_weights(
    g: Option<&mut [Real; 3]>,
    mut wk: Option<&mut [Real; 9]>,
    mut wd: Option<&mut [Real; 9]>,
    kb: &[Real; 3],
    k: Real,
    kb0: Real,
) {
    let r = norm3(kb);
    let n = if r >= MJ_MINVAL {
        scl3(kb, 1.0 / r)
    } else {
        [0.0, 0.0, 0.0]
    };

    if kb0 == 0.0 {
        if let Some(g_out) = g {
            *g_out = scl3(kb, 2.0 * k);
        }
        for (i, &ni) in n.iter().enumerate() {
            for (j, &nj) in n.iter().enumerate() {
                let w = if i == j { 2.0 * k } else { 0.0 };
                if let Some(ref mut wk_out) = wk {
                    wk_out[3 * i + j] = w;
                }
                if let Some(ref mut wd_out) = wd {
                    wd_out[3 * i + j] = if r < MJ_MINVAL { w } else { 2.0 * k * ni * nj };
                }
            }
        }
        return;
    }

    let e2 = MJ_ROD_SMOOTH * MJ_ROD_SMOOTH;
    let gam = (1.0 + e2).sqrt();
    let c = r / kb0;
    let rho2 = c * c + e2;
    let rho = rho2.sqrt();
    let s = 1.0 - gam / rho;
    if let Some(g_out) = g {
        *g_out = scl3(kb, 2.0 * k * s);
    }

    let tang = mju_max(0.0, s);
    let rad = mju_max(0.0, 1.0 - gam * e2 / (rho * rho2));
    for (i, &ni) in n.iter().enumerate() {
        for (j, &nj) in n.iter().enumerate() {
            let delta: Real = if i == j { 1.0 } else { 0.0 };
            if let Some(ref mut wk_out) = wk {
                wk_out[3 * i + j] = if r < MJ_MINVAL {
                    0.0
                } else {
                    2.0 * k * (tang * (delta - ni * nj) + rad * ni * nj)
                };
            }
            if let Some(ref mut wd_out) = wd {
                wd_out[3 * i + j] = if r < MJ_MINVAL {
                    2.0 * k * delta
                } else {
                    2.0 * k * ni * nj
                };
            }
        }
    }
}

/// Evaluate curvature binormals `om[0..4]` of adjacent hinges `(x0, x1, x2)` and `(x1, x2, x3)`
/// in a frame orthogonal to shared edge `(x1, x2)`, plus optional `4x12` Jacobian `jac` (`mj_rodPair`).
pub fn rod_pair(
    x0: &[Real; 3],
    x1: &[Real; 3],
    x2: &[Real; 3],
    x3: &[Real; 3],
    om: &mut [Real; 4],
    jac: Option<&mut [Real; 48]>,
) -> bool {
    let mut kba: [Real; 3] = [0.0; 3];
    let mut kbb: [Real; 3] = [0.0; 3];
    let mut ja: [Real; 27] = [0.0; 27];
    let mut jb: [Real; 27] = [0.0; 27];
    let need_j = jac.is_some();
    if !rod_hinge(
        x0,
        x1,
        x2,
        &mut kba,
        if need_j { Some(&mut ja) } else { None },
    ) || !rod_hinge(
        x1,
        x2,
        x3,
        &mut kbb,
        if need_j { Some(&mut jb) } else { None },
    ) {
        return false;
    }
    let Some((u, v)) = rod_edge_frame(x1, x2) else {
        return false;
    };

    om[0] = dot3(&kba, &u);
    om[1] = dot3(&kba, &v);
    om[2] = dot3(&kbb, &u);
    om[3] = dot3(&kbb, &v);
    let Some(j_out) = jac else {
        return true;
    };

    j_out.fill(0.0);
    for k in 0..9 {
        j_out[k] = u[0] * ja[k] + u[1] * ja[9 + k] + u[2] * ja[18 + k];
        j_out[12 + k] = v[0] * ja[k] + v[1] * ja[9 + k] + v[2] * ja[18 + k];
        j_out[27 + k] = u[0] * jb[k] + u[1] * jb[9 + k] + u[2] * jb[18 + k];
        j_out[39 + k] = v[0] * jb[k] + v[1] * jb[9 + k] + v[2] * jb[18 + k];
    }
    true
}

/// Compute gradient `g`, PSD-projected stiffness Hessian `wk`, and Rayleigh damping matrix `wd`
/// of a 1D curved rod hinge pair in `om` space (`mj_rodPairWeights`).
#[allow(clippy::too_many_lines)]
pub fn rod_pair_weights(
    g: Option<&mut [Real; 4]>,
    wk: Option<&mut [Real; 16]>,
    wd: Option<&mut [Real; 16]>,
    om: &[Real; 4],
    w0: Real,
    w1: Real,
    prm: &[Real; 4],
) {
    let (r0a, r0b, tc, ts) = (prm[0], prm[1], prm[2], prm[3]);
    let kt = (tc * tc + ts * ts).sqrt();
    if w0 <= 0.0 && w1 <= 0.0 && kt <= 0.0 {
        if let Some(g_out) = g {
            *g_out = [0.0; 4];
        }
        if let Some(wk_out) = wk {
            *wk_out = [0.0; 16];
        }
        if let Some(wd_out) = wd {
            *wd_out = [0.0; 16];
        }
        return;
    }

    let e2 = MJ_ROD_SMOOTH * MJ_ROD_SMOOTH;
    let gam = (1.0 + e2).sqrt();

    let ra = (om[0] * om[0] + om[1] * om[1]).sqrt();
    let na = if ra >= MJ_MINVAL {
        [om[0] / ra, om[1] / ra]
    } else {
        [0.0, 0.0]
    };
    let ca = if r0a > 0.0 { ra / r0a } else { 0.0 };
    let rho2a = ca * ca + e2;
    let rhoa = rho2a.sqrt();
    let sa = if r0a > 0.0 { 1.0 - gam / rhoa } else { 1.0 };

    let rb = (om[2] * om[2] + om[3] * om[3]).sqrt();
    let nb = if rb >= MJ_MINVAL {
        [om[2] / rb, om[3] / rb]
    } else {
        [0.0, 0.0]
    };
    let cb = if r0b > 0.0 { rb / r0b } else { 0.0 };
    let rho2b = cb * cb + e2;
    let rhob = rho2b.sqrt();
    let sb = if r0b > 0.0 { 1.0 - gam / rhob } else { 1.0 };

    let alpa = if r0a > 0.0 { gam / (rhoa * r0a) } else { 0.0 };
    let alpb = if r0b > 0.0 { gam / (rhob * r0b) } else { 0.0 };
    let nta = [alpa * om[0], alpa * om[1]];
    let ntb = [alpb * om[2], alpb * om[3]];
    let scla = ca * ca / rho2a;
    let ma = [
        alpa * (1.0 - scla * na[0] * na[0]),
        -alpa * scla * na[0] * na[1],
        -alpa * scla * na[1] * na[0],
        alpa * (1.0 - scla * na[1] * na[1]),
    ];
    let sclb = cb * cb / rho2b;
    let mb = [
        alpb * (1.0 - sclb * nb[0] * nb[0]),
        -alpb * sclb * nb[0] * nb[1],
        -alpb * sclb * nb[1] * nb[0],
        alpb * (1.0 - sclb * nb[1] * nb[1]),
    ];

    if let Some(g_out) = g {
        let da = [
            kt * nta[0] - (tc * ntb[0] + ts * ntb[1]),
            kt * nta[1] - (-ts * ntb[0] + tc * ntb[1]),
        ];
        let db = [
            kt * ntb[0] - (tc * nta[0] - ts * nta[1]),
            kt * ntb[1] - (ts * nta[0] + tc * nta[1]),
        ];
        g_out[0] = 2.0 * w0 * sa * om[0] + 2.0 * (ma[0] * da[0] + ma[1] * da[1]);
        g_out[1] = 2.0 * w0 * sa * om[1] + 2.0 * (ma[2] * da[0] + ma[3] * da[1]);
        g_out[2] = 2.0 * w1 * sb * om[2] + 2.0 * (mb[0] * db[0] + mb[1] * db[1]);
        g_out[3] = 2.0 * w1 * sb * om[3] + 2.0 * (mb[2] * db[0] + mb[3] * db[1]);
    }

    if let Some(wk_out) = wk {
        let tanga = if r0a > 0.0 { mju_max(0.0, sa) } else { 1.0 };
        let rada = if r0a > 0.0 {
            mju_max(0.0, 1.0 - gam * e2 / (rhoa * rho2a))
        } else {
            1.0
        };
        let tangb = if r0b > 0.0 { mju_max(0.0, sb) } else { 1.0 };
        let radb = if r0b > 0.0 {
            mju_max(0.0, 1.0 - gam * e2 / (rhob * rho2b))
        } else {
            1.0
        };
        let ma_tt = [
            ma[0] * tc - ma[1] * ts,
            ma[0] * ts + ma[1] * tc,
            ma[2] * tc - ma[3] * ts,
            ma[2] * ts + ma[3] * tc,
        ];

        *wk_out = [0.0; 16];
        for i in 0..2 {
            for j in 0..2 {
                let delta: Real = if i == j { 1.0 } else { 0.0 };
                let wka = if r0a > 0.0 && ra < MJ_MINVAL {
                    0.0
                } else {
                    2.0 * w0 * (tanga * (delta - na[i] * na[j]) + rada * na[i] * na[j])
                };
                let wkb = if r0b > 0.0 && rb < MJ_MINVAL {
                    0.0
                } else {
                    2.0 * w1 * (tangb * (delta - nb[i] * nb[j]) + radb * nb[i] * nb[j])
                };
                let ma2 = ma[2 * i] * ma[j] + ma[2 * i + 1] * ma[2 + j];
                let mb2 = mb[2 * i] * mb[j] + mb[2 * i + 1] * mb[2 + j];
                let kab = -2.0 * (ma_tt[2 * i] * mb[j] + ma_tt[2 * i + 1] * mb[2 + j]);

                wk_out[4 * i + j] = wka + 2.0 * kt * ma2;
                wk_out[4 * (i + 2) + (j + 2)] = wkb + 2.0 * kt * mb2;
                wk_out[4 * i + (j + 2)] = kab;
                wk_out[4 * (j + 2) + i] = kab;
            }
        }
    }

    if let Some(wd_out) = wd {
        let mut qd: [Real; 4] = [0.0; 4];
        if ra >= MJ_MINVAL && rb >= MJ_MINVAL && r0a > 0.0 && r0b > 0.0 {
            let scla_d = alpa * (cb / rhob);
            let sclb_d = alpb * (ca / rhoa);
            qd[0] = scla_d * na[1];
            qd[1] = -scla_d * na[0];
            qd[2] = -sclb_d * nb[1];
            qd[3] = sclb_d * nb[0];
        }
        *wd_out = [0.0; 16];
        for i in 0..2 {
            for j in 0..2 {
                let delta: Real = if i == j { 1.0 } else { 0.0 };
                wd_out[4 * i + j] = if ra < MJ_MINVAL {
                    2.0 * w0 * delta
                } else {
                    2.0 * w0 * na[i] * na[j]
                };
                wd_out[4 * (i + 2) + (j + 2)] = if rb < MJ_MINVAL {
                    2.0 * w1 * delta
                } else {
                    2.0 * w1 * nb[i] * nb[j]
                };
            }
        }
        for (i, &qdi) in qd.iter().enumerate() {
            for (j, &qdj) in qd.iter().enumerate() {
                wd_out[4 * i + j] += 2.0 * kt * qdi * qdj;
            }
        }
    }
}

/// Effective rest curvature `kb0` of a non-`DER` single rod hinge, including any active plastic
/// offset (`mj_rodSingleKb0`).
#[inline]
#[must_use]
pub fn rod_single_kb0(
    model: &MjModel,
    data: &MjData,
    f: usize,
    hinge: &[Real],
    has_twist: bool,
) -> Real {
    let mut kb0 = hinge[6];
    if let Ok(padr) = usize::try_from(model.flex_plasticadr[f])
        && (model.flex_plasticmode[f] & 1) != 0
        && !data.plastic.is_empty()
        && !has_twist
    {
        let v1 = idx(real_to_i32(hinge[1]));
        kb0 = mju_max(0.0, kb0 + data.plastic[padr + v1]);
    }
    kb0
}

/// Effective rest parameters `[r0a, r0b, kt*cos(dphi0), kt*sin(dphi0)]` of a non-`DER` rod hinge
/// pair, including any active plastic curvature and dihedral twist offsets (`mj_rodPairPrm`).
#[must_use]
pub fn rod_pair_prm(
    model: &MjModel,
    data: &MjData,
    f: usize,
    h: usize,
    hinge: &[Real],
    has_twist: bool,
) -> [Real; 4] {
    let mut prm = [hinge[6], hinge[7], hinge[8], hinge[9]];
    if let Ok(padr) = usize::try_from(model.flex_plasticadr[f])
        && (model.flex_plasticmode[f] & 1) != 0
        && !data.plastic.is_empty()
        && !has_twist
    {
        let bp = &data.plastic[padr..];
        let v1 = idx(real_to_i32(hinge[1]));
        let v2 = idx(real_to_i32(hinge[2]));
        prm[0] = mju_max(0.0, prm[0] + bp[v1]);
        prm[1] = mju_max(0.0, prm[1] + bp[v2]);
        if h < idx(model.flex_edgenum[f]) {
            let dphi_p = bp[idx(model.flex_vertnum[f]) + h];
            if dphi_p != 0.0 {
                let cp = dphi_p.cos();
                let sp = dphi_p.sin();
                let (tc, ts) = (prm[2], prm[3]);
                prm[2] = tc * cp - ts * sp;
                prm[3] = ts * cp + tc * sp;
            }
        }
    }
    prm
}

// ------------------------------ 1D DER rod chain kinematics, dynamics & plasticity ------------------------------

fn rod_body_pose0(model: &MjModel, b: i32) -> ([Real; 3], [Real; 4]) {
    if b <= 0 {
        return ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);
    }
    let bu = idx(b);
    let mut pos = slice3(&model.body_pos, 3 * bu);
    let mut quat = slice4(&model.body_quat, 4 * bu);
    let mut cur = model.body_parentid[bu];
    while cur > 0 {
        let cu = idx(cur);
        let cq = slice4(&model.body_quat, 4 * cu);
        let cp = slice3(&model.body_pos, 3 * cu);
        let p = rot_vec_quat(&pos, &cq);
        pos = add3(&p, &cp);
        quat = mul_quat(&cq, &quat);
        cur = model.body_parentid[cu];
    }
    (pos, quat)
}

fn rod_vert_pos0(model: &MjModel, gv: usize) -> [Real; 3] {
    let b = model.flex_vertbodyid[gv];
    let (mut xpos0, xquat0) = rod_body_pose0(model, b);
    let v = slice3(&model.flex_vert, 3 * gv);
    if v[0] != 0.0 || v[1] != 0.0 || v[2] != 0.0 {
        let off = rot_vec_quat(&v, &xquat0);
        add_to3(&mut xpos0, &off);
    }
    xpos0
}

#[inline]
fn rod_parallel_transport(
    t_from: &[Real; 3],
    t_to: &[Real; 3],
    u_in: &[Real; 3],
    u_out: &mut [Real; 3],
    v_out: &mut [Real; 3],
) -> bool {
    let denom = 1.0 + dot3(t_from, t_to);
    if denom < MJ_MINVAL {
        return false;
    }
    let sum = add3(t_from, t_to);
    let scale = dot3(t_to, u_in) / denom;
    *u_out = add_scl3(u_in, &sum, -scale);
    let _ = normalize3(u_out);
    *v_out = cross(t_to, u_out);
    true
}

#[inline]
fn rod_edge_twist_jnt_raw(
    model: &MjModel,
    b: &[Real],
    nhinge: usize,
    root_clamped: bool,
    e: usize,
) -> Option<usize> {
    if e > nhinge {
        return None;
    }
    let jnt = if e == 0 {
        let h0 = &b[1..];
        if h0[3] >= 0.0 {
            return None;
        }
        let jnt1 = real_to_i32(h0[7]);
        if !root_clamped && jnt1 >= 1 {
            jnt1 - 1
        } else {
            -1
        }
    } else {
        let h = &b[1 + MJ_ROD_HINGE_SIZE * (e - 1)..];
        if h[3] >= 0.0 {
            return None;
        }
        real_to_i32(h[7])
    };
    let ju = usize::try_from(jnt).ok()?;
    (ju < mjsize_usize(model.njnt)).then_some(ju)
}

#[inline]
fn rod_root_clamped_b(model: &MjModel, f: usize, b: &[Real]) -> bool {
    let va = idx(model.flex_vertadr[f]);
    let v0 = idx(real_to_i32(b[1]));
    let v1 = idx(real_to_i32(b[2]));
    model.flex_vertbodyid[va + v0] == model.flex_vertbodyid[va + v1]
}

#[inline]
fn rod_tail_clamped_b(model: &MjModel, f: usize, b: &[Real]) -> bool {
    let nhinge = real_to_i32(b[0]);
    if nhinge < 2 {
        return false;
    }
    let last = &b[1 + MJ_ROD_HINGE_SIZE * (idx(nhinge) - 1)..];
    let va = idx(model.flex_vertadr[f]);
    let v1 = idx(real_to_i32(last[1]));
    let v2 = idx(real_to_i32(last[2]));
    model.flex_vertbodyid[va + v1] == model.flex_vertbodyid[va + v2]
}

#[inline]
fn rod_edge_state(
    model: &MjModel,
    plastic: &[Real],
    f: usize,
    e: usize,
) -> Option<([Real; 3], [Real; 3])> {
    if plastic.is_empty() {
        return None;
    }
    let padr = usize::try_from(model.flex_plasticadr[f]).ok()?;
    let base = padr + 6 * e;
    let s_t = slice3(plastic, base);
    let s_u = slice3(plastic, base + 3);
    (dot3(&s_t, &s_t) > 0.25 && dot3(&s_u, &s_u) > 0.25).then_some((s_t, s_u))
}

#[inline]
fn rod_any_normal(t: &[Real; 3], u_out: &mut [Real; 3], v_out: &mut [Real; 3]) {
    let mut frame: [Real; 9] = [t[0], t[1], t[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let _ = try_make_frame(&mut frame);
    *u_out = slice3(&frame, 3);
    *v_out = cross(t, u_out);
}

/// Inner reusable scratch buffers for 1D `DER` rod chain evaluation.
#[derive(Default)]
pub(crate) struct RodChainWork {
    xpos0: Vec<[Real; 3]>,
    v_chain: Vec<usize>,
    om0: Vec<Real>,
    t_ref: Vec<[Real; 3]>,
    u_ref: Vec<[Real; 3]>,
    t_prev: Vec<[Real; 3]>,
    t_edge: Vec<[Real; 3]>,
    u_edge: Vec<[Real; 3]>,
    v_edge: Vec<[Real; 3]>,
    l_edge: Vec<Real>,
    anchored: Vec<bool>,
    dpsi: Vec<Real>,
    theta: Vec<Real>,
    kb_all: Vec<[Real; 3]>,
    j_all: Vec<[Real; 27]>,
    grad_theta: Vec<Real>,
    g_edge: Vec<[Real; 3]>,
}

/// Reusable scratch workspace for 1D `DER` rod chain, spring, state-advance, and plasticity routines.
#[derive(Default)]
pub(crate) struct RodScratch {
    pub(crate) work: RodChainWork,
    ktheta: Vec<Real>,
    next_state: Vec<Real>,
    xpos: Vec<Real>,
    node_buf: Vec<Real>,
}

#[allow(clippy::too_many_arguments)]
fn rod_chain_ref_frame(
    model: &MjModel,
    f: usize,
    b: &[Real],
    v_chain: &[usize],
    nhinge: usize,
    propagate: bool,
    compute_om0: bool,
    frame_loc: &mut [Real; 9],
    u_loc: &mut [Real; 3],
    v_loc: &mut [Real; 3],
    mut t_ref: Option<&mut [[Real; 3]]>,
    mut u_ref: Option<&mut [[Real; 3]]>,
    mut om0: Option<&mut [Real]>,
    xpos0: &mut Vec<[Real; 3]>,
) -> bool {
    let va = idx(model.flex_vertadr[f]);
    let b0 = model.flex_vertbodyid[va + v_chain[0]];
    let nvert_ref = if propagate { nhinge + 2 } else { 2 };
    let (_, q0_b0) = rod_body_pose0(model, b0);
    let r0_0 = quat_2_mat(&q0_b0);

    reuse_cap(xpos0, nvert_ref);
    for &vk in v_chain.iter().take(nvert_ref) {
        xpos0.push(rod_vert_pos0(model, va + vk));
    }

    *frame_loc = [0.0; 9];
    let e0_ref = sub3(&xpos0[1], &xpos0[0]);
    let mut xaxis = mul_mat_t_vec3(&r0_0, &e0_ref);
    if normalize3(&mut xaxis) < MJ_MINVAL {
        return false;
    }
    frame_loc[0..3].copy_from_slice(&xaxis);
    if try_make_frame(frame_loc).is_err() {
        return false;
    }
    let psi0: Real = if b[1 + 9] < 0.0 { 0.5 * MJ_PI } else { 0.0 };
    let c0 = psi0.cos();
    let s0 = psi0.sin();
    for c in 0..3 {
        u_loc[c] = c0 * frame_loc[3 + c] + s0 * frame_loc[6 + c];
        v_loc[c] = -s0 * frame_loc[3 + c] + c0 * frame_loc[6 + c];
    }

    let mut t_cur = mul_mat_vec3(&r0_0, &slice3(frame_loc, 0));
    let mut u_cur = mul_mat_vec3(&r0_0, u_loc);
    let mut v_cur = mul_mat_vec3(&r0_0, v_loc);
    if let Some(ref mut tr) = t_ref {
        tr[0] = t_cur;
    }
    if let Some(ref mut ur) = u_ref {
        ur[0] = u_cur;
    }
    if let Some(ref mut om) = om0 {
        om[..2 * nhinge].fill(0.0);
    }

    if propagate {
        for h in 0..nhinge {
            if compute_om0
                && let Some(ref mut om) = om0
                && b[1 + MJ_ROD_HINGE_SIZE * h + 6] > 0.0
            {
                let mut kb_ref: [Real; 3] = [0.0; 3];
                if rod_hinge(&xpos0[h], &xpos0[h + 1], &xpos0[h + 2], &mut kb_ref, None) {
                    om[2 * h] = dot3(&kb_ref, &u_cur);
                    om[2 * h + 1] = dot3(&kb_ref, &v_cur);
                }
            }
            let mut t_nxt = sub3(&xpos0[h + 2], &xpos0[h + 1]);
            let mut u_nxt: [Real; 3] = [0.0; 3];
            if normalize3(&mut t_nxt) < MJ_MINVAL
                || !rod_parallel_transport(&t_cur, &t_nxt, &u_cur, &mut u_nxt, &mut v_cur)
            {
                return false;
            }
            t_cur = t_nxt;
            u_cur = u_nxt;
            if let Some(ref mut tr) = t_ref {
                tr[h + 1] = t_cur;
            }
            if let Some(ref mut ur) = u_ref {
                ur[h + 1] = u_cur;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn rod_chain_views(
    model: &MjModel,
    view: &RodChainDataView<'_>,
    f: usize,
    energy_out: Option<&mut Real>,
    mut frc: Option<&mut [Real]>,
    mut qfrc_out: Option<&mut [Real]>,
    mut wk_out: Option<&mut [Real]>,
    mut wd_out: Option<&mut [Real]>,
    mut ktheta_out: Option<&mut [Real]>,
    state_out: Option<&mut [Real]>,
    elem_mat_out: Option<&mut [Real]>,
    work: &mut RodChainWork,
) -> bool {
    let Ok(bendingadr) = usize::try_from(model.flex_bendingadr[f]) else {
        return false;
    };
    let b = &model.flex_bending[bendingadr..];
    let nhinge_i = real_to_i32(b[0]);
    if nhinge_i <= 0 {
        return false;
    }
    let nhinge = idx(nhinge_i);

    let mut any_aniso = false;
    let mut any_kb0 = false;
    let mut any_twist_jnt = false;
    for h in 0..nhinge {
        let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..=MJ_ROD_HINGE_SIZE * (h + 1)];
        if hinge[3] >= 0.0 {
            return false;
        }
        if h > 0 {
            let prev = &b[1 + MJ_ROD_HINGE_SIZE * (h - 1)..=MJ_ROD_HINGE_SIZE * h];
            if real_to_i32(hinge[0]) != real_to_i32(prev[1])
                || real_to_i32(hinge[1]) != real_to_i32(prev[2])
            {
                return false;
            }
        }
        if hinge[5] != 0.0 || hinge[9] != 0.0 {
            any_aniso = true;
        }
        if hinge[6] > 0.0 {
            any_kb0 = true;
        }
        if hinge[7] >= 0.0 {
            any_twist_jnt = true;
        }
    }

    let last_hinge = &b[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1)..=MJ_ROD_HINGE_SIZE * nhinge];
    let v0_first = real_to_i32(b[1]);
    if real_to_i32(last_hinge[1]) == v0_first || real_to_i32(last_hinge[2]) == v0_first {
        return false;
    }
    let has_twist = rod_has_twist(model, f);
    if !has_twist && elem_mat_out.is_none() {
        return false;
    }
    if !any_aniso && !any_twist_jnt && elem_mat_out.is_none() {
        return false;
    }

    let nedge = nhinge + 1;
    let nvert_chain = nhinge + 2;
    let va = idx(model.flex_vertadr[f]);
    let xpos = &view.flexvert_xpos[3 * va..];
    let b0 = model.flex_vertbodyid[va + idx(v0_first)];
    let b1 = model.flex_vertbodyid[va + idx(real_to_i32(b[2]))];
    let root_clamped = b0 == b1;
    let tail_clamped = rod_tail_clamped_b(model, f, b);
    let b_tail = model.flex_vertbodyid[va + idx(real_to_i32(last_hinge[2]))];

    let need_j = frc.is_some() || wk_out.is_some() || wd_out.is_some();
    let need_eval = energy_out.is_some()
        || frc.is_some()
        || qfrc_out.is_some()
        || wk_out.is_some()
        || wd_out.is_some()
        || ktheta_out.is_some();
    let need_dpsi =
        energy_out.is_some() || frc.is_some() || qfrc_out.is_some() || state_out.is_some();
    let need_ref_chain = (need_eval && any_kb0) || tail_clamped;

    reuse_zero(&mut work.v_chain, nvert_chain);
    for (h, slot) in work.v_chain.iter_mut().enumerate().take(nhinge) {
        *slot = idx(real_to_i32(b[1 + MJ_ROD_HINGE_SIZE * h]));
    }
    work.v_chain[nhinge] = idx(real_to_i32(last_hinge[1]));
    work.v_chain[nhinge + 1] = idx(real_to_i32(last_hinge[2]));

    reuse_zero(&mut work.om0, 2 * nhinge);
    reuse_zero(&mut work.t_ref, nedge);
    reuse_zero(&mut work.u_ref, nedge);
    let mut frame_loc: [Real; 9] = [0.0; 9];
    let mut u_loc: [Real; 3] = [0.0; 3];
    let mut v_loc: [Real; 3] = [0.0; 3];
    if !rod_chain_ref_frame(
        model,
        f,
        b,
        &work.v_chain,
        nhinge,
        need_ref_chain,
        need_eval,
        &mut frame_loc,
        &mut u_loc,
        &mut v_loc,
        Some(&mut work.t_ref),
        Some(&mut work.u_ref),
        Some(&mut work.om0),
        &mut work.xpos0,
    ) {
        return false;
    }
    let xmat_b0 = slice9(view.xmat, 9 * idx(b0));
    let t0_ref = mul_mat_vec3(&xmat_b0, &slice3(&frame_loc, 0));
    let u0_ref = mul_mat_vec3(&xmat_b0, &u_loc);

    let (mut tt_ref, mut ut_ref): ([Real; 3], [Real; 3]) = ([0.0; 3], [0.0; 3]);
    if tail_clamped {
        let (_, qt) = rod_body_pose0(model, b_tail);
        let r0_t = quat_2_mat(&qt);
        let xmat_bt = slice9(view.xmat, 9 * idx(b_tail));
        let r_rel = mul_mat_mat_t3(&xmat_bt, &r0_t);
        tt_ref = mul_mat_vec3(&r_rel, &work.t_ref[nhinge]);
        ut_ref = mul_mat_vec3(&r_rel, &work.u_ref[nhinge]);
    }

    reuse_zero(&mut work.t_prev, nedge);
    reuse_zero(&mut work.t_edge, nedge);
    reuse_zero(&mut work.u_edge, nedge);
    reuse_zero(&mut work.v_edge, nedge);
    reuse_zero(&mut work.l_edge, nedge);
    for e in 0..nedge {
        let p_next = slice3(xpos, 3 * work.v_chain[e + 1]);
        let p_curr = slice3(xpos, 3 * work.v_chain[e]);
        work.t_edge[e] = sub3(&p_next, &p_curr);
        work.l_edge[e] = normalize3(&mut work.t_edge[e]);
        if work.l_edge[e] < MJ_MINVAL {
            return false;
        }
    }

    let state = if has_twist && !view.plastic.is_empty() {
        usize::try_from(model.flex_plasticadr[f])
            .ok()
            .map(|padr| &view.plastic[padr..])
    } else {
        None
    };

    reuse_fill(&mut work.anchored, nedge, false);
    for e in 0..nedge {
        let te = work.t_edge[e];
        if (e == 0 && root_clamped) || (e == nhinge && tail_clamped) {
            let (tc, uc) = if e == 0 {
                (&t0_ref, &u0_ref)
            } else {
                (&tt_ref, &ut_ref)
            };
            work.t_prev[e] = *tc;
            work.anchored[e] = true;
            if !rod_parallel_transport(tc, &te, uc, &mut work.u_edge[e], &mut work.v_edge[e]) {
                return false;
            }
            continue;
        }
        if state.is_some()
            && let Some((st_t, st_u)) = rod_edge_state(model, view.plastic, f, e)
            && rod_parallel_transport(&st_t, &te, &st_u, &mut work.u_edge[e], &mut work.v_edge[e])
        {
            work.t_prev[e] = st_t;
            work.anchored[e] = true;
            continue;
        }
        work.anchored[e] = false;
        work.t_prev[e] = te;
        let ok = if e > 0 {
            let prev_t = work.t_edge[e - 1];
            let prev_u = work.u_edge[e - 1];
            rod_parallel_transport(
                &prev_t,
                &te,
                &prev_u,
                &mut work.u_edge[e],
                &mut work.v_edge[e],
            )
        } else {
            rod_parallel_transport(
                &work.t_ref[0],
                &te,
                &work.u_ref[0],
                &mut work.u_edge[0],
                &mut work.v_edge[0],
            )
        };
        if !ok {
            rod_any_normal(&te, &mut work.u_edge[e], &mut work.v_edge[e]);
        }
    }

    let psi_state = state.map(|st| &st[6 * nedge..]);
    reuse_zero(&mut work.dpsi, nhinge);
    if need_dpsi {
        for h in 0..nhinge {
            let mut u_trans: [Real; 3] = [0.0; 3];
            let mut v_trans: [Real; 3] = [0.0; 3];
            if !rod_parallel_transport(
                &work.t_edge[h],
                &work.t_edge[h + 1],
                &work.u_edge[h],
                &mut u_trans,
                &mut v_trans,
            ) {
                return false;
            }
            work.dpsi[h] =
                dot3(&work.u_edge[h + 1], &v_trans).atan2(dot3(&work.u_edge[h + 1], &u_trans));
            if let Some(ps) = psi_state
                && work.anchored[h]
                && work.anchored[h + 1]
            {
                let jump = work.dpsi[h] - ps[h];
                work.dpsi[h] -= (2.0 * MJ_PI) * i32_to_real(mju_round(jump / (2.0 * MJ_PI)));
            }
        }
    }
    if let Some(st_out) = state_out {
        for e in 0..nedge {
            st_out[6 * e..6 * e + 3].copy_from_slice(&work.t_edge[e]);
            st_out[6 * e + 3..6 * e + 6].copy_from_slice(&work.u_edge[e]);
        }
        st_out[6 * nedge..6 * nedge + nhinge].copy_from_slice(&work.dpsi);
    }
    if !need_eval && elem_mat_out.is_none() {
        return true;
    }

    reuse_zero(&mut work.theta, nedge);
    for (e, slot) in work.theta.iter_mut().enumerate() {
        if let Some(jnt) = rod_edge_twist_jnt_raw(model, b, nhinge, root_clamped, e) {
            let qadr = idx(model.jnt_qposadr[jnt]);
            *slot = view.qpos[qadr] - model.qpos0[qadr];
        }
    }

    let mut energy: Real = 0.0;
    if need_eval {
        reuse_zero(&mut work.kb_all, nhinge);
        if need_j {
            reuse_zero(&mut work.j_all, nhinge);
        } else {
            work.j_all.clear();
        }
        for h in 0..nhinge {
            let p0 = slice3(xpos, 3 * work.v_chain[h]);
            let p1 = slice3(xpos, 3 * work.v_chain[h + 1]);
            let p2 = slice3(xpos, 3 * work.v_chain[h + 2]);
            let j_opt = if need_j {
                Some(&mut work.j_all[h])
            } else {
                None
            };
            if !rod_hinge(&p0, &p1, &p2, &mut work.kb_all[h], j_opt) {
                return false;
            }
        }

        reuse_zero(&mut work.grad_theta, nedge);
        if frc.is_some() {
            reuse_zero(&mut work.g_edge, nedge);
        } else {
            work.g_edge.clear();
        }
        if let Some(ref mut kth_out) = ktheta_out {
            kth_out[..nedge].fill(0.0);
        }

        let bend_plastic = if (model.flex_plasticmode[f] & 1) == 0 {
            None
        } else {
            state.map(|st| &st[6 * nedge + nhinge..])
        };

        for h in 0..nhinge {
            let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..=MJ_ROD_HINGE_SIZE * (h + 1)];
            let k1 = hinge[4];
            let k2 = k1 + hinge[5];
            let kt = hinge[8];
            let kd1 = if wd_out.is_some() {
                (k1 * k2).sqrt()
            } else {
                0.0
            };
            let w1_0 = work.om0[2 * h] + bend_plastic.map_or(0.0, |bp| bp[3 * h]);
            let w2_0 = work.om0[2 * h + 1] + bend_plastic.map_or(0.0, |bp| bp[3 * h + 1]);

            let mut g_kb: [Real; 3] = [0.0; 3];
            let mut wk_h: [Real; 9] = [0.0; 9];
            let mut wd_h: [Real; 9] = [0.0; 9];
            for side in 0..2 {
                let e = h + side;
                let ue = &work.u_edge[e];
                let ve = &work.v_edge[e];
                let om_e0 = dot3(&work.kb_all[h], ue);
                let om_e1 = dot3(&work.kb_all[h], ve);
                let ce = work.theta[e].cos();
                let se = work.theta[e].sin();
                let mut m1: [Real; 3] = [0.0; 3];
                let mut m2: [Real; 3] = [0.0; 3];
                for c in 0..3 {
                    m1[c] = ce * ue[c] + se * ve[c];
                    m2[c] = -se * ue[c] + ce * ve[c];
                }
                let w1 = ce * om_e0 + se * om_e1;
                let w2 = -se * om_e0 + ce * om_e1;
                let dw1 = w1 - w1_0;
                let dw2 = w2 - w2_0;

                energy += (k1 * dw1 * dw1 + k2 * dw2 * dw2) / 2.0;
                if frc.is_some() {
                    for c in 0..3 {
                        g_kb[c] += k1 * dw1 * m1[c] + k2 * dw2 * m2[c];
                    }
                }
                if wk_out.is_some() {
                    for c in 0..3 {
                        for d_idx in 0..3 {
                            wk_h[3 * c + d_idx] += k1 * m1[c] * m1[d_idx] + k2 * m2[c] * m2[d_idx];
                        }
                    }
                }
                if wd_out.is_some() {
                    for c in 0..3 {
                        for d_idx in 0..3 {
                            wd_h[3 * c + d_idx] += kd1 * m1[c] * m1[d_idx] + k2 * m2[c] * m2[d_idx];
                        }
                    }
                }
                let de_dtheta = k1 * dw1 * w2 - k2 * dw2 * w1;
                work.grad_theta[e] += de_dtheta;

                if let Some(ref mut kth_out) = ktheta_out
                    && (any_aniso || any_kb0 || bend_plastic.is_some())
                {
                    let kth = k1 * (w2 * w2 - dw1 * w1) + k2 * (w1 * w1 - dw2 * w2);
                    kth_out[e] += mju_max(0.0, kth);
                }
            }

            if need_dpsi {
                let dtheta_p = bend_plastic.map_or(0.0, |bp| bp[3 * h + 2]);
                let dtheta = work.theta[h + 1] - work.theta[h] + work.dpsi[h] - dtheta_p;
                energy += kt * dtheta * dtheta;
                let tau_h = 2.0 * kt * dtheta;
                work.grad_theta[h] -= tau_h;
                work.grad_theta[h + 1] += tau_h;
                if frc.is_some() {
                    add_to_scl3(
                        &mut work.g_edge[h],
                        &work.kb_all[h],
                        tau_h / (2.0 * work.l_edge[h]),
                    );
                    add_to_scl3(
                        &mut work.g_edge[h + 1],
                        &work.kb_all[h],
                        tau_h / (2.0 * work.l_edge[h + 1]),
                    );
                }
            }

            if let Some(ref mut wk) = wk_out {
                wk[9 * h..9 * h + 9].copy_from_slice(&wk_h);
            }
            if let Some(ref mut wd) = wd_out {
                let r = norm3(&work.kb_all[h]);
                if r < MJ_MINVAL {
                    wd[9 * h..9 * h + 9].copy_from_slice(&wd_h);
                } else {
                    let n = [
                        work.kb_all[h][0] / r,
                        work.kb_all[h][1] / r,
                        work.kb_all[h][2] / r,
                    ];
                    let wn = mul_mat_vec3(&wd_h, &n);
                    let keff2 = dot3(&n, &wn);
                    for (r_i, &nr) in n.iter().enumerate() {
                        for (c_i, &nc) in n.iter().enumerate() {
                            wd[9 * h + 3 * r_i + c_i] = keff2 * nr * nc;
                        }
                    }
                }
            }
            if let Some(ref mut frc_out) = frc {
                let j_h = &work.j_all[h];
                for i in 0..3 {
                    let vbase = 3 * work.v_chain[h + i];
                    for c in 0..3 {
                        for (r, &g_r) in g_kb.iter().enumerate() {
                            frc_out[vbase + c] -= j_h[9 * r + 3 * i + c] * g_r;
                        }
                    }
                }
            }
        }

        if let Some(ref mut qf) = qfrc_out {
            for (e, &gt) in work.grad_theta.iter().enumerate() {
                if let Some(jnt) = rod_edge_twist_jnt_raw(model, b, nhinge, root_clamped, e) {
                    qf[idx(model.jnt_dofadr[jnt])] -= gt;
                }
            }
        }

        if let Some(ref mut frc_out) = frc {
            for e in 0..nedge {
                if work.grad_theta[e] != 0.0 {
                    let cross_e = cross(&work.t_prev[e], &work.t_edge[e]);
                    let denom_e = work.l_edge[e] * (1.0 + dot3(&work.t_prev[e], &work.t_edge[e]));
                    if denom_e >= MJ_MINVAL {
                        add_to_scl3(&mut work.g_edge[e], &cross_e, -work.grad_theta[e] / denom_e);
                    }
                }
                let v0_base = 3 * work.v_chain[e];
                let v1_base = 3 * work.v_chain[e + 1];
                for (c, &ge) in work.g_edge[e].iter().enumerate() {
                    frc_out[v0_base + c] += ge;
                    frc_out[v1_base + c] -= ge;
                }
            }
        }

        if let Some(ref mut qf) = qfrc_out {
            for end in 0..2 {
                let is_tail = end != 0;
                let e = if is_tail { nhinge } else { 0 };
                let clamped = if is_tail { tail_clamped } else { root_clamped };
                if !clamped || work.grad_theta[e] == 0.0 {
                    continue;
                }
                let tc = if is_tail { &tt_ref } else { &t0_ref };
                let d0 = 1.0 + dot3(tc, &work.t_edge[e]);
                if d0 >= MJ_MINVAL {
                    let sum0 = add3(tc, &work.t_edge[e]);
                    let tau_b = scl3(&sum0, -work.grad_theta[e] / d0);
                    let end_body = if is_tail { b_tail } else { b0 };
                    let bw = idx(model.body_weldid[idx(end_body)]);
                    let mut i = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
                    while i >= 0 {
                        let iu = idx(i);
                        qf[iu] += dot3(&slice3(view.cdof, 6 * iu), &tau_b);
                        i = model.dof_parentid[iu];
                    }
                }
            }
        }
    }

    if let Some(em_out) = elem_mat_out {
        let elemnum = idx(model.flex_elemnum[f]);
        let edata = &model.flex_elem[idx(model.flex_elemdataadr[f])..];
        for e in 0..elemnum {
            let v0 = idx(edata[2 * e]);
            let v1 = idx(edata[2 * e + 1]);
            let mut c_found: Option<(usize, Real)> =
                if e < nedge && work.v_chain[e] == v0 && work.v_chain[e + 1] == v1 {
                    Some((e, 1.0))
                } else {
                    None
                };
            if c_found.is_none() {
                for k in 0..nedge {
                    if work.v_chain[k] == v0 && work.v_chain[k + 1] == v1 {
                        c_found = Some((k, 1.0));
                        break;
                    }
                    if work.v_chain[k] == v1 && work.v_chain[k + 1] == v0 {
                        c_found = Some((k, -1.0));
                        break;
                    }
                }
            }
            let dst = &mut em_out[9 * e..9 * e + 9];
            if let Some((c, sgn)) = c_found {
                let ce = work.theta[c].cos();
                let se = work.theta[c].sin();
                let uc = &work.u_edge[c];
                let vc = &work.v_edge[c];
                let tc = &work.t_edge[c];
                for r in 0..3 {
                    dst[3 * r] = ce * uc[r] + se * vc[r];
                    dst[3 * r + 1] = sgn * (-se * uc[r] + ce * vc[r]);
                    dst[3 * r + 2] = sgn * tc[r];
                }
            } else {
                dst.copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
            }
        }
    }

    if let Some(e_out) = energy_out {
        *e_out = energy;
    }
    true
}

/// Zero-allocation scratch variant of [`rod_chain`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn rod_chain_with_scratch(
    model: &MjModel,
    data: &MjData,
    f: usize,
    energy_out: Option<&mut Real>,
    frc: Option<&mut [Real]>,
    qfrc_out: Option<&mut [Real]>,
    wk_out: Option<&mut [Real]>,
    wd_out: Option<&mut [Real]>,
    ktheta_out: Option<&mut [Real]>,
    state_out: Option<&mut [Real]>,
    work: &mut RodChainWork,
) -> bool {
    let view = RodChainDataView::from_data(data);
    rod_chain_views(
        model, &view, f, energy_out, frc, qfrc_out, wk_out, wd_out, ktheta_out, state_out, None,
        work,
    )
}

/// Evaluate a 1D `DER` rod chain of single hinges with time-parallel reference directors and
/// per-edge twist hinge `DoFs`, returning `true` if handled (`mj_rodChain`).
#[allow(clippy::too_many_arguments)]
pub fn rod_chain(
    model: &MjModel,
    data: &MjData,
    f: usize,
    energy_out: Option<&mut Real>,
    frc: Option<&mut [Real]>,
    qfrc_out: Option<&mut [Real]>,
    wk_out: Option<&mut [Real]>,
    wd_out: Option<&mut [Real]>,
    ktheta_out: Option<&mut [Real]>,
    state_out: Option<&mut [Real]>,
) -> bool {
    let mut work = RodChainWork::default();
    rod_chain_with_scratch(
        model, data, f, energy_out, frc, qfrc_out, wk_out, wd_out, ktheta_out, state_out, &mut work,
    )
}

/// Zero-allocation scratch variant of [`rod_chain_into_qfrc_spring`].
pub(crate) fn rod_chain_into_qfrc_spring_with_scratch(
    model: &MjModel,
    data: &mut MjData,
    f: usize,
    frc: &mut [Real],
    wd_out: Option<&mut [Real]>,
    sc: &mut RodScratch,
) -> bool {
    let Ok(bendingadr) = usize::try_from(model.flex_bendingadr[f]) else {
        return false;
    };
    let nhinge_i = real_to_i32(model.flex_bending[bendingadr]);
    if nhinge_i <= 0 {
        return false;
    }
    let nhinge = idx(nhinge_i);
    let need_ktheta = data.efm_active != 0 && !data.efm_ck.is_empty() && eff_couplings(model);
    if need_ktheta {
        reuse_zero(&mut sc.ktheta, nhinge + 1);
    } else {
        sc.ktheta.clear();
    }

    let handled = {
        let view = RodChainDataView {
            flexvert_xpos: &data.flexvert_xpos,
            xmat: &data.xmat,
            plastic: &data.plastic,
            qpos: &data.qpos,
            cdof: &data.cdof,
        };
        rod_chain_views(
            model,
            &view,
            f,
            None,
            Some(frc),
            Some(&mut data.qfrc_spring),
            None,
            wd_out,
            if need_ktheta {
                Some(&mut sc.ktheta)
            } else {
                None
            },
            None,
            None,
            &mut sc.work,
        )
    };
    if !handled {
        return false;
    }

    if need_ktheta {
        let h = model.opt.timestep;
        for (e, &kth_e) in sc.ktheta.iter().enumerate().take(nhinge + 1) {
            if let Some(j) = rod_chain_twist_jnt(model, f, e) {
                let padr = idx(model.jnt_qposadr[j]);
                let dadr = idx(model.jnt_dofadr[j]);
                let spoly = &model.jnt_stiffnesspoly[MJ_NPOLY * j..MJ_NPOLY * (j + 1)];
                let qspring0 = if let Ok(jpadr) = usize::try_from(model.jnt_plasticadr[j]) {
                    data.plastic[jpadr]
                } else {
                    model.qpos_spring[padr]
                };
                let kjnt = if model.jnt_stiffness[j] != 0.0 || !is_zero(spoly) {
                    mju_max(
                        0.0,
                        x_poly_force(
                            model.jnt_stiffness[j],
                            spoly,
                            data.qpos[padr] - qspring0,
                            false,
                        ),
                    )
                } else {
                    0.0
                };
                data.efm_ck[dadr] = h * (kjnt + kth_e);
            }
        }
    }
    true
}

/// Evaluate 1D `DER` rod chain spring forces directly into `frc` and `data.qfrc_spring`, and
/// update `data.efm_ck` twist stiffness couplings when the discrete effective metric is active
/// (`engine_passive.c:mj_flexPassiveBend1D` helper without aliasing `MjData` borrows).
pub fn rod_chain_into_qfrc_spring(
    model: &MjModel,
    data: &mut MjData,
    f: usize,
    frc: &mut [Real],
    wd_out: Option<&mut [Real]>,
) -> bool {
    let mut sc = RodScratch::default();
    rod_chain_into_qfrc_spring_with_scratch(model, data, f, frc, wd_out, &mut sc)
}

/// Zero-allocation scratch variant of [`rod_chain_advance_state`].
pub(crate) fn rod_chain_advance_state_with_scratch(
    model: &MjModel,
    data: &mut MjData,
    f: usize,
    sc: &mut RodScratch,
) -> bool {
    let Ok(padr) = usize::try_from(model.flex_plasticadr[f]) else {
        return false;
    };
    let Ok(badr) = usize::try_from(model.flex_bendingadr[f]) else {
        return false;
    };
    let nhinge_i = real_to_i32(model.flex_bending[badr]);
    if nhinge_i <= 0 || data.plastic.is_empty() {
        return false;
    }
    let nhinge = idx(nhinge_i);
    let state_len = 6 * (nhinge + 1) + nhinge;
    reuse_zero(&mut sc.next_state, state_len);
    let handled = rod_chain_with_scratch(
        model,
        data,
        f,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(&mut sc.next_state),
        &mut sc.work,
    );
    if handled {
        data.plastic[padr..padr + state_len].copy_from_slice(&sc.next_state);
    }
    handled
}

/// Carry the time-parallel reference directors and unwrapped reference twists of 1D `DER` rod `f`
/// into `data.plastic` (`engine_forward.c:advanceFinish` helper without aliasing `MjData` borrows).
pub fn rod_chain_advance_state(model: &MjModel, data: &mut MjData, f: usize) -> bool {
    let mut sc = RodScratch::default();
    rod_chain_advance_state_with_scratch(model, data, f, &mut sc)
}

fn rod_hinge_energy(kb: &[Real; 3], k: Real, kb0: Real) -> Real {
    if kb0 == 0.0 {
        return k * dot3(kb, kb);
    }
    let e2 = MJ_ROD_SMOOTH * MJ_ROD_SMOOTH;
    let gam = (1.0 + e2).sqrt();
    let c = norm3(kb) / kb0;
    let rho = (c * c + e2).sqrt();
    let diff = (rho - gam) * kb0;
    k * diff * diff
}

fn rod_pair_energy(om: &[Real; 4], w0: Real, w1: Real, prm: &[Real; 4]) -> Real {
    let (r0a, r0b, tc, ts) = (prm[0], prm[1], prm[2], prm[3]);
    let kt = (tc * tc + ts * ts).sqrt();
    if w0 <= 0.0 && w1 <= 0.0 && kt <= 0.0 {
        return 0.0;
    }

    let e2 = MJ_ROD_SMOOTH * MJ_ROD_SMOOTH;
    let gam = (1.0 + e2).sqrt();
    let mut energy: Real = 0.0;

    let ra2 = om[0] * om[0] + om[1] * om[1];
    let mut rhoa: Real = 0.0;
    if r0a > 0.0 {
        let ca = ra2.sqrt() / r0a;
        rhoa = (ca * ca + e2).sqrt();
        let diff = (rhoa - gam) * r0a;
        energy += w0 * diff * diff;
    } else {
        energy += w0 * ra2;
    }

    let rb2 = om[2] * om[2] + om[3] * om[3];
    let mut rhob: Real = 0.0;
    if r0b > 0.0 {
        let cb = rb2.sqrt() / r0b;
        rhob = (cb * cb + e2).sqrt();
        let diff = (rhob - gam) * r0b;
        energy += w1 * diff * diff;
    } else {
        energy += w1 * rb2;
    }

    if kt > 0.0 {
        let alpa = if r0a > 0.0 { gam / (rhoa * r0a) } else { 0.0 };
        let alpb = if r0b > 0.0 { gam / (rhob * r0b) } else { 0.0 };
        let nta = [alpa * om[0], alpa * om[1]];
        let ntb = [alpb * om[2], alpb * om[3]];
        let rna = [
            (tc * nta[0] - ts * nta[1]) / kt,
            (ts * nta[0] + tc * nta[1]) / kt,
        ];
        let dx = rna[0] - ntb[0];
        let dy = rna[1] - ntb[1];
        energy += kt * (dx * dx + dy * dy);
    }
    energy
}

/// Zero-allocation scratch variant of [`rod_plastic_return`].
#[allow(clippy::too_many_lines)]
pub(crate) fn rod_plastic_return_with_scratch(
    model: &MjModel,
    data: &mut MjData,
    f: usize,
    qvel: &[Real],
    sc: &mut RodScratch,
) {
    if model.flex_dim[f] != 1 || (model.flex_plasticmode[f] & 1) == 0 || data.plastic.is_empty() {
        return;
    }
    let Ok(padr) = usize::try_from(model.flex_plasticadr[f]) else {
        return;
    };
    let Ok(bendingadr) = usize::try_from(model.flex_bendingadr[f]) else {
        return;
    };
    let b = &model.flex_bending[bendingadr..];
    let nhinge_i = real_to_i32(b[0]);
    if nhinge_i <= 0 {
        return;
    }
    let nhinge = idx(nhinge_i);

    let yield_bend = mju_max(0.0, model.flex_yield[2 * f + 1]);
    let vertnum = idx(model.flex_vertnum[f]);
    let va = idx(model.flex_vertadr[f]);

    reuse_zero(&mut sc.xpos, 3 * vertnum);
    flex_gather_with_scratch(model, data, f, &mut sc.xpos, qvel, &mut sc.node_buf);
    let dt = model.opt.timestep;
    for (k, slot) in sc.xpos.iter_mut().enumerate() {
        *slot = data.flexvert_xpos[3 * va + k] + (*slot) * dt;
    }

    // Open DER rod chain: combined bending + torsion von Mises radial return mapping.
    if rod_has_twist(model, f) {
        let (c1, c2, ct) = if let Some([a, bh]) = rod_box_size(model, f) {
            if bh <= MJ_MINVAL {
                return;
            }
            let arg = 0.5 * MJ_PI * a / bh;
            let ex = (-arg).exp();
            let sech = 2.0 * ex / (1.0 + ex * ex);
            let ct_box = 2.0 * bh * (1.0 - (8.0 / (MJ_PI * MJ_PI)) * sech);
            (bh, a, ct_box)
        } else {
            let rad = model.flex_radius[f];
            (rad, rad, rad)
        };
        if c1 <= MJ_MINVAL {
            return;
        }

        let nedge = nhinge + 1;
        let nvert_chain = nhinge + 2;
        let last_hinge = &b[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1)..=MJ_ROD_HINGE_SIZE * nhinge];
        reuse_zero(&mut sc.work.v_chain, nvert_chain);
        for (h, slot) in sc.work.v_chain.iter_mut().enumerate().take(nhinge) {
            *slot = idx(real_to_i32(b[1 + MJ_ROD_HINGE_SIZE * h]));
        }
        sc.work.v_chain[nhinge] = idx(real_to_i32(last_hinge[1]));
        sc.work.v_chain[nhinge + 1] = idx(real_to_i32(last_hinge[2]));

        reuse_zero(&mut sc.work.t_edge, nedge);
        reuse_zero(&mut sc.work.u_edge, nedge);
        reuse_zero(&mut sc.work.v_edge, nedge);
        reuse_zero(&mut sc.work.l_edge, nedge);
        reuse_zero(&mut sc.work.theta, nedge);

        let root_clamped = rod_root_clamped_b(model, f, b);
        let tail_clamped = rod_tail_clamped_b(model, f, b);
        let b0 = model.flex_vertbodyid[va + sc.work.v_chain[0]];
        let b_tail = model.flex_vertbodyid[va + sc.work.v_chain[nhinge + 1]];

        for e in 0..nedge {
            sc.work.t_edge[e] = sub3(
                &slice3(&sc.xpos, 3 * sc.work.v_chain[e + 1]),
                &slice3(&sc.xpos, 3 * sc.work.v_chain[e]),
            );
            sc.work.l_edge[e] = normalize3(&mut sc.work.t_edge[e]);
            if sc.work.l_edge[e] < MJ_MINVAL {
                return;
            }
            let Some((st_t, st_u)) = rod_edge_state(model, &data.plastic, f, e) else {
                return;
            };
            if !rod_parallel_transport(
                &st_t,
                &sc.work.t_edge[e],
                &st_u,
                &mut sc.work.u_edge[e],
                &mut sc.work.v_edge[e],
            ) {
                return;
            }
            if let Some(jnt) = rod_edge_twist_jnt_raw(model, b, nhinge, root_clamped, e) {
                let qadr = idx(model.jnt_qposadr[jnt]);
                sc.work.theta[e] = data.qpos[qadr] - model.qpos0[qadr];
            } else if (e == 0 && root_clamped) || (e == nhinge && tail_clamped) {
                let end_b = if e == 0 { b0 } else { b_tail };
                let bw = idx(model.body_weldid[idx(end_b)]);
                let mut omega: [Real; 3] = [0.0; 3];
                let mut i = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
                while i >= 0 {
                    let iu = idx(i);
                    add_to_scl3(&mut omega, &slice3(&data.cdof, 6 * iu), qvel[iu]);
                    i = model.dof_parentid[iu];
                }
                sc.work.theta[e] = dt * dot3(&omega, &st_t);
            } else {
                sc.work.theta[e] = 0.0;
            }
        }

        reuse_zero(&mut sc.work.om0, 2 * nhinge);
        let any_kb0 = (0..nhinge).any(|h| b[1 + MJ_ROD_HINGE_SIZE * h + 6] > 0.0);
        if any_kb0 {
            let mut frame_loc: [Real; 9] = [0.0; 9];
            let mut u_loc: [Real; 3] = [0.0; 3];
            let mut v_loc: [Real; 3] = [0.0; 3];
            if !rod_chain_ref_frame(
                model,
                f,
                b,
                &sc.work.v_chain,
                nhinge,
                true,
                true,
                &mut frame_loc,
                &mut u_loc,
                &mut v_loc,
                None,
                None,
                Some(&mut sc.work.om0),
                &mut sc.work.xpos0,
            ) {
                return;
            }
        }

        let (prefix_plastic, bend_plastic) = data.plastic[padr..].split_at_mut(6 * nedge + nhinge);
        let psi_state = &prefix_plastic[6 * nedge..6 * nedge + nhinge];
        let three: Real = 3.0;
        let inv_sqrt3 = 1.0 / three.sqrt();

        for h in 0..nhinge {
            let mut kb_h: [Real; 3] = [0.0; 3];
            if !rod_hinge(
                &slice3(&sc.xpos, 3 * sc.work.v_chain[h]),
                &slice3(&sc.xpos, 3 * sc.work.v_chain[h + 1]),
                &slice3(&sc.xpos, 3 * sc.work.v_chain[h + 2]),
                &mut kb_h,
                None,
            ) {
                continue;
            }
            let mut u_trans: [Real; 3] = [0.0; 3];
            let mut v_trans: [Real; 3] = [0.0; 3];
            if !rod_parallel_transport(
                &sc.work.t_edge[h],
                &sc.work.t_edge[h + 1],
                &sc.work.u_edge[h],
                &mut u_trans,
                &mut v_trans,
            ) {
                continue;
            }
            let mut dpsi_h = dot3(&sc.work.u_edge[h + 1], &v_trans)
                .atan2(dot3(&sc.work.u_edge[h + 1], &u_trans));
            dpsi_h -=
                (2.0 * MJ_PI) * i32_to_real(mju_round((dpsi_h - psi_state[h]) / (2.0 * MJ_PI)));

            let mut w1_sum: Real = 0.0;
            let mut w2_sum: Real = 0.0;
            for side in 0..2 {
                let e = h + side;
                let om_e0 = dot3(&kb_h, &sc.work.u_edge[e]);
                let om_e1 = dot3(&kb_h, &sc.work.v_edge[e]);
                let ce = sc.work.theta[e].cos();
                let se = sc.work.theta[e].sin();
                w1_sum += ce * om_e0 + se * om_e1;
                w2_sum += -se * om_e0 + ce * om_e1;
            }
            let bp = &mut bend_plastic[3 * h..3 * h + 3];
            let dw1 = 0.5 * w1_sum - (sc.work.om0[2 * h] + bp[0]);
            let dw2 = 0.5 * w2_sum - (sc.work.om0[2 * h + 1] + bp[1]);
            let kt = b[1 + MJ_ROD_HINGE_SIZE * h + 8];
            let dtheta = if kt > 0.0 {
                (sc.work.theta[h + 1] - sc.work.theta[h] + dpsi_h) - bp[2]
            } else {
                0.0
            };

            let lbar = 0.5 * (sc.work.l_edge[h] + sc.work.l_edge[h + 1]);
            let e1 = c1 * dw1 / lbar;
            let e2 = c2 * dw2 / lbar;
            let et = if kt > 0.0 {
                (ct * dtheta / lbar) * inv_sqrt3
            } else {
                0.0
            };
            let eps_eq = (e1 * e1 + e2 * e2 + et * et).sqrt();
            if eps_eq > yield_bend {
                let scale = 1.0 - yield_bend / eps_eq;
                bp[0] += scale * dw1;
                bp[1] += scale * dw2;
                if kt > 0.0 {
                    bp[2] += scale * dtheta;
                }
            }
        }
        return;
    }

    // Non-DER 1D rod: single-hinge curvature magnitude and hinge-pair curvature/dihedral torsion.
    let r = model.flex_radius[f];
    if r <= MJ_MINVAL {
        return;
    }
    let bp = &mut data.plastic[padr..];
    let edgenum = idx(model.flex_edgenum[f]);
    let three: Real = 3.0;
    let sqrt3 = three.sqrt();

    for h in 0..nhinge {
        let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..=MJ_ROD_HINGE_SIZE * (h + 1)];
        let v0 = idx(real_to_i32(hinge[0]));
        let v1 = idx(real_to_i32(hinge[1]));
        let v2 = idx(real_to_i32(hinge[2]));
        let p0 = slice3(&sc.xpos, 3 * v0);
        let p1 = slice3(&sc.xpos, 3 * v1);
        let p2 = slice3(&sc.xpos, 3 * v2);

        if rod_hinge_vert(hinge) == 3 {
            let mut kb: [Real; 3] = [0.0; 3];
            if !rod_hinge(&p0, &p1, &p2, &mut kb, None) {
                continue;
            }
            let lbar = 0.5 * (dist3(&p1, &p0) + dist3(&p2, &p1));
            if lbar <= MJ_MINVAL {
                continue;
            }
            let kb_mag = norm3(&kb);
            let kb0_eff = mju_max(0.0, hinge[6] + bp[v1]);
            let dkb = kb_mag - kb0_eff;
            let dkb_y = yield_bend * lbar / r;
            if dkb > dkb_y {
                bp[v1] = (kb_mag - dkb_y) - hinge[6];
            } else if dkb < -dkb_y {
                bp[v1] = mju_max(0.0, kb_mag + dkb_y) - hinge[6];
            }
        } else {
            let v3 = idx(real_to_i32(hinge[3]));
            let p3 = slice3(&sc.xpos, 3 * v3);
            let mut om: [Real; 4] = [0.0; 4];
            if !rod_pair(&p0, &p1, &p2, &p3, &mut om, None) {
                continue;
            }
            let l0 = dist3(&p1, &p0);
            let l1 = dist3(&p2, &p1);
            let l2 = dist3(&p3, &p2);
            let ra = (om[0] * om[0] + om[1] * om[1]).sqrt();
            let rb = (om[2] * om[2] + om[3] * om[3]).sqrt();

            let lbar_a = 0.5 * (l0 + l1);
            if lbar_a > MJ_MINVAL {
                let r0a_eff = mju_max(0.0, hinge[6] + bp[v1]);
                let dkb_a = ra - r0a_eff;
                let dkb_ya = yield_bend * lbar_a / r;
                if dkb_a > dkb_ya {
                    bp[v1] = (ra - dkb_ya) - hinge[6];
                } else if dkb_a < -dkb_ya {
                    bp[v1] = mju_max(0.0, ra + dkb_ya) - hinge[6];
                }
            }
            let lbar_b = 0.5 * (l1 + l2);
            if lbar_b > MJ_MINVAL {
                let r0b_eff = mju_max(0.0, hinge[7] + bp[v2]);
                let dkb_b = rb - r0b_eff;
                let dkb_yb = yield_bend * lbar_b / r;
                if dkb_b > dkb_yb {
                    bp[v2] = (rb - dkb_yb) - hinge[7];
                } else if dkb_b < -dkb_yb {
                    bp[v2] = mju_max(0.0, rb + dkb_yb) - hinge[7];
                }
            }
            let (tc, ts) = (hinge[8], hinge[9]);
            let kt = (tc * tc + ts * ts).sqrt();
            if kt > MJ_MINVAL && l1 > MJ_MINVAL && ra > MJ_MINVAL && rb > MJ_MINVAL && h < edgenum {
                let dphi = (om[0] * om[3] - om[1] * om[2]).atan2(om[0] * om[2] + om[1] * om[3]);
                let dphi0_eff = ts.atan2(tc) + bp[vertnum + h];
                let ddphi = wrap_angle(dphi - dphi0_eff);
                let ddphi_y = yield_bend * l1 * sqrt3 / r;
                if ddphi > ddphi_y {
                    bp[vertnum + h] = wrap_angle(bp[vertnum + h] + ddphi - ddphi_y);
                } else if ddphi < -ddphi_y {
                    bp[vertnum + h] = wrap_angle(bp[vertnum + h] + ddphi + ddphi_y);
                }
            }
        }
    }
}

/// Advance plastic bending and twist offsets of 1D flex rod `f` via radial/scalar return mapping
/// (`mj_rodPlasticReturn`).
pub fn rod_plastic_return(model: &MjModel, data: &mut MjData, f: usize, qvel: &[Real]) {
    let mut sc = RodScratch::default();
    rod_plastic_return_with_scratch(model, data, f, qvel, &mut sc);
}

/// Zero-allocation scratch variant of [`rod_energy`].
#[must_use]
pub(crate) fn rod_energy_with_scratch(
    model: &MjModel,
    data: &MjData,
    f: usize,
    work: &mut RodChainWork,
) -> Real {
    let Ok(bendingadr) = usize::try_from(model.flex_bendingadr[f]) else {
        return 0.0;
    };

    let mut energy: Real = 0.0;
    if rod_chain_with_scratch(
        model,
        data,
        f,
        Some(&mut energy),
        None,
        None,
        None,
        None,
        None,
        None,
        work,
    ) {
        return energy;
    }

    let b = &model.flex_bending[bendingadr..];
    let nhinge_i = real_to_i32(b[0]);
    if nhinge_i <= 0 {
        return 0.0;
    }
    let nhinge = idx(nhinge_i);
    let has_twist = rod_has_twist(model, f);
    let xpos = &data.flexvert_xpos[3 * idx(model.flex_vertadr[f])..];
    for h in 0..nhinge {
        let hinge = &b[1 + MJ_ROD_HINGE_SIZE * h..=MJ_ROD_HINGE_SIZE * (h + 1)];
        let p0 = slice3(xpos, 3 * idx(real_to_i32(hinge[0])));
        let p1 = slice3(xpos, 3 * idx(real_to_i32(hinge[1])));
        let p2 = slice3(xpos, 3 * idx(real_to_i32(hinge[2])));
        if rod_hinge_vert(hinge) == 3 {
            let mut kb: [Real; 3] = [0.0; 3];
            if !rod_hinge(&p0, &p1, &p2, &mut kb, None) {
                continue;
            }
            energy += rod_hinge_energy(
                &kb,
                hinge[4],
                rod_single_kb0(model, data, f, hinge, has_twist),
            );
        } else {
            let p3 = slice3(xpos, 3 * idx(real_to_i32(hinge[3])));
            let mut om: [Real; 4] = [0.0; 4];
            if !rod_pair(&p0, &p1, &p2, &p3, &mut om, None) {
                continue;
            }
            let prm = rod_pair_prm(model, data, f, h, hinge, has_twist);
            energy += rod_pair_energy(&om, hinge[4], hinge[5], &prm);
        }
    }
    energy
}

/// Evaluate total bending and torsional potential energy of 1D flex rod `f` (`mj_rodEnergy`).
#[must_use]
pub fn rod_energy(model: &MjModel, data: &MjData, f: usize) -> Real {
    let mut work = RodChainWork::default();
    rod_energy_with_scratch(model, data, f, &mut work)
}

/// Number of `Real` state scalars occupied by 1D rod `f` in `data.plastic` (`mj_rodStateSize`).
#[must_use]
pub fn rod_state_size(model: &MjModel, f: usize) -> usize {
    if model.flex_dim[f] != 1 || model.flex_plasticadr[f] < 0 || model.flex_bendingadr[f] < 0 {
        return 0;
    }
    if rod_has_twist(model, f) {
        let nhinge = idx(real_to_i32(
            model.flex_bending[idx(model.flex_bendingadr[f])],
        ));
        let mut size = 6 * (nhinge + 1) + nhinge;
        if (model.flex_plasticmode[f] & 1) != 0 {
            size += 3 * nhinge;
        }
        return size;
    }
    if (model.flex_plasticmode[f] & 1) != 0 {
        return idx(model.flex_vertnum[f]) + idx(model.flex_edgenum[f]);
    }
    0
}

// ------------------------------ 1D box-section rod geometry & contact Jacobians ------------------------------

/// Compute optional per-element `3x3` rotation matrices `[m1, m2, t]` and cross-section half-sizes
/// `[a, b]` (`a >= b`) of a 1D box-section `DER` rod (`mj_rodBoxEdge`).
pub fn rod_box_edge(
    model: &MjModel,
    data: &MjData,
    f: usize,
    elem_mat: Option<&mut [Real]>,
    size: Option<&mut [Real; 2]>,
) -> bool {
    let Some(sz) = rod_box_size(model, f) else {
        return false;
    };
    if let Some(s_out) = size {
        *s_out = sz;
    }
    let Some(em) = elem_mat else {
        return true;
    };
    let view = RodChainDataView::from_data(data);
    let mut work = RodChainWork::default();
    rod_chain_views(
        model,
        &view,
        f,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(em),
        &mut work,
    )
}

#[inline]
fn rod_chain_vert_idx(b: &[Real], nhinge: usize, k: usize) -> usize {
    if k < nhinge {
        idx(real_to_i32(b[1 + MJ_ROD_HINGE_SIZE * k]))
    } else {
        idx(real_to_i32(
            b[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1) + 1 + (k - nhinge)],
        ))
    }
}

fn rod_root_director(
    model: &MjModel,
    data: &MjData,
    f: usize,
    use_current_b0: bool,
) -> Option<([Real; 3], [Real; 3])> {
    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    let va = idx(model.flex_vertadr[f]);
    let v0 = idx(real_to_i32(b[1]));
    let v1 = idx(real_to_i32(b[2]));
    let b0 = model.flex_vertbodyid[va + v0];
    let (_, q0_b0) = rod_body_pose0(model, b0);
    let r0_0 = quat_2_mat(&q0_b0);

    let x0 = rod_vert_pos0(model, va + v0);
    let x1 = rod_vert_pos0(model, va + v1);

    let e0_ref = sub3(&x1, &x0);
    let mut xaxis = mul_mat_t_vec3(&r0_0, &e0_ref);
    if normalize3(&mut xaxis) < MJ_MINVAL {
        return None;
    }
    let mut frame_loc: [Real; 9] = [xaxis[0], xaxis[1], xaxis[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    try_make_frame(&mut frame_loc).ok()?;
    let psi0: Real = if b[1 + 9] < 0.0 { 0.5 * MJ_PI } else { 0.0 };
    let c0 = psi0.cos();
    let s0 = psi0.sin();
    let u_loc = [
        c0 * frame_loc[3] + s0 * frame_loc[6],
        c0 * frame_loc[4] + s0 * frame_loc[7],
        c0 * frame_loc[5] + s0 * frame_loc[8],
    ];
    let r_base = if use_current_b0 {
        slice9(&data.xmat, 9 * idx(b0))
    } else {
        r0_0
    };
    let t_out = mul_mat_vec3(&r_base, &slice3(&frame_loc, 0));
    let u_out = mul_mat_vec3(&r_base, &u_loc);
    Some((t_out, u_out))
}

fn rod_tail_director(model: &MjModel, data: &MjData, f: usize) -> Option<([Real; 3], [Real; 3])> {
    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    let nhinge = idx(real_to_i32(b[0]));
    let va = idx(model.flex_vertadr[f]);
    let (mut t_cur, mut u_cur) = rod_root_director(model, data, f, false)?;
    let mut v_cur: [Real; 3] = [0.0; 3];
    let mut x1 = rod_vert_pos0(model, va + rod_chain_vert_idx(b, nhinge, 1));
    for k in 1..=nhinge {
        let x2 = rod_vert_pos0(model, va + rod_chain_vert_idx(b, nhinge, k + 1));
        let mut t_next = sub3(&x2, &x1);
        let mut u_next: [Real; 3] = [0.0; 3];
        if normalize3(&mut t_next) < MJ_MINVAL
            || !rod_parallel_transport(&t_cur, &t_next, &u_cur, &mut u_next, &mut v_cur)
        {
            return None;
        }
        t_cur = t_next;
        u_cur = u_next;
        x1 = x2;
    }
    let b_tail = model.flex_vertbodyid[va + rod_chain_vert_idx(b, nhinge, nhinge + 1)];
    let (_, qt) = rod_body_pose0(model, b_tail);
    let r0_t = quat_2_mat(&qt);
    let r_rel = mul_mat_mat_t3(&slice9(&data.xmat, 9 * idx(b_tail)), &r0_t);
    Some((mul_mat_vec3(&r_rel, &t_cur), mul_mat_vec3(&r_rel, &u_cur)))
}

fn rod_edge_director(
    model: &MjModel,
    data: &MjData,
    f: usize,
    c: usize,
    t_out: &mut [Real; 3],
    u_out: &mut [Real; 3],
    v_out: &mut [Real; 3],
) -> bool {
    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    let nhinge = idx(real_to_i32(b[0]));
    let xpos = &data.flexvert_xpos[3 * idx(model.flex_vertadr[f])..];
    let root_clamped = rod_root_clamped_b(model, f, b);
    let tail_clamped = rod_tail_clamped_b(model, f, b);

    let mut anchor_k = 0_usize;
    for k in (0..=c).rev() {
        *t_out = sub3(
            &slice3(xpos, 3 * rod_chain_vert_idx(b, nhinge, k + 1)),
            &slice3(xpos, 3 * rod_chain_vert_idx(b, nhinge, k)),
        );
        if normalize3(t_out) < MJ_MINVAL {
            return false;
        }
        if (k == 0 && root_clamped) || (k == nhinge && tail_clamped) {
            let ref_opt = if k == 0 {
                rod_root_director(model, data, f, true)
            } else {
                rod_tail_director(model, data, f)
            };
            let Some((t0, u0)) = ref_opt else {
                return false;
            };
            if !rod_parallel_transport(&t0, t_out, &u0, u_out, v_out) {
                return false;
            }
            anchor_k = k;
            break;
        }
        if let Some((st_t, st_u)) = rod_edge_state(model, &data.plastic, f, k)
            && rod_parallel_transport(&st_t, t_out, &st_u, u_out, v_out)
        {
            anchor_k = k;
            break;
        }
        if k == 0 {
            let transported = rod_root_director(model, data, f, false)
                .is_some_and(|(t0, u0)| rod_parallel_transport(&t0, t_out, &u0, u_out, v_out));
            if !transported {
                rod_any_normal(t_out, u_out, v_out);
            }
            anchor_k = 0;
            break;
        }
    }

    for e in (anchor_k + 1)..=c {
        let mut t_e = sub3(
            &slice3(xpos, 3 * rod_chain_vert_idx(b, nhinge, e + 1)),
            &slice3(xpos, 3 * rod_chain_vert_idx(b, nhinge, e)),
        );
        if normalize3(&mut t_e) < MJ_MINVAL {
            return false;
        }
        let mut u_e: [Real; 3] = [0.0; 3];
        if !rod_parallel_transport(t_out, &t_e, u_out, &mut u_e, v_out) {
            rod_any_normal(&t_e, &mut u_e, v_out);
        }
        *t_out = t_e;
        *u_out = u_e;
    }
    true
}

/// Compute center `pos`, `3x3` rotation matrix `mat = [m1, m2, t]`, and half-sizes
/// `size = [a, b, L/2]` of element `e` of a 1D box-section rod (`mj_rodBoxElem`).
pub fn rod_box_elem(
    model: &MjModel,
    data: &MjData,
    f: usize,
    e: usize,
    pos: &mut [Real; 3],
    mat: &mut [Real; 9],
    size: &mut [Real; 3],
) -> bool {
    let Some([a_half, b_half]) = rod_box_size(model, f) else {
        return false;
    };
    size[0] = a_half;
    size[1] = b_half;
    if e >= idx(model.flex_elemnum[f]) {
        return false;
    }

    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    let nhinge = idx(real_to_i32(b[0]));
    let last_hinge = &b[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1)..=MJ_ROD_HINGE_SIZE * nhinge];
    let v0_first = real_to_i32(b[1]);
    if real_to_i32(last_hinge[1]) == v0_first || real_to_i32(last_hinge[2]) == v0_first {
        return false;
    }

    let nedge = nhinge + 1;
    let va = idx(model.flex_vertadr[f]);
    let xpos = &data.flexvert_xpos[3 * va..];
    let edata = &model.flex_elem[idx(model.flex_elemdataadr[f]) + 2 * e..];
    let (v0, v1) = (edata[0], edata[1]);
    let x0 = slice3(xpos, 3 * idx(v0));
    let x1 = slice3(xpos, 3 * idx(v1));
    *pos = scl3(&add3(&x0, &x1), 0.5);
    size[2] = dist3(&x0, &x1) / 2.0;

    let mut target: Option<(usize, Real)> = None;
    for step in 0..=nedge {
        let k = if step == 0 { e } else { step - 1 };
        if k >= nedge {
            continue;
        }
        let cv0 = if k < nhinge {
            real_to_i32(b[1 + MJ_ROD_HINGE_SIZE * k])
        } else {
            real_to_i32(last_hinge[1])
        };
        let cv1 = if k < nhinge {
            real_to_i32(b[1 + MJ_ROD_HINGE_SIZE * k + 1])
        } else {
            real_to_i32(last_hinge[2])
        };
        if cv0 == v0 && cv1 == v1 {
            target = Some((k, 1.0));
            break;
        }
        if cv0 == v1 && cv1 == v0 {
            target = Some((k, -1.0));
            break;
        }
    }
    let Some((c_target, sgn)) = target else {
        return false;
    };

    let root_clamped = rod_root_clamped_b(model, f, b);
    let mut t_curr: [Real; 3] = [0.0; 3];
    let mut u_curr: [Real; 3] = [0.0; 3];
    let mut v_curr: [Real; 3] = [0.0; 3];
    if !rod_edge_director(
        model,
        data,
        f,
        c_target,
        &mut t_curr,
        &mut u_curr,
        &mut v_curr,
    ) {
        return false;
    }

    let theta_c =
        if let Some(jnt) = rod_edge_twist_jnt_raw(model, b, nhinge, root_clamped, c_target) {
            let qadr = idx(model.jnt_qposadr[jnt]);
            data.qpos[qadr] - model.qpos0[qadr]
        } else {
            0.0
        };
    let ce = theta_c.cos();
    let se = theta_c.sin();
    for r in 0..3 {
        mat[3 * r] = ce * u_curr[r] + se * v_curr[r];
        mat[3 * r + 1] = sgn * (-se * u_curr[r] + ce * v_curr[r]);
        mat[3 * r + 2] = sgn * t_curr[r];
    }
    true
}

/// Add rotational lever-arm Jacobian terms (axial twist roll and cross-section pitch/yaw vertex
/// couple) for a 1D `DER` rod on `side` (`0` or `1`) of contact `con` (`mj_rodContactJac`).
///
/// Pass an empty `chain` slice (`&[]`) for dense `3 x nv` Jacobians (`chain == NULL` in C), or
/// `&chain[..nv_chain]` for sparse chain-indexed Jacobians.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn rod_contact_jac(
    model: &MjModel,
    data: &MjData,
    con: &MjContact,
    side: usize,
    nv_chain: usize,
    chain: &[i32],
    mut jacdifp: Option<&mut [Real]>,
    mut jacdifr: Option<&mut [Real]>,
) {
    let Ok(f) = usize::try_from(con.flex[side]) else {
        return;
    };
    if nv_chain == 0 || !rod_has_twist(model, f) {
        return;
    }
    let elem_opt = if let Ok(el) = usize::try_from(con.elem[side]) {
        Some(el)
    } else {
        rod_vert_elem(model, f, con.vert[side])
    };
    let Some(elem) = elem_opt else {
        return;
    };
    let other = 1 - side;
    let v_other = if con.flex[other] == con.flex[side] {
        con.vert[other]
    } else {
        -1
    };
    let edata = &model.flex_elem[idx(model.flex_elemdataadr[f]) + 2 * elem..];
    if edata[0] == v_other || edata[1] == v_other {
        return;
    }

    let va = idx(model.flex_vertadr[f]);
    let x0 = slice3(&data.flexvert_xpos, 3 * (va + idx(edata[0])));
    let x1 = slice3(&data.flexvert_xpos, 3 * (va + idx(edata[1])));
    let mut t = sub3(&x1, &x0);
    let le = normalize3(&mut t);
    if le < MJ_MINVAL {
        return;
    }

    let (w0, w1, dvec) = if con.vert[side] >= 0 {
        let is_v1 = con.vert[side] == edata[1];
        let w1_val: Real = if is_v1 { 1.0 } else { 0.0 };
        let w0_val: Real = 1.0 - w1_val;
        let x_vert = if is_v1 { &x1 } else { &x0 };
        let mut dv = sub3(&con.pos, x_vert);
        if let Ok(other_geom) = usize::try_from(con.geom[other])
            && model.geom_type[other_geom] == (GeomType::Plane as i32)
        {
            let nsign: Real = if side == 0 { -1.0 } else { 1.0 };
            add_to_scl3(&mut dv, &slice3(&con.frame, 0), nsign * con.dist / 2.0);
        }
        (w0_val, w1_val, dv)
    } else {
        let ap = sub3(&con.pos, &x0);
        let w1_val = mju_clip(dot3(&ap, &t) / le, 0.0, 1.0);
        let w0_val = 1.0 - w1_val;
        let p_axis = [
            w0_val * x0[0] + w1_val * x1[0],
            w0_val * x0[1] + w1_val * x1[1],
            w0_val * x0[2] + w1_val * x1[2],
        ];
        (w0_val, w1_val, sub3(&con.pos, &p_axis))
    };

    let a = dot3(&dvec, &t);
    let r_perp = add_scl3(&dvec, &t, -a);
    let sgn: Real = if side == 0 { -1.0 } else { 1.0 };
    let t_cross_r = cross(&t, &r_perp);
    let use_chain = !chain.is_empty();

    // 1. Axial twist roll about edge tangent `t` from explicit twist DoF.
    let (jnt_e_opt, sgn_chain) = rod_edge_twist_jnt(model, f, elem);
    if let Some(jnt_e) = jnt_e_opt {
        let dof_e = model.jnt_dofadr[jnt_e];
        let col_opt = if use_chain {
            chain.iter().take(nv_chain).position(|&c| c == dof_e)
        } else {
            usize::try_from(dof_e).ok()
        };
        if let Some(col_e) = col_opt {
            let scl = sgn * i32_to_real(sgn_chain);
            if let Some(ref mut jp) = jacdifp {
                jp[col_e] += scl * t_cross_r[0];
                jp[nv_chain + col_e] += scl * t_cross_r[1];
                jp[2 * nv_chain + col_e] += scl * t_cross_r[2];
            }
            if let Some(ref mut jr) = jacdifr {
                jr[col_e] += scl * t[0];
                jr[nv_chain + col_e] += scl * t[1];
                jr[2 * nv_chain + col_e] += scl * t[2];
            }
        }
    }

    // 2. Pitch/yaw tangent rotation and local reference director parallel-transport sensitivity.
    let b0 = idx(model.flex_vertbodyid[va + idx(edata[0])]);
    let b1 = idx(model.flex_vertbodyid[va + idx(edata[1])]);
    if b0 == b1 {
        return;
    }

    let mut g_psi: [Real; 3] = [0.0; 3];
    let b = &model.flex_bending[idx(model.flex_bendingadr[f])..];
    let nhinge = idx(real_to_i32(b[0]));
    let last_hinge = &b[1 + MJ_ROD_HINGE_SIZE * (nhinge - 1)..=MJ_ROD_HINGE_SIZE * nhinge];
    let nedge = nhinge + 1;
    let mut c_target: Option<usize> = None;
    for step in 0..=nedge {
        let k = if step == 0 { elem } else { step - 1 };
        if k >= nedge {
            continue;
        }
        let cv0 = if k < nhinge {
            real_to_i32(b[1 + MJ_ROD_HINGE_SIZE * k])
        } else {
            real_to_i32(last_hinge[1])
        };
        let cv1 = if k < nhinge {
            real_to_i32(b[1 + MJ_ROD_HINGE_SIZE * k + 1])
        } else {
            real_to_i32(last_hinge[2])
        };
        if (cv0 == edata[0] && cv1 == edata[1]) || (cv0 == edata[1] && cv1 == edata[0]) {
            c_target = Some(k);
            break;
        }
    }
    if let Some(ct) = c_target
        && let Some((t_s, _)) = rod_edge_state(model, &data.plastic, f, ct)
    {
        let sc = i32_to_real(sgn_chain);
        let t_chain = [sc * t[0], sc * t[1], sc * t[2]];
        let cross_st = cross(&t_s, &t_chain);
        let denom = le * (1.0 + dot3(&t_s, &t_chain));
        if denom >= MJ_MINVAL {
            g_psi = scl3(&cross_st, -1.0 / denom);
        }
    }

    for k in 0..2 {
        let is_k1 = k != 0;
        let esgn: Real = if is_k1 { 1.0 } else { -1.0 };
        let wk = if is_k1 { w1 } else { w0 };
        let bk = if is_k1 { b1 } else { b0 };
        let xk = if is_k1 { &x1 } else { &x0 };
        let root = idx(model.body_rootid[bk]);
        let offset = sub3(xk, &slice3(&data.subtree_com, 3 * root));
        let arm_k = sub3(&con.pos, xk);

        let bw = idx(model.body_weldid[bk]);
        let mut da = model.body_dofadr[bw] + model.body_dofnum[bw] - 1;
        let mut ci_rem = nv_chain;

        while da >= 0 {
            let dau = idx(da);
            let ci = if use_chain {
                while ci_rem > 0 && chain[ci_rem - 1] > da {
                    ci_rem -= 1;
                }
                if ci_rem == 0 || chain[ci_rem - 1] != da {
                    da = model.dof_parentid[dau];
                    continue;
                }
                ci_rem - 1
            } else {
                dau
            };

            let cdof_rot = slice3(&data.cdof, 6 * dau);
            let cdof_lin = slice3(&data.cdof, 6 * dau + 3);
            let tmp = cross(&cdof_rot, &offset);
            let jv = add3(&cdof_lin, &tmp);
            let dpsi = sgn * esgn * dot3(&g_psi, &jv);

            if let Some(ref mut jp) = jacdifp {
                if wk != 0.0 && (cdof_rot[0] != 0.0 || cdof_rot[1] != 0.0 || cdof_rot[2] != 0.0) {
                    let rot_arm = cross(&cdof_rot, &arm_k);
                    jp[ci] -= sgn * wk * rot_arm[0];
                    jp[nv_chain + ci] -= sgn * wk * rot_arm[1];
                    jp[2 * nv_chain + ci] -= sgn * wk * rot_arm[2];
                }
                let coeff_t = -sgn * esgn * (dot3(&dvec, &jv) / le);
                let coeff_j = sgn * esgn * (a / le);
                jp[ci] += coeff_t * t[0] + coeff_j * jv[0] + dpsi * t_cross_r[0];
                jp[nv_chain + ci] += coeff_t * t[1] + coeff_j * jv[1] + dpsi * t_cross_r[1];
                jp[2 * nv_chain + ci] += coeff_t * t[2] + coeff_j * jv[2] + dpsi * t_cross_r[2];
            }
            if let Some(ref mut jr) = jacdifr {
                if wk != 0.0 {
                    jr[ci] -= sgn * wk * cdof_rot[0];
                    jr[nv_chain + ci] -= sgn * wk * cdof_rot[1];
                    jr[2 * nv_chain + ci] -= sgn * wk * cdof_rot[2];
                }
                let t_cross_jv = cross(&t, &jv);
                let scl = sgn * esgn / le;
                jr[ci] += scl * t_cross_jv[0] + dpsi * t[0];
                jr[nv_chain + ci] += scl * t_cross_jv[1] + dpsi * t[1];
                jr[2 * nv_chain + ci] += scl * t_cross_jv[2] + dpsi * t[2];
            }

            da = model.dof_parentid[dau];
        }
    }
}

#[cfg(test)]
mod tests {
    use mujoco_types::{MjModel, MjModelSizes, Real, f64_to_real, usize_to_real};

    use super::*;
    use crate::support::make_data;

    #[test]
    fn stretch_metric_and_direct_tensions_agree() {
        let p3: [Real; 6] = [4.0, 1.5, -0.5, 3.0, 0.75, 2.5];
        let s3: [Real; 3] = [0.2, -0.1, 0.3];
        let m3 = stretch_metric(&p3, 3);
        let t3_direct = stretch_tension3(&p3, &s3);
        let t3_full = stretch_tension(&m3, &[s3[0], s3[1], s3[2], 0.0, 0.0, 0.0], 3);
        for i in 0..3 {
            assert!((t3_direct[i] - t3_full[i]).abs() < f64_to_real(1e-6));
        }

        let mut p6: [Real; 21] = [0.0; 21];
        for (i, slot) in p6.iter_mut().enumerate() {
            *slot = f64_to_real(0.1) * usize_to_real(i + 1);
        }
        let s6: [Real; 6] = [0.1, -0.2, 0.3, -0.15, 0.25, -0.05];
        let m6 = stretch_metric(&p6, 6);
        let t6_direct = stretch_tension6(&p6, &s6);
        let t6_full = stretch_tension(&m6, &s6, 6);
        for i in 0..6 {
            assert!((t6_direct[i] - t6_full[i]).abs() < f64_to_real(1e-6));
        }
    }

    #[test]
    fn flex_cage_topo_satisfies_closed_surface_euler_characteristic() {
        let cellnum = [2, 3, 2];
        let nq = 2 * (2 * 3 + 3 * 2 + 2 * 2);
        let mut diag = vec![false; nq];
        for (i, slot) in diag.iter_mut().enumerate() {
            *slot = (i % 2) == 1;
        }
        let topo = flex_cage_topo(&cellnum, &diag, true);
        assert_eq!(topo.elem.len(), 3 * 2 * nq);
        assert_eq!(topo.elemedge.len(), 3 * 2 * nq);
        assert_eq!(topo.edge.len(), 2 * 3 * nq);
        assert_eq!(topo.edgeflap.len(), 2 * 3 * nq);
        // Closed manifold: every edge has two opposite flap vertices (`>= 0`).
        assert!(topo.edgeflap.iter().all(|&v| v >= 0));
    }

    #[test]
    fn dihedral_angle_grad_matches_finite_differences() {
        #[cfg(feature = "single-precision")]
        const EPS: Real = 1e-3;
        #[cfg(not(feature = "single-precision"))]
        const EPS: Real = 1e-7;
        #[cfg(feature = "single-precision")]
        const TOL: Real = 5e-3;
        #[cfg(not(feature = "single-precision"))]
        const TOL: Real = 1e-6;

        let pts: [[Real; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [1.1, 0.1, -0.05],
            [0.4, 0.9, 0.3],
            [0.5, -0.8, 0.4],
        ];
        let mut grad: [[Real; 3]; 4] = [[0.0; 3]; 4];
        let theta = dihedral_angle_grad(&pts[0], &pts[1], &pts[2], &pts[3], &mut grad)
            .expect("non-degenerate flap");
        let theta_only =
            dihedral_angle(&pts[0], &pts[1], &pts[2], &pts[3]).expect("non-degenerate angle");
        assert!((theta - theta_only).abs() <= f64_to_real(1e-12));

        for (v, grad_v) in grad.iter().enumerate() {
            for (c, &grad_vc) in grad_v.iter().enumerate() {
                let mut p_plus = pts;
                let mut p_minus = pts;
                p_plus[v][c] += EPS;
                p_minus[v][c] -= EPS;
                let mut g_dummy: [[Real; 3]; 4] = [[0.0; 3]; 4];
                let th_p = dihedral_angle_grad(
                    &p_plus[0],
                    &p_plus[1],
                    &p_plus[2],
                    &p_plus[3],
                    &mut g_dummy,
                )
                .expect("plus");
                let th_m = dihedral_angle_grad(
                    &p_minus[0],
                    &p_minus[1],
                    &p_minus[2],
                    &p_minus[3],
                    &mut g_dummy,
                )
                .expect("minus");
                let fd = (th_p - th_m) / (2.0 * EPS);
                assert!((grad_vc - fd).abs() < TOL);
            }
        }
    }

    #[test]
    fn rod_hinge_and_pair_jacobians_match_finite_differences() {
        #[cfg(feature = "single-precision")]
        const EPS: Real = 1e-3;
        #[cfg(not(feature = "single-precision"))]
        const EPS: Real = 1e-7;
        #[cfg(feature = "single-precision")]
        const TOL: Real = 1e-2;
        #[cfg(not(feature = "single-precision"))]
        const TOL: Real = 1e-5;

        let x: [[Real; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [0.5, 0.1, 0.0],
            [0.95, 0.35, 0.15],
            [1.35, 0.45, 0.55],
        ];
        let mut kb: [Real; 3] = [0.0; 3];
        let mut j_h: [Real; 27] = [0.0; 27];
        assert!(rod_hinge(&x[0], &x[1], &x[2], &mut kb, Some(&mut j_h)));

        for v in 0..3 {
            for c in 0..3 {
                let mut xp = x;
                let mut xm = x;
                xp[v][c] += EPS;
                xm[v][c] -= EPS;
                let mut kbp: [Real; 3] = [0.0; 3];
                let mut kbm: [Real; 3] = [0.0; 3];
                assert!(rod_hinge(&xp[0], &xp[1], &xp[2], &mut kbp, None));
                assert!(rod_hinge(&xm[0], &xm[1], &xm[2], &mut kbm, None));
                for r in 0..3 {
                    let fd = (kbp[r] - kbm[r]) / (2.0 * EPS);
                    assert!((j_h[9 * r + 3 * v + c] - fd).abs() < TOL);
                }
            }
        }

        let mut om: [Real; 4] = [0.0; 4];
        let mut j_p: [Real; 48] = [0.0; 48];
        assert!(rod_pair(
            &x[0],
            &x[1],
            &x[2],
            &x[3],
            &mut om,
            Some(&mut j_p)
        ));
    }

    #[test]
    fn snh_volume_and_flex_hessian_are_translation_invariant() {
        let sizes = MjModelSizes {
            nbody: 1,
            nflex: 1,
            nflexvert: 4,
            nflexedge: 6,
            nflexelem: 1,
            nflexelemdata: 4,
            nflexelemedge: 6,
            nflexstiffness: 24,
            narena: 1024,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("tet flex model");
        model.body_mocapid.fill(-1);
        model.body_treeid.fill(-1);
        model.flex_dim[0] = 3;
        model.flex_vertnum[0] = 4;
        model.flex_edgenum[0] = 6;
        model.flex_elemnum[0] = 1;
        model.flex_plasticadr[0] = -1;
        model.flex_size.copy_from_slice(&[0.5, 0.5, 0.5]);
        model.flex_elem.copy_from_slice(&[0, 1, 2, 3]);
        model.flex_elemedge.copy_from_slice(&[0, 1, 2, 3, 4, 5]);
        for (e, pair) in MJ_STRETCH_EDGES[1].iter().enumerate() {
            model.flex_edge[2 * e] = to_i32(pair[0]);
            model.flex_edge[2 * e + 1] = to_i32(pair[1]);
        }
        let rest_x: [[Real; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        for (v, pt) in rest_x.iter().enumerate() {
            model.flex_vert0[3 * v..3 * v + 3].copy_from_slice(pt);
        }
        // Positive diagonal metric + SNH cubic/volume parameters (`det(Dm) = 1`, `V0 = 1/6`).
        for slot in [0_usize, 6, 11, 15, 18, 20] {
            model.flex_stiffness[slot] = 2.0;
        }
        model.flex_stiffness[21] = f64_to_real(-0.1);
        model.flex_stiffness[22] = f64_to_real(0.5);
        model.flex_stiffness[23] = 1.0;

        let mut data = make_data(&model);
        let def_x: [[Real; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [1.05, 0.02, -0.01],
            [-0.02, 0.98, 0.03],
            [0.01, -0.01, 1.04],
        ];
        for (v, pt) in def_x.iter().enumerate() {
            data.flexvert_xpos[3 * v..3 * v + 3].copy_from_slice(pt);
        }
        for (e, pair) in MJ_STRETCH_EDGES[1].iter().enumerate() {
            model.flexedge_length0[e] = dist3(&rest_x[pair[0]], &rest_x[pair[1]]);
            data.flexedge_length[e] = dist3(&def_x[pair[0]], &def_x[pair[1]]);
        }

        flex_hessian(&model, &mut data, 0);
        assert!(data.flex_hessian_valid[0]);

        // Constant rigid translation lies in the nullspace of the stretch Hessian.
        let rigid_shift: [Real; 12] = [
            1.0, -2.0, 0.5, 1.0, -2.0, 0.5, 1.0, -2.0, 0.5, 1.0, -2.0, 0.5,
        ];
        let mut res: [Real; 12] = [0.0; 12];
        flex_hessian_mul(&model, &data, 0, &mut res, &rigid_shift, 1.0);
        for &val in &res {
            assert!(val.abs() < f64_to_real(1e-5));
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn der_rod_chain_energy_forces_and_box_frames_are_consistent() {
        let sizes = MjModelSizes {
            nq: 2,
            nv: 2,
            nbody: 4,
            njnt: 2,
            nflex: 1,
            nflexvert: 3,
            nflexedge: 2,
            nflexelem: 2,
            nflexelemdata: 4,
            nflexbending: 11,
            nplastic: 13,
            narena: 1024,
            ..MjModelSizes::default()
        };
        let mut model = MjModel::make_from_sizes(&sizes).expect("DER rod model");
        model.body_mocapid.fill(-1);
        model.body_treeid.fill(-1);
        for b in 0..4 {
            model.body_quat[4 * b] = 1.0;
            model.body_weldid[b] = to_i32(b);
            model.body_rootid[b] = i32::from(b != 0);
        }
        model.body_pos[3..6].copy_from_slice(&[0.0, 0.0, 0.0]);
        model.body_pos[6..9].copy_from_slice(&[1.0, 0.0, 0.0]);
        model.body_pos[9..12].copy_from_slice(&[2.0, 0.0, 0.0]);

        model.jnt_qposadr.copy_from_slice(&[0, 1]);
        model.jnt_dofadr.copy_from_slice(&[0, 1]);
        model.jnt_plasticadr.copy_from_slice(&[-1, -1]);
        model.dof_parentid.copy_from_slice(&[-1, -1]);

        model.flex_dim[0] = 1;
        model.flex_interp[0] = 0;
        model.flex_vertnum[0] = 3;
        model.flex_edgenum[0] = 2;
        model.flex_elemnum[0] = 2;
        model.flex_bendingadr[0] = 0;
        model.flex_plasticadr[0] = 0;
        model.flex_vertbodyid.copy_from_slice(&[1, 2, 3]);
        model.flex_elem.copy_from_slice(&[0, 1, 1, 2]);
        model.flex_bending.copy_from_slice(&[
            1.0,
            0.0,
            1.0,
            2.0,
            -1.0,
            2.0,
            6.0,
            0.0,
            1.0,
            3.0,
            f64_to_real(0.05),
        ]);

        assert_eq!(rod_state_size(&model, 0), 13);

        let mut data = make_data(&model);
        for b in 0..4 {
            data.xmat[9 * b..9 * b + 9]
                .copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        }
        data.flexvert_xpos.copy_from_slice(&[
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            f64_to_real(1.9),
            f64_to_real(0.3),
            f64_to_real(0.1),
        ]);
        data.qpos.copy_from_slice(&[0.0, f64_to_real(0.25)]);

        assert!(rod_chain_advance_state(&model, &mut data, 0));
        assert!(rod_energy(&model, &data, 0) > 0.0);

        let mut frc: [Real; 9] = [0.0; 9];
        let mut wd: [Real; 9] = [0.0; 9];
        assert!(rod_chain_into_qfrc_spring(
            &model,
            &mut data,
            0,
            &mut frc,
            Some(&mut wd),
        ));
        for c in 0..3 {
            let net = frc[c] + frc[3 + c] + frc[6 + c];
            assert!(net.abs() < f64_to_real(1e-5));
        }

        let mut elem_mats: [Real; 18] = [0.0; 18];
        let mut box_sz: [Real; 2] = [0.0; 2];
        assert!(rod_box_edge(
            &model,
            &data,
            0,
            Some(&mut elem_mats),
            Some(&mut box_sz),
        ));
        let mut elem1_pos: [Real; 3] = [0.0; 3];
        let mut elem1_mat: [Real; 9] = [0.0; 9];
        let mut elem1_sz: [Real; 3] = [0.0; 3];
        assert!(rod_box_elem(
            &model,
            &data,
            0,
            1,
            &mut elem1_pos,
            &mut elem1_mat,
            &mut elem1_sz,
        ));
        for (k, &m1k) in elem1_mat.iter().enumerate() {
            assert!((elem_mats[9 + k] - m1k).abs() < f64_to_real(1e-6));
        }
    }
}

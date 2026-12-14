//! Flex elasticity, bending, Discrete Elastic Rod, coarse shell cage, and Finite Cell Method
//! (FCM) numerical kernels (`src/user/user_flexcomp.h` and `src/user/user_flexcomp.cc` port).
//!
//! Includes `D-FLEX-BEND-NONMANIFOLD`: rejects non-manifold 2D edges shared by three or more
//! triangles when constructing flap bending stencils.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::items_after_statements,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::struct_field_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity
)]

use std::collections::HashMap;

use mujoco_engine::core_util::{MJ_ROD_HINGE_SIZE, MJ_SHELL_BEND_SIZE};
use mujoco_engine::flex_util::flex_cage_topo;
use mujoco_types::{MJ_MINVAL, MJ_PI, real_to_f64};

use crate::defaults::SpecError;
use crate::mesh::eig3;
use crate::spec::{cross3, dot3, norm_vec};

/// Number of edges per simplex by dimension (`dim - 1` indexed: 1D -> 1, 2D -> 3, 3D -> 6).
pub(crate) const K_NUM_EDGES: [usize; 3] = [1, 3, 6];

/// Simplex local edge vertex pairs by dimension (`eledge[dim - 1][edge]`).
pub(crate) const ELEDGE: [[[i32; 2]; 6]; 3] = [
    [[0, 1], [-1, -1], [-1, -1], [-1, -1], [-1, -1], [-1, -1]],
    [[1, 2], [2, 0], [0, 1], [-1, -1], [-1, -1], [-1, -1]],
    [[0, 1], [1, 2], [2, 0], [2, 3], [0, 3], [1, 3]],
];

const TRI_EDGE: [[usize; 2]; 3] = [[1, 2], [2, 0], [0, 1]];
const TRI_FACE: [[usize; 2]; 3] = [[1, 2], [2, 0], [0, 1]];
const TRI_EDGE2FACE: [[usize; 2]; 3] = [[1, 2], [2, 0], [0, 1]];

const TET_FACE: [[usize; 3]; 4] = [[2, 1, 0], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
const TET_EDGE2FACE: [[usize; 2]; 6] = [[2, 3], [1, 3], [2, 1], [1, 0], [0, 2], [0, 3]];

/// Bend angle tolerance of a straight 1D flex vertex in the reference configuration.
const K_ROD_STRAIGHT_TOL: f64 = 1e-4;
/// Finite Cell Method (FCM) subcell quadrature subdivisions per axis.
pub(crate) const K_FCM_SUBDIV: usize = 2;
/// Minimum FCM quadrature multiplier alpha in void regions.
pub(crate) const K_FCM_ALPHA_MIN: f64 = 1e-6;
/// Minimum fraction of full-cell nodal mass assigned to nodes of active cut cells.
pub(crate) const K_FCM_MASS_MIN: f64 = 2e-2;
/// Relative cell core shrink margin for pruning tiny-cut sliver cells.
const K_SLIVER_MARGIN: f64 = 0.02;

#[inline]
fn minval() -> f64 {
    real_to_f64(MJ_MINVAL)
}

#[inline]
fn pi() -> f64 {
    real_to_f64(MJ_PI)
}

#[inline]
fn pt3(arr: &[f64], i: usize) -> [f64; 3] {
    [arr[3 * i], arr[3 * i + 1], arr[3 * i + 2]]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn mul_vec_mat_row(p: [f64; 3], mat: &[f64; 9]) -> [f64; 3] {
    [
        mat[0] * p[0] + mat[1] * p[1] + mat[2] * p[2],
        mat[3] * p[0] + mat[4] * p[1] + mat[5] * p[2],
        mat[6] * p[0] + mat[7] * p[1] + mat[8] * p[2],
    ]
}

/// Checked 3D grid size matching `mjuu_gridSize`.
#[must_use]
pub(crate) fn grid_size(count: [i32; 3]) -> Option<usize> {
    if count[0] < 0 || count[1] < 0 || count[2] < 0 {
        return None;
    }
    let prod = i64::from(count[0]) * i64::from(count[1]) * i64::from(count[2]);
    if prod > i64::from(i32::MAX) {
        return None;
    }
    Some(prod as usize)
}

// --------------------------- Nonlinear Elasticity (2D & 3D) --------------------------------------

/// Area of 2D triangle `(v0, v1, v2)` (`ComputeVolume<Stencil2D>`).
#[must_use]
pub(crate) fn compute_volume_2d(x: &[f64], v: &[i32]) -> f64 {
    let x0 = pt3(x, v[0] as usize);
    let x1 = pt3(x, v[1] as usize);
    let x2 = pt3(x, v[2] as usize);
    let mut nrm = cross3(sub3(x1, x0), sub3(x2, x0));
    norm_vec(&mut nrm) * 0.5
}

/// Signed volume of 3D tetrahedron `(v0, v1, v2, v3)` (`ComputeVolume<Stencil3D>`).
#[must_use]
pub(crate) fn compute_volume_3d(x: &[f64], v: &[i32]) -> f64 {
    let x0 = pt3(x, v[0] as usize);
    let x1 = pt3(x, v[1] as usize);
    let x2 = pt3(x, v[2] as usize);
    let x3 = pt3(x, v[3] as usize);
    let nrm = cross3(sub3(x1, x0), sub3(x2, x0));
    dot3(nrm, sub3(x3, x0)) / 6.0
}

fn metric_tensor<const NE: usize>(
    metric: &mut [f64],
    idx: usize,
    mu: f64,
    la: f64,
    basis: &[[f64; 9]; NE],
    stride: usize,
) {
    let mut tr_e = [0.0; NE];
    for e in 0..NE {
        tr_e[e] = basis[e][0] + basis[e][4] + basis[e][8];
    }

    let mut id = 0_usize;
    for ed1 in 0..NE {
        for ed2 in ed1..NE {
            let mut tr_ee = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    tr_ee += basis[ed1][3 * i + j] * basis[ed2][3 * j + i];
                }
            }
            metric[stride * idx + id] = mu * tr_ee + la * tr_e[ed2] * tr_e[ed1];
            id += 1;
        }
    }
}

fn compute_basis_2d(
    x: &[f64],
    v: &[i32],
    face_l: [usize; 2],
    face_r: [usize; 2],
    volume: f64,
) -> [f64; 9] {
    let xl0 = pt3(x, v[face_l[0]] as usize);
    let xl1 = pt3(x, v[face_l[1]] as usize);
    let xr0 = pt3(x, v[face_r[0]] as usize);
    let xr1 = pt3(x, v[face_r[1]] as usize);
    let edges_l = sub3(xl0, xl1);
    let edges_r = sub3(xr1, xr0);

    let mut normal = cross3(edges_r, edges_l);
    norm_vec(&mut normal);
    let basis_l = cross3(normal, edges_l);
    let basis_r = cross3(edges_r, normal);
    let denom = 8.0 * volume * volume;

    let mut basis = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            basis[3 * i + j] = (basis_l[i] * basis_r[j] + basis_r[i] * basis_l[j]) / denom;
        }
    }
    basis
}

fn compute_basis_3d(
    x: &[f64],
    v: &[i32],
    face_l: [usize; 3],
    face_r: [usize; 3],
    volume: f64,
) -> [f64; 9] {
    let xl0 = pt3(x, v[face_l[0]] as usize);
    let xl1 = pt3(x, v[face_l[1]] as usize);
    let xl2 = pt3(x, v[face_l[2]] as usize);
    let xr0 = pt3(x, v[face_r[0]] as usize);
    let xr1 = pt3(x, v[face_r[1]] as usize);
    let xr2 = pt3(x, v[face_r[2]] as usize);

    let normal_l = cross3(sub3(xl1, xl0), sub3(xl2, xl0));
    let normal_r = cross3(sub3(xr1, xr0), sub3(xr2, xr0));
    let denom = 72.0 * volume * volume;

    let mut basis = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            basis[3 * i + j] = (normal_l[i] * normal_r[j] + normal_r[i] * normal_l[j]) / denom;
        }
    }
    basis
}

/// Orthonormal in-plane material frame `(d1, d2)` from triangle texture coordinates
/// (`MaterialFrame2D`).
pub(crate) fn material_frame_2d(
    x: &[f64],
    v: &[i32],
    texcoord: &[f32],
    elemtexcoord: &[i32],
) -> Option<([f64; 3], [f64; 3])> {
    const K_MIN_SIN: f64 = 1e-6;
    let x0 = pt3(x, v[0] as usize);
    let x1 = pt3(x, v[1] as usize);
    let x2 = pt3(x, v[2] as usize);
    let e1 = sub3(x1, x0);
    let e2 = sub3(x2, x0);
    let normal = cross3(e1, e2);
    let area2 = dot3(normal, normal).sqrt();
    if !area2.is_finite() || area2 <= 0.0 {
        return None;
    }

    let t0 = [
        f64::from(texcoord[2 * elemtexcoord[0] as usize]),
        f64::from(texcoord[2 * elemtexcoord[0] as usize + 1]),
    ];
    let t1 = [
        f64::from(texcoord[2 * elemtexcoord[1] as usize]),
        f64::from(texcoord[2 * elemtexcoord[1] as usize + 1]),
    ];
    let t2 = [
        f64::from(texcoord[2 * elemtexcoord[2] as usize]),
        f64::from(texcoord[2 * elemtexcoord[2] as usize + 1]),
    ];
    let du1 = t1[0] - t0[0];
    let dv1 = t1[1] - t0[1];
    let du2 = t2[0] - t0[0];
    let dv2 = t2[1] - t0[1];

    let det = du1 * dv2 - du2 * dv1;
    let scale = (du1 * du1 + dv1 * dv1) * (du2 * du2 + dv2 * dv2);
    let thresh = K_MIN_SIN * K_MIN_SIN * scale;
    if !det.is_finite() || !thresh.is_finite() || det * det <= thresh {
        return None;
    }

    let sign = if det > 0.0 { 1.0 } else { -1.0 };
    let mut d1 = [
        sign * (dv2 * e1[0] - dv1 * e2[0]),
        sign * (dv2 * e1[1] - dv1 * e2[1]),
        sign * (dv2 * e1[2] - dv1 * e2[2]),
    ];
    let norm = dot3(d1, d1).sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return None;
    }
    for c in &mut d1 {
        *c /= norm;
    }
    let mut d2 = cross3(normal, d1);
    for c in &mut d2 {
        *c /= area2;
    }
    Some((d1, d2))
}

/// 2D triangle plane-stress `StVK` stretching metric (`ComputeStiffness<Stencil2D>`).
pub(crate) fn compute_stiffness_2d(
    stiffness: &mut [f64],
    body_pos: &[f64],
    v: &[i32],
    t: usize,
    young: f64,
    poisson: f64,
    thickness: f64,
    shear: f64,
    frame: Option<([f64; 3], [f64; 3])>,
) {
    let volume = compute_volume_2d(body_pos, v);
    let measure = volume.abs() * thickness;
    let mu = young / (2.0 * (1.0 + poisson));
    let lambda = young * poisson / (1.0 - poisson * poisson);
    let mu_k = mu * measure;
    let la_k = 0.5 * lambda * measure;

    let mut basis = [[0.0; 9]; 3];
    for e in 0..3 {
        basis[e] = compute_basis_2d(
            body_pos,
            v,
            TRI_FACE[TRI_EDGE2FACE[e][0]],
            TRI_FACE[TRI_EDGE2FACE[e][1]],
            volume,
        );
    }
    metric_tensor::<3>(stiffness, t, mu_k, la_k, &basis, 21);

    if shear > 0.0
        && let Some((d1, d2)) = frame
    {
        let mut q = [0.0; 3];
        for e in 0..3 {
            for i in 0..3 {
                for j in 0..3 {
                    q[e] += d1[i] * basis[e][3 * i + j] * d2[j];
                }
            }
        }
        let delta_g = 2.0 * (shear - mu) * measure;
        let mut id = 0_usize;
        for ed1 in 0..3 {
            for ed2 in ed1..3 {
                stiffness[21 * t + id] += delta_g * q[ed1] * q[ed2];
                id += 1;
            }
        }
    }
}

/// 3D tetrahedron `StVK` stretching metric (`ComputeStiffness<Stencil3D>`).
pub(crate) fn compute_stiffness_3d(
    stiffness: &mut [f64],
    body_pos: &[f64],
    v: &[i32],
    t: usize,
    young: f64,
    poisson: f64,
) {
    let volume = compute_volume_3d(body_pos, v);
    let measure = volume.abs();
    let mu = young / (2.0 * (1.0 + poisson));
    let lambda = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let mu_k = mu * measure;
    let la_k = 0.5 * lambda * measure;

    let mut basis = [[0.0; 9]; 6];
    for e in 0..6 {
        basis[e] = compute_basis_3d(
            body_pos,
            v,
            TET_FACE[TET_EDGE2FACE[e][0]],
            TET_FACE[TET_EDGE2FACE[e][1]],
            volume,
        );
    }
    metric_tensor::<6>(stiffness, t, mu_k, la_k, &basis, 24);
}

/// Ratio of smallest to largest eigenvalue of 2D triangle metric (`MetricEigenvalueRatio`).
#[must_use]
pub(crate) fn metric_eigenvalue_ratio(k: &[f64]) -> f64 {
    let mat = [k[0], k[1], k[2], k[1], k[3], k[4], k[2], k[4], k[5]];
    if mat.iter().any(|v| !v.is_finite()) {
        return 1.0;
    }
    let (eigval, _, _) = eig3(mat, 1e-12);
    let largest = eigval[0].max(eigval[1]).max(eigval[2]);
    if largest > 0.0 {
        eigval[0].min(eigval[1]).min(eigval[2]).max(0.0) / largest
    } else {
        1.0
    }
}

/// 3D Stable Neo-Hookean metric and cubic/volume coefficients (`ComputeSNH`).
pub(crate) fn compute_snh(
    stiffness: &mut [f64],
    body_pos: &[f64],
    v: &[i32],
    t: usize,
    young: f64,
    poisson: f64,
) {
    let volume = compute_volume_3d(body_pos, v);
    let mu = young / (2.0 * (1.0 + poisson));
    let lambda = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let volume0 = volume.abs();

    let mut basis = [[0.0; 9]; 6];
    for e in 0..6 {
        basis[e] = compute_basis_3d(
            body_pos,
            v,
            TET_FACE[TET_EDGE2FACE[e][0]],
            TET_FACE[TET_EDGE2FACE[e][1]],
            volume,
        );
    }
    metric_tensor::<6>(stiffness, t, mu * volume0, -mu * volume0, &basis, 24);
    stiffness[24 * t + 21] = -mu / (72.0 * volume0);
    stiffness[24 * t + 22] = volume0 * (lambda + 2.0 * mu) * 0.5;
    stiffness[24 * t + 23] = 1.0 / (6.0 * volume);
}

// --------------------------- 2D Flap Stencils & Shell Bending ------------------------------------

/// Interior/boundary edge flap stencil `[v0, v1, opp_left, opp_right]` (`StencilFlap`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StencilFlap {
    pub vertices: [i32; 4],
}

/// Build edge-to-opposite-vertex flap stencils for a 2D triangle mesh (`CreateFlapStencil`).
///
/// Enforces `D-FLEX-BEND-NONMANIFOLD`: when `reject_nonmanifold` is `true`, rejects any edge
/// shared by 3 or more triangles instead of silently overwriting `flap.vertices[3]`.
pub(crate) fn create_flap_stencil(
    simplex: &[i32],
    edgeidx: &[i32],
    reject_nonmanifold: bool,
) -> Result<Vec<StencilFlap>, SpecError> {
    let nt = simplex.len() / 3;
    let mut flaps: Vec<StencilFlap> = Vec::new();
    let mut edge_indices: HashMap<(i32, i32), usize> = HashMap::new();
    let mut edge_count: Vec<usize> = Vec::new();

    for t in 0..nt {
        let v = &simplex[3 * t..3 * t + 3];
        for e in 0..3 {
            let a = v[TRI_EDGE[e][0]];
            let b = v[TRI_EDGE[e][1]];
            let pair = if a < b { (a, b) } else { (b, a) };
            let opp = v[(TRI_EDGE[e][1] + 1) % 3];

            let eid = if let Some(&existing) = edge_indices.get(&pair) {
                edge_count[existing] += 1;
                if reject_nonmanifold && edge_count[existing] > 2 {
                    return Err(SpecError::new(format!(
                        "non-manifold bending edge ({}, {}) shared by {} triangles",
                        pair.0, pair.1, edge_count[existing]
                    )));
                }
                flaps[existing].vertices[3] = opp;
                existing
            } else {
                let ne = flaps.len();
                edge_indices.insert(pair, ne);
                edge_count.push(1);
                flaps.push(StencilFlap {
                    vertices: [pair.0, pair.1, opp, -1],
                });
                ne
            };

            if !edgeidx.is_empty() && eid as i32 != edgeidx[3 * t + e] {
                return Err(SpecError::new(
                    "edge indices do not match in CreateFlapStencil",
                ));
            }
        }
    }
    Ok(flaps)
}

/// Area-weighted dependent-normal Crouzeix-Raviart 2D shell bending (`ComputeShellBending`).
pub(crate) fn compute_shell_bending(
    pos: &[f64],
    elem: &[i32],
    edgeidx: &[i32],
    flaps: &[StencilFlap],
    rigidity: f64,
    poisson: f64,
) -> Vec<f64> {
    let ntri = elem.len() / 3;
    let nedge = flaps.len();
    let mv = minval();
    let mut bending = vec![0.0; nedge + MJ_SHELL_BEND_SIZE * ntri];

    let mut tri_area = vec![0.0; ntri];
    let mut tri_nrm = vec![0.0; 3 * ntri];
    for t in 0..ntri {
        let p0 = pt3(pos, elem[3 * t] as usize);
        let p1 = pt3(pos, elem[3 * t + 1] as usize);
        let p2 = pt3(pos, elem[3 * t + 2] as usize);
        let cr = cross3(sub3(p1, p0), sub3(p2, p0));
        let len = dot3(cr, cr).sqrt();
        if len > mv {
            tri_area[t] = 0.5 * len;
            tri_nrm[3 * t] = cr[0] / len;
            tri_nrm[3 * t + 1] = cr[1] / len;
            tri_nrm[3 * t + 2] = cr[2] / len;
        }
    }

    let mut edge_tris = vec![-1_i32; 2 * nedge];
    for t in 0..ntri {
        for k in 0..3 {
            let ei = edgeidx[3 * t + k] as usize;
            let opp = elem[3 * t + k];
            if flaps[ei].vertices[2] == opp && edge_tris[2 * ei] < 0 {
                edge_tris[2 * ei] = t as i32;
            } else if flaps[ei].vertices[3] == opp && edge_tris[2 * ei + 1] < 0 {
                edge_tris[2 * ei + 1] = t as i32;
            }
        }
    }

    // Rest dihedral angles.
    for e in 0..nedge {
        let v = flaps[e].vertices;
        if v[3] < 0 {
            continue;
        }
        let x0 = pt3(pos, v[0] as usize);
        let x1 = pt3(pos, v[1] as usize);
        let x2 = pt3(pos, v[2] as usize);
        let x3 = pt3(pos, v[3] as usize);
        let e0 = sub3(x1, x0);
        let e1 = sub3(x2, x0);
        let e2 = sub3(x3, x0);
        let n1 = cross3(e0, e1);
        let n2 = cross3(e2, e0);
        let l2 = dot3(e0, e0);
        let n1_sq = dot3(n1, n1);
        let n2_sq = dot3(n2, n2);
        let mv2 = mv * mv;
        if l2 <= mv2 || n1_sq <= mv2 || n2_sq <= mv2 {
            continue;
        }
        let n1xn2 = cross3(n1, n2);
        let s = dot3(n1xn2, e0) / l2.sqrt();
        let c = dot3(n1, n2);
        let th0 = s.atan2(c);
        if th0.is_finite() {
            bending[e] = th0;
        }
    }

    // Per-triangle 3x3 SPD bending stiffness M_T = A_T * B_T^T * C_bend * B_T.
    for t in 0..ntri {
        let area_t = tri_area[t];
        if area_t <= mv {
            continue;
        }
        let p0 = pt3(pos, elem[3 * t] as usize);
        let p1 = pt3(pos, elem[3 * t + 1] as usize);
        let p2 = pt3(pos, elem[3 * t + 2] as usize);

        let mut u_hat = sub3(p1, p0);
        let u_len = dot3(u_hat, u_hat).sqrt();
        if u_len <= mv {
            continue;
        }
        u_hat[0] /= u_len;
        u_hat[1] /= u_len;
        u_hat[2] /= u_len;
        let n_hat = pt3(&tri_nrm, t);
        let v_hat = cross3(n_hat, u_hat);

        let dp2 = sub3(p2, p0);
        let pts_2d = [
            [0.0, 0.0],
            [u_len, 0.0],
            [dot3(dp2, u_hat), dot3(dp2, v_hat)],
        ];

        let mut bmat = [[0.0; 3]; 3];
        for k in 0..3 {
            let ei = edgeidx[3 * t + k] as usize;
            if flaps[ei].vertices[3] < 0 {
                continue;
            }
            let side = if edge_tris[2 * ei] == t as i32 {
                0
            } else if edge_tris[2 * ei + 1] == t as i32 {
                1
            } else {
                continue;
            };
            let t_other = edge_tris[2 * ei + (1 - side)];
            if t_other < 0 {
                continue;
            }
            let area_sum = area_t + tri_area[t_other as usize];
            if area_sum <= mv {
                continue;
            }

            let a_l = ELEDGE[1][k][0] as usize;
            let b_l = ELEDGE[1][k][1] as usize;
            let ex = pts_2d[b_l][0] - pts_2d[a_l][0];
            let ey = pts_2d[b_l][1] - pts_2d[a_l][1];
            let lk = ex.hypot(ey);
            if lk <= mv {
                continue;
            }
            let nu_u = ey / lk;
            let nu_v = -ex / lk;

            let fv = flaps[ei].vertices;
            let fx0 = pt3(pos, fv[0] as usize);
            let fx1 = pt3(pos, fv[1] as usize);
            let fe0 = sub3(fx1, fx0);
            let n_flap = if side == 0 {
                let fx2 = pt3(pos, fv[2] as usize);
                cross3(fe0, sub3(fx2, fx0))
            } else {
                let fx3 = pt3(pos, fv[3] as usize);
                cross3(sub3(fx3, fx0), fe0)
            };
            let sgn = if dot3(n_hat, n_flap) >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let coeff = sgn * lk / area_sum;
            bmat[0][k] = coeff * nu_u * nu_u;
            bmat[1][k] = coeff * nu_v * nu_v;
            bmat[2][k] = coeff * nu_u * nu_v;
        }

        let mut mpack = [0.0; 6];
        let scale = area_t * rigidity;
        let mut idx = 0_usize;
        let mut ok = true;
        for i in 0..3 {
            for j in i..3 {
                let val = scale
                    * (bmat[0][i] * bmat[0][j]
                        + bmat[1][i] * bmat[1][j]
                        + poisson * (bmat[0][i] * bmat[1][j] + bmat[1][i] * bmat[0][j])
                        + 2.0 * (1.0 - poisson) * bmat[2][i] * bmat[2][j]);
                if !val.is_finite() {
                    ok = false;
                }
                mpack[idx] = val;
                idx += 1;
            }
        }
        if ok {
            let off = nedge + MJ_SHELL_BEND_SIZE * t;
            bending[off..off + 6].copy_from_slice(&mpack);
        }
    }
    bending
}

// --------------------------- 1D Discrete Elastic Rods (DER) --------------------------------------

/// Extract ordered vertices of a single connected open 1D chain of `>= 2` edges
/// (`ExtractOpenRodChain`).
#[must_use]
pub(crate) fn extract_open_rod_chain(
    nvert: usize,
    edges: &[(i32, i32)],
    preferred_start: i32,
) -> Option<Vec<i32>> {
    let nedge = edges.len();
    if nedge < 2 || nvert < 3 {
        return None;
    }
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); nvert];
    for &(u, v) in edges {
        if u < 0 || (u as usize) >= nvert || v < 0 || (v as usize) >= nvert || u == v {
            return None;
        }
        neighbors[u as usize].push(v as usize);
        neighbors[v as usize].push(u as usize);
    }

    let mut end0: Option<usize> = None;
    let mut end1: Option<usize> = None;
    for (v, nb) in neighbors.iter().enumerate() {
        if nb.len() > 2 {
            return None;
        }
        if nb.len() == 1 {
            if end0.is_none() {
                end0 = Some(v);
            } else if end1.is_none() {
                end1 = Some(v);
            } else {
                return None;
            }
        }
    }
    let (e0, e1) = (end0?, end1?);
    let start = if preferred_start >= 0
        && (preferred_start as usize == e0 || preferred_start as usize == e1)
    {
        preferred_start as usize
    } else {
        e0
    };

    let mut chain = Vec::with_capacity(nedge + 1);
    let mut prev = usize::MAX;
    let mut curr = start;
    for step in 0..=nedge {
        chain.push(curr as i32);
        if step == nedge {
            break;
        }
        let next = neighbors[curr].iter().copied().find(|&nb| nb != prev)?;
        prev = curr;
        curr = next;
    }
    (chain.len() == nedge + 1).then_some(chain)
}

/// Extract ordered vertices of an open 1D chain from element endpoint list
/// (`ExtractOpenRodChainElem`).
#[must_use]
pub(crate) fn extract_open_rod_chain_elem(nvert: usize, elem: &[i32]) -> Option<Vec<i32>> {
    if elem.len() < 4 || !elem.len().is_multiple_of(2) {
        return None;
    }
    let mut edges: Vec<(i32, i32)> = Vec::with_capacity(elem.len() / 2);
    for chunk in elem.chunks_exact(2) {
        let pair = if chunk[0] < chunk[1] {
            (chunk[0], chunk[1])
        } else {
            (chunk[1], chunk[0])
        };
        if !edges.contains(&pair) {
            edges.push(pair);
        }
    }
    extract_open_rod_chain(nvert, &edges, elem[0])
}

/// Curvature binormal `kb = 2 (e0 x e1) / (|e0||e1| + e0.e1)` (`RodCurvatureBinormal`).
pub(crate) fn rod_curvature_binormal(
    xa: [f64; 3],
    xv: [f64; 3],
    xb: [f64; 3],
) -> Option<([f64; 3], f64, f64)> {
    let mv = minval();
    let e0 = sub3(xv, xa);
    let e1 = sub3(xb, xv);
    let l0 = dot3(e0, e0).sqrt();
    let l1 = dot3(e1, e1).sqrt();
    let denom = l0 * l1 + dot3(e0, e1);
    if l0 < mv || l1 < mv || denom < mv {
        return None;
    }
    let cr = cross3(e0, e1);
    let scl = 2.0 / denom;
    Some(([scl * cr[0], scl * cr[1], scl * cr[2]], l0, l1))
}

/// Compute 1D rod bending and torsion data (`ComputeRodBending`).
///
/// Returns `Ok(bending)` on success, or `Err(bad_vertex_id)` when a hinge is degenerate.
pub(crate) fn compute_rod_bending(
    pos: &[f64],
    nvert: usize,
    edges: &[(i32, i32)],
    ei1: f64,
    ei2: f64,
    gj: f64,
    psi0: f64,
    der_chain: bool,
    preferred_start: i32,
) -> Result<Vec<f64>, i32> {
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); nvert];
    for &(u, v) in edges {
        neighbors[u as usize].push(v as usize);
        neighbors[v as usize].push(u as usize);
    }

    let mut stiffness = vec![0.0; nvert];
    let mut dstiffness = vec![0.0; nvert];
    let mut torsion = vec![0.0; nvert];
    let mut curvature = vec![0.0; nvert];

    for v in 0..nvert {
        if neighbors[v].len() != 2 {
            continue;
        }
        let xa = pt3(pos, neighbors[v][0]);
        let xv = pt3(pos, v);
        let xb = pt3(pos, neighbors[v][1]);
        let Some((kb, l0, l1)) = rod_curvature_binormal(xa, xv, xb) else {
            return Err(v as i32);
        };
        stiffness[v] = ei1 / (l0 + l1);
        dstiffness[v] = (ei2 - ei1) / (l0 + l1);
        torsion[v] = gj / (l0 + l1);
        let norm = dot3(kb, kb).sqrt();
        if norm > K_ROD_STRAIGHT_TOL {
            curvature[v] = norm;
        }
    }

    if der_chain && let Some(chain_verts) = extract_open_rod_chain(nvert, edges, preferred_start) {
        let nhinge = chain_verts.len().saturating_sub(2);
        let mut bending = Vec::with_capacity(1 + MJ_ROD_HINGE_SIZE * nhinge);
        bending.push(0.0);
        for h in 0..nhinge {
            let v = chain_verts[h + 1] as usize;
            bending.extend_from_slice(&[
                f64::from(chain_verts[h]),
                v as f64,
                f64::from(chain_verts[h + 2]),
                -1.0,
                stiffness[v],
                dstiffness[v],
                curvature[v],
                -1.0,
                torsion[v],
                psi0,
            ]);
            bending[0] += 1.0;
        }
        return Ok(bending);
    }

    let mut npair = vec![0_usize; nvert];
    if ei1 == ei2 && psi0 == 0.0 {
        for &(u, v) in edges {
            if curvature[u as usize] > 0.0 && curvature[v as usize] > 0.0 {
                npair[u as usize] += 1;
                npair[v as usize] += 1;
            }
        }
    }

    let mut bending = vec![0.0];
    if ei1 == ei2 && psi0 == 0.0 {
        for &(e0, e1) in edges {
            let v1 = e0 as usize;
            let v2 = e1 as usize;
            if curvature[v1] == 0.0 || curvature[v2] == 0.0 {
                continue;
            }
            let v0 = if neighbors[v1][0] == v2 {
                neighbors[v1][1]
            } else {
                neighbors[v1][0]
            };
            let v3 = if neighbors[v2][0] == v1 {
                neighbors[v2][1]
            } else {
                neighbors[v2][0]
            };
            let Some((kb1, _, l1)) =
                rod_curvature_binormal(pt3(pos, v0), pt3(pos, v1), pt3(pos, v2))
            else {
                return Err(v1 as i32);
            };
            let Some((kb2, _, _)) =
                rod_curvature_binormal(pt3(pos, v1), pt3(pos, v2), pt3(pos, v3))
            else {
                return Err(v2 as i32);
            };
            let mut t = sub3(pt3(pos, v2), pt3(pos, v1));
            norm_vec(&mut t);
            let r0a = curvature[v1];
            let r0b = curvature[v2];
            let cr = cross3(kb1, kb2);
            let cos_dphi0 = dot3(kb1, kb2) / (r0a * r0b);
            let sin_dphi0 = dot3(cr, t) / (r0a * r0b);
            let kt = gj / (2.0 * l1);
            bending.extend_from_slice(&[
                v0 as f64,
                v1 as f64,
                v2 as f64,
                v3 as f64,
                stiffness[v1] / (npair[v1] as f64),
                stiffness[v2] / (npair[v2] as f64),
                r0a,
                r0b,
                kt * cos_dphi0,
                kt * sin_dphi0,
            ]);
            bending[0] += 1.0;
        }
    }

    for v in 0..nvert {
        if neighbors[v].len() != 2 || npair[v] > 0 {
            continue;
        }
        bending.extend_from_slice(&[
            neighbors[v][0] as f64,
            v as f64,
            neighbors[v][1] as f64,
            -1.0,
            stiffness[v],
            dstiffness[v],
            curvature[v],
            -1.0,
            torsion[v],
            psi0,
        ]);
        bending[0] += 1.0;
    }

    Ok(bending)
}

// --------------------------- Coarse Shell Cage & Closest-Point BVH -------------------------------

/// Exact closest point on triangle `(a, b, c)` to query point `p` (Ericson, RTCD 5.1.5).
#[must_use]
pub(crate) fn closest_point_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> [f64; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom > 0.0 { d1 / denom } else { 0.0 };
        return [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom > 0.0 { d2 / denom } else { 0.0 };
        return [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom > 0.0 { (d4 - d3) / denom } else { 0.0 };
        return [
            b[0] + w * (c[0] - b[0]),
            b[1] + w * (c[1] - b[1]),
            b[2] + w * (c[2] - b[2]),
        ];
    }

    let sum = va + vb + vc;
    if sum <= 0.0 {
        return a;
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    [
        a[0] + v * ab[0] + w * ac[0],
        a[1] + v * ab[1] + w * ac[1],
        a[2] + v * ab[2] + w * ac[2],
    ]
}

#[derive(Clone, Debug)]
struct ShellBvhNode {
    bmin: [f64; 3],
    bmax: [f64; 3],
    left: i32,
    right: i32,
    start: usize,
    count: usize,
}

/// Lightweight median-split triangle BVH for closest-point queries (`ShellTriBVH`).
pub(crate) struct ShellTriBvh<'a> {
    verts: &'a [f64],
    tris: &'a [i32],
    order: Vec<usize>,
    nodes: Vec<ShellBvhNode>,
}

impl<'a> ShellTriBvh<'a> {
    pub(crate) fn build(verts: &'a [f64], tris: &'a [i32], ntri: usize, min_area2: f64) -> Self {
        let mut order = Vec::with_capacity(ntri);
        if min_area2 > 0.0 {
            let min_n2 = min_area2 * min_area2;
            for i in 0..ntri {
                let p0 = pt3(verts, tris[3 * i] as usize);
                let p1 = pt3(verts, tris[3 * i + 1] as usize);
                let p2 = pt3(verts, tris[3 * i + 2] as usize);
                let nrm = cross3(sub3(p1, p0), sub3(p2, p0));
                if dot3(nrm, nrm) > min_n2 {
                    order.push(i);
                }
            }
        }
        if order.is_empty() {
            order.extend(0..ntri);
        }
        let nkeep = order.len();
        let mut bvh = Self {
            verts,
            tris,
            order,
            nodes: Vec::with_capacity(2 * nkeep.max(1)),
        };
        if nkeep > 0 {
            bvh.build_rec(0, nkeep);
        }
        bvh
    }

    fn build_rec(&mut self, start: usize, count: usize) -> i32 {
        let id = self.nodes.len();
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for i in start..start + count {
            let ti = self.order[i];
            for k in 0..3 {
                let p = pt3(self.verts, self.tris[3 * ti + k] as usize);
                for a in 0..3 {
                    bmin[a] = bmin[a].min(p[a]);
                    bmax[a] = bmax[a].max(p[a]);
                }
            }
        }
        self.nodes.push(ShellBvhNode {
            bmin,
            bmax,
            left: -1,
            right: -1,
            start: 0,
            count: 0,
        });
        if count <= 8 {
            self.nodes[id].start = start;
            self.nodes[id].count = count;
            return id as i32;
        }
        let ext0 = bmax[0] - bmin[0];
        let ext1 = bmax[1] - bmin[1];
        let ext2 = bmax[2] - bmin[2];
        let axis = if ext1 > ext0 && ext1 >= ext2 {
            1
        } else if ext2 > ext0 && ext2 > ext1 {
            2
        } else {
            0
        };
        let mid = count / 2;
        let verts = self.verts;
        let tris = self.tris;
        self.order[start..start + count].select_nth_unstable_by(mid, |&a, &b| {
            let ca = verts[3 * tris[3 * a] as usize + axis]
                + verts[3 * tris[3 * a + 1] as usize + axis]
                + verts[3 * tris[3 * a + 2] as usize + axis];
            let cb = verts[3 * tris[3 * b] as usize + axis]
                + verts[3 * tris[3 * b + 1] as usize + axis]
                + verts[3 * tris[3 * b + 2] as usize + axis];
            if ca == cb {
                a.cmp(&b)
            } else {
                ca.total_cmp(&cb)
            }
        });
        let left = self.build_rec(start, mid);
        let right = self.build_rec(start + mid, count - mid);
        self.nodes[id].left = left;
        self.nodes[id].right = right;
        id as i32
    }

    fn box_dist2(p: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> f64 {
        let mut d2 = 0.0;
        for a in 0..3 {
            if p[a] < bmin[a] {
                let d = bmin[a] - p[a];
                d2 += d * d;
            } else if p[a] > bmax[a] {
                let d = p[a] - bmax[a];
                d2 += d * d;
            }
        }
        d2
    }

    pub(crate) fn closest_point(&self, p: [f64; 3]) -> (f64, [f64; 3], i32) {
        let mut best_d2 = f64::INFINITY;
        let mut best_tri = 0_i32;
        let mut out = [0.0; 3];
        if self.nodes.is_empty() {
            return (best_d2, out, -1);
        }
        let lex_less = |a: [f64; 3], b: [f64; 3]| -> bool {
            for k in 0..3 {
                if (a[k] - b[k]).abs() > 1e-12 {
                    return a[k] < b[k];
                }
            }
            false
        };
        let mut stack = [0_usize; 64];
        let mut sp = 1_usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let nd = &self.nodes[stack[sp]];
            let eps = if best_d2.is_finite() {
                1e-12 * best_d2 + 1e-24
            } else {
                0.0
            };
            if Self::box_dist2(p, nd.bmin, nd.bmax) > best_d2 + eps {
                continue;
            }
            if nd.count > 0 {
                for i in nd.start..nd.start + nd.count {
                    let ti = self.order[i];
                    let q = closest_point_on_triangle(
                        p,
                        pt3(self.verts, self.tris[3 * ti] as usize),
                        pt3(self.verts, self.tris[3 * ti + 1] as usize),
                        pt3(self.verts, self.tris[3 * ti + 2] as usize),
                    );
                    let d = sub3(p, q);
                    let d2 = dot3(d, d);
                    let eps_i = if best_d2.is_finite() {
                        1e-12 * best_d2 + 1e-24
                    } else {
                        0.0
                    };
                    if d2 < best_d2 - eps_i {
                        best_d2 = d2;
                        best_tri = ti as i32;
                        out = q;
                    } else if d2 <= best_d2 + eps_i {
                        if lex_less(q, out) || (!lex_less(out, q) && (ti as i32) < best_tri) {
                            best_tri = ti as i32;
                            out = q;
                        }
                        if d2 < best_d2 {
                            best_d2 = d2;
                        }
                    }
                }
            } else {
                let left = nd.left as usize;
                let right = nd.right as usize;
                let dl = Self::box_dist2(p, self.nodes[left].bmin, self.nodes[left].bmax);
                let dr = Self::box_dist2(p, self.nodes[right].bmin, self.nodes[right].bmax);
                if dl < dr {
                    if dr <= best_d2 + eps && sp < 64 {
                        stack[sp] = right;
                        sp += 1;
                    }
                    if dl <= best_d2 + eps && sp < 64 {
                        stack[sp] = left;
                        sp += 1;
                    }
                } else {
                    if dl <= best_d2 + eps && sp < 64 {
                        stack[sp] = left;
                        sp += 1;
                    }
                    if dr <= best_d2 + eps && sp < 64 {
                        stack[sp] = right;
                        sp += 1;
                    }
                }
            }
        }
        (best_d2.sqrt(), out, best_tri)
    }
}

/// Number of boundary nodes on an `(nx, ny, nz)` box surface grid (`BoxSurfaceNodeCount`).
#[must_use]
pub(crate) fn box_surface_node_count(nx: i32, ny: i32, nz: i32) -> Option<usize> {
    if nx < 2 || ny < 2 || nz < 2 {
        return None;
    }
    let ex = i64::from(nx - 1);
    let ey = i64::from(ny - 1);
    let ez = i64::from(nz - 1);
    let nq = 2 * (ex * ey + ey * ez + ex * ez);
    let nn = nq + 2;
    if nn > i64::from(i32::MAX) {
        return None;
    }
    Some(nn as usize)
}

/// Canonical 6-face outward-oriented quads and grid-to-cage map (`BuildBoxSurfaceQuads`).
pub(crate) fn build_box_surface_quads(
    nx: usize,
    ny: usize,
    nz: usize,
) -> (Vec<i32>, Vec<[usize; 4]>) {
    let mut grid_to_cage = vec![-1_i32; nx * ny * nz];
    let mut nc = 0_i32;
    for gi in 0..nx {
        for gj in 0..ny {
            for gk in 0..nz {
                if gi == 0 || gi == nx - 1 || gj == 0 || gj == ny - 1 || gk == 0 || gk == nz - 1 {
                    grid_to_cage[(gi * ny + gj) * nz + gk] = nc;
                    nc += 1;
                }
            }
        }
    }
    let cid = |i: usize, j: usize, k: usize| grid_to_cage[(i * ny + j) * nz + k] as usize;
    let mut quads =
        Vec::with_capacity(2 * ((nx - 1) * (ny - 1) + (ny - 1) * (nz - 1) + (nx - 1) * (nz - 1)));
    for j in 0..ny - 1 {
        for k in 0..nz - 1 {
            quads.push([
                cid(0, j, k),
                cid(0, j, k + 1),
                cid(0, j + 1, k + 1),
                cid(0, j + 1, k),
            ]);
            quads.push([
                cid(nx - 1, j, k),
                cid(nx - 1, j + 1, k),
                cid(nx - 1, j + 1, k + 1),
                cid(nx - 1, j, k + 1),
            ]);
        }
    }
    for i in 0..nx - 1 {
        for k in 0..nz - 1 {
            quads.push([
                cid(i, 0, k),
                cid(i + 1, 0, k),
                cid(i + 1, 0, k + 1),
                cid(i, 0, k + 1),
            ]);
            quads.push([
                cid(i, ny - 1, k),
                cid(i, ny - 1, k + 1),
                cid(i + 1, ny - 1, k + 1),
                cid(i + 1, ny - 1, k),
            ]);
        }
    }
    for i in 0..nx - 1 {
        for j in 0..ny - 1 {
            quads.push([
                cid(i, j, 0),
                cid(i, j + 1, 0),
                cid(i + 1, j + 1, 0),
                cid(i + 1, j, 0),
            ]);
            quads.push([
                cid(i, j, nz - 1),
                cid(i + 1, j, nz - 1),
                cid(i + 1, j + 1, nz - 1),
                cid(i, j + 1, nz - 1),
            ]);
        }
    }
    (grid_to_cage, quads)
}

/// Extract boundary surface triangles from `dim=2` triangles or `dim=3` tetrahedra
/// (`ExtractBoundaryTriangles`).
pub(crate) fn extract_boundary_triangles(dim: i32, elem: &[i32]) -> Vec<i32> {
    if dim == 2 {
        return elem.to_vec();
    }
    if dim != 3 {
        return Vec::new();
    }
    const K_TET_FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let mut counts: HashMap<[i32; 3], (usize, [i32; 3])> = HashMap::new();
    let ntet = elem.len() / 4;
    for t in 0..ntet {
        let v = &elem[4 * t..4 * t + 4];
        for face in K_TET_FACES {
            let a = v[face[0]];
            let b = v[face[1]];
            let c = v[face[2]];
            let mut key = [a, b, c];
            key.sort_unstable();
            counts
                .entry(key)
                .and_modify(|e| e.0 += 1)
                .or_insert((1, [a, b, c]));
        }
    }
    let mut tris = Vec::new();
    for (cnt, tri) in counts.into_values() {
        if cnt == 1 {
            tris.extend_from_slice(&tri);
        }
    }
    tris
}

/// Shrink-wrap box surface cage onto input mesh boundary (`ShrinkWrapCage`).
pub(crate) fn shrink_wrap_cage(
    nx: usize,
    ny: usize,
    nz: usize,
    minmax: [f64; 6],
    surf_verts: &[f64],
    surf_tris: &[i32],
) -> (Vec<f64>, Vec<[usize; 4]>, Vec<i32>) {
    let Some(nc) = box_surface_node_count(nx as i32, ny as i32, nz as i32) else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    let (grid_to_cage, cage_quads) = build_box_surface_quads(nx, ny, nz);
    let mut cage_pos = vec![0.0; 3 * nc];
    for gi in 0..nx {
        for gj in 0..ny {
            for gk in 0..nz {
                let c = grid_to_cage[(gi * ny + gj) * nz + gk];
                if c < 0 {
                    continue;
                }
                let cu = c as usize;
                let s = gi as f64 / (nx - 1) as f64;
                let t = gj as f64 / (ny - 1) as f64;
                let u = gk as f64 / (nz - 1) as f64;
                cage_pos[3 * cu] = minmax[0] + s * (minmax[3] - minmax[0]);
                cage_pos[3 * cu + 1] = minmax[1] + t * (minmax[4] - minmax[1]);
                cage_pos[3 * cu + 2] = minmax[2] + u * (minmax[5] - minmax[2]);
            }
        }
    }
    let ntri = surf_tris.len() / 3;
    if ntri == 0 {
        return (cage_pos, cage_quads, grid_to_cage);
    }
    let dx = minmax[3] - minmax[0];
    let dy = minmax[4] - minmax[1];
    let dz = minmax[5] - minmax[2];
    let diag = (dx * dx + dy * dy + dz * dz).sqrt();
    if diag <= minval() {
        return (cage_pos, cage_quads, grid_to_cage);
    }

    let bvh = ShellTriBvh::build(surf_verts, surf_tris, ntri, 0.0);
    let mut max_init_dist = 0.0_f64;
    for c in 0..nc {
        let (d, _, _) = bvh.closest_point(pt3(&cage_pos, c));
        max_init_dist = max_init_dist.max(d);
    }
    if max_init_dist <= 1e-9 * diag {
        return (cage_pos, cage_quads, grid_to_cage);
    }

    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); nc];
    for q in &cage_quads {
        for k in 0..4 {
            let a = q[k];
            let b = q[(k + 1) & 3];
            if !nbrs[a].contains(&b) {
                nbrs[a].push(b);
            }
            if !nbrs[b].contains(&a) {
                nbrs[b].push(a);
            }
        }
    }

    let mut normals = vec![0.0; 3 * nc];
    let mut next_pos = vec![0.0; 3 * nc];
    let neighbor_delta = |c: usize, pos_arr: &[f64]| -> [f64; 3] {
        let pc = pt3(pos_arr, c);
        let mut avg = [0.0; 3];
        for &nb in &nbrs[c] {
            avg[0] += pos_arr[3 * nb];
            avg[1] += pos_arr[3 * nb + 1];
            avg[2] += pos_arr[3 * nb + 2];
        }
        let inv = if nbrs[c].is_empty() {
            0.0
        } else {
            1.0 / nbrs[c].len() as f64
        };
        [
            avg[0] * inv - pc[0],
            avg[1] * inv - pc[1],
            avg[2] * inv - pc[2],
        ]
    };

    const K_NUM_ITERS: usize = 20;
    for iter in 0..K_NUM_ITERS {
        for c in 0..nc {
            let (_, q, _) = bvh.closest_point(pt3(&cage_pos, c));
            cage_pos[3 * c..3 * c + 3].copy_from_slice(&q);
        }
        if iter >= K_NUM_ITERS - 2 {
            continue;
        }
        normals.fill(0.0);
        for q in &cage_quads {
            let p0 = pt3(&cage_pos, q[0]);
            let p1 = pt3(&cage_pos, q[1]);
            let p2 = pt3(&cage_pos, q[2]);
            let p3 = pt3(&cage_pos, q[3]);
            let fnrm = cross3(sub3(p2, p0), sub3(p3, p1));
            for &idx in q {
                normals[3 * idx] += fnrm[0];
                normals[3 * idx + 1] += fnrm[1];
                normals[3 * idx + 2] += fnrm[2];
            }
        }
        for c in 0..nc {
            let nrm = pt3(&normals, c);
            let nlen = dot3(nrm, nrm).sqrt();
            let pc = pt3(&cage_pos, c);
            let mut d = neighbor_delta(c, &cage_pos);
            if nlen > 1e-12 {
                let nh = [nrm[0] / nlen, nrm[1] / nlen, nrm[2] / nlen];
                let dn = dot3(d, nh);
                d[0] -= dn * nh[0];
                d[1] -= dn * nh[1];
                d[2] -= dn * nh[2];
            }
            next_pos[3 * c] = pc[0] + 0.25 * d[0];
            next_pos[3 * c + 1] = pc[1] + 0.25 * d[1];
            next_pos[3 * c + 2] = pc[2] + 0.25 * d[2];
        }
        core::mem::swap(&mut cage_pos, &mut next_pos);
    }

    let min_edge = 1e-2 * diag / (nx.max(ny).max(nz) as f64);
    let min_edge2 = min_edge * min_edge;
    for _ in 0..10 {
        let mut any_short = false;
        next_pos.copy_from_slice(&cage_pos);
        for c in 0..nc {
            let pc = pt3(&cage_pos, c);
            let short_edge = nbrs[c].iter().any(|&nb| {
                let diff = sub3(pt3(&cage_pos, nb), pc);
                dot3(diff, diff) < min_edge2
            });
            if !short_edge {
                continue;
            }
            any_short = true;
            let d = neighbor_delta(c, &cage_pos);
            next_pos[3 * c] = pc[0] + 0.25 * d[0];
            next_pos[3 * c + 1] = pc[1] + 0.25 * d[1];
            next_pos[3 * c + 2] = pc[2] + 0.25 * d[2];
        }
        if !any_short {
            break;
        }
        core::mem::swap(&mut cage_pos, &mut next_pos);
    }

    (cage_pos, cage_quads, grid_to_cage)
}

/// Triangulated coarse shell cage outputs (`TriangulateCage`).
pub(crate) struct TriangulatedCage {
    pub cage_diag: Vec<bool>,
    pub cage_elem: Vec<i32>,
    pub cage_elemedge: Vec<i32>,
    pub flaps: Vec<StencilFlap>,
    pub tri_quad_id: Vec<usize>,
}

/// Triangulate shrink-wrapped box-surface quads along shorter diagonals (`TriangulateCage`).
pub(crate) fn triangulate_cage(
    cellnum: [i32; 3],
    cage_pos: &[f64],
    cage_quads: &[[usize; 4]],
) -> TriangulatedCage {
    let nq = cage_quads.len();
    let mut cage_diag = vec![false; nq];
    let mut tri_quad_id = Vec::with_capacity(2 * nq);
    for (qi, q) in cage_quads.iter().enumerate() {
        let p0 = pt3(cage_pos, q[0]);
        let p1 = pt3(cage_pos, q[1]);
        let p2 = pt3(cage_pos, q[2]);
        let p3 = pt3(cage_pos, q[3]);
        let v02 = sub3(p2, p0);
        let v13 = sub3(p3, p1);
        let d02 = dot3(v02, v02);
        let d13 = dot3(v13, v13);
        cage_diag[qi] = d02 > d13 + 1e-12 * d02.max(d13).max(1.0);
        tri_quad_id.push(qi);
        tri_quad_id.push(qi);
    }

    let topo = flex_cage_topo(&cellnum, &cage_diag, true);
    let nedge = topo.edge.len() / 2;
    let mut flaps = Vec::with_capacity(nedge);
    for e in 0..nedge {
        flaps.push(StencilFlap {
            vertices: [
                topo.edge[2 * e],
                topo.edge[2 * e + 1],
                topo.edgeflap[2 * e],
                topo.edgeflap[2 * e + 1],
            ],
        });
    }

    TriangulatedCage {
        cage_diag,
        cage_elem: topo.elem,
        cage_elemedge: topo.elemedge,
        flaps,
        tri_quad_id,
    }
}

/// Bind each high-res vertex linearly to 4 coarse cage nodes (`BindVerticesToCage`).
pub(crate) fn bind_vertices_to_cage(
    vertxpos: &[f64],
    nvert: usize,
    cage_pos: &[f64],
    nnode: usize,
    cage_elem: &[i32],
) -> (Vec<i32>, Vec<f64>, Vec<i32>) {
    let ntri = cage_elem.len() / 3;
    let mut vertnode = vec![0_i32; 4 * nvert];
    let mut vertweight = vec![0.0; 4 * nvert];
    let mut vertcell = vec![0_i32; nvert];
    if nvert == 0 || ntri == 0 || nnode == 0 {
        return (vertnode, vertweight, vertcell);
    }

    let mut bmin = pt3(cage_pos, 0);
    let mut bmax = bmin;
    for c in 1..nnode {
        let p = pt3(cage_pos, c);
        for a in 0..3 {
            bmin[a] = bmin[a].min(p[a]);
            bmax[a] = bmax[a].max(p[a]);
        }
    }
    let dvec = sub3(bmax, bmin);
    let mut diag = dot3(dvec, dvec).sqrt();
    if diag <= minval() {
        diag = 1.0;
    }

    let area2_tol = 1e-12 * diag * diag;
    let denom_tol = area2_tol * area2_tol;

    let mut tri_n = vec![0.0; 3 * ntri];
    let mut tri_c = vec![0.0; 3 * ntri];
    for t in 0..ntri {
        let p0 = pt3(cage_pos, cage_elem[3 * t] as usize);
        let p1 = pt3(cage_pos, cage_elem[3 * t + 1] as usize);
        let p2 = pt3(cage_pos, cage_elem[3 * t + 2] as usize);
        let nrm = cross3(sub3(p1, p0), sub3(p2, p0));
        let nlen = dot3(nrm, nrm).sqrt();
        if nlen > area2_tol {
            tri_n[3 * t] = nrm[0] / nlen;
            tri_n[3 * t + 1] = nrm[1] / nlen;
            tri_n[3 * t + 2] = nrm[2] / nlen;
        }
        for a in 0..3 {
            tri_c[3 * t + a] = (p0[a] + p1[a] + p2[a]) / 3.0;
        }
    }

    let bvh = ShellTriBvh::build(cage_pos, cage_elem, ntri, area2_tol);
    for vi in 0..nvert {
        let x = pt3(vertxpos, vi);
        let (_, q, ti_i) = bvh.closest_point(x);
        let ti = ti_i.max(0) as usize;
        vertcell[vi] = ti as i32;

        let n0 = cage_elem[3 * ti];
        let n1 = cage_elem[3 * ti + 1];
        let n2 = cage_elem[3 * ti + 2];
        let p0 = pt3(cage_pos, n0 as usize);
        let p1 = pt3(cage_pos, n1 as usize);
        let p2 = pt3(cage_pos, n2 as usize);
        let nh = pt3(&tri_n, ti);
        let tc = pt3(&tri_c, ti);

        let ab = sub3(p1, p0);
        let ac = sub3(p2, p0);
        let ap = sub3(x, p0);
        let d00 = dot3(ab, ab);
        let d01 = dot3(ab, ac);
        let d11 = dot3(ac, ac);
        let denom = d00 * d11 - d01 * d01;

        let mut set_binding = |ids: [i32; 4], ws: [f64; 4]| {
            vertnode[4 * vi..4 * vi + 4].copy_from_slice(&ids);
            vertweight[4 * vi..4 * vi + 4].copy_from_slice(&ws);
        };

        if denom <= denom_tol {
            set_binding([n0, n0, n0, n0], [1.0, 0.0, 0.0, 0.0]);
            continue;
        }

        let solve_bary = |r: [f64; 3]| -> (f64, f64) {
            let r_ab = dot3(r, ab);
            let r_ac = dot3(r, ac);
            (
                (d11 * r_ab - d01 * r_ac) / denom,
                (d00 * r_ac - d01 * r_ab) / denom,
            )
        };

        let h = dot3(ap, nh);
        if h.abs() <= 1e-12 * diag {
            let (u, v) = solve_bary(ap);
            set_binding([n0, n1, n2, n0], [1.0 - u - v, u, v, 0.0]);
        } else {
            let mut best_n3 = -1_i32;
            let mut best_score = f64::INFINITY;
            let mut best_leb = f64::INFINITY;
            let mut best_w = [1.0, 0.0, 0.0, 0.0];
            for thresh in [0.05 * diag, 1e-6 * diag, 1e-12 * diag] {
                for c in 0..nnode {
                    let p3 = pt3(cage_pos, c);
                    let d3 = sub3(p3, p0);
                    let h3 = dot3(d3, nh);
                    if h3.abs() <= thresh {
                        continue;
                    }
                    let w3 = h / h3;
                    let res = [ap[0] - w3 * d3[0], ap[1] - w3 * d3[1], ap[2] - w3 * d3[2]];
                    let (u, v) = solve_bary(res);
                    let w0 = 1.0 - u - v - w3;
                    let leb = w0.abs() + u.abs() + v.abs() + w3.abs();
                    let dt = sub3(p3, tc);
                    let score = leb + 0.25 * dot3(dt, dt).sqrt() / diag;
                    if score < best_score {
                        best_score = score;
                        best_leb = leb;
                        best_n3 = c as i32;
                        best_w = [w0, u, v, w3];
                    }
                }
                if best_n3 >= 0 && best_leb <= 4.0 {
                    break;
                }
            }

            if best_n3 < 0 || best_leb > 4.0 {
                let (mut u, mut v) = solve_bary(sub3(q, p0));
                u = u.clamp(0.0, 1.0);
                v = v.clamp(0.0, 1.0);
                if u + v > 1.0 {
                    let s = 1.0 / (u + v);
                    u *= s;
                    v *= s;
                }
                set_binding([n0, n1, n2, n0], [1.0 - u - v, u, v, 0.0]);
            } else {
                set_binding([n0, n1, n2, best_n3], best_w);
            }
        }

        // Snap roundoff-level weights to exact zero.
        let w = &mut vertweight[4 * vi..4 * vi + 4];
        let mut wsum = 0.0;
        let mut snapped = false;
        for wj in w.iter_mut() {
            if *wj != 0.0 && wj.abs() <= 1e-12 {
                *wj = 0.0;
                snapped = true;
            }
            wsum += *wj;
        }
        if snapped && wsum.abs() > 1e-12 {
            let inv = 1.0 / wsum;
            for wj in w.iter_mut() {
                *wj *= inv;
            }
        }
    }

    (vertnode, vertweight, vertcell)
}

// --------------------------- Linear FEM & Eigendecomposition -------------------------------------

/// 1D Gauss-Legendre quadrature points and weights on `[a, b]` (`quadratureGaussLegendre`).
pub(crate) fn quadrature_gauss_legendre(
    points: &mut [f64],
    weights: &mut [f64],
    order: usize,
    a: f64,
    b: f64,
) -> Result<(), SpecError> {
    let p0 = f64::midpoint(a, b);
    let dpdx = 0.5 * (b - a);
    match order {
        1 => {
            points[0] = p0;
            weights[0] = 2.0 * dpdx;
        }
        2 => {
            let off = dpdx / 3.0_f64.sqrt();
            points[0] = p0 - off;
            points[1] = p0 + off;
            weights[0] = dpdx;
            weights[1] = dpdx;
        }
        3 => {
            let off = dpdx * (3.0_f64 / 5.0).sqrt();
            points[0] = p0;
            points[1] = p0 - off;
            points[2] = p0 + off;
            weights[0] = (8.0 / 9.0) * dpdx;
            weights[1] = (5.0 / 9.0) * dpdx;
            weights[2] = (5.0 / 9.0) * dpdx;
        }
        4 => {
            let s30 = 30.0_f64.sqrt();
            let x1 = ((3.0 - 2.0 * (6.0_f64 / 5.0).sqrt()) / 7.0).sqrt();
            let x2 = ((3.0 + 2.0 * (6.0_f64 / 5.0).sqrt()) / 7.0).sqrt();
            let w1 = (18.0 + s30) / 36.0 * dpdx;
            let w2 = (18.0 - s30) / 36.0 * dpdx;
            points[0] = p0 - dpdx * x2;
            points[1] = p0 - dpdx * x1;
            points[2] = p0 + dpdx * x1;
            points[3] = p0 + dpdx * x2;
            weights[0] = w2;
            weights[1] = w1;
            weights[2] = w1;
            weights[3] = w2;
        }
        5 => {
            let s70 = 70.0_f64.sqrt();
            let x1 = (5.0 - 2.0 * (10.0_f64 / 7.0).sqrt()).sqrt() / 3.0;
            let x2 = (5.0 + 2.0 * (10.0_f64 / 7.0).sqrt()).sqrt() / 3.0;
            let w0 = (128.0 / 225.0) * dpdx;
            let w1 = (322.0 + 13.0 * s70) / 900.0 * dpdx;
            let w2 = (322.0 - 13.0 * s70) / 900.0 * dpdx;
            points[0] = p0;
            points[1] = p0 - dpdx * x1;
            points[2] = p0 + dpdx * x1;
            points[3] = p0 - dpdx * x2;
            points[4] = p0 + dpdx * x2;
            weights[0] = w0;
            weights[1] = w1;
            weights[2] = w1;
            weights[3] = w2;
            weights[4] = w2;
        }
        8 => {
            const KX: [f64; 4] = [
                0.183_434_642_495_649_8,
                0.525_532_409_916_329,
                0.796_666_477_413_626_7,
                0.960_289_856_497_536_3,
            ];
            const KW: [f64; 4] = [
                0.362_683_783_378_362,
                0.313_706_645_877_887_3,
                0.222_381_034_453_374_47,
                0.101_228_536_290_376_26,
            ];
            for i in 0..4 {
                points[2 * i] = p0 - dpdx * KX[i];
                points[2 * i + 1] = p0 + dpdx * KX[i];
                weights[2 * i] = KW[i] * dpdx;
                weights[2 * i + 1] = KW[i] * dpdx;
            }
        }
        _ => {
            return Err(SpecError::new(format!(
                "unsupported Gauss-Legendre integration order {order}"
            )));
        }
    }
    Ok(())
}

/// 1D Lagrange basis function on `[0, 1]` (`phi`).
#[inline]
fn phi(s: f64, i: usize, order: usize) -> f64 {
    if order == 1 {
        if i == 0 { 1.0 - s } else { s }
    } else {
        match i {
            0 => 2.0 * s * s - 3.0 * s + 1.0,
            1 => 4.0 * (s - s * s),
            _ => 2.0 * s * s - s,
        }
    }
}

/// Derivative of 1D Lagrange basis function on `[0, 1]` (`dphi`).
#[inline]
fn dphi(s: f64, i: usize, order: usize) -> f64 {
    if order == 1 {
        if i == 0 { -1.0 } else { 1.0 }
    } else {
        match i {
            0 => 4.0 * s - 3.0,
            1 => 4.0 * (1.0 - 2.0 * s),
            _ => 4.0 * s - 1.0,
        }
    }
}

/// Composite Gauss-Legendre rule on `[0, 1]` (`CompositeGaussLegendre`).
pub(crate) fn composite_gauss_legendre(
    order: usize,
    qpts: &mut [f64],
    qwts: &mut [f64],
) -> Result<(), SpecError> {
    let nbasis = order + 1;
    for sub in 0..K_FCM_SUBDIV {
        let a = sub as f64 / K_FCM_SUBDIV as f64;
        let b = (sub + 1) as f64 / K_FCM_SUBDIV as f64;
        quadrature_gauss_legendre(
            &mut qpts[sub * nbasis..(sub + 1) * nbasis],
            &mut qwts[sub * nbasis..(sub + 1) * nbasis],
            nbasis,
            a,
            b,
        )?;
    }
    Ok(())
}

/// Linear hexahedral FEM stiffness matrix (`ComputeLinearStiffness`, stored as `-K_physical`).
pub(crate) fn compute_linear_stiffness(
    k_mat: &mut [f64],
    pos: &[f64],
    young: f64,
    poisson: f64,
    order: usize,
    alphas: Option<&[f64]>,
) -> Result<(), SpecError> {
    if order != 1 && order != 2 {
        return Err(SpecError::new("interpolation order must be 1 or 2"));
    }
    let nbasis = order + 1;
    let n = nbasis * nbasis * nbasis;
    let ndof = 3 * n;

    let dx = pos[3 * (n - 1)] - pos[0];
    let dy = pos[3 * (n - 1) + 1] - pos[1];
    let dz = pos[3 * (n - 1) + 2] - pos[2];
    let det_j = dx * dy * dz;
    let inv_j = [1.0 / dx, 1.0 / dy, 1.0 / dz];

    let la = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson));
    let mu = young / (2.0 * (1.0 + poisson));
    let mut grad_f = vec![[0.0; 3]; n];

    if let Some(alpha_vec) = alphas
        && !alpha_vec.is_empty()
    {
        let nq_axis = K_FCM_SUBDIV * nbasis;
        let mut points = vec![0.0; nq_axis];
        let mut weight = vec![0.0; nq_axis];
        composite_gauss_legendre(order, &mut points, &mut weight)?;

        let mut phi_tab = vec![0.0; nbasis * nq_axis];
        let mut dphi_tab = vec![0.0; nbasis * nq_axis];
        for b in 0..nbasis {
            for p in 0..nq_axis {
                phi_tab[b * nq_axis + p] = phi(points[p], b, order);
                dphi_tab[b * nq_axis + p] = dphi(points[p], b, order);
            }
        }

        let mut g_mat = vec![[[0.0; 3]; 3]; n * n];
        let mut q_idx = 0_usize;
        for ps in 0..nq_axis {
            for pt in 0..nq_axis {
                for pu in 0..nq_axis {
                    let alpha = alpha_vec[q_idx];
                    q_idx += 1;
                    let dvol = weight[ps] * weight[pt] * weight[pu] * det_j * alpha;
                    let mut dof = 0_usize;
                    for bx in 0..nbasis {
                        let ph_s = phi_tab[bx * nq_axis + ps];
                        let dph_s = inv_j[0] * dphi_tab[bx * nq_axis + ps];
                        for by in 0..nbasis {
                            let ph_t = phi_tab[by * nq_axis + pt];
                            let dph_t = inv_j[1] * dphi_tab[by * nq_axis + pt];
                            let st_x = dph_s * ph_t;
                            let st_y = ph_s * dph_t;
                            let st_z = ph_s * ph_t * inv_j[2];
                            for bz in 0..nbasis {
                                let ph_u = phi_tab[bz * nq_axis + pu];
                                let dph_u = dphi_tab[bz * nq_axis + pu];
                                grad_f[dof] = [st_x * ph_u, st_y * ph_u, st_z * dph_u];
                                dof += 1;
                            }
                        }
                    }
                    for i in 0..n {
                        let f0 = dvol * grad_f[i][0];
                        let f1 = dvol * grad_f[i][1];
                        let f2 = dvol * grad_f[i][2];
                        for j in i..n {
                            let gij = &mut g_mat[i * n + j];
                            gij[0][0] += f0 * grad_f[j][0];
                            gij[0][1] += f0 * grad_f[j][1];
                            gij[0][2] += f0 * grad_f[j][2];
                            gij[1][0] += f1 * grad_f[j][0];
                            gij[1][1] += f1 * grad_f[j][1];
                            gij[1][2] += f1 * grad_f[j][2];
                            gij[2][0] += f2 * grad_f[j][0];
                            gij[2][1] += f2 * grad_f[j][1];
                            gij[2][2] += f2 * grad_f[j][2];
                        }
                    }
                }
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                let gij = g_mat[i * n + j];
                for a in 0..3 {
                    for b in 0..3 {
                        g_mat[j * n + i][a][b] = gij[b][a];
                    }
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                let gij = g_mat[i * n + j];
                let dot_g = mu * (gij[0][0] + gij[1][1] + gij[2][2]);
                for k in 0..3 {
                    for l in 0..3 {
                        let val =
                            la * gij[k][l] + mu * gij[l][k] + if k == l { dot_g } else { 0.0 };
                        k_mat[ndof * (3 * i + k) + 3 * j + l] -= val;
                    }
                }
            }
        }
        return Ok(());
    }

    // Full-cell quadrature.
    let mut points = vec![0.0; nbasis];
    let mut weight = vec![0.0; nbasis];
    quadrature_gauss_legendre(&mut points, &mut weight, nbasis, 0.0, 1.0)?;

    for ps in 0..nbasis {
        let s = points[ps];
        for pt in 0..nbasis {
            let t = points[pt];
            for pu in 0..nbasis {
                let u = points[pu];
                let dvol = weight[ps] * weight[pt] * weight[pu] * det_j;
                let mut dof = 0_usize;
                for bx in 0..nbasis {
                    for by in 0..nbasis {
                        for bz in 0..nbasis {
                            grad_f[dof] = [
                                dphi(s, bx, order) * phi(t, by, order) * phi(u, bz, order),
                                phi(s, bx, order) * dphi(t, by, order) * phi(u, bz, order),
                                phi(s, bx, order) * phi(t, by, order) * dphi(u, bz, order),
                            ];
                            dof += 1;
                        }
                    }
                }
                for i in 0..n {
                    let gi = [
                        inv_j[0] * grad_f[i][0],
                        inv_j[1] * grad_f[i][1],
                        inv_j[2] * grad_f[i][2],
                    ];
                    for j in 0..n {
                        let gj = [
                            inv_j[0] * grad_f[j][0],
                            inv_j[1] * grad_f[j][1],
                            inv_j[2] * grad_f[j][2],
                        ];
                        let dot_ij = gi[0] * gj[0] + gi[1] * gj[1] + gi[2] * gj[2];
                        for k in 0..3 {
                            for l in 0..3 {
                                // Matches C++ `la * trace(du)*trace(dv) + 2*mu * trace(sym(du)*sym(dv))`.
                                let val = la * gi[k] * gj[l]
                                    + mu * (gi[l] * gj[k] + if k == l { dot_ij } else { 0.0 });
                                k_mat[ndof * (3 * i + k) + 3 * j + l] -= val * dvol;
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Jacobi eigendecomposition of an `n x n` symmetric matrix (`mjuu_eigendecompose`).
pub(crate) fn eigendecompose_sym(
    mat: &mut [f64],
    eigval: &mut [f64],
    eigvec: &mut [f64],
    n: usize,
) {
    eigvec.fill(0.0);
    for i in 0..n {
        eigvec[i * n + i] = 1.0;
    }
    const MAX_SWEEPS: usize = 200;
    const TOL: f64 = 1e-12;

    for _ in 0..MAX_SWEEPS {
        let mut off_diag = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                let v = mat[i * n + j];
                off_diag += v * v;
            }
        }
        if off_diag < TOL * TOL {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = mat[p * n + q];
                if apq.abs() < TOL * 1e-3 {
                    continue;
                }
                let app = mat[p * n + p];
                let aqq = mat[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t =
                    (if tau >= 0.0 { 1.0 } else { -1.0 }) / (tau.abs() + (1.0 + tau * tau).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                mat[p * n + p] -= t * apq;
                mat[q * n + q] += t * apq;
                mat[p * n + q] = 0.0;
                mat[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let mrp = mat[r * n + p];
                    let mrq = mat[r * n + q];
                    let nrp = c * mrp - s * mrq;
                    let nrq = s * mrp + c * mrq;
                    mat[r * n + p] = nrp;
                    mat[p * n + r] = nrp;
                    mat[r * n + q] = nrq;
                    mat[q * n + r] = nrq;
                }
                for r in 0..n {
                    let vrp = eigvec[r * n + p];
                    let vrq = eigvec[r * n + q];
                    eigvec[r * n + p] = c * vrp - s * vrq;
                    eigvec[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for i in 0..n {
        eigval[i] = mat[i * n + i];
    }
}

/// Eigendecompose cell stiffness matrix for `mjEQ_FLEXSTRAIN` (`EigendecomposeStiffness`).
pub(crate) fn eigendecompose_stiffness(k_cell: &[f64], out: &mut [f64], ndof: usize) -> usize {
    let mut mat = k_cell[..ndof * ndof].to_vec();
    let mut eigval = vec![0.0; ndof];
    let mut eigvec = vec![0.0; ndof * ndof];
    eigendecompose_sym(&mut mat, &mut eigval, &mut eigvec, ndof);

    let max_eigval = eigval.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let threshold = max_eigval * 1e-8;
    let mut neig = 0_usize;
    for i in 0..ndof {
        let lambda_phys = -eigval[i];
        if lambda_phys > threshold {
            let scale = lambda_phys.sqrt();
            let dst = &mut out[(1 + neig * ndof)..=((neig + 1) * ndof)];
            for j in 0..ndof {
                dst[j] = scale * eigvec[j * ndof + i];
            }
            neig += 1;
        }
    }
    out[0] = neig as f64;
    neig
}

// --------------------------- Finite Cell Method (FCM) Occupancy & Moments ------------------------

/// Compute unrotated node positions and grid rotation `R0` (`ComputeUnrotatedNodePositions`).
pub(crate) fn compute_unrotated_node_positions(
    nodexpos: &[f64],
    nnode: usize,
    interpolated: bool,
    elastic2d: i32,
    cellcount: [i32; 3],
    order: i32,
    cell_empty: &[bool],
) -> Result<(Vec<f64>, [f64; 9]), SpecError> {
    let mut r0 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    if !(interpolated && elastic2d == 0 && nnode > 0) {
        return Ok((nodexpos.to_vec(), r0));
    }

    let cx = cellcount[0] as usize;
    let cy = cellcount[1] as usize;
    let cz = cellcount[2] as usize;
    let ord = order as usize;
    let ny_global = cy * ord + 1;
    let nz_global = cz * ord + 1;

    let mut ref_ci = 0_usize;
    let mut ref_cj = 0_usize;
    let mut ref_ck = 0_usize;
    'outer: for ci in 0..cx {
        for cj in 0..cy {
            for ck in 0..cz {
                let cidx = ci * cy * cz + cj * cz + ck;
                if cell_empty.is_empty() || !cell_empty[cidx] {
                    ref_ci = ci;
                    ref_cj = cj;
                    ref_ck = ck;
                    break 'outer;
                }
            }
        }
    }

    let gidx = |i: usize, j: usize, k: usize| i * ny_global * nz_global + j * nz_global + k;
    let g000 = gidx(ref_ci * ord, ref_cj * ord, ref_ck * ord);
    let g100 = gidx(ref_ci * ord + ord, ref_cj * ord, ref_ck * ord);
    let g010 = gidx(ref_ci * ord, ref_cj * ord + ord, ref_ck * ord);
    let g001 = gidx(ref_ci * ord, ref_cj * ord, ref_ck * ord + ord);

    let mut row0 = sub3(pt3(nodexpos, g100), pt3(nodexpos, g000));
    let mut row1 = sub3(pt3(nodexpos, g010), pt3(nodexpos, g000));
    let mut row2 = sub3(pt3(nodexpos, g001), pt3(nodexpos, g000));
    norm_vec(&mut row0);
    norm_vec(&mut row1);
    norm_vec(&mut row2);
    r0[0..3].copy_from_slice(&row0);
    r0[3..6].copy_from_slice(&row1);
    r0[6..9].copy_from_slice(&row2);

    let rows = [row0, row1, row2];
    for a in 0..3 {
        for b in a..3 {
            let expected = if a == b { 1.0 } else { 0.0 };
            if (dot3(rows[a], rows[b]) - expected).abs() > 1e-8 {
                return Err(SpecError::new("flex grid rotation R0 is not orthonormal"));
            }
        }
    }

    let mut local = vec![0.0; 3 * nnode];
    for i in 0..nnode {
        let q = mul_vec_mat_row(pt3(nodexpos, i), &r0);
        local[3 * i..3 * i + 3].copy_from_slice(&q);
    }
    Ok((local, r0))
}

#[derive(Clone, Copy)]
struct TriCellData {
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
}

fn triangle_winding(x: [f64; 3], t: &TriCellData) -> f64 {
    let ra = sub3(t.a, x);
    let rb = sub3(t.b, x);
    let rc = sub3(t.c, x);
    let la = dot3(ra, ra).sqrt();
    let lb = dot3(rb, rb).sqrt();
    let lc = dot3(rc, rc).sqrt();
    let labc = la * lb * lc;
    if labc < 1e-30 {
        return 1.0;
    }
    let bxc = cross3(rb, rc);
    let num = dot3(ra, bxc);
    let ab = dot3(ra, rb);
    let bc = dot3(rb, rc);
    let ca = dot3(rc, ra);
    let den = labc + ab * lc + bc * la + ca * lb;
    if num.abs() <= 1e-12 * labc {
        return if den <= 1e-12 * labc { 1.0 } else { 0.0 };
    }
    2.0 * num.atan2(den) / (4.0 * pi())
}

#[derive(Clone, Default)]
struct WindingBvhNode {
    p: [f64; 3],
    r_max: f64,
    a_dip: [f64; 3],
    q_quad: [[f64; 3]; 3],
    left: i32,
    right: i32,
    begin: usize,
    end: usize,
}

struct FastWindingBvh<'a> {
    tris: &'a [TriCellData],
    tri_indices: Vec<usize>,
    tri_areas: Vec<f64>,
    tri_centroids: Vec<[f64; 3]>,
    tri_normals: Vec<[f64; 3]>,
    nodes: Vec<WindingBvhNode>,
}

impl<'a> FastWindingBvh<'a> {
    fn build(in_tris: &'a [TriCellData]) -> Self {
        let ne = in_tris.len();
        let mut tri_indices = Vec::with_capacity(ne);
        let mut tri_areas = Vec::with_capacity(ne);
        let mut tri_centroids = Vec::with_capacity(ne);
        let mut tri_normals = Vec::with_capacity(ne);
        for (i, t) in in_tris.iter().enumerate() {
            tri_indices.push(i);
            tri_centroids.push([
                (t.a[0] + t.b[0] + t.c[0]) / 3.0,
                (t.a[1] + t.b[1] + t.c[1]) / 3.0,
                (t.a[2] + t.b[2] + t.c[2]) / 3.0,
            ]);
            let n = cross3(sub3(t.b, t.a), sub3(t.c, t.a));
            tri_normals.push([0.5 * n[0], 0.5 * n[1], 0.5 * n[2]]);
            tri_areas.push(0.5 * dot3(n, n).sqrt());
        }
        let mut bvh = Self {
            tris: in_tris,
            tri_indices,
            tri_areas,
            tri_centroids,
            tri_normals,
            nodes: Vec::with_capacity(2 * ne.max(1)),
        };
        if ne > 0 {
            bvh.build_node(0, ne);
        }
        bvh
    }

    fn build_node(&mut self, begin: usize, end: usize) -> i32 {
        let node_idx = self.nodes.len();
        self.nodes.push(WindingBvhNode {
            left: -1,
            right: -1,
            ..WindingBvhNode::default()
        });

        let mut w_sum = 0.0;
        let mut p_sum = [0.0; 3];
        let mut c_mean = [0.0; 3];
        let mut a_sum = [0.0; 3];
        let mut c_min = [1e30_f64; 3];
        let mut c_max = [-1e30_f64; 3];

        for i in begin..end {
            let tid = self.tri_indices[i];
            let w = self.tri_areas[tid];
            w_sum += w;
            for d in 0..3 {
                let c = self.tri_centroids[tid][d];
                p_sum[d] += w * c;
                c_mean[d] += c;
                a_sum[d] += self.tri_normals[tid][d];
                c_min[d] = c_min[d].min(c);
                c_max[d] = c_max[d].max(c);
            }
        }

        let count = end - begin;
        let p = if w_sum > 1e-30 {
            [p_sum[0] / w_sum, p_sum[1] / w_sum, p_sum[2] / w_sum]
        } else {
            [
                c_mean[0] / count as f64,
                c_mean[1] / count as f64,
                c_mean[2] / count as f64,
            ]
        };

        let mut r2_max = 0.0_f64;
        let mut q_quad = [[0.0; 3]; 3];
        for i in begin..end {
            let tid = self.tri_indices[i];
            let t = &self.tris[tid];
            for v in [t.a, t.b, t.c] {
                let d = sub3(v, p);
                r2_max = r2_max.max(dot3(d, d));
            }
            let dc = sub3(self.tri_centroids[tid], p);
            let tn = self.tri_normals[tid];
            for j in 0..3 {
                for k in 0..3 {
                    q_quad[j][k] += dc[j] * tn[k];
                }
            }
        }

        {
            let nd = &mut self.nodes[node_idx];
            nd.p = p;
            nd.a_dip = a_sum;
            nd.r_max = r2_max.sqrt();
            nd.q_quad = q_quad;
            nd.begin = begin;
            nd.end = end;
        }

        if count > 16 {
            let ext0 = c_max[0] - c_min[0];
            let ext1 = c_max[1] - c_min[1];
            let ext2 = c_max[2] - c_min[2];
            let axis = if ext1 > ext0 && ext1 >= ext2 {
                1
            } else if ext2 > ext0 && ext2 > ext1 {
                2
            } else {
                0
            };
            if c_max[axis] - c_min[axis] > 1e-20 {
                let mid = count / 2;
                let centroids = &self.tri_centroids;
                self.tri_indices[begin..end].select_nth_unstable_by(mid, |&a, &b| {
                    centroids[a][axis].total_cmp(&centroids[b][axis])
                });
                let left = self.build_node(begin, begin + mid);
                let right = self.build_node(begin + mid, end);
                self.nodes[node_idx].left = left;
                self.nodes[node_idx].right = right;
            }
        }
        node_idx as i32
    }

    fn evaluate(&self, x: [f64; 3]) -> f64 {
        if self.nodes.is_empty() {
            return 0.0;
        }
        let mut on_surface = false;
        self.eval_node(0, x, &mut on_surface)
    }

    fn eval_node(&self, node_idx: usize, x: [f64; 3], on_surface: &mut bool) -> f64 {
        let nd = &self.nodes[node_idx];
        let d = sub3(nd.p, x);
        let r2 = dot3(d, d);
        if r2 > 4.0 * nd.r_max * nd.r_max && r2 > 1e-30 {
            let inv_r = 1.0 / r2.sqrt();
            let inv_r2 = inv_r * inv_r;
            let inv_r3 = inv_r2 * inv_r;
            let dipole = dot3(d, nd.a_dip) * inv_r3;
            let tr_q = nd.q_quad[0][0] + nd.q_quad[1][1] + nd.q_quad[2][2];
            let mut d_q_d = 0.0;
            for j in 0..3 {
                let qd_j = nd.q_quad[j][0] * d[0] + nd.q_quad[j][1] * d[1] + nd.q_quad[j][2] * d[2];
                d_q_d += d[j] * qd_j;
            }
            let quad = (tr_q - 3.0 * d_q_d * inv_r2) * inv_r3;
            return (dipole + quad) / (4.0 * pi());
        }
        if nd.left < 0 {
            let mut sum = 0.0;
            for i in nd.begin..nd.end {
                let w = triangle_winding(x, &self.tris[self.tri_indices[i]]);
                if w >= 1.0 {
                    *on_surface = true;
                    return 1.0;
                }
                sum += w;
            }
            return sum;
        }
        let wl = self.eval_node(nd.left as usize, x, on_surface);
        if *on_surface {
            return 1.0;
        }
        let wr = self.eval_node(nd.right as usize, x, on_surface);
        if *on_surface {
            return 1.0;
        }
        wl + wr
    }
}

fn triangle_intersects_box(
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    bmin: [f64; 3],
    bmax: [f64; 3],
) -> bool {
    let c = [
        f64::midpoint(bmin[0], bmax[0]),
        f64::midpoint(bmin[1], bmax[1]),
        f64::midpoint(bmin[2], bmax[2]),
    ];
    let mut e = [
        0.5 * (bmax[0] - bmin[0]),
        0.5 * (bmax[1] - bmin[1]),
        0.5 * (bmax[2] - bmin[2]),
    ];
    let eps = 1e-9 * e[0].max(e[1]).max(e[2]).max(1e-6);
    e[0] += eps;
    e[1] += eps;
    e[2] += eps;

    let u0 = sub3(v0, c);
    let u1 = sub3(v1, c);
    let u2 = sub3(v2, c);
    for d in 0..3 {
        let lo = u0[d].min(u1[d]).min(u2[d]);
        let hi = u0[d].max(u1[d]).max(u2[d]);
        if lo > e[d] || hi < -e[d] {
            return false;
        }
    }
    let f = [sub3(u1, u0), sub3(u2, u1), sub3(u0, u2)];
    for i in 0..3 {
        for j in 0..3 {
            let mut a = [0.0; 3];
            let i1 = (i + 1) % 3;
            let i2 = (i + 2) % 3;
            a[i1] = -f[j][i2];
            a[i2] = f[j][i1];
            let p0 = dot3(a, u0);
            let p1 = dot3(a, u1);
            let p2 = dot3(a, u2);
            let r = e[i1] * a[i1].abs() + e[i2] * a[i2].abs();
            if p0.min(p1).min(p2) > r || p0.max(p1).max(p2) < -r {
                return false;
            }
        }
    }
    let n = cross3(f[0], f[1]);
    let d0 = dot3(n, u0);
    let r = e[0] * n[0].abs() + e[1] * n[1].abs() + e[2] * n[2].abs();
    d0.abs() <= r
}

fn segment_intersects_box(v0: [f64; 3], v1: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> bool {
    triangle_intersects_box(v0, v1, v1, bmin, bmax)
}

#[derive(Clone)]
struct TetCellData {
    v: [[f64; 3]; 4],
    v0: [f64; 3],
    inv_m: [[f64; 3]; 3],
    lo: [f64; 3],
    hi: [f64; 3],
    boundary_mask: u8,
}

fn point_in_tet(x: [f64; 3], tet: &TetCellData) -> bool {
    for d in 0..3 {
        if x[d] < tet.lo[d] || x[d] > tet.hi[d] {
            return false;
        }
    }
    let dx = sub3(x, tet.v0);
    let l1 = dot3(tet.inv_m[0], dx);
    let l2 = dot3(tet.inv_m[1], dx);
    let l3 = dot3(tet.inv_m[2], dx);
    let l0 = 1.0 - l1 - l2 - l3;
    const K_BARY_TOL: f64 = -1e-7;
    l0 >= K_BARY_TOL && l1 >= K_BARY_TOL && l2 >= K_BARY_TOL && l3 >= K_BARY_TOL
}

fn tet_intersects_box(
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    v3: [f64; 3],
    tet: Option<&TetCellData>,
    bmin: [f64; 3],
    bmax: [f64; 3],
) -> bool {
    if triangle_intersects_box(v0, v1, v2, bmin, bmax)
        || triangle_intersects_box(v0, v1, v3, bmin, bmax)
        || triangle_intersects_box(v0, v2, v3, bmin, bmax)
        || triangle_intersects_box(v1, v2, v3, bmin, bmax)
    {
        return true;
    }
    if let Some(td) = tet {
        let c = [
            f64::midpoint(bmin[0], bmax[0]),
            f64::midpoint(bmin[1], bmax[1]),
            f64::midpoint(bmin[2], bmax[2]),
        ];
        if point_in_tet(c, td) {
            return true;
        }
    }
    false
}

#[inline]
fn eval_shifted_legendre_1d(s: f64) -> ([f64; 5], [f64; 5]) {
    let x = 2.0 * s - 1.0;
    let x2 = x * x;
    let p = [
        1.0,
        x,
        0.5 * (3.0 * x2 - 1.0),
        0.5 * x * (5.0 * x2 - 3.0),
        0.125 * (35.0 * x2 * x2 - 30.0 * x2 + 3.0),
    ];
    let p5 = 0.125 * x * (63.0 * x2 * x2 - 70.0 * x2 + 15.0);
    let int_p = [
        s,
        (p[2] - p[0]) / 6.0,
        (p[3] - p[1]) / 10.0,
        (p[4] - p[2]) / 14.0,
        (p5 - p[3]) / 18.0,
    ];
    (p, int_p)
}

fn build_legendre_moment_projector(order: usize, qpts: &[f64], qwts: &[f64]) -> [[f64; 5]; 6] {
    let nbasis = order + 1;
    let nq_axis = K_FCM_SUBDIV * nbasis;
    let nmom = 2 * order + 1;
    let mut vmat = [[0.0; 6]; 5];
    for k in 0..nq_axis {
        let (p, _) = eval_shifted_legendre_1d(qpts[k]);
        for r in 0..nmom {
            vmat[r][k] = p[r];
        }
    }
    let mut g = [[0.0; 10]; 5];
    for r in 0..nmom {
        for c in 0..nmom {
            let mut sum = 0.0;
            for k in 0..nq_axis {
                sum += qwts[k] * vmat[r][k] * vmat[c][k];
            }
            g[r][c] = sum;
        }
        g[r][nmom + r] = 1.0;
    }
    for i in 0..nmom {
        let mut piv = i;
        for r in (i + 1)..nmom {
            if g[r][i].abs() > g[piv][i].abs() {
                piv = r;
            }
        }
        if piv != i {
            g.swap(i, piv);
        }
        let inv_diag = 1.0 / g[i][i];
        for c in 0..(2 * nmom) {
            g[i][c] *= inv_diag;
        }
        for r in 0..nmom {
            if r == i {
                continue;
            }
            let factor = g[r][i];
            for c in 0..(2 * nmom) {
                g[r][c] -= factor * g[i][c];
            }
        }
    }
    let mut h = [[0.0; 5]; 6];
    for k in 0..nq_axis {
        for r in 0..nmom {
            let mut sum = 0.0;
            for c in 0..nmom {
                sum += vmat[c][k] * g[c][nmom + r];
            }
            h[k][r] = sum;
        }
    }
    h
}

fn clip_polygon_axis(
    in_pts: &[[f64; 3]],
    n_in: usize,
    axis: usize,
    bound: f64,
    sign: f64,
    out_pts: &mut [[f64; 3]],
) -> usize {
    if n_in < 3 {
        return 0;
    }
    let mut n_out = 0_usize;
    let mut d_prev = sign * (in_pts[n_in - 1][axis] - bound);
    for i in 0..n_in {
        let p_prev = in_pts[(i + n_in - 1) % n_in];
        let p_curr = in_pts[i];
        let d_curr = sign * (p_curr[axis] - bound);
        if d_curr <= 0.0 {
            if d_prev > 0.0 {
                let t = d_prev / (d_prev - d_curr);
                for d in 0..3 {
                    out_pts[n_out][d] = p_prev[d] + t * (p_curr[d] - p_prev[d]);
                }
                out_pts[n_out][axis] = bound;
                n_out += 1;
            }
            out_pts[n_out] = p_curr;
            n_out += 1;
        } else if d_prev <= 0.0 {
            let t = d_prev / (d_prev - d_curr);
            for d in 0..3 {
                out_pts[n_out][d] = p_prev[d] + t * (p_curr[d] - p_prev[d]);
            }
            out_pts[n_out][axis] = bound;
            n_out += 1;
        }
        d_prev = d_curr;
    }
    n_out
}

fn accumulate_clipped_tet_moments(
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
    v3: [f64; 3],
    boundary_mask: u8,
    sign_weight: f64,
    nmom: usize,
    n_duffy: usize,
    duffy_pts: &[f64],
    duffy_wts: &[f64],
    n_duffy_cap: usize,
    duffy_cap_pts: &[f64],
    duffy_cap_wts: &[f64],
    moments: &mut [[[f64; 5]; 5]; 5],
) {
    const K_CLIP_EPS: f64 = 1e-12;
    let min_s = v0[0].min(v1[0]).min(v2[0]).min(v3[0]);
    let max_s = v0[0].max(v1[0]).max(v2[0]).max(v3[0]);
    let min_t = v0[1].min(v1[1]).min(v2[1]).min(v3[1]);
    let max_t = v0[1].max(v1[1]).max(v2[1]).max(v3[1]);
    let min_u = v0[2].min(v1[2]).min(v2[2]).min(v3[2]);
    let max_u = v0[2].max(v1[2]).max(v2[2]).max(v3[2]);

    if max_s <= K_CLIP_EPS
        || min_s >= 1.0 - K_CLIP_EPS
        || max_t <= K_CLIP_EPS
        || min_t >= 1.0 - K_CLIP_EPS
        || max_u <= K_CLIP_EPS
        || min_u >= 1.0 - K_CLIP_EPS
    {
        return;
    }

    let clip_tu = |buf0: &mut [[f64; 3]; 16], n: usize, buf1: &mut [[f64; 3]; 16]| -> usize {
        let n = clip_polygon_axis(buf0, n, 1, 0.0, -1.0, buf1);
        let n = clip_polygon_axis(buf1, n, 1, 1.0, 1.0, buf0);
        let n = clip_polygon_axis(buf0, n, 2, 0.0, -1.0, buf1);
        clip_polygon_axis(buf1, n, 2, 1.0, 1.0, buf0)
    };

    let mut integrate_clipped_poly = |poly: &[[f64; 3]], npoly: usize, on_s1_cap: bool| {
        if npoly < 3 {
            return;
        }
        let (nq, q_pts, q_wts) = if on_s1_cap {
            (n_duffy_cap, duffy_cap_pts, duffy_cap_wts)
        } else {
            (n_duffy, duffy_pts, duffy_wts)
        };
        let p0 = poly[0];
        for m in 1..(npoly - 1) {
            let p1 = poly[m];
            let p2 = poly[m + 1];
            let nx = (p1[1] - p0[1]) * (p2[2] - p0[2]) - (p1[2] - p0[2]) * (p2[1] - p0[1]);
            if nx.abs() <= 1e-16 {
                continue;
            }
            let flux_scale = sign_weight * nx;
            for ia in 0..nq {
                let alpha = q_pts[ia];
                let wa = flux_scale * alpha * q_wts[ia];
                let c0 = 1.0 - alpha;
                for ib in 0..nq {
                    let beta = q_pts[ib];
                    let w = wa * q_wts[ib];
                    let c1 = alpha * (1.0 - beta);
                    let c2 = alpha * beta;
                    let t = c0 * p0[1] + c1 * p1[1] + c2 * p2[1];
                    let u = c0 * p0[2] + c1 * p1[2] + c2 * p2[2];
                    let (pt_v, _) = eval_shifted_legendre_1d(t);
                    let (pu_v, _) = eval_shifted_legendre_1d(u);
                    if on_s1_cap {
                        for b in 0..nmom {
                            let wb = w * pt_v[b];
                            for c in 0..nmom {
                                moments[0][b][c] += wb * pu_v[c];
                            }
                        }
                    } else {
                        let s = c0 * p0[0] + c1 * p1[0] + c2 * p2[0];
                        let (_, int_ps) = eval_shifted_legendre_1d(s);
                        for a in 0..nmom {
                            let wa_s = w * int_ps[a];
                            for b in 0..nmom {
                                let wab = wa_s * pt_v[b];
                                for c in 0..nmom {
                                    moments[a][b][c] += wab * pu_v[c];
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    let faces = [[v0, v2, v1], [v0, v1, v3], [v0, v3, v2], [v1, v2, v3]];
    for (f, &[a, b, c]) in faces.iter().enumerate() {
        let min_fs = a[0].min(b[0]).min(c[0]);
        if (boundary_mask & (1 << f)) == 0 && min_fs < 1.0 - K_CLIP_EPS {
            continue;
        }
        let max_fs = a[0].max(b[0]).max(c[0]);
        if max_fs <= K_CLIP_EPS
            || min_fs >= 1.0 + K_CLIP_EPS
            || a[1].max(b[1]).max(c[1]) <= K_CLIP_EPS
            || a[1].min(b[1]).min(c[1]) >= 1.0 - K_CLIP_EPS
            || a[2].max(b[2]).max(c[2]) <= K_CLIP_EPS
            || a[2].min(b[2]).min(c[2]) >= 1.0 - K_CLIP_EPS
        {
            continue;
        }
        let nx = (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]);
        if nx.abs() <= 1e-16 {
            continue;
        }
        let mut buf0 = [[0.0; 3]; 16];
        let mut buf1 = [[0.0; 3]; 16];
        buf0[0] = a;
        buf0[1] = b;
        buf0[2] = c;
        let mut n = 3_usize;
        let on_s1_cap = min_fs >= 1.0 - K_CLIP_EPS && max_fs <= 1.0 + K_CLIP_EPS;
        if !on_s1_cap {
            n = clip_polygon_axis(&buf0, n, 0, 0.0, -1.0, &mut buf1);
            n = clip_polygon_axis(&buf1, n, 0, 1.0, 1.0, &mut buf0);
        }
        n = clip_tu(&mut buf0, n, &mut buf1);
        integrate_clipped_poly(&buf0, n, on_s1_cap);
    }

    // Cap polygon on plane s = 1 when the tetrahedron strictly straddles s = 1.
    if min_s < 1.0 - K_CLIP_EPS && max_s > 1.0 + K_CLIP_EPS {
        let verts = [v0, v1, v2, v3];
        let mut idx_le = [0_usize; 4];
        let mut idx_gt = [0_usize; 4];
        let mut n_le = 0_usize;
        let mut n_gt = 0_usize;
        for (i, vert) in verts.iter().enumerate() {
            if vert[0] <= 1.0 {
                idx_le[n_le] = i;
                n_le += 1;
            } else {
                idx_gt[n_gt] = i;
                n_gt += 1;
            }
        }
        if n_le > 0 && n_gt > 0 {
            let edge_point = |i: usize, j: usize| -> [f64; 3] {
                let pi = verts[i];
                let pj = verts[j];
                let t = (1.0 - pi[0]) / (pj[0] - pi[0]);
                [
                    1.0,
                    pi[1] + t * (pj[1] - pi[1]),
                    pi[2] + t * (pj[2] - pi[2]),
                ]
            };
            let mut buf0 = [[0.0; 3]; 16];
            let mut buf1 = [[0.0; 3]; 16];
            let n = if n_le == 1 {
                for k in 0..3 {
                    buf0[k] = edge_point(idx_le[0], idx_gt[k]);
                }
                3
            } else if n_gt == 1 {
                for k in 0..3 {
                    buf0[k] = edge_point(idx_le[k], idx_gt[0]);
                }
                3
            } else {
                buf0[0] = edge_point(idx_le[0], idx_gt[0]);
                buf0[1] = edge_point(idx_le[0], idx_gt[1]);
                buf0[2] = edge_point(idx_le[1], idx_gt[1]);
                buf0[3] = edge_point(idx_le[1], idx_gt[0]);
                4
            };
            let mut area2 = 0.0;
            for m in 1..(n - 1) {
                area2 += (buf0[m][1] - buf0[0][1]) * (buf0[m + 1][2] - buf0[0][2])
                    - (buf0[m][2] - buf0[0][2]) * (buf0[m + 1][1] - buf0[0][1]);
            }
            if area2 < 0.0 {
                buf0[1..n].reverse();
            }
            let n = clip_tu(&mut buf0, n, &mut buf1);
            integrate_clipped_poly(&buf0, n, true);
        }
    }
}

fn is_closed_surface_mesh(vpos: &[f64], elems: &[i32], ne: usize, minmax: [f64; 6]) -> bool {
    if ne < 4 {
        return false;
    }
    let max_ext = (minmax[3] - minmax[0])
        .max(minmax[4] - minmax[1])
        .max(minmax[5] - minmax[2])
        .max(1e-6);
    let inv_tol = 1e9 / max_ext;

    let mut welded_id: HashMap<[i64; 3], i32> = HashMap::with_capacity(ne * 2);
    let mut get_welded_id = |vid: usize| -> i32 {
        let key = [
            ((vpos[3 * vid] - minmax[0]) * inv_tol).round() as i64,
            ((vpos[3 * vid + 1] - minmax[1]) * inv_tol).round() as i64,
            ((vpos[3 * vid + 2] - minmax[2]) * inv_tol).round() as i64,
        ];
        let next = welded_id.len() as i32;
        *welded_id.entry(key).or_insert(next)
    };

    let mut edge_counts: HashMap<(i32, i32), (usize, i32)> = HashMap::with_capacity(ne * 2);
    let mut n_nondegen = 0_usize;
    for e in 0..ne {
        let w = [
            get_welded_id(elems[3 * e] as usize),
            get_welded_id(elems[3 * e + 1] as usize),
            get_welded_id(elems[3 * e + 2] as usize),
        ];
        if w[0] == w[1] || w[1] == w[2] || w[2] == w[0] {
            continue;
        }
        n_nondegen += 1;
        for k in 0..3 {
            let u = w[k];
            let v = w[(k + 1) % 3];
            let (key, sign) = if u < v { ((u, v), 1) } else { ((v, u), -1) };
            let entry = edge_counts.entry(key).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += sign;
        }
    }
    if n_nondegen < 4 {
        return false;
    }
    edge_counts
        .values()
        .all(|&(cnt, sgn)| cnt >= 2 && cnt.is_multiple_of(2) && sgn == 0)
}

/// Finite Cell Method (FCM) cell occupancy and quadrature state (`ComputeCellEmpty` outputs).
#[derive(Clone, Debug, Default)]
pub(crate) struct FcmCells {
    pub cell_empty: Vec<bool>,
    pub cell_full: Vec<bool>,
    pub cell_vol: Vec<f64>,
    pub cell_alphas: Vec<Vec<f64>>,
}

/// Identify empty cells and compute FCM subcell quadrature weights (`mjCFlex::ComputeCellEmpty`).
pub(crate) fn compute_cell_empty(
    cellcount: [i32; 3],
    spec_order: i32,
    vpos: &[f64],
    elems: &[i32],
    ne: usize,
    fdim: i32,
    minmax: [f64; 6],
) -> Result<FcmCells, SpecError> {
    let Some(ncells) = grid_size(cellcount) else {
        return Ok(FcmCells::default());
    };
    if ncells == 0 {
        return Ok(FcmCells::default());
    }
    let cx = cellcount[0] as usize;
    let cy = cellcount[1] as usize;
    let cz = cellcount[2] as usize;
    let dx = minmax[3] - minmax[0];
    let dy = minmax[4] - minmax[1];
    let dz = minmax[5] - minmax[2];

    let mut out = FcmCells {
        cell_empty: vec![false; ncells],
        cell_full: vec![true; ncells],
        cell_vol: vec![1.0; ncells],
        cell_alphas: vec![Vec::new(); ncells],
    };

    let nvpe = (fdim + 1).max(0) as usize;
    if nvpe == 0 || ne == 0 {
        return Ok(out);
    }

    let cell_idx_lo = |coord: f64, lo: f64, d: f64, nc: usize| -> usize {
        if d <= 0.0 {
            return 0;
        }
        let eps = 1e-9 * d;
        let c = ((coord - eps - lo) / d * nc as f64).floor() as i64;
        c.clamp(0, (nc - 1) as i64) as usize
    };
    let cell_idx_hi = |coord: f64, lo: f64, d: f64, nc: usize| -> usize {
        if d <= 0.0 {
            return 0;
        }
        let eps = 1e-9 * d;
        let c = ((coord + eps - lo) / d * nc as f64).floor() as i64;
        c.clamp(0, (nc - 1) as i64) as usize
    };
    let cell_range = |elo: [f64; 3], ehi: [f64; 3]| -> ([usize; 3], [usize; 3]) {
        (
            [
                cell_idx_lo(elo[0], minmax[0], dx, cx),
                cell_idx_lo(elo[1], minmax[1], dy, cy),
                cell_idx_lo(elo[2], minmax[2], dz, cz),
            ],
            [
                cell_idx_hi(ehi[0], minmax[0], dx, cx),
                cell_idx_hi(ehi[1], minmax[1], dy, cy),
                cell_idx_hi(ehi[2], minmax[2], dz, cz),
            ],
        )
    };

    let mv = minval();
    if dx <= mv || dy <= mv || dz <= mv {
        let mut has_element = vec![false; ncells];
        for e in 0..ne {
            let mut elo = [1e30_f64; 3];
            let mut ehi = [-1e30_f64; 3];
            for v in 0..nvpe {
                let vid = elems[nvpe * e + v] as usize;
                for j in 0..3 {
                    elo[j] = elo[j].min(vpos[3 * vid + j]);
                    ehi[j] = ehi[j].max(vpos[3 * vid + j]);
                }
            }
            let (c0, c1) = cell_range(elo, ehi);
            for ci in c0[0]..=c1[0] {
                for cj in c0[1]..=c1[1] {
                    for ck in c0[2]..=c1[2] {
                        has_element[ci * cy * cz + cj * cz + ck] = true;
                    }
                }
            }
        }
        if ncells > 1 {
            for c in 0..ncells {
                out.cell_empty[c] = !has_element[c];
                out.cell_full[c] = has_element[c];
                out.cell_vol[c] = if has_element[c] { 1.0 } else { 0.0 };
            }
        }
        return Ok(out);
    }

    let hx = dx / cx as f64;
    let hy = dy / cy as f64;
    let hz = dz / cz as f64;
    let mx = if cx > 1 { K_SLIVER_MARGIN * hx } else { 0.0 };
    let my = if cy > 1 { K_SLIVER_MARGIN * hy } else { 0.0 };
    let mz = if cz > 1 { K_SLIVER_MARGIN * hz } else { 0.0 };

    let order = spec_order.max(1) as usize;
    let nbasis = order + 1;
    let nq_axis = K_FCM_SUBDIV * nbasis;
    let nq_cell = nq_axis * nq_axis * nq_axis;
    let nmom = 2 * order + 1;
    let mut qpts = vec![0.0; nq_axis];
    let mut qwts = vec![0.0; nq_axis];
    composite_gauss_legendre(order, &mut qpts, &mut qwts)?;

    let h_proj = build_legendre_moment_projector(order, &qpts, &qwts);
    let n_duffy = if order == 1 { 5 } else { 8 };
    let mut duffy_pts = [0.0; 8];
    let mut duffy_wts = [0.0; 8];
    let n_duffy_cap = 2 * order + 1;
    let mut duffy_cap_pts = [0.0; 5];
    let mut duffy_cap_wts = [0.0; 5];
    quadrature_gauss_legendre(&mut duffy_pts, &mut duffy_wts, n_duffy, 0.0, 1.0)?;
    quadrature_gauss_legendre(
        &mut duffy_cap_pts,
        &mut duffy_cap_wts,
        n_duffy_cap,
        0.0,
        1.0,
    )?;

    let inv_hx = 1.0 / hx;
    let inv_hy = 1.0 / hy;
    let inv_hz = 1.0 / hz;

    let moments_to_cell_quad = |moments: &[[[f64; 5]; 5]; 5], c: usize, out: &mut FcmCells| {
        let vol_exact = moments[0][0][0];
        out.cell_empty[c] = false;
        if vol_exact >= 1.0 - 1e-7 {
            out.cell_full[c] = true;
            out.cell_vol[c] = 1.0;
            out.cell_alphas[c].clear();
        } else if vol_exact <= 1e-12 {
            out.cell_full[c] = false;
            out.cell_vol[c] = K_FCM_ALPHA_MIN;
            out.cell_alphas[c] = vec![K_FCM_ALPHA_MIN; nq_cell];
        } else {
            let mut t1 = [[[0.0; 6]; 5]; 5];
            for a in 0..nmom {
                for b in 0..nmom {
                    for pu in 0..nq_axis {
                        let mut s = 0.0;
                        for mc in 0..nmom {
                            s += moments[a][b][mc] * h_proj[pu][mc];
                        }
                        t1[a][b][pu] = s;
                    }
                }
            }
            let mut t2 = [[[0.0; 6]; 6]; 5];
            for a in 0..nmom {
                for pt in 0..nq_axis {
                    for pu in 0..nq_axis {
                        let mut s = 0.0;
                        for mb in 0..nmom {
                            s += t1[a][mb][pu] * h_proj[pt][mb];
                        }
                        t2[a][pt][pu] = s;
                    }
                }
            }
            let mut alphas = Vec::with_capacity(nq_cell);
            for ps in 0..nq_axis {
                for pt in 0..nq_axis {
                    for pu in 0..nq_axis {
                        let mut s = 0.0;
                        for ma in 0..nmom {
                            s += t2[ma][pt][pu] * h_proj[ps][ma];
                        }
                        alphas.push(K_FCM_ALPHA_MIN + (1.0 - K_FCM_ALPHA_MIN) * s);
                    }
                }
            }
            out.cell_full[c] = false;
            out.cell_vol[c] = K_FCM_ALPHA_MIN + (1.0 - K_FCM_ALPHA_MIN) * vol_exact.min(1.0);
            out.cell_alphas[c] = alphas;
        }
    };

    let mut has_element = vec![false; ncells];
    let mut has_core = vec![false; ncells];

    let finalize_binary = |has_elem: &[bool], has_cr: &[bool], out: &mut FcmCells| {
        let any_core = has_cr.iter().any(|&v| v);
        if ncells > 1 {
            for c in 0..ncells {
                let active = if any_core { has_cr[c] } else { has_elem[c] };
                out.cell_empty[c] = !active;
                out.cell_full[c] = active;
                out.cell_vol[c] = if active { 1.0 } else { 0.0 };
            }
        }
    };

    let integrate_tets = |tets_in: &[([f64; 3], [f64; 3], [f64; 3], [f64; 3])],
                          has_element: &mut [bool],
                          has_core: &mut [bool],
                          out: &mut FcmCells| {
        let vol_scale = hx * hy * hz;
        let bbox_eps = 1e-9 * dx.max(dy).max(dz).max(1e-6);
        let mut valid_tets: Vec<TetCellData> = Vec::with_capacity(tets_in.len());
        let mut cell_tets: Vec<Vec<usize>> = vec![Vec::new(); ncells];

        for &(v0, v1, v2, v3) in tets_in {
            let mut elo = [0.0; 3];
            let mut ehi = [0.0; 3];
            for j in 0..3 {
                elo[j] = v0[j].min(v1[j]).min(v2[j]).min(v3[j]);
                ehi[j] = v0[j].max(v1[j]).max(v2[j]).max(v3[j]);
            }
            let d1 = sub3(v1, v0);
            let d2 = sub3(v2, v0);
            let d3 = sub3(v3, v0);
            let c1 = cross3(d2, d3);
            let c2 = cross3(d3, d1);
            let c3 = cross3(d1, d2);
            let det = dot3(d1, c1);

            let tet_id = if det.abs() > 1e-14 * vol_scale {
                let inv_det = 1.0 / det;
                let (tv1, tv2) = if det > 0.0 { (v1, v2) } else { (v2, v1) };
                let td = TetCellData {
                    v: [v0, tv1, tv2, v3],
                    v0,
                    inv_m: [
                        [c1[0] * inv_det, c1[1] * inv_det, c1[2] * inv_det],
                        [c2[0] * inv_det, c2[1] * inv_det, c2[2] * inv_det],
                        [c3[0] * inv_det, c3[1] * inv_det, c3[2] * inv_det],
                    ],
                    lo: [elo[0] - bbox_eps, elo[1] - bbox_eps, elo[2] - bbox_eps],
                    hi: [ehi[0] + bbox_eps, ehi[1] + bbox_eps, ehi[2] + bbox_eps],
                    boundary_mask: 0x0F,
                };
                let id = valid_tets.len();
                valid_tets.push(td);
                Some(id)
            } else {
                None
            };

            let tet_ref = tet_id.map(|id| &valid_tets[id]);
            let (c0, c1) = cell_range(elo, ehi);
            for ci in c0[0]..=c1[0] {
                let bmin_x = minmax[0] + ci as f64 * hx;
                for cj in c0[1]..=c1[1] {
                    let bmin_y = minmax[1] + cj as f64 * hy;
                    for ck in c0[2]..=c1[2] {
                        let bmin_z = minmax[2] + ck as f64 * hz;
                        let bmin = [bmin_x, bmin_y, bmin_z];
                        let bmax = [bmin_x + hx, bmin_y + hy, bmin_z + hz];
                        if tet_intersects_box(v0, v1, v2, v3, tet_ref, bmin, bmax) {
                            let c = ci * cy * cz + cj * cz + ck;
                            has_element[c] = true;
                            let cmin = [bmin_x + mx, bmin_y + my, bmin_z + mz];
                            let cmax = [bmax[0] - mx, bmax[1] - my, bmax[2] - mz];
                            if tet_intersects_box(v0, v1, v2, v3, tet_ref, cmin, cmax) {
                                has_core[c] = true;
                            }
                            if let Some(id) = tet_id {
                                cell_tets[c].push(id);
                            }
                        }
                    }
                }
            }
        }

        let any_core = has_core.iter().any(|&v| v);
        if valid_tets.is_empty() {
            finalize_binary(has_element, has_core, out);
            return;
        }

        // Cancel shared interior faces with opposite orientation across valid_tets.
        let max_ext = dx.max(dy).max(dz).max(1e-6);
        let inv_tol = 1e9 / max_ext;
        let mut welded_id: HashMap<[i64; 3], i32> = HashMap::with_capacity(valid_tets.len() * 2);
        let mut get_welded_id = |p: [f64; 3]| -> i32 {
            let key = [
                ((p[0] - minmax[0]) * inv_tol).round() as i64,
                ((p[1] - minmax[1]) * inv_tol).round() as i64,
                ((p[2] - minmax[2]) * inv_tol).round() as i64,
            ];
            let next = welded_id.len() as i32;
            *welded_id.entry(key).or_insert(next)
        };
        const K_TET_FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let mut face_map: HashMap<[i32; 3], (usize, i32, usize, usize, usize, usize)> =
            HashMap::with_capacity(valid_tets.len() * 4);
        for (tid, td) in valid_tets.iter().enumerate() {
            let w = [
                get_welded_id(td.v[0]),
                get_welded_id(td.v[1]),
                get_welded_id(td.v[2]),
                get_welded_id(td.v[3]),
            ];
            for (f, &fc) in K_TET_FACES.iter().enumerate() {
                let mut s0 = w[fc[0]];
                let mut s1 = w[fc[1]];
                let mut s2 = w[fc[2]];
                let mut sign = 1_i32;
                if s0 > s1 {
                    core::mem::swap(&mut s0, &mut s1);
                    sign = -sign;
                }
                if s1 > s2 {
                    core::mem::swap(&mut s1, &mut s2);
                    sign = -sign;
                }
                if s0 > s1 {
                    core::mem::swap(&mut s0, &mut s1);
                    sign = -sign;
                }
                let entry = face_map.entry([s0, s1, s2]).or_insert((0, 0, 0, 0, 0, 0));
                if entry.0 == 0 {
                    entry.2 = tid;
                    entry.3 = f;
                } else if entry.0 == 1 {
                    entry.4 = tid;
                    entry.5 = f;
                }
                entry.0 += 1;
                entry.1 += sign;
            }
        }
        for &(cnt, sgn, tid0, f0, tid1, f1) in face_map.values() {
            if cnt == 2 && sgn == 0 {
                valid_tets[tid0].boundary_mask &= !(1 << f0);
                valid_tets[tid1].boundary_mask &= !(1 << f1);
            }
        }

        for ci in 0..cx {
            let bmin_x = minmax[0] + ci as f64 * hx;
            for cj in 0..cy {
                let bmin_y = minmax[1] + cj as f64 * hy;
                for ck in 0..cz {
                    let bmin_z = minmax[2] + ck as f64 * hz;
                    let c = ci * cy * cz + cj * cz + ck;
                    let active = if any_core {
                        has_core[c]
                    } else {
                        has_element[c]
                    };
                    if !active {
                        if ncells > 1 {
                            out.cell_empty[c] = true;
                            out.cell_full[c] = false;
                            out.cell_vol[c] = 0.0;
                        } else {
                            out.cell_empty[c] = false;
                            out.cell_full[c] = false;
                            out.cell_vol[c] = K_FCM_ALPHA_MIN;
                            out.cell_alphas[c] = vec![K_FCM_ALPHA_MIN; nq_cell];
                        }
                        continue;
                    }
                    let bmin = [bmin_x, bmin_y, bmin_z];
                    let bmax = [bmin_x + hx, bmin_y + hy, bmin_z + hz];
                    let mut has_boundary = false;
                    'bcheck: for &tid in &cell_tets[c] {
                        let td = &valid_tets[tid];
                        if td.boundary_mask == 0 {
                            continue;
                        }
                        for (f, &fc) in K_TET_FACES.iter().enumerate() {
                            if (td.boundary_mask & (1 << f)) == 0 {
                                continue;
                            }
                            if triangle_intersects_box(
                                td.v[fc[0]],
                                td.v[fc[1]],
                                td.v[fc[2]],
                                bmin,
                                bmax,
                            ) {
                                has_boundary = true;
                                break 'bcheck;
                            }
                        }
                    }
                    if !has_boundary {
                        out.cell_empty[c] = false;
                        out.cell_full[c] = true;
                        out.cell_vol[c] = 1.0;
                        out.cell_alphas[c].clear();
                        continue;
                    }
                    let mut moments = [[[0.0; 5]; 5]; 5];
                    for &tid in &cell_tets[c] {
                        let td = &valid_tets[tid];
                        let mut lv = [[0.0; 3]; 4];
                        for k in 0..4 {
                            lv[k] = [
                                (td.v[k][0] - bmin_x) * inv_hx,
                                (td.v[k][1] - bmin_y) * inv_hy,
                                (td.v[k][2] - bmin_z) * inv_hz,
                            ];
                        }
                        accumulate_clipped_tet_moments(
                            lv[0],
                            lv[1],
                            lv[2],
                            lv[3],
                            td.boundary_mask,
                            1.0,
                            nmom,
                            n_duffy,
                            &duffy_pts,
                            &duffy_wts,
                            n_duffy_cap,
                            &duffy_cap_pts,
                            &duffy_cap_wts,
                            &mut moments,
                        );
                    }
                    moments_to_cell_quad(&moments, c, out);
                }
            }
        }
    };

    if fdim == 3 {
        let mut tets = Vec::with_capacity(ne);
        for e in 0..ne {
            tets.push((
                pt3(vpos, elems[4 * e] as usize),
                pt3(vpos, elems[4 * e + 1] as usize),
                pt3(vpos, elems[4 * e + 2] as usize),
                pt3(vpos, elems[4 * e + 3] as usize),
            ));
        }
        integrate_tets(&tets, &mut has_element, &mut has_core, &mut out);
    } else if fdim == 2 {
        let origin = [
            f64::midpoint(minmax[0], minmax[3]),
            f64::midpoint(minmax[1], minmax[4]),
            f64::midpoint(minmax[2], minmax[5]),
        ];
        let vol_scale = hx * hy * hz;
        let mut total_det = 0.0;
        let mut has_pos = false;
        let mut has_neg = false;
        let mut is_closed = is_closed_surface_mesh(vpos, elems, ne, minmax);
        if is_closed {
            for e in 0..ne {
                let a = pt3(vpos, elems[3 * e] as usize);
                let b = pt3(vpos, elems[3 * e + 1] as usize);
                let c = pt3(vpos, elems[3 * e + 2] as usize);
                let det = dot3(sub3(a, origin), cross3(sub3(b, origin), sub3(c, origin)));
                total_det += det;
                if det > 1e-14 * vol_scale {
                    has_pos = true;
                }
                if det < -1e-14 * vol_scale {
                    has_neg = true;
                }
            }
            if total_det.abs() <= 1e-12 * vol_scale {
                is_closed = false;
            }
        }

        if is_closed && !(has_pos && has_neg) {
            let mut tets = Vec::with_capacity(ne);
            for e in 0..ne {
                tets.push((
                    origin,
                    pt3(vpos, elems[3 * e] as usize),
                    pt3(vpos, elems[3 * e + 1] as usize),
                    pt3(vpos, elems[3 * e + 2] as usize),
                ));
            }
            integrate_tets(&tets, &mut has_element, &mut has_core, &mut out);
            return Ok(out);
        }

        let mut tris = Vec::with_capacity(ne);
        let mut cell_tris: Vec<Vec<usize>> = vec![Vec::new(); ncells];
        for e in 0..ne {
            let v0 = pt3(vpos, elems[3 * e] as usize);
            let v1 = pt3(vpos, elems[3 * e + 1] as usize);
            let v2 = pt3(vpos, elems[3 * e + 2] as usize);
            tris.push(TriCellData {
                a: v0,
                b: v1,
                c: v2,
            });
            let elo = [
                v0[0].min(v1[0]).min(v2[0]),
                v0[1].min(v1[1]).min(v2[1]),
                v0[2].min(v1[2]).min(v2[2]),
            ];
            let ehi = [
                v0[0].max(v1[0]).max(v2[0]),
                v0[1].max(v1[1]).max(v2[1]),
                v0[2].max(v1[2]).max(v2[2]),
            ];
            let (c0, c1) = cell_range(elo, ehi);
            for ci in c0[0]..=c1[0] {
                let bmin_x = minmax[0] + ci as f64 * hx;
                for cj in c0[1]..=c1[1] {
                    let bmin_y = minmax[1] + cj as f64 * hy;
                    for ck in c0[2]..=c1[2] {
                        let bmin_z = minmax[2] + ck as f64 * hz;
                        let bmin = [bmin_x, bmin_y, bmin_z];
                        let bmax = [bmin_x + hx, bmin_y + hy, bmin_z + hz];
                        if triangle_intersects_box(v0, v1, v2, bmin, bmax) {
                            let c = ci * cy * cz + cj * cz + ck;
                            has_element[c] = true;
                            let cmin = [bmin_x + mx, bmin_y + my, bmin_z + mz];
                            let cmax = [bmax[0] - mx, bmax[1] - my, bmax[2] - mz];
                            if triangle_intersects_box(v0, v1, v2, cmin, cmax) {
                                has_core[c] = true;
                            }
                            cell_tris[c].push(e);
                        }
                    }
                }
            }
        }

        let winding_bvh = FastWindingBvh::build(&tris);
        const K_WINDING_THRESHOLD: f64 = 0.5 - 1e-5;
        let mut any_inside = is_closed;
        let mut is_cut_cell = vec![false; ncells];

        for ci in 0..cx {
            let bmin_x = minmax[0] + ci as f64 * hx;
            for cj in 0..cy {
                let bmin_y = minmax[1] + cj as f64 * hy;
                for ck in 0..cz {
                    let bmin_z = minmax[2] + ck as f64 * hz;
                    let c = ci * cy * cz + cj * cz + ck;
                    if !has_element[c] || (!has_core[c] && ncells > 1) {
                        let inside = if !has_element[c] && ck > 0 && !has_element[c - 1] {
                            out.cell_full[c - 1]
                        } else if !has_element[c] && cj > 0 && !has_element[c - cz] {
                            out.cell_full[c - cz]
                        } else if !has_element[c] && ci > 0 && !has_element[c - cy * cz] {
                            out.cell_full[c - cy * cz]
                        } else {
                            let center = [bmin_x + 0.5 * hx, bmin_y + 0.5 * hy, bmin_z + 0.5 * hz];
                            winding_bvh.evaluate(center).abs() >= K_WINDING_THRESHOLD
                        };
                        if !has_element[c] {
                            if inside {
                                any_inside = true;
                                out.cell_empty[c] = false;
                                out.cell_full[c] = true;
                                out.cell_vol[c] = 1.0;
                            } else {
                                out.cell_empty[c] = ncells > 1;
                                out.cell_full[c] = false;
                                out.cell_vol[c] = if ncells > 1 { 0.0 } else { K_FCM_ALPHA_MIN };
                                if ncells == 1 {
                                    out.cell_alphas[c] = vec![K_FCM_ALPHA_MIN; nq_cell];
                                }
                            }
                            continue;
                        } else if !inside {
                            out.cell_empty[c] = true;
                            out.cell_full[c] = false;
                            out.cell_vol[c] = 0.0;
                            continue;
                        }
                    }

                    if is_closed {
                        is_cut_cell[c] = true;
                        continue;
                    }

                    // Open/non-watertight triangle soup fallback via composite Gauss sampling.
                    let mut sub_cut = [[[false; K_FCM_SUBDIV]; K_FCM_SUBDIV]; K_FCM_SUBDIV];
                    let mut sub_in = [[[false; K_FCM_SUBDIV]; K_FCM_SUBDIV]; K_FCM_SUBDIV];
                    for si in 0..K_FCM_SUBDIV {
                        let smin_x = bmin_x + (si as f64 * hx) / K_FCM_SUBDIV as f64;
                        let smax_x = bmin_x + ((si + 1) as f64 * hx) / K_FCM_SUBDIV as f64;
                        for sj in 0..K_FCM_SUBDIV {
                            let smin_y = bmin_y + (sj as f64 * hy) / K_FCM_SUBDIV as f64;
                            let smax_y = bmin_y + ((sj + 1) as f64 * hy) / K_FCM_SUBDIV as f64;
                            for sk in 0..K_FCM_SUBDIV {
                                let smin = [
                                    smin_x,
                                    smin_y,
                                    bmin_z + (sk as f64 * hz) / K_FCM_SUBDIV as f64,
                                ];
                                let smax = [
                                    smax_x,
                                    smax_y,
                                    bmin_z + ((sk + 1) as f64 * hz) / K_FCM_SUBDIV as f64,
                                ];
                                let cut = cell_tris[c].iter().any(|&tid| {
                                    triangle_intersects_box(
                                        tris[tid].a,
                                        tris[tid].b,
                                        tris[tid].c,
                                        smin,
                                        smax,
                                    )
                                });
                                sub_cut[si][sj][sk] = cut;
                                if !cut {
                                    let sc = [
                                        f64::midpoint(smin[0], smax[0]),
                                        f64::midpoint(smin[1], smax[1]),
                                        f64::midpoint(smin[2], smax[2]),
                                    ];
                                    sub_in[si][sj][sk] =
                                        winding_bvh.evaluate(sc).abs() >= K_WINDING_THRESHOLD;
                                }
                            }
                        }
                    }

                    let mut alphas = vec![K_FCM_ALPHA_MIN; nq_cell];
                    let mut n_inside = 0_usize;
                    let mut vol = 0.0;
                    let mut q_idx = 0_usize;
                    for ps in 0..nq_axis {
                        let si = ps / nbasis;
                        let x_coord = bmin_x + qpts[ps] * hx;
                        let ws = qwts[ps];
                        for pt in 0..nq_axis {
                            let sj = pt / nbasis;
                            let y_coord = bmin_y + qpts[pt] * hy;
                            let wst = ws * qwts[pt];
                            for pu in 0..nq_axis {
                                let sk = pu / nbasis;
                                let w_q = wst * qwts[pu];
                                let inside = if sub_cut[si][sj][sk] {
                                    let x_q = [x_coord, y_coord, bmin_z + qpts[pu] * hz];
                                    winding_bvh.evaluate(x_q).abs() >= K_WINDING_THRESHOLD
                                } else {
                                    sub_in[si][sj][sk]
                                };
                                if inside {
                                    alphas[q_idx] = 1.0;
                                    n_inside += 1;
                                    any_inside = true;
                                }
                                vol += w_q * alphas[q_idx];
                                q_idx += 1;
                            }
                        }
                    }
                    out.cell_empty[c] = false;
                    if n_inside == nq_cell {
                        out.cell_full[c] = true;
                        out.cell_vol[c] = 1.0;
                    } else {
                        out.cell_full[c] = false;
                        out.cell_vol[c] = vol;
                        out.cell_alphas[c] = alphas;
                    }
                }
            }
        }

        if is_closed {
            let mut cell_moments = vec![[[[0.0; 5]; 5]; 5]; ncells];
            let orient = if total_det >= 0.0 { 1.0 } else { -1.0 };
            for t in &tris {
                let det = dot3(
                    sub3(t.a, origin),
                    cross3(sub3(t.b, origin), sub3(t.c, origin)),
                );
                let positive = det > 0.0 || det.abs() <= 1e-14 * vol_scale;
                let sign_w = if positive { orient } else { -orient };
                let tv = [
                    origin,
                    if positive { t.a } else { t.b },
                    if positive { t.b } else { t.a },
                    t.c,
                ];
                let mut elo = [0.0; 3];
                let mut ehi = [0.0; 3];
                for j in 0..3 {
                    elo[j] = origin[j].min(t.a[j]).min(t.b[j]).min(t.c[j]);
                    ehi[j] = origin[j].max(t.a[j]).max(t.b[j]).max(t.c[j]);
                }
                let (c_lo, c_hi) = cell_range(elo, ehi);
                for ci in c_lo[0]..=c_hi[0] {
                    let bmin_x = minmax[0] + ci as f64 * hx;
                    for cj in c_lo[1]..=c_hi[1] {
                        let bmin_y = minmax[1] + cj as f64 * hy;
                        for ck in c_lo[2]..=c_hi[2] {
                            let cidx = ci * cy * cz + cj * cz + ck;
                            if !is_cut_cell[cidx] {
                                continue;
                            }
                            let bmin_z = minmax[2] + ck as f64 * hz;
                            let mut lv = [[0.0; 3]; 4];
                            for k in 0..4 {
                                lv[k] = [
                                    (tv[k][0] - bmin_x) * inv_hx,
                                    (tv[k][1] - bmin_y) * inv_hy,
                                    (tv[k][2] - bmin_z) * inv_hz,
                                ];
                            }
                            accumulate_clipped_tet_moments(
                                lv[0],
                                lv[1],
                                lv[2],
                                lv[3],
                                0x08,
                                sign_w,
                                nmom,
                                n_duffy,
                                &duffy_pts,
                                &duffy_wts,
                                n_duffy_cap,
                                &duffy_cap_pts,
                                &duffy_cap_wts,
                                &mut cell_moments[cidx],
                            );
                        }
                    }
                }
            }
            for c in 0..ncells {
                if is_cut_cell[c] {
                    moments_to_cell_quad(&cell_moments[c], c, &mut out);
                }
            }
        }

        if !any_inside {
            finalize_binary(&has_element, &has_core, &mut out);
        }
    } else {
        // 1D segments.
        for e in 0..ne {
            let v0 = pt3(vpos, elems[2 * e] as usize);
            let v1 = pt3(vpos, elems[2 * e + 1] as usize);
            let elo = [v0[0].min(v1[0]), v0[1].min(v1[1]), v0[2].min(v1[2])];
            let ehi = [v0[0].max(v1[0]), v0[1].max(v1[1]), v0[2].max(v1[2])];
            let (c0, c1) = cell_range(elo, ehi);
            for ci in c0[0]..=c1[0] {
                let bmin_x = minmax[0] + ci as f64 * hx;
                for cj in c0[1]..=c1[1] {
                    let bmin_y = minmax[1] + cj as f64 * hy;
                    for ck in c0[2]..=c1[2] {
                        let bmin_z = minmax[2] + ck as f64 * hz;
                        let bmin = [bmin_x, bmin_y, bmin_z];
                        let bmax = [bmin_x + hx, bmin_y + hy, bmin_z + hz];
                        if segment_intersects_box(v0, v1, bmin, bmax) {
                            let c = ci * cy * cz + cj * cz + ck;
                            has_element[c] = true;
                            let cmin = [bmin_x + mx, bmin_y + my, bmin_z + mz];
                            let cmax = [bmax[0] - mx, bmax[1] - my, bmax[2] - mz];
                            if segment_intersects_box(v0, v1, cmin, cmax) {
                                has_core[c] = true;
                            }
                        }
                    }
                }
            }
        }
        finalize_binary(&has_element, &has_core, &mut out);
    }

    Ok(out)
}

#[inline]
fn node_cell_range(g: usize, order: usize, nc: usize) -> (usize, usize) {
    let cmin = if g == 0 { 0 } else { (g - 1) / order };
    let cmax = (g / order).min(nc - 1);
    (cmin, cmax)
}

/// Return `true` when all cells adjacent to lattice node `(gi, gj, gk)` are empty
/// (`mjCFlex::NodeInEmptyCells`).
#[must_use]
pub(crate) fn node_in_empty_cells(
    cellcount: [i32; 3],
    order: i32,
    cell_empty: &[bool],
    gi: usize,
    gj: usize,
    gk: usize,
) -> bool {
    if cell_empty.is_empty() || order <= 0 {
        return false;
    }
    let cx = cellcount[0] as usize;
    let cy = cellcount[1] as usize;
    let cz = cellcount[2] as usize;
    let ord = order as usize;
    let (ci_min, ci_max) = node_cell_range(gi, ord, cx);
    let (cj_min, cj_max) = node_cell_range(gj, ord, cy);
    let (ck_min, ck_max) = node_cell_range(gk, ord, cz);
    for ci in ci_min..=ci_max {
        for cj in cj_min..=cj_max {
            for ck in ck_min..=ck_max {
                if !cell_empty[ci * cy * cz + cj * cz + ck] {
                    return false;
                }
            }
        }
    }
    true
}

#[inline]
fn mass_basis_1d(s: f64, l: usize, order: usize) -> f64 {
    if order == 1 {
        if l == 0 { 1.0 - s } else { s }
    } else if l == 0 {
        0.5 * (1.0 - s) * (1.0 - s)
    } else if l == 1 {
        0.5 + s * (1.0 - s)
    } else {
        0.5 * s * s
    }
}

/// Compute FCM volume-weighted nodal mass weight for node `(gi, gj, gk)`
/// (`mjCFlex::NodeMassWeight`).
pub(crate) fn node_mass_weight(
    cellcount: [i32; 3],
    spec_order: i32,
    cells: &FcmCells,
    gi: usize,
    gj: usize,
    gk: usize,
) -> Result<f64, SpecError> {
    let cx = cellcount[0] as usize;
    let cy = cellcount[1] as usize;
    let cz = cellcount[2] as usize;
    let order = spec_order.max(1) as usize;
    let nbasis = order + 1;
    let nq_axis = K_FCM_SUBDIV * nbasis;

    let mut qpts = [0.0; 6];
    let mut qwts = [0.0; 6];
    composite_gauss_legendre(order, &mut qpts[..nq_axis], &mut qwts[..nq_axis])?;
    let mut m1d = [[0.0; 6]; 3];
    for l in 0..nbasis {
        for p in 0..nq_axis {
            m1d[l][p] = qwts[p] * mass_basis_1d(qpts[p], l, order);
        }
    }
    let full_w: &[f64] = if order == 1 {
        &[0.5, 0.5]
    } else {
        &[1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0]
    };

    let (ci_min, ci_max) = node_cell_range(gi, order, cx);
    let (cj_min, cj_max) = node_cell_range(gj, order, cy);
    let (ck_min, ck_max) = node_cell_range(gk, order, cz);

    let mut weight = 0.0;
    for ci in ci_min..=ci_max {
        for cj in cj_min..=cj_max {
            for ck in ck_min..=ck_max {
                let c = ci * cy * cz + cj * cz + ck;
                if !cells.cell_empty.is_empty() && cells.cell_empty[c] {
                    continue;
                }
                let li = gi - ci * order;
                let lj = gj - cj * order;
                let lk = gk - ck * order;
                let w_full = full_w[li] * full_w[lj] * full_w[lk];
                if c >= cells.cell_alphas.len() || cells.cell_alphas[c].is_empty() {
                    weight += w_full;
                } else {
                    let alphas = &cells.cell_alphas[c];
                    let ms = &m1d[li];
                    let mt = &m1d[lj];
                    let mu = &m1d[lk];
                    let mut c_weight = 0.0;
                    let mut q_idx = 0_usize;
                    for ps in 0..nq_axis {
                        let ws = ms[ps];
                        for pt in 0..nq_axis {
                            let wst = ws * mt[pt];
                            for pu in 0..nq_axis {
                                c_weight += wst * mu[pu] * alphas[q_idx];
                                q_idx += 1;
                            }
                        }
                    }
                    weight += c_weight.max(K_FCM_MASS_MIN * w_full);
                }
            }
        }
    }
    Ok(weight)
}

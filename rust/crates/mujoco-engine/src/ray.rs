// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Ray casting against primitive geoms, triangles, `BVH` meshes, mesh sites, heightfields,
//! signed distance fields, flexes, skins, and batched multi-ray cone-culled queries
//! (`src/engine/engine_ray.h` and `src/engine/engine_ray.c` port).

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
use core::mem::{align_of, size_of};

use mujoco_types::{
    GeomType, MJ_MAXTREEDEPTH, MJ_MINVAL, MjData, MjModel, Real, i32_to_real, usize_to_real,
};

use crate::math::{
    add_scl3, add_to3, add3, dist3, dot3, mju_max, mju_min, mju_round, mul_mat_mat3,
    mul_mat_t_vec3, mul_mat_vec3, norm3, normalize3, scl3, sub3, zero3,
};
use crate::sort::mj_sort;
use crate::spatial::{cross, quat_2_mat, quat_z_2_vec};

/// Number of visualization groups (`mjNGROUP`).
const MJ_NGROUP: i32 = 6;

/// Rounding tolerance (`~1e3 * eps`) for bounding-sphere projection, cone threshold, and distance (`mjRAY_BOUNDEPS`).
#[cfg(feature = "single-precision")]
const MJ_RAY_BOUNDEPS: Real = 1e-4;
#[cfg(not(feature = "single-precision"))]
const MJ_RAY_BOUNDEPS: Real = 1e-12;

/// Coordinate tolerance keeping heightfield cell bounds and vertical rejection watertight.
#[cfg(feature = "single-precision")]
const HFIELD_EPS: Real = 1e-4;
#[cfg(not(feature = "single-precision"))]
const HFIELD_EPS: Real = 1e-11;

/// `BVH` slab pruning tolerances for float-narrowed `mesh_vert` and `AABB` rounding.
#[cfg(feature = "single-precision")]
const SLAB_PAD: Real = 1.0 + 1e-4;
#[cfg(feature = "single-precision")]
const AABB_EPS: Real = 4.0 * f32::EPSILON;
#[cfg(feature = "single-precision")]
const SRC_EPS: Real = 4.0 * f32::EPSILON;
#[cfg(feature = "single-precision")]
const FLT_MIN_REAL: Real = f32::MIN_POSITIVE;

#[cfg(not(feature = "single-precision"))]
const SLAB_PAD: Real = 1.0 + 1e-11;
#[cfg(not(feature = "single-precision"))]
const AABB_EPS: Real = 4.0 * (f32::EPSILON as f64);
#[cfg(not(feature = "single-precision"))]
const SRC_EPS: Real = 4.0 * f64::EPSILON;
#[cfg(not(feature = "single-precision"))]
const FLT_MIN_REAL: Real = f32::MIN_POSITIVE as f64;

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
fn mjsize_usize(n: i64) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

#[inline]
#[allow(clippy::cast_lossless, clippy::unnecessary_cast)]
const fn f32_to_real(x: f32) -> Real {
    x as Real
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

// ------------------------------ Utility functions ------------------------------

/// Map world-frame ray `(pnt, vec)` into local geom frame `(pos, mat)` (`ray_map`).
#[inline]
fn ray_map(
    pos: &[Real; 3],
    mat: &[Real; 9],
    pnt: &[Real; 3],
    vec: &[Real; 3],
) -> ([Real; 3], [Real; 3]) {
    let dif = [pnt[0] - pos[0], pnt[1] - pos[1], pnt[2] - pos[2]];
    let lpnt = [
        mat[0] * dif[0] + mat[3] * dif[1] + mat[6] * dif[2],
        mat[1] * dif[0] + mat[4] * dif[1] + mat[7] * dif[2],
        mat[2] * dif[0] + mat[5] * dif[1] + mat[8] * dif[2],
    ];
    let lvec = [
        mat[0] * vec[0] + mat[3] * vec[1] + mat[6] * vec[2],
        mat[1] * vec[0] + mat[4] * vec[1] + mat[7] * vec[2],
        mat[2] * vec[0] + mat[5] * vec[1] + mat[8] * vec[2],
    ];
    (lpnt, lvec)
}

/// Construct orthonormal basis `(b0, b1)` of the plane perpendicular to `vec` (`vec2 = dot(vec, vec)`, `ray_basis`).
#[inline]
fn ray_basis(vec: &[Real; 3], vec2: Real) -> ([Real; 3], [Real; 3]) {
    let mut b0: [Real; 3] = [1.0, 1.0, 1.0];
    if vec[0].abs() >= vec[1].abs() && vec[0].abs() >= vec[2].abs() {
        b0[0] = 0.0;
    } else if vec[1].abs() >= vec[2].abs() {
        b0[1] = 0.0;
    } else {
        b0[2] = 0.0;
    }
    let mut b1 = add_scl3(&b0, vec, -dot3(vec, &b0) / vec2);
    let _ = normalize3(&mut b1);
    b0 = cross(&b1, vec);
    let _ = normalize3(&mut b0);
    (b0, b1)
}

/// Return `true` when `geomid` is excluded by body, opacity, static flag, or `geomgroup` (`ray_eliminate`).
#[inline]
#[allow(clippy::float_cmp)]
fn ray_eliminate(
    model: &MjModel,
    geomid: usize,
    geomgroup: Option<&[u8]>,
    flg_static: bool,
    bodyexclude: i32,
) -> bool {
    if model.geom_bodyid[geomid] == bodyexclude {
        return true;
    }

    let matid = model.geom_matid[geomid];
    if matid < 0 && model.geom_rgba[4 * geomid + 3] == 0.0 {
        return true;
    }
    if matid >= 0 && model.mat_rgba[4 * idx(matid) + 3] == 0.0 {
        return true;
    }

    if !flg_static && model.body_weldid[idx(model.geom_bodyid[geomid])] == 0 {
        return true;
    }

    let Some(gg) = geomgroup else {
        return false;
    };

    let groupid = idx(model.geom_group[geomid].clamp(0, MJ_NGROUP - 1));
    gg.get(groupid).copied().unwrap_or(0) == 0
}

/// Cull `geomid` by its bounding sphere; return `true` if ray cannot improve `dist` (`ray_cull`).
#[inline]
fn ray_cull(
    model: &MjModel,
    data: &MjData,
    geomid: usize,
    pnt: &[Real; 3],
    dir: &[Real; 3],
    vec_len: Real,
    dist: Real,
) -> bool {
    let rbound = model.geom_rbound[geomid];
    if rbound <= 0.0 || model.geom_type[geomid] == (GeomType::Sdf as i32) {
        return false;
    }

    let gpos = slice3(&data.geom_xpos, 3 * geomid);
    let dif = sub3(&gpos, pnt);
    let proj = dot3(&dif, dir);
    let rpad = rbound + MJ_RAY_BOUNDEPS * (proj.abs() + rbound);

    // Behind ray origin.
    if proj + rpad < 0.0 {
        return true;
    }

    // Beyond closest hit.
    if dist >= 0.0 && proj - rpad > dist * vec_len {
        return true;
    }

    // Outside bounding sphere.
    let perp = add_scl3(&dif, dir, -proj);
    dot3(&perp, &perp) > rpad * rpad
}

/// Solve `a * x^2 + 2 * b * x + c = 0`, writing both roots to `x` and returning the smallest
/// non-negative root, or `-1.0` if none exists (`ray_quad`).
#[inline]
fn ray_quad(a: Real, b: Real, c: Real, x: &mut [Real; 2]) -> Real {
    let det = b * b - a * c;
    if det < 0.0 || a < MJ_MINVAL {
        x[0] = -1.0;
        x[1] = -1.0;
        return -1.0;
    }

    let sqrt_det = det.sqrt();
    x[0] = (-b - sqrt_det) / a;
    x[1] = (-b + sqrt_det) / a;

    if x[0] >= 0.0 {
        x[0]
    } else if x[1] >= 0.0 {
        x[1]
    } else {
        -1.0
    }
}

/// Intersect ray `lpnt + x * lvec` (`x >= 0`) with triangle `v`, given precomputed normal-plane
/// basis `(b0, b1)` (`mju_rayTriangle`).
///
/// Returns ray multiplier `x >= 0.0` on hit, or `-1.0` on miss (zeroing `normal` when provided).
pub fn ray_triangle(
    v: &[[Real; 3]; 3],
    lpnt: &[Real; 3],
    lvec: &[Real; 3],
    b0: &[Real; 3],
    b1: &[Real; 3],
    normal: Option<&mut [Real; 3]>,
) -> Real {
    let mut normal = normal;
    if let Some(ref mut n) = normal {
        zero3(n);
    }

    let mut dif: [[Real; 3]; 3] = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            dif[i][j] = v[i][j] - lpnt[j];
        }
    }

    let mut planar: [[Real; 2]; 3] = [[0.0; 2]; 3];
    for i in 0..3 {
        planar[i][0] = dot3(b0, &dif[i]);
        planar[i][1] = dot3(b1, &dif[i]);
    }

    // Reject if all three vertices project strictly to the same side of either basis axis.
    if (planar[0][0] > 0.0 && planar[1][0] > 0.0 && planar[2][0] > 0.0)
        || (planar[0][0] < 0.0 && planar[1][0] < 0.0 && planar[2][0] < 0.0)
        || (planar[0][1] > 0.0 && planar[1][1] > 0.0 && planar[2][1] > 0.0)
        || (planar[0][1] < 0.0 && planar[1][1] < 0.0 && planar[2][1] < 0.0)
    {
        return -1.0;
    }

    // Barycentric test in normal plane: `A = [p0 - p2, p1 - p2]`, `b = -p2`.
    let a = [
        planar[0][0] - planar[2][0],
        planar[1][0] - planar[2][0],
        planar[0][1] - planar[2][1],
        planar[1][1] - planar[2][1],
    ];
    let b = [-planar[2][0], -planar[2][1]];
    let det = a[0] * a[3] - a[1] * a[2];
    if det.abs() < MJ_MINVAL {
        return -1.0;
    }
    let t0 = (a[3] * b[0] - a[1] * b[1]) / det;
    let t1 = (-a[2] * b[0] + a[0] * b[1]) / det;

    if t0 < 0.0 || t1 < 0.0 || t0 + t1 > 1.0 {
        return -1.0;
    }

    // Intersect ray with triangle plane.
    dif[0] = sub3(&v[0], &v[2]);
    dif[1] = sub3(&v[1], &v[2]);
    dif[2] = sub3(lpnt, &v[2]);
    let mut nrm = cross(&dif[0], &dif[1]);
    let denom = dot3(lvec, &nrm);
    if denom.abs() < MJ_MINVAL {
        return -1.0;
    }

    let x = -dot3(&dif[2], &nrm) / denom;
    if x < 0.0 {
        return -1.0;
    }

    if let Some(n_out) = normal {
        let _ = normalize3(&mut nrm);
        *n_out = nrm;
    }

    x
}

// ------------------------------ Primitive geom intersections ------------------------------

fn ray_plane(
    pos: &[Real; 3],
    mat: &[Real; 9],
    size: &[Real; 3],
    pnt: &[Real; 3],
    vec: &[Real; 3],
    mut normal: Option<&mut [Real; 3]>,
) -> Real {
    if let Some(ref mut n) = normal {
        zero3(n);
    }

    let (lpnt, lvec) = ray_map(pos, mat, pnt, vec);

    if lvec[2] > -MJ_MINVAL {
        return -1.0;
    }

    let x = -lpnt[2] / lvec[2];
    if x < 0.0 {
        return -1.0;
    }
    let p0 = lpnt[0] + x * lvec[0];
    let p1 = lpnt[1] + x * lvec[1];

    if (size[0] <= 0.0 || p0.abs() <= size[0]) && (size[1] <= 0.0 || p1.abs() <= size[1]) {
        if let Some(n_out) = normal {
            *n_out = [mat[2], mat[5], mat[8]];
        }
        x
    } else {
        -1.0
    }
}

fn ray_sphere(
    pos: &[Real; 3],
    dist_sqr: Real,
    pnt: &[Real; 3],
    vec: &[Real; 3],
    normal: Option<&mut [Real; 3]>,
) -> Real {
    let dif = [pnt[0] - pos[0], pnt[1] - pos[1], pnt[2] - pos[2]];
    let a = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
    let b = vec[0] * dif[0] + vec[1] * dif[1] + vec[2] * dif[2];
    let c = dif[0] * dif[0] + dif[1] * dif[1] + dif[2] * dif[2] - dist_sqr;

    let mut xx: [Real; 2] = [0.0; 2];
    let x = ray_quad(a, b, c, &mut xx);

    if let Some(n_out) = normal {
        if x < 0.0 {
            zero3(n_out);
        } else {
            let s = add_scl3(pnt, vec, x);
            *n_out = sub3(&s, pos);
            let _ = normalize3(n_out);
        }
    }

    x
}

fn ray_capsule(
    pos: &[Real; 3],
    mat: &[Real; 9],
    size: &[Real; 3],
    pnt: &[Real; 3],
    vec: &[Real; 3],
    normal: Option<&mut [Real; 3]>,
) -> Real {
    let ssz = size[0] + size[1];
    if ray_sphere(pos, ssz * ssz, pnt, vec, None) < 0.0 {
        if let Some(n_out) = normal {
            zero3(n_out);
        }
        return -1.0;
    }

    let (lpnt, lvec) = ray_map(pos, mat, pnt, vec);

    let mut x: Real = -1.0;
    let mut hit_type = 0_i32;
    let mut xx: [Real; 2] = [0.0; 2];

    // Cylinder round side.
    let mut a = lvec[0] * lvec[0] + lvec[1] * lvec[1];
    let mut b = lvec[0] * lpnt[0] + lvec[1] * lpnt[1];
    let mut c = lpnt[0] * lpnt[0] + lpnt[1] * lpnt[1] - size[0] * size[0];
    let sol = ray_quad(a, b, c, &mut xx);
    if sol >= 0.0 && (lpnt[2] + sol * lvec[2]).abs() <= size[1] {
        x = sol;
        hit_type = 0;
    }

    // Top cap.
    let mut ldif = [lpnt[0], lpnt[1], lpnt[2] - size[1]];
    a = lvec[0] * lvec[0] + lvec[1] * lvec[1] + lvec[2] * lvec[2];
    b = lvec[0] * ldif[0] + lvec[1] * ldif[1] + lvec[2] * ldif[2];
    c = ldif[0] * ldif[0] + ldif[1] * ldif[1] + ldif[2] * ldif[2] - size[0] * size[0];
    let _ = ray_quad(a, b, c, &mut xx);
    for &root in &xx {
        if root >= 0.0 && lpnt[2] + root * lvec[2] >= size[1] && (x < 0.0 || root < x) {
            x = root;
            hit_type = 1;
        }
    }

    // Bottom cap.
    ldif[2] = lpnt[2] + size[1];
    b = lvec[0] * ldif[0] + lvec[1] * ldif[1] + lvec[2] * ldif[2];
    c = ldif[0] * ldif[0] + ldif[1] * ldif[1] + ldif[2] * ldif[2] - size[0] * size[0];
    let _ = ray_quad(a, b, c, &mut xx);
    for &root in &xx {
        if root >= 0.0 && lpnt[2] + root * lvec[2] <= -size[1] && (x < 0.0 || root < x) {
            x = root;
            hit_type = -1;
        }
    }

    if let Some(n_out) = normal {
        if x < 0.0 {
            zero3(n_out);
        } else {
            let mut n_local = [
                lpnt[0] + lvec[0] * x,
                lpnt[1] + lvec[1] * x,
                if hit_type == 0 {
                    0.0
                } else {
                    lpnt[2] + lvec[2] * x - size[1] * i32_to_real(hit_type)
                },
            ];
            let _ = normalize3(&mut n_local);
            *n_out = mul_mat_vec3(mat, &n_local);
        }
    }

    x
}

fn ray_ellipsoid(
    pos: &[Real; 3],
    mat: &[Real; 9],
    size: &[Real; 3],
    pnt: &[Real; 3],
    vec: &[Real; 3],
    normal: Option<&mut [Real; 3]>,
) -> Real {
    let (lpnt, lvec) = ray_map(pos, mat, pnt, vec);

    let s = [
        1.0 / (size[0] * size[0]),
        1.0 / (size[1] * size[1]),
        1.0 / (size[2] * size[2]),
    ];

    let a = s[0] * lvec[0] * lvec[0] + s[1] * lvec[1] * lvec[1] + s[2] * lvec[2] * lvec[2];
    let b = s[0] * lvec[0] * lpnt[0] + s[1] * lvec[1] * lpnt[1] + s[2] * lvec[2] * lpnt[2];
    let c = s[0] * lpnt[0] * lpnt[0] + s[1] * lpnt[1] * lpnt[1] + s[2] * lpnt[2] * lpnt[2] - 1.0;

    let mut xx: [Real; 2] = [0.0; 2];
    let x = ray_quad(a, b, c, &mut xx);

    if let Some(n_out) = normal {
        if x < 0.0 {
            zero3(n_out);
        } else {
            let l = add_scl3(&lpnt, &lvec, x);
            let mut n_local = [s[0] * l[0], s[1] * l[1], s[2] * l[2]];
            let _ = normalize3(&mut n_local);
            *n_out = mul_mat_vec3(mat, &n_local);
        }
    }

    x
}

fn ray_cylinder(
    pos: &[Real; 3],
    mat: &[Real; 9],
    size: &[Real; 3],
    pnt: &[Real; 3],
    vec: &[Real; 3],
    normal: Option<&mut [Real; 3]>,
) -> Real {
    let ssz = size[0] * size[0] + size[1] * size[1];
    if ray_sphere(pos, ssz, pnt, vec, None) < 0.0 {
        if let Some(n_out) = normal {
            zero3(n_out);
        }
        return -1.0;
    }

    let (lpnt, lvec) = ray_map(pos, mat, pnt, vec);

    let mut x: Real = -1.0;
    let mut hit_type = 0_i32;

    if lvec[2].abs() > MJ_MINVAL {
        for side in [-1_i32, 1_i32] {
            let sol = (i32_to_real(side) * size[1] - lpnt[2]) / lvec[2];
            if sol >= 0.0 {
                let p0 = lpnt[0] + sol * lvec[0];
                let p1 = lpnt[1] + sol * lvec[1];
                if p0 * p0 + p1 * p1 <= size[0] * size[0] && (x < 0.0 || sol < x) {
                    x = sol;
                    hit_type = side;
                }
            }
        }
    }

    let a = lvec[0] * lvec[0] + lvec[1] * lvec[1];
    let b = lvec[0] * lpnt[0] + lvec[1] * lpnt[1];
    let c = lpnt[0] * lpnt[0] + lpnt[1] * lpnt[1] - size[0] * size[0];

    let mut xx: [Real; 2] = [0.0; 2];
    let sol = ray_quad(a, b, c, &mut xx);
    if sol >= 0.0 && (lpnt[2] + sol * lvec[2]).abs() <= size[1] && (x < 0.0 || sol < x) {
        x = sol;
        hit_type = 0;
    }

    if let Some(n_out) = normal {
        if x < 0.0 {
            zero3(n_out);
        } else {
            let n_local = if hit_type == 0 {
                let mut nl = [lpnt[0] + lvec[0] * x, lpnt[1] + lvec[1] * x, 0.0];
                let _ = normalize3(&mut nl);
                nl
            } else {
                [0.0, 0.0, i32_to_real(hit_type)]
            };
            *n_out = mul_mat_vec3(mat, &n_local);
        }
    }

    x
}

fn ray_box(
    pos: &[Real; 3],
    mat: &[Real; 9],
    size: &[Real; 3],
    pnt: &[Real; 3],
    vec: &[Real; 3],
    mut all: Option<&mut [Real; 6]>,
    mut normal: Option<&mut [Real; 3]>,
) -> Real {
    const IFACE: [[usize; 2]; 3] = [[1, 2], [0, 2], [0, 1]];

    if let Some(ref mut a) = all {
        **a = [-1.0; 6];
    }
    if let Some(ref mut n) = normal {
        zero3(n);
    }

    let ssz = size[0] * size[0] + size[1] * size[1] + size[2] * size[2];
    if ray_sphere(pos, ssz, pnt, vec, None) < 0.0 {
        return -1.0;
    }

    let (lpnt, lvec) = ray_map(pos, mat, pnt, vec);

    let mut x: Real = -1.0;
    let mut face_side = 0_i32;
    let mut face_axis = 0_usize;

    for i in 0..3_usize {
        if lvec[i].abs() > MJ_MINVAL {
            for side in [-1_i32, 1_i32] {
                let sol = (i32_to_real(side) * size[i] - lpnt[i]) / lvec[i];
                if sol >= 0.0 {
                    let i0 = IFACE[i][0];
                    let i1 = IFACE[i][1];
                    let p0 = lpnt[i0] + sol * lvec[i0];
                    let p1 = lpnt[i1] + sol * lvec[i1];

                    if p0.abs() <= size[i0] && p1.abs() <= size[i1] {
                        if x < 0.0 || sol < x {
                            x = sol;
                            face_axis = i;
                            face_side = side;
                        }
                        if let Some(ref mut a) = all {
                            a[2 * i + usize::from(side > 0)] = sol;
                        }
                    }
                }
            }
        }
    }

    if let Some(n_out) = normal
        && x >= 0.0
    {
        let mut n_local: [Real; 3] = [0.0; 3];
        n_local[face_axis] = i32_to_real(face_side);
        *n_out = mul_mat_vec3(mat, &n_local);
    }

    x
}

/// Intersect ray `pnt + x * vec` (`x >= 0`) with a primitive geom `(pos, mat, size, geomtype)`
/// (no meshes, heightfields, or `SDF`s; `mju_rayGeom`).
///
/// Returns ray multiplier `x >= 0.0` on hit, or `-1.0` on miss or unsupported `geomtype`.
pub fn ray_geom(
    pos: &[Real; 3],
    mat: &[Real; 9],
    size: &[Real; 3],
    pnt: &[Real; 3],
    vec: &[Real; 3],
    geomtype: i32,
    normal: Option<&mut [Real; 3]>,
) -> Real {
    match GeomType::try_from(geomtype) {
        Ok(GeomType::Plane) => ray_plane(pos, mat, size, pnt, vec, normal),
        Ok(GeomType::Sphere) => ray_sphere(pos, size[0] * size[0], pnt, vec, normal),
        Ok(GeomType::Capsule) => ray_capsule(pos, mat, size, pnt, vec, normal),
        Ok(GeomType::Ellipsoid) => ray_ellipsoid(pos, mat, size, pnt, vec, normal),
        Ok(GeomType::Cylinder) => ray_cylinder(pos, mat, size, pnt, vec, normal),
        Ok(GeomType::Box) => ray_box(pos, mat, size, pnt, vec, None, normal),
        _ => {
            if let Some(n_out) = normal {
                zero3(n_out);
            }
            -1.0
        }
    }
}

// ------------------------------ Heightfield intersection ------------------------------

struct MjRayHfield<'a> {
    data: &'a [f32],
    ncol: usize,
    size: [Real; 4],
    d: [Real; 2],
    inv_d: [Real; 2],
    lpnt: [Real; 3],
    lvec: [Real; 3],
    b0: [Real; 3],
    b1: [Real; 3],
    pad: Real,
}

#[inline]
fn ray_hfield_cell(
    hf: &MjRayHfield<'_>,
    r: usize,
    c: usize,
    zmin: Real,
    zmax: Real,
    x: &mut Real,
    mut normal_local: Option<&mut [Real; 3]>,
) {
    let ncol = hf.ncol;
    let f00 = hf.data[r * ncol + c];
    let f01 = hf.data[r * ncol + c + 1];
    let f10 = hf.data[(r + 1) * ncol + c];
    let f11 = hf.data[(r + 1) * ncol + c + 1];

    let mut fmin = if f00 < f01 { f00 } else { f01 };
    let mut fmax = if f00 > f01 { f00 } else { f01 };
    if f10 < fmin {
        fmin = f10;
    }
    if f10 > fmax {
        fmax = f10;
    }
    if f11 < fmin {
        fmin = f11;
    }
    if f11 > fmax {
        fmax = f11;
    }
    if zmin > f32_to_real(fmax) * hf.size[2] || zmax < f32_to_real(fmin) * hf.size[2] {
        return;
    }

    let x0 = hf.d[0] * usize_to_real(c) - hf.size[0];
    let x1 = hf.d[0] * usize_to_real(c + 1) - hf.size[0];
    let y0 = hf.d[1] * usize_to_real(r) - hf.size[1];
    let y1 = hf.d[1] * usize_to_real(r + 1) - hf.size[1];
    let z00 = f32_to_real(f00) * hf.size[2];
    let z01 = f32_to_real(f01) * hf.size[2];
    let z10 = f32_to_real(f10) * hf.size[2];
    let z11 = f32_to_real(f11) * hf.size[2];
    let mut normal_tri: [Real; 3] = [0.0; 3];
    let want_norm = normal_local.is_some();

    // First triangle (`CCW` winding so upward normals match `C`).
    let va = [[x0, y0, z00], [x1, y0, z01], [x1, y1, z11]];
    let sol_a = ray_triangle(
        &va,
        &hf.lpnt,
        &hf.lvec,
        &hf.b0,
        &hf.b1,
        if want_norm {
            Some(&mut normal_tri)
        } else {
            None
        },
    );
    if sol_a >= 0.0 && (*x < 0.0 || sol_a < *x) {
        *x = sol_a;
        if let Some(ref mut nl) = normal_local {
            **nl = normal_tri;
        }
    }

    // Second triangle.
    let vb = [[x0, y0, z00], [x1, y1, z11], [x0, y1, z10]];
    let sol_b = ray_triangle(
        &vb,
        &hf.lpnt,
        &hf.lvec,
        &hf.b0,
        &hf.b1,
        if want_norm {
            Some(&mut normal_tri)
        } else {
            None
        },
    );
    if sol_b >= 0.0 && (*x < 0.0 || sol_b < *x) {
        *x = sol_b;
        if let Some(nl) = normal_local {
            *nl = normal_tri;
        }
    }
}

/// Clamp `floor(u)` to `[lo, hi]` without float-to-int overflow or `NaN` UB (`ray_clampFloor`).
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn ray_clamp_floor(u: Real, lo: i32, hi: i32) -> i32 {
    let lo_r = i32_to_real(lo);
    let hi_r = i32_to_real(hi);
    if u > lo_r {
        if u >= hi_r { hi } else { u.floor() as i32 }
    } else {
        lo
    }
}

fn ray_hfield_sweep(
    hf: &MjRayHfield<'_>,
    major: usize,
    lo: &[i32; 2],
    hi: &[i32; 2],
    t_start: Real,
    t_bound: Real,
    x: &mut Real,
    mut normal_local: Option<&mut [Real; 3]>,
) {
    let minor = 1 - major;
    let dmaj = hf.d[major];
    let smaj = hf.size[major];
    let smin = hf.size[minor];
    let inv_lmaj = 1.0 / hf.lvec[major];
    let pad = hf.pad;
    let step: i32 = if hf.lvec[major] > 0.0 { 1 } else { -1 };
    let i_start = if step > 0 { lo[major] } else { hi[major] };
    let i_end = if step > 0 { hi[major] } else { lo[major] };
    let mut cell = [0_i32; 2];

    let mut k = i_start;
    loop {
        let k_r = i32_to_real(k);
        let kp1_r = i32_to_real(k + 1);
        let p_lo = if step > 0 {
            dmaj * k_r - smaj - pad
        } else {
            dmaj * kp1_r - smaj + pad
        };
        let p_hi = if step > 0 {
            dmaj * kp1_r - smaj + pad
        } else {
            dmaj * k_r - smaj - pad
        };
        let mut t_lo = (p_lo - hf.lpnt[major]) * inv_lmaj;
        let mut t_hi = (p_hi - hf.lpnt[major]) * inv_lmaj;
        if t_lo < t_start {
            t_lo = t_start;
        }
        if t_hi > t_bound {
            t_hi = t_bound;
        }

        if t_lo > t_bound || (*x >= 0.0 && t_lo > *x) {
            break;
        }

        if t_lo <= t_hi {
            let ua = hf.lpnt[minor] + t_lo * hf.lvec[minor];
            let ub = hf.lpnt[minor] + t_hi * hf.lvec[minor];
            let j_lo = ray_clamp_floor(
                (mju_min(ua, ub) - pad + smin) * hf.inv_d[minor],
                lo[minor],
                hi[minor],
            );
            let j_hi = ray_clamp_floor(
                (mju_max(ua, ub) + pad + smin) * hf.inv_d[minor],
                lo[minor],
                hi[minor],
            );
            let za = hf.lpnt[2] + t_lo * hf.lvec[2];
            let zb = hf.lpnt[2] + t_hi * hf.lvec[2];
            let zmin = mju_min(za, zb) - pad;
            let zmax = mju_max(za, zb) + pad;
            cell[major] = k;
            for j in j_lo..=j_hi {
                cell[minor] = j;
                ray_hfield_cell(
                    hf,
                    idx(cell[1]),
                    idx(cell[0]),
                    zmin,
                    zmax,
                    x,
                    normal_local.as_deref_mut(),
                );
            }
        }

        if k == i_end {
            break;
        }
        k += step;
    }
}

#[inline]
#[allow(clippy::float_cmp)]
fn ray_slab_range(
    lpnt: &[Real; 3],
    lvec: &[Real; 3],
    lo: &[Real; 3],
    hi: &[Real; 3],
    t_lo: &mut Real,
    t_hi: &mut Real,
) -> bool {
    let mut tmin: Real = 0.0;
    let mut tmax = Real::INFINITY;
    for i in 0..3 {
        if lvec[i] == 0.0 {
            if lpnt[i] < lo[i] || lpnt[i] > hi[i] {
                return false;
            }
            continue;
        }
        let mut t1 = (lo[i] - lpnt[i]) / lvec[i];
        let mut t2 = (hi[i] - lpnt[i]) / lvec[i];
        if t1 > t2 {
            core::mem::swap(&mut t1, &mut t2);
        }
        if t1 > tmin {
            tmin = t1;
        }
        if t2 < tmax {
            tmax = t2;
        }
    }
    if !tmax.is_finite() || tmin > tmax {
        return false;
    }
    *t_lo = tmin;
    *t_hi = tmax;
    true
}

/// Intersect ray `pnt + x * vec` (`x >= 0`) with heightfield geom `geomid` (`mj_rayHfield`).
#[allow(clippy::float_cmp)]
pub fn ray_hfield(
    model: &MjModel,
    data: &MjData,
    geomid: usize,
    pnt: &[Real; 3],
    vec: &[Real; 3],
    mut normal: Option<&mut [Real; 3]>,
) -> Real {
    if let Some(ref mut n) = normal {
        zero3(n);
    }

    if geomid >= mjsize_usize(model.ngeom) || model.geom_type[geomid] != (GeomType::Hfield as i32) {
        return -1.0;
    }
    let Ok(hid) = usize::try_from(model.geom_dataid[geomid]) else {
        return -1.0;
    };

    let nrow = model.hfield_nrow[hid];
    let ncol = model.hfield_ncol[hid];
    let size = slice4(&model.hfield_size, 4 * hid);
    let hf_adr = idx(model.hfield_adr[hid]);
    let hf_data = &model.hfield_data[hf_adr..];

    let xmat = slice9(&data.geom_xmat, 9 * geomid);
    let xpos = slice3(&data.geom_xpos, 3 * geomid);

    let base_size = [size[0], size[1], size[3] / 2.0];
    let base_pos = [
        xpos[0] - xmat[2] * base_size[2],
        xpos[1] - xmat[5] * base_size[2],
        xpos[2] - xmat[8] * base_size[2],
    ];

    let top_size = [size[0], size[1], size[2] / 2.0];
    let top_pos = [
        xpos[0] + xmat[2] * top_size[2],
        xpos[1] + xmat[5] * top_size[2],
        xpos[2] + xmat[8] * top_size[2],
    ];

    let mut all: [Real; 6] = [0.0; 6];
    let top_intersect = ray_box(&top_pos, &xmat, &top_size, pnt, vec, Some(&mut all), None);
    if top_intersect < 0.0 || nrow < 2 || ncol < 2 {
        return ray_box(&base_pos, &xmat, &base_size, pnt, vec, None, normal);
    }

    let (lpnt, lvec) = ray_map(&xpos, &xmat, pnt, vec);

    let box_lo = [-size[0], -size[1], 0.0];
    let box_hi = [size[0], size[1], size[2]];
    let mut tmin: Real = 0.0;
    let mut tmax: Real = 0.0;
    if !ray_slab_range(&lpnt, &lvec, &box_lo, &box_hi, &mut tmin, &mut tmax) {
        tmin = top_intersect;
        tmax = top_intersect;
        for &ai in &all {
            if ai > tmax {
                tmax = ai;
            }
        }
        if lpnt[0].abs() <= size[0]
            && lpnt[1].abs() <= size[1]
            && (0.0..=size[2]).contains(&lpnt[2])
        {
            tmin = 0.0;
        }
    }

    let scale = lpnt[0].abs()
        + lpnt[1].abs()
        + lpnt[2].abs()
        + tmax * (lvec[0].abs() + lvec[1].abs() + lvec[2].abs())
        + size[0]
        + size[1]
        + size[2];
    let pad = HFIELD_EPS * scale;

    let pad_lo = [-size[0] - pad, -size[1] - pad, -pad];
    let pad_hi = [size[0] + pad, size[1] + pad, size[2] + pad];
    let mut t_start = tmin;
    let mut t_end = tmax;
    let _ = ray_slab_range(&lpnt, &lvec, &pad_lo, &pad_hi, &mut t_start, &mut t_end);

    let mut x: Real = -1.0;
    let mut normal_base: [Real; 3] = [0.0; 3];
    let mut normal_local: [Real; 3] = [0.0; 3];
    let want_norm = normal.is_some();
    let mut base_checked = false;
    if lpnt[2] <= pad {
        base_checked = true;
        x = ray_box(
            &base_pos,
            &xmat,
            &base_size,
            pnt,
            vec,
            None,
            if want_norm {
                Some(&mut normal_base)
            } else {
                None
            },
        );
        if want_norm && x >= 0.0 {
            normal_local = mul_mat_t_vec3(&xmat, &normal_base);
        }
    }

    let ncol_u = idx(ncol);
    let nrow_u = idx(nrow);
    let nc = ncol - 1;
    let nr = nrow - 1;
    let dx = (2.0 * size[0]) / i32_to_real(nc);
    let dy = (2.0 * size[1]) / i32_to_real(nr);
    let inv_dx = 1.0 / dx;
    let inv_dy = 1.0 / dy;

    let mut x_side: Real = -1.0;
    let mut side_id: i32 = -1;
    for i in 0..4_usize {
        if all[i] >= 0.0 && (x < 0.0 || all[i] < x) && (x_side < 0.0 || all[i] < x_side) {
            let z = (lpnt[2] + all[i] * lvec[2]) / size[2];
            let (y, y0, z0, z1) = if i < 2 {
                let y_val = (lpnt[1] + all[i] * lvec[1] + size[1]) / dy;
                let y0_val = mju_max(0.0, mju_min(i32_to_real(nrow - 2), y_val.floor()));
                let col_off = if i == 1 { ncol_u - 1 } else { 0 };
                let r0 = idx(mju_round(y0_val));
                let r1 = idx(mju_round(y0_val + 1.0));
                (
                    y_val,
                    y0_val,
                    f32_to_real(hf_data[r0 * ncol_u + col_off]),
                    f32_to_real(hf_data[r1 * ncol_u + col_off]),
                )
            } else {
                let y_val = (lpnt[0] + all[i] * lvec[0] + size[0]) / dx;
                let y0_val = mju_max(0.0, mju_min(i32_to_real(ncol - 2), y_val.floor()));
                let row_off = if i == 3 { (nrow_u - 1) * ncol_u } else { 0 };
                let c0 = idx(mju_round(y0_val));
                let c1 = idx(mju_round(y0_val + 1.0));
                (
                    y_val,
                    y0_val,
                    f32_to_real(hf_data[c0 + row_off]),
                    f32_to_real(hf_data[c1 + row_off]),
                )
            };

            if z < z0 * (y0 + 1.0 - y) + z1 * (y - y0) {
                x_side = all[i];
                side_id = to_i32(i);
            }
        }
    }

    let mut t_bound = t_end;
    if x >= 0.0 && x < t_bound {
        t_bound = x;
    }
    if x_side >= 0.0 && x_side < t_bound {
        t_bound = x_side;
    }

    if t_start <= t_bound {
        let (b0, b1) = ray_basis(&lvec, dot3(&lvec, &lvec));

        let px0 = lpnt[0] + t_start * lvec[0];
        let px1 = lpnt[0] + t_bound * lvec[0];
        let py0 = lpnt[1] + t_start * lvec[1];
        let py1 = lpnt[1] + t_bound * lvec[1];
        let cmin = ray_clamp_floor((mju_min(px0, px1) - pad + size[0]) * inv_dx, 0, nc - 1);
        let cmax = ray_clamp_floor((mju_max(px0, px1) + pad + size[0]) * inv_dx, 0, nc - 1);
        let rmin = ray_clamp_floor((mju_min(py0, py1) - pad + size[1]) * inv_dy, 0, nr - 1);
        let rmax = ray_clamp_floor((mju_max(py0, py1) + pad + size[1]) * inv_dy, 0, nr - 1);

        let hf = MjRayHfield {
            data: hf_data,
            ncol: ncol_u,
            size,
            d: [dx, dy],
            inv_d: [inv_dx, inv_dy],
            lpnt,
            lvec,
            b0,
            b1,
            pad,
        };
        let lo = [cmin, rmin];
        let hi = [cmax, rmax];
        let adx = lvec[0].abs() * inv_dx;
        let ady = lvec[1].abs() * inv_dy;
        let multi_cell = (cmax - cmin > 1 || rmax - rmin > 1) && (lvec[0] != 0.0 || lvec[1] != 0.0);

        if multi_cell && adx >= ady && (1.0 / lvec[0]).is_finite() {
            ray_hfield_sweep(
                &hf,
                0,
                &lo,
                &hi,
                t_start,
                t_bound,
                &mut x,
                if want_norm {
                    Some(&mut normal_local)
                } else {
                    None
                },
            );
        } else if multi_cell && lvec[1] != 0.0 && (1.0 / lvec[1]).is_finite() {
            ray_hfield_sweep(
                &hf,
                1,
                &lo,
                &hi,
                t_start,
                t_bound,
                &mut x,
                if want_norm {
                    Some(&mut normal_local)
                } else {
                    None
                },
            );
        } else {
            let za = lpnt[2] + t_start * lvec[2];
            let zb = lpnt[2] + t_bound * lvec[2];
            let zmin = mju_min(za, zb) - pad;
            let zmax = mju_max(za, zb) + pad;
            for r in rmin..=rmax {
                for c in cmin..=cmax {
                    ray_hfield_cell(
                        &hf,
                        idx(r),
                        idx(c),
                        zmin,
                        zmax,
                        &mut x,
                        if want_norm {
                            Some(&mut normal_local)
                        } else {
                            None
                        },
                    );
                }
            }
        }
    }

    if !base_checked && lvec[2] < 0.0 && (x < 0.0 || lpnt[2] + x * lvec[2] <= pad) {
        let x_base = ray_box(
            &base_pos,
            &xmat,
            &base_size,
            pnt,
            vec,
            None,
            if want_norm {
                Some(&mut normal_base)
            } else {
                None
            },
        );
        if x_base >= 0.0 && (x < 0.0 || x_base <= x) {
            x = x_base;
            if want_norm {
                normal_local = mul_mat_t_vec3(&xmat, &normal_base);
            }
        }
    }

    if x_side >= 0.0 && (x < 0.0 || x_side < x) {
        x = x_side;
        if want_norm {
            zero3(&mut normal_local);
            match side_id {
                0 => normal_local[0] = -1.0,
                1 => normal_local[0] = 1.0,
                2 => normal_local[1] = -1.0,
                3 => normal_local[1] = 1.0,
                _ => {}
            }
        }
    }

    if let Some(n_out) = normal
        && x >= 0.0
    {
        *n_out = mul_mat_vec3(&xmat, &normal_local);
    }

    x
}

// ------------------------------ Mesh & site mesh BVH intersection ------------------------------

/// Ray vs local `AABB` (`[center(3), half_size(3)]`) slab test avoiding `0 * INF` `NaN` propagation (`raySlabDist`).
#[inline]
fn ray_slab_dist(
    aabb: &[Real],
    src_near: &[Real; 3],
    src_far: &[Real; 3],
    invdir: &[Real; 3],
    neg: &[bool; 3],
    mut tmax: Real,
    tmin_out: &mut Real,
) -> bool {
    let mut tmin: Real = 0.0;
    for d in 0..3 {
        let bmin = aabb[d] - aabb[3 + d];
        let bmax = aabb[d] + aabb[3 + d];
        let near_face = if neg[d] { bmax } else { bmin };
        let far_face = if neg[d] { bmin } else { bmax };
        let tlo = (near_face - src_near[d]) * invdir[d];
        let thi = (far_face - src_far[d]) * invdir[d];
        tmin = if tlo > tmin { tlo } else { tmin };
        tmax = if thi < tmax { thi } else { tmax };
    }
    *tmin_out = tmin;
    tmin <= tmax && tmin < Real::INFINITY
}

fn ray_mesh_tree(
    model: &MjModel,
    mut bvh_active: Option<&mut [bool]>,
    meshid: usize,
    pos: &[Real; 3],
    mat: &[Real; 9],
    pnt: &[Real; 3],
    vec: &[Real; 3],
    mut normal: Option<&mut [Real; 3]>,
) -> Real {
    if let Some(ref mut n) = normal {
        zero3(n);
    }

    let Ok(bvhadr) = usize::try_from(model.mesh_bvhadr[meshid]) else {
        return -1.0;
    };

    let faceid = &model.bvh_nodeid[bvhadr..];
    let bvh = &model.bvh_aabb[6 * bvhadr..];
    let child = &model.bvh_child[2 * bvhadr..];
    if bvh.len() < 6 {
        return -1.0;
    }

    let (lpnt, lvec) = ray_map(pos, mat, pnt, vec);
    let invdir = [1.0 / lvec[0], 1.0 / lvec[1], 1.0 / lvec[2]];
    let neg = [invdir[0] < 0.0, invdir[1] < 0.0, invdir[2] < 0.0];
    let mut src_near: [Real; 3] = [0.0; 3];
    let mut src_far: [Real; 3] = [0.0; 3];
    for k in 0..3 {
        let mut pad = AABB_EPS * (bvh[k].abs() + bvh[3 + k]) + SRC_EPS * lpnt[k].abs();
        pad += FLT_MIN_REAL;
        src_near[k] = if neg[k] { lpnt[k] - pad } else { lpnt[k] + pad };
        src_far[k] = if neg[k] { lpnt[k] + pad } else { lpnt[k] - pad };
    }

    let mut max_t = Real::INFINITY;
    let mut node_tmin: Real = 0.0;
    if !ray_slab_dist(
        &bvh[..6],
        &src_near,
        &src_far,
        &invdir,
        &neg,
        max_t,
        &mut node_tmin,
    ) {
        return -1.0;
    }

    let lvec2 = dot3(&lvec, &lvec);
    if !(MJ_MINVAL * MJ_MINVAL..Real::INFINITY).contains(&lvec2)
        || !lpnt[0].is_finite()
        || !lpnt[1].is_finite()
        || !lpnt[2].is_finite()
    {
        return -1.0;
    }

    let (b0, b1) = ray_basis(&lvec, lvec2);

    let mut stack_node = [0_usize; MJ_MAXTREEDEPTH];
    let mut stack_tmin: [Real; MJ_MAXTREEDEPTH] = [0.0; MJ_MAXTREEDEPTH];
    let mut nstack = 0_usize;
    let mut node = 0_usize;

    let mut x: Real = -1.0;
    let mut normal_local: [Real; 3] = [0.0; 3];
    let want_norm = normal.is_some();
    let faceadr = idx(model.mesh_faceadr[meshid]);
    let vertadr = idx(model.mesh_vertadr[meshid]);

    loop {
        if node_tmin <= max_t {
            if faceid[node] == -1 {
                if let Some(ref mut active) = bvh_active {
                    active[node + bvhadr] = true;
                }

                let c0 = child[2 * node];
                let c1 = child[2 * node + 1];
                let mut t0: Real = 0.0;
                let mut t1: Real = 0.0;
                let h0 = c0 != -1 && {
                    let c0u = idx(c0);
                    ray_slab_dist(
                        &bvh[6 * c0u..6 * c0u + 6],
                        &src_near,
                        &src_far,
                        &invdir,
                        &neg,
                        max_t,
                        &mut t0,
                    )
                };
                let h1 = c1 != -1 && {
                    let c1u = idx(c1);
                    ray_slab_dist(
                        &bvh[6 * c1u..6 * c1u + 6],
                        &src_near,
                        &src_far,
                        &invdir,
                        &neg,
                        max_t,
                        &mut t1,
                    )
                };
                if h0 && h1 {
                    if nstack >= MJ_MAXTREEDEPTH {
                        if let Some(n_out) = normal {
                            zero3(n_out);
                        }
                        return -1.0;
                    }
                    let c0u = idx(c0);
                    let c1u = idx(c1);
                    if t0 <= t1 {
                        stack_node[nstack] = c1u;
                        stack_tmin[nstack] = t1;
                        nstack += 1;
                        node = c0u;
                        node_tmin = t0;
                    } else {
                        stack_node[nstack] = c0u;
                        stack_tmin[nstack] = t0;
                        nstack += 1;
                        node = c1u;
                        node_tmin = t1;
                    }
                    continue;
                }
                if h0 {
                    node = idx(c0);
                    node_tmin = t0;
                    continue;
                }
                if h1 {
                    node = idx(c1);
                    node_tmin = t1;
                    continue;
                }
            } else {
                let face = idx(faceid[node]) + faceadr;
                let v0_base = 3 * (idx(model.mesh_face[3 * face]) + vertadr);
                let v1_base = 3 * (idx(model.mesh_face[3 * face + 1]) + vertadr);
                let v2_base = 3 * (idx(model.mesh_face[3 * face + 2]) + vertadr);

                let v = [
                    [
                        f32_to_real(model.mesh_vert[v0_base]),
                        f32_to_real(model.mesh_vert[v0_base + 1]),
                        f32_to_real(model.mesh_vert[v0_base + 2]),
                    ],
                    [
                        f32_to_real(model.mesh_vert[v1_base]),
                        f32_to_real(model.mesh_vert[v1_base + 1]),
                        f32_to_real(model.mesh_vert[v1_base + 2]),
                    ],
                    [
                        f32_to_real(model.mesh_vert[v2_base]),
                        f32_to_real(model.mesh_vert[v2_base + 1]),
                        f32_to_real(model.mesh_vert[v2_base + 2]),
                    ],
                ];

                let sol = ray_triangle(
                    &v,
                    &lpnt,
                    &lvec,
                    &b0,
                    &b1,
                    if want_norm {
                        Some(&mut normal_local)
                    } else {
                        None
                    },
                );

                if sol >= 0.0 && (x < 0.0 || sol < x) {
                    x = sol;
                    max_t = x * SLAB_PAD + MJ_MINVAL;
                    if let Some(ref mut n_out) = normal {
                        **n_out = normal_local;
                    }
                    if let Some(ref mut active) = bvh_active {
                        active[node + bvhadr] = true;
                    }
                }
            }
        }

        if nstack == 0 {
            break;
        }
        nstack -= 1;
        node = stack_node[nstack];
        node_tmin = stack_tmin[nstack];
    }

    if let Some(n_out) = normal
        && x >= 0.0
    {
        let world_n = mul_mat_vec3(mat, n_out);
        *n_out = world_n;
    }

    x
}

/// Intersect ray `pnt + x * vec` (`x >= 0`) with mesh geom `geomid` (`mj_rayMesh`).
pub fn ray_mesh(
    model: &MjModel,
    data: &MjData,
    geomid: usize,
    pnt: &[Real; 3],
    vec: &[Real; 3],
    normal: Option<&mut [Real; 3]>,
) -> Real {
    if geomid >= mjsize_usize(model.ngeom) || model.geom_type[geomid] != (GeomType::Mesh as i32) {
        if let Some(n_out) = normal {
            zero3(n_out);
        }
        return -1.0;
    }
    let Ok(meshid) = usize::try_from(model.geom_dataid[geomid]) else {
        if let Some(n_out) = normal {
            zero3(n_out);
        }
        return -1.0;
    };
    let pos = slice3(&data.geom_xpos, 3 * geomid);
    let mat = slice9(&data.geom_xmat, 9 * geomid);
    ray_mesh_tree(model, None, meshid, &pos, &mat, pnt, vec, normal)
}

/// Intersect ray `pnt + x * vec` (`x >= 0`) with mesh site `siteid` (`mj_raySiteMesh`).
pub fn ray_site_mesh(
    model: &MjModel,
    data: &MjData,
    siteid: usize,
    pnt: &[Real; 3],
    vec: &[Real; 3],
    normal: Option<&mut [Real; 3]>,
) -> Real {
    if siteid >= mjsize_usize(model.nsite) || model.site_type[siteid] != (GeomType::Mesh as i32) {
        if let Some(n_out) = normal {
            zero3(n_out);
        }
        return -1.0;
    }
    let Ok(meshid) = usize::try_from(model.site_dataid[siteid]) else {
        if let Some(n_out) = normal {
            zero3(n_out);
        }
        return -1.0;
    };

    let site_xmat = slice9(&data.site_xmat, 9 * siteid);
    let site_xpos = slice3(&data.site_xpos, 3 * siteid);
    let mesh_quat = slice4(&model.mesh_quat, 4 * meshid);
    let mesh_pos = slice3(&model.mesh_pos, 3 * meshid);

    let meshmat = quat_2_mat(&mesh_quat);
    let mat = mul_mat_mat3(&site_xmat, &meshmat);
    let mut pos = mul_mat_vec3(&site_xmat, &mesh_pos);
    add_to3(&mut pos, &site_xpos);

    ray_mesh_tree(model, None, meshid, &pos, &mat, pnt, vec, normal)
}

// ------------------------------ SDF ray marching ------------------------------

fn ray_sdf(
    model: &MjModel,
    data: &MjData,
    g: usize,
    pnt: &[Real; 3],
    vec: &[Real; 3],
    mut normal: Option<&mut [Real; 3]>,
) -> Real {
    const K_MIN_DIST: Real = 1e-7;

    if let Some(ref mut n) = normal {
        zero3(n);
    }

    let xpos = slice3(&data.geom_xpos, 3 * g);
    let xmat = slice9(&data.geom_xmat, 9 * g);
    let gsize = slice3(&model.geom_size, 3 * g);

    if ray_box(&xpos, &xmat, &gsize, pnt, vec, None, None) < 0.0 {
        return -1.0;
    }

    let sdf = crate::collision::sdf::init_single_sdf(model, g);
    let (lpnt, mut lvec) = ray_map(&xpos, &xmat, pnt, vec);

    let norm = normalize3(&mut lvec);
    if norm < MJ_MINVAL {
        return -1.0;
    }

    let mut distance_total: Real = 0.0;
    for _ in 0..40 {
        let mut p = add_scl3(&lpnt, &lvec, distance_total);
        let dist = crate::collision::sdf::distance(model, data, &sdf, &p).abs();
        distance_total += dist;
        if dist < K_MIN_DIST {
            if let Some(n_out) = normal {
                p = add_scl3(&lpnt, &lvec, distance_total);
                let mut grad = crate::collision::sdf::gradient(model, data, &sdf, &p);
                let _ = normalize3(&mut grad);
                *n_out = mul_mat_vec3(&xmat, &grad);
            }
            return distance_total / norm;
        }
        if dist > 1_000_000.0 {
            break;
        }
    }

    -1.0
}

// ------------------------------ Flex & skin intersections ------------------------------

/// Intersect ray `pnt + x * vec` (`x >= 0`) with deformable flex `flexid`, optionally writing the
/// nearest flex-local vertex id to `vertid` and outward normal to `normal` (`mj_rayFlex`).
#[allow(clippy::fn_params_excessive_bools)]
pub fn ray_flex(
    model: &MjModel,
    data: &MjData,
    flex_layer: i32,
    flg_vert: bool,
    flg_edge: bool,
    flg_face: bool,
    flg_skin: bool,
    flexid: usize,
    pnt: &[Real; 3],
    vec: &[Real; 3],
    mut vertid: Option<&mut i32>,
    mut normal: Option<&mut [Real; 3]>,
) -> Real {
    const EYE: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    const VID: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];

    if let Some(ref mut n) = normal {
        zero3(n);
    }
    if let Some(ref mut vid_out) = vertid {
        **vid_out = -1;
    }

    if flexid >= mjsize_usize(model.nflex) {
        return -1.0;
    }

    let dim = model.flex_dim[flexid];
    let vertadr = idx(model.flex_vertadr[flexid]);
    let vertnum = idx(model.flex_vertnum[flexid]);

    let mut box_bounds: [[Real; 2]; 3] = [[0.0; 2]; 3];
    for i in 0..vertnum {
        let base = 3 * (vertadr + i);
        for j in 0..3 {
            let coord = data.flexvert_xpos[base + j];
            if box_bounds[j][0] > coord || i == 0 {
                box_bounds[j][0] = coord;
            }
            if box_bounds[j][1] < coord || i == 0 {
                box_bounds[j][1] = coord;
            }
        }
    }

    let radius = model.flex_radius[flexid];
    for row in &mut box_bounds {
        row[0] -= radius;
        row[1] += radius;
    }

    let mut pos: [Real; 3] = [0.0; 3];
    let mut size: [Real; 3] = [0.0; 3];
    let mut mat = EYE;
    for j in 0..3 {
        pos[j] = (box_bounds[j][0] + box_bounds[j][1]) / 2.0;
        size[j] = (box_bounds[j][1] - box_bounds[j][0]) / 2.0;
    }

    if ray_box(&pos, &mat, &size, pnt, vec, None, None) < 0.0 {
        return -1.0;
    }

    let (b0, b1) = ray_basis(vec, dot3(vec, vec));

    let mut x: Real = -1.0;
    let mut normal_local: [Real; 3] = [0.0; 3];
    let want_norm = normal.is_some();

    let edgenum = model.flex_edgenum[flexid];
    if (flg_edge || (dim > 1 && flg_skin)) && edgenum > 0 {
        let edge_start = idx(model.flex_edgeadr[flexid]);
        let edge_end = edge_start + idx(edgenum);
        for e in edge_start..edge_end {
            let e0 = model.flex_edge[2 * e];
            let e1 = model.flex_edge[2 * e + 1];
            let v1 = slice3(&data.flexvert_xpos, 3 * (vertadr + idx(e0)));
            let v2 = slice3(&data.flexvert_xpos, 3 * (vertadr + idx(e1)));

            pos = scl3(&add3(&v1, &v2), 0.5);
            let mut dif = sub3(&v2, &v1);
            size[0] = radius;
            size[1] = normalize3(&mut dif) / 2.0;
            let quat = quat_z_2_vec(&dif);
            mat = quat_2_mat(&quat);

            let sol = ray_geom(
                &pos,
                &mat,
                &size,
                pnt,
                vec,
                GeomType::Capsule as i32,
                if want_norm {
                    Some(&mut normal_local)
                } else {
                    None
                },
            );

            if sol >= 0.0 && (x < 0.0 || sol < x) {
                x = sol;
                if let Some(ref mut n_out) = normal {
                    **n_out = normal_local;
                }
                let intersect = add_scl3(pnt, vec, sol);
                if let Some(ref mut vid_out) = vertid {
                    **vid_out = if dist3(&v1, &intersect) < dist3(&v2, &intersect) {
                        e0
                    } else {
                        e1
                    };
                }
            }
        }
    } else if flg_vert && !(dim > 1 && flg_skin) {
        size[0] = radius;
        for v in 0..vertnum {
            let vpos = slice3(&data.flexvert_xpos, 3 * (vertadr + v));
            let sol = ray_geom(
                &vpos,
                &EYE,
                &size,
                pnt,
                vec,
                GeomType::Sphere as i32,
                if want_norm {
                    Some(&mut normal_local)
                } else {
                    None
                },
            );
            if sol >= 0.0 && (x < 0.0 || sol < x) {
                x = sol;
                if let Some(ref mut n_out) = normal {
                    **n_out = normal_local;
                }
                if let Some(ref mut vid_out) = vertid {
                    **vid_out = to_i32(v);
                }
            }
        }
    }

    if dim > 1 && (flg_face || flg_skin) {
        let elemnum = idx(model.flex_elemnum[flexid]);
        let elemadr = idx(model.flex_elemadr[flexid]);
        let elemdataadr = idx(model.flex_elemdataadr[flexid]);
        let stride = idx(dim) + 1;
        let ntri = if dim == 2 { 1_usize } else { 4_usize };

        for e in 0..elemnum {
            let elayer = model.flex_elemlayer[elemadr + e];
            if dim == 3 && ((flg_skin && elayer > 0) || (!flg_skin && elayer != flex_layer)) {
                continue;
            }

            let edata = &model.flex_elem[elemdataadr + e * stride..elemdataadr + (e + 1) * stride];
            for tri_vid in VID.iter().take(ntri) {
                let v = [
                    slice3(&data.flexvert_xpos, 3 * (vertadr + idx(edata[tri_vid[0]]))),
                    slice3(&data.flexvert_xpos, 3 * (vertadr + idx(edata[tri_vid[1]]))),
                    slice3(&data.flexvert_xpos, 3 * (vertadr + idx(edata[tri_vid[2]]))),
                ];

                let sol = ray_triangle(
                    &v,
                    pnt,
                    vec,
                    &b0,
                    &b1,
                    if want_norm {
                        Some(&mut normal_local)
                    } else {
                        None
                    },
                );

                if sol >= 0.0 && (x < 0.0 || sol < x) {
                    x = sol;
                    if let Some(ref mut n_out) = normal {
                        **n_out = normal_local;
                    }
                    let intersect = add_scl3(pnt, vec, sol);
                    let d = [
                        dist3(&v[0], &intersect),
                        dist3(&v[1], &intersect),
                        dist3(&v[2], &intersect),
                    ];
                    if let Some(ref mut vid_out) = vertid {
                        **vid_out = if d[0] <= d[1] && d[0] <= d[2] {
                            edata[tri_vid[0]]
                        } else if d[1] <= d[2] {
                            edata[tri_vid[1]]
                        } else {
                            edata[tri_vid[2]]
                        };
                    }
                }
            }
        }
    }

    x
}

/// Intersect ray `pnt + x * vec` (`x >= 0`) with a triangle skin `(nface, nvert, face, vert)`,
/// optionally writing the nearest vertex id to `vertid` (`mju_raySkin`).
pub fn ray_skin(
    nface: usize,
    nvert: usize,
    face: &[i32],
    vert: &[f32],
    pnt: &[Real; 3],
    vec: &[Real; 3],
    mut vertid: Option<&mut i32>,
) -> Real {
    const EYE: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    if let Some(ref mut vid_out) = vertid {
        **vid_out = -1;
    }

    if 3 * nvert > vert.len() || 3 * nface > face.len() {
        return -1.0;
    }

    let mut box_bounds: [[Real; 2]; 3] = [[0.0; 2]; 3];
    for i in 0..nvert {
        for j in 0..3 {
            let coord = f32_to_real(vert[3 * i + j]);
            if box_bounds[j][0] > coord || i == 0 {
                box_bounds[j][0] = coord;
            }
            if box_bounds[j][1] < coord || i == 0 {
                box_bounds[j][1] = coord;
            }
        }
    }

    let mut pos: [Real; 3] = [0.0; 3];
    let mut size: [Real; 3] = [0.0; 3];
    for j in 0..3 {
        pos[j] = (box_bounds[j][0] + box_bounds[j][1]) / 2.0;
        size[j] = (box_bounds[j][1] - box_bounds[j][0]) / 2.0;
    }

    if ray_box(&pos, &EYE, &size, pnt, vec, None, None) < 0.0 {
        return -1.0;
    }

    let (b0, b1) = ray_basis(vec, dot3(vec, vec));
    let mut x: Real = -1.0;

    for i in 0..nface {
        let (Ok(f0), Ok(f1), Ok(f2)) = (
            usize::try_from(face[3 * i]),
            usize::try_from(face[3 * i + 1]),
            usize::try_from(face[3 * i + 2]),
        ) else {
            continue;
        };
        if f0 >= nvert || f1 >= nvert || f2 >= nvert {
            continue;
        }
        let idx_tri = [f0, f1, f2];
        let mut v: [[Real; 3]; 3] = [[0.0; 3]; 3];
        for j in 0..3 {
            let base = 3 * idx_tri[j];
            v[j] = [
                f32_to_real(vert[base]),
                f32_to_real(vert[base + 1]),
                f32_to_real(vert[base + 2]),
            ];
        }

        let sol = ray_triangle(&v, pnt, vec, &b0, &b1, None);
        if sol >= 0.0 && (x < 0.0 || sol < x) {
            x = sol;
            let intersect = add_scl3(pnt, vec, sol);
            let mut best_dist = dist3(&intersect, &v[0]);
            if let Some(ref mut vid_out) = vertid {
                **vid_out = face[3 * i];
            }
            for j in 1..3 {
                let newdist = dist3(&intersect, &v[j]);
                if newdist < best_dist {
                    best_dist = newdist;
                    if let Some(ref mut vid_out) = vertid {
                        **vid_out = face[3 * i + j];
                    }
                }
            }
        }
    }

    x
}

// ------------------------------ Single-geom & scene ray dispatch ------------------------------

#[inline]
fn ray_single_geom(
    model: &MjModel,
    data: &MjData,
    g: usize,
    pnt: &[Real; 3],
    vec: &[Real; 3],
    normal: Option<&mut [Real; 3]>,
) -> Real {
    let gtype = model.geom_type[g];
    if gtype == (GeomType::Mesh as i32) {
        ray_mesh(model, data, g, pnt, vec, normal)
    } else if gtype == (GeomType::Hfield as i32) {
        ray_hfield(model, data, g, pnt, vec, normal)
    } else if gtype == (GeomType::Sdf as i32) {
        ray_sdf(model, data, g, pnt, vec, normal)
    } else {
        let pos = slice3(&data.geom_xpos, 3 * g);
        let mat = slice9(&data.geom_xmat, 9 * g);
        let size = slice3(&model.geom_size, 3 * g);
        ray_geom(&pos, &mat, &size, pnt, vec, gtype, normal)
    }
}

#[inline]
fn ray_single_geom_mut(
    model: &MjModel,
    data: &mut MjData,
    g: usize,
    pnt: &[Real; 3],
    vec: &[Real; 3],
    normal: Option<&mut [Real; 3]>,
) -> Real {
    let gtype = model.geom_type[g];
    if gtype == (GeomType::Mesh as i32) {
        let Ok(meshid) = usize::try_from(model.geom_dataid[g]) else {
            if let Some(n_out) = normal {
                zero3(n_out);
            }
            return -1.0;
        };
        let pos = slice3(&data.geom_xpos, 3 * g);
        let mat = slice9(&data.geom_xmat, 9 * g);
        let active = if model.vis.global.bvactive != 0 {
            Some(data.bvh_active.as_mut_slice())
        } else {
            None
        };
        ray_mesh_tree(model, active, meshid, &pos, &mat, pnt, vec, normal)
    } else {
        ray_single_geom(model, data, g, pnt, vec, normal)
    }
}

/// Intersect ray `pnt + x * vec` (`x >= 0`) with all visible geoms in `model`, excluding geoms
/// attached to `bodyexclude` (`mj_ray`).
///
/// Writes the winning geom index (or `-1`) to `geomid`, optional world-frame unit normal to
/// `normal`, and returns ray multiplier `x >= 0.0` (or `-1.0` on miss or degenerate `vec`).
pub fn ray(
    model: &MjModel,
    data: &MjData,
    pnt: &[Real; 3],
    vec: &[Real; 3],
    geomgroup: Option<&[u8]>,
    flg_static: bool,
    bodyexclude: i32,
    geomid: &mut i32,
    mut normal: Option<&mut [Real; 3]>,
) -> Real {
    *geomid = -1;
    if let Some(ref mut n) = normal {
        zero3(n);
    }

    let vec_len = norm3(vec);
    if !(MJ_MINVAL..).contains(&vec_len) {
        return -1.0;
    }

    let dir = scl3(vec, 1.0 / vec_len);
    let ngeom = mjsize_usize(model.ngeom);

    let mut dist: Real = -1.0;
    let mut normal_local: [Real; 3] = [0.0; 3];
    let want_norm = normal.is_some();

    for i in 0..ngeom {
        if !ray_eliminate(model, i, geomgroup, flg_static, bodyexclude) {
            if ray_cull(model, data, i, pnt, &dir, vec_len, dist) {
                continue;
            }

            let newdist = ray_single_geom(
                model,
                data,
                i,
                pnt,
                vec,
                if want_norm {
                    Some(&mut normal_local)
                } else {
                    None
                },
            );

            if newdist >= 0.0 && (newdist < dist || dist < 0.0) {
                dist = newdist;
                *geomid = to_i32(i);
                if let Some(ref mut n_out) = normal {
                    **n_out = normal_local;
                }
            }
        }
    }

    dist
}

// ------------------------------ Batched multi-ray query ------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct RaySortEntry {
    dmin: Real,
    clen: Real,
    rpad: Real,
    gid: i32,
}

#[inline]
fn ray_sort_cmp(a: &RaySortEntry, b: &RaySortEntry) -> Ordering {
    if a.dmin < b.dmin {
        Ordering::Less
    } else if a.dmin > b.dmin {
        Ordering::Greater
    } else {
        a.gid.cmp(&b.gid)
    }
}

#[inline]
#[allow(clippy::float_cmp)]
fn ray_update_geom(
    model: &MjModel,
    data: &mut MjData,
    g: i32,
    pnt: &[Real; 3],
    rvec: &[Real; 3],
    len_pad: Real,
    rd: &mut Real,
    best_w: &mut Real,
    best_gid: &mut i32,
    mut n_out: Option<&mut [Real; 3]>,
) {
    let gu = idx(g);
    let mut normal_local: [Real; 3] = [0.0; 3];
    let want_norm = n_out.is_some();
    let newdist = ray_single_geom_mut(
        model,
        data,
        gu,
        pnt,
        rvec,
        if want_norm {
            Some(&mut normal_local)
        } else {
            None
        },
    );
    if newdist >= 0.0 && (*rd < 0.0 || newdist < *rd || (newdist == *rd && g < *best_gid)) {
        *rd = newdist;
        *best_gid = g;
        *best_w = newdist * len_pad;
        if let Some(ref mut out) = n_out {
            **out = normal_local;
        }
    }
}

/// Intersect `nray` rays emanating from common origin `pnt` along directions `vec[3 * i..3 * i + 3]`
/// using front-to-back `SoA` 4-wide bounding-cone culling (`mj_multiRay`).
pub fn multi_ray(
    model: &MjModel,
    data: &mut MjData,
    pnt: &[Real; 3],
    vec: &[Real],
    geomgroup: Option<&[u8]>,
    flg_static: bool,
    bodyexclude: i32,
    geomid: &mut [i32],
    dist: &mut [Real],
    mut normal: Option<&mut [Real]>,
    nray: usize,
    cutoff: Real,
) {
    if nray == 0 {
        return;
    }

    let ngeom = mjsize_usize(model.ngeom);
    if ngeom == 0 {
        for i in 0..nray {
            dist[i] = -1.0;
            if i < geomid.len() {
                geomid[i] = -1;
            }
            if let Some(ref mut n_slice) = normal {
                n_slice[3 * i..3 * i + 3].fill(0.0);
            }
        }
        return;
    }

    let outer_mark = data.arena.mark_stack();
    let _ = data
        .arena
        .alloc_stack(ngeom * size_of::<i32>(), align_of::<i32>());
    let _ = data.arena.alloc_stack(
        ngeom * size_of::<RaySortEntry>(),
        align_of::<RaySortEntry>(),
    );

    let mut unb_gid = Vec::with_capacity(ngeom);
    let mut order = Vec::with_capacity(ngeom);

    for g in 0..ngeom {
        if ray_eliminate(model, g, geomgroup, flg_static, bodyexclude) {
            continue;
        }
        let rbound = model.geom_rbound[g];
        if rbound <= 0.0 || model.geom_type[g] == (GeomType::Sdf as i32) {
            unb_gid.push(to_i32(g));
            continue;
        }

        let gpos = slice3(&data.geom_xpos, 3 * g);
        let dx = gpos[0] - pnt[0];
        let dy = gpos[1] - pnt[1];
        let dz = gpos[2] - pnt[2];
        let clen = (dx * dx + dy * dy + dz * dz).sqrt();
        if clen > cutoff + rbound {
            continue;
        }

        let rpad = rbound + MJ_RAY_BOUNDEPS * (clen + rbound);
        order.push(RaySortEntry {
            dmin: if clen > rpad { clen - rpad } else { 0.0 },
            clen,
            rpad,
            gid: to_i32(g),
        });
    }

    let nbnd = order.len();
    let sorted = nbnd > 1 && nray >= 4;
    if sorted {
        let inner_mark = data.arena.mark_stack();
        let _ = data
            .arena
            .alloc_stack(nbnd * size_of::<RaySortEntry>(), align_of::<RaySortEntry>());
        let mut tmp = vec![RaySortEntry::default(); nbnd];
        mj_sort(&mut order, &mut tmp, ray_sort_cmp);
        let _ = data.arena.free_stack(inner_mark);
    }

    let nbnd4 = (nbnd + 3) & !3;
    let nblk = nbnd4 / 4;
    let mut cx = Vec::new();
    let mut cy = Vec::new();
    let mut cz = Vec::new();
    let mut thresh = Vec::new();
    let mut rpad_arr = Vec::new();
    let mut blk_dmin = Vec::new();
    let mut bnd_gid = Vec::new();

    if nbnd > 0 {
        for _ in 0..5 {
            let _ = data
                .arena
                .alloc_stack(nbnd4 * size_of::<Real>(), align_of::<Real>());
        }
        let _ = data
            .arena
            .alloc_stack(nbnd4 * size_of::<i32>(), align_of::<i32>());

        cx.resize(nbnd4, 0.0);
        cy.resize(nbnd4, 0.0);
        cz.resize(nbnd4, 0.0);
        thresh.resize(nbnd4, Real::INFINITY);
        rpad_arr.resize(nbnd4, 0.0);
        bnd_gid.resize(nbnd4, -1_i32);

        for k in 0..nbnd {
            let g = idx(order[k].gid);
            let gpos = slice3(&data.geom_xpos, 3 * g);
            let clen = order[k].clen;
            let rpad = order[k].rpad;
            cx[k] = gpos[0] - pnt[0];
            cy[k] = gpos[1] - pnt[1];
            cz[k] = gpos[2] - pnt[2];
            rpad_arr[k] = rpad;
            bnd_gid[k] = order[k].gid;

            if clen > rpad {
                let ratio = rpad / clen;
                thresh[k] = clen * ((1.0 - ratio) * (1.0 + ratio)).sqrt() - MJ_RAY_BOUNDEPS * clen;
            } else {
                thresh[k] = -Real::INFINITY;
            }
        }

        if sorted {
            let _ = data
                .arena
                .alloc_stack(nblk * size_of::<Real>(), align_of::<Real>());
            blk_dmin.resize(nblk, 0.0);
            for b in 0..nblk {
                blk_dmin[b] = order[4 * b].dmin;
            }
        }
    }

    for i in 0..nray {
        let rvec = slice3(vec, 3 * i);
        let vec_len = norm3(&rvec);
        if !(MJ_MINVAL..).contains(&vec_len) {
            dist[i] = -1.0;
            if i < geomid.len() {
                geomid[i] = -1;
            }
            if let Some(ref mut n_slice) = normal {
                n_slice[3 * i..3 * i + 3].fill(0.0);
            }
            continue;
        }

        let mut rd: Real = -1.0;
        let mut best_w = Real::INFINITY;
        let len_pad = vec_len * (1.0 + MJ_RAY_BOUNDEPS);
        let mut best_gid: i32 = -1;
        let want_norm = normal.is_some();
        let mut n_cur: [Real; 3] = [0.0; 3];

        for &ug in &unb_gid {
            ray_update_geom(
                model,
                data,
                ug,
                pnt,
                &rvec,
                len_pad,
                &mut rd,
                &mut best_w,
                &mut best_gid,
                if want_norm { Some(&mut n_cur) } else { None },
            );
        }

        let inv_len = 1.0 / vec_len;
        let dx = rvec[0] * inv_len;
        let dy = rvec[1] * inv_len;
        let dz = rvec[2] * inv_len;

        for b in 0..nblk {
            if sorted && best_w < blk_dmin[b] {
                break;
            }
            let k = 4 * b;
            let p4 = [
                (dx * cx[k] + dy * cy[k]) + dz * cz[k],
                (dx * cx[k + 1] + dy * cy[k + 1]) + dz * cz[k + 1],
                (dx * cx[k + 2] + dy * cy[k + 2]) + dz * cz[k + 2],
                (dx * cx[k + 3] + dy * cy[k + 3]) + dz * cz[k + 3],
            ];
            let mask = usize::from(p4[0] >= thresh[k])
                | (usize::from(p4[1] >= thresh[k + 1]) << 1)
                | (usize::from(p4[2] >= thresh[k + 2]) << 2)
                | (usize::from(p4[3] >= thresh[k + 3]) << 3);
            if mask == 0 {
                continue;
            }
            for j in 0..4 {
                if (mask & (1 << j)) == 0 {
                    continue;
                }
                let lane_idx = k + j;
                if p4[j] - rpad_arr[lane_idx] <= best_w {
                    ray_update_geom(
                        model,
                        data,
                        bnd_gid[lane_idx],
                        pnt,
                        &rvec,
                        len_pad,
                        &mut rd,
                        &mut best_w,
                        &mut best_gid,
                        if want_norm { Some(&mut n_cur) } else { None },
                    );
                }
            }
        }

        dist[i] = rd;
        if i < geomid.len() {
            geomid[i] = best_gid;
        }
        if let Some(ref mut n_slice) = normal {
            n_slice[3 * i..3 * i + 3].copy_from_slice(&n_cur);
        }
    }

    let _ = data.arena.free_stack(outer_mark);
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use mujoco_types::f64_to_real;

    use super::*;

    const EYE: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    #[test]
    fn ray_geom_primitives_and_triangle_normals_are_accurate() {
        let pos: [Real; 3] = [0.0, 0.0, 0.0];
        let pnt: [Real; 3] = [0.0, 0.0, 2.0];
        let vec: [Real; 3] = [0.0, 0.0, -1.0];
        let mut nrm: [Real; 3] = [0.0; 3];

        // Sphere of radius 0.5 at origin hit from z = 2 -> dist = 1.5, normal = [0, 0, 1].
        let d_sph = ray_geom(
            &pos,
            &EYE,
            &[f64_to_real(0.5), 0.0, 0.0],
            &pnt,
            &vec,
            GeomType::Sphere as i32,
            Some(&mut nrm),
        );
        assert!((d_sph - f64_to_real(1.5)).abs() < f64_to_real(1e-6));
        assert_eq!(nrm, [0.0, 0.0, 1.0]);

        // Box of half-sizes [0.5, 0.5, 0.25] -> dist = 1.75.
        let d_box = ray_geom(
            &pos,
            &EYE,
            &[f64_to_real(0.5), f64_to_real(0.5), f64_to_real(0.25)],
            &pnt,
            &vec,
            GeomType::Box as i32,
            Some(&mut nrm),
        );
        assert!((d_box - f64_to_real(1.75)).abs() < f64_to_real(1e-6));
        assert_eq!(nrm, [0.0, 0.0, 1.0]);

        // Triangle behind origin returns -1 and zeroes normal.
        let tri = [[1.0, 0.0, -5.0], [0.0, 1.0, -5.0], [-1.0, -1.0, -5.0]];
        nrm = [9.0, 9.0, 9.0];
        let d_miss = ray_triangle(
            &tri,
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0],
            &[1.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0],
            Some(&mut nrm),
        );
        assert!(d_miss < 0.0);
        assert_eq!(nrm, [0.0, 0.0, 0.0]);
    }
}

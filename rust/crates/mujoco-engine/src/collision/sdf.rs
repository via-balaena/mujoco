// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Signed distance field evaluation, octree trilinear interpolation, `SdfPlugin` dispatch,
//! and unified zero-storage surface-seeded SDF narrowphase collision detection
//! (`src/engine/engine_collision_sdf.h` and `src/engine/engine_collision_sdf.c` port).

#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use std::sync::Arc;

use mujoco_types::{
    Aabb, GeomType, MJ_MAXCONPAIR, MJ_MAXVAL, MJ_MINVAL, MJ_PI, MjData, MjModel, MjPreContact,
    MjSize, Real, SdfPlugin, SdfType, f64_to_real, i32_to_real, usize_to_real,
};

use crate::core_util::is_bad;
use crate::math::{
    add_scl3, add_to_scl3, add_to3, dist3, dot3, mju_clip, mju_max, mju_min, mul_mat_t_mat3,
    mul_mat_t_vec3, mul_mat_vec3, norm3, normalize3, scl3, sub3, zero3,
};
use crate::scratch::{SLOT_GJK, with_slot};
use crate::spatial::cross;

/// Maximum raw surface seeds collected per collision pair (`kMaxSdfSeeds`).
const MAX_SDF_SEEDS: usize = 512;

/// Maximum local tangent polish iterations per surviving candidate (`kMaxSdfPolish`).
const MAX_SDF_POLISH: usize = 3;

/// Maximum candidates polished before final farthest-point reduction (`kMaxSdfCand`).
const MAX_SDF_CAND: usize = 64;

/// Explicit traversal stack capacity for octree and static/dynamic BVH walks (`kMaxTreeStack`).
const MAX_TREE_STACK: usize = 256;

/// Octree traversal depth cap for zero-isosurface seeding (`kOctStopDepth`).
const OCT_STOP_DEPTH: i32 = 4;

/// Minimum relative distance improvement required to accept a polish step (`kPolishImproveEps`).
#[cfg(feature = "single-precision")]
const POLISH_IMPROVE_EPS: Real = 1e-6;

/// Minimum relative distance improvement required to accept a polish step (`kPolishImproveEps`).
#[cfg(not(feature = "single-precision"))]
const POLISH_IMPROVE_EPS: Real = 1e-9;

/// Canonical local vertex indices for the triangular faces of a flex element (`kTetFaces`).
const TET_FACES: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];

/// Descriptor for single or composed signed distance field queries (`mjSDF`).
#[derive(Clone, Debug)]
pub struct MjSdf {
    /// Registered [`SdfPlugin`] instances per slot (`None` for built-in or octree SDFs).
    pub plugin: [Option<Arc<dyn SdfPlugin>>; 2],
    /// Plugin instance, mesh, or geom indices per slot.
    pub id: [i32; 2],
    /// SDF composition rule (`mjSDF::type`).
    pub sdf_type: SdfType,
    /// Relative translation mapping slot `0` coordinates into slot `1` (`y = relmat * x + relpos`).
    pub relpos: [Real; 3],
    /// Row-major `3x3` relative rotation mapping slot `0` coordinates into slot `1`.
    pub relmat: [Real; 9],
    /// Geometric shape type of each slot.
    pub geomtype: [GeomType; 2],
}

impl Default for MjSdf {
    fn default() -> Self {
        Self {
            plugin: [None, None],
            id: [-1, -1],
            sdf_type: SdfType::Single,
            relpos: [0.0; 3],
            relmat: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            geomtype: [GeomType::Sdf, GeomType::None],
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
fn mjsize_usize(n: MjSize) -> usize {
    usize::try_from(n.max(0)).unwrap_or(0)
}

#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
const fn to_i32(i: usize) -> i32 {
    i as i32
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
const fn slice8(buf: &[Real], base: usize) -> [Real; 8] {
    [
        buf[base],
        buf[base + 1],
        buf[base + 2],
        buf[base + 3],
        buf[base + 4],
        buf[base + 5],
        buf[base + 6],
        buf[base + 7],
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

// ---------------------------------------- Interpolated octree SDF ----------------------------------------

/// Project an outside `point` inside `box_aabb` (`[center(3), half_size(3)]`) in-place and return
/// the signed exterior/interior box distance (`boxProjection`).
fn box_projection(point: &mut [Real; 3], box_aabb: &[Real; 6]) -> Real {
    let r = [
        point[0] - box_aabb[0],
        point[1] - box_aabb[1],
        point[2] - box_aabb[2],
    ];
    let q = [
        r[0].abs() - box_aabb[3],
        r[1].abs() - box_aabb[4],
        r[2].abs() - box_aabb[5],
    ];
    let mut dist_sqr: Real = 0.0;
    let eps: Real = f64_to_real(1e-6);

    // Skip projection if inside all three slabs.
    if q[0] <= 0.0 && q[1] <= 0.0 && q[2] <= 0.0 {
        return mju_max(q[0], mju_max(q[1], q[2]));
    }

    // Project inside the box when outside, clamping to absorb cancellation error far from the box.
    for i in 0..3 {
        if q[i] >= 0.0 {
            dist_sqr += q[i] * q[i];
            point[i] -= if r[i] > 0.0 {
                q[i] + eps
            } else {
                -(q[i] + eps)
            };
            point[i] = mju_clip(
                point[i],
                box_aabb[i] - box_aabb[i + 3],
                box_aabb[i] + box_aabb[i + 3],
            );
        }
    }

    dist_sqr.sqrt()
}

/// Find the octree leaf containing `p`, populating trilinear vertex weights `w` and/or spatial
/// derivatives `dw`, or returning `None` if `p` falls outside the octree (`D-SDF-FAR` safe miss).
fn find_oct(
    mut w: Option<&mut [Real; 8]>,
    mut dw: Option<&mut [[Real; 3]; 8]>,
    oct_aabb: &[Real],
    oct_child: &[i32],
    p: &[Real; 3],
) -> Option<usize> {
    #[cfg(feature = "single-precision")]
    const EPS: Real = 1e-5;
    #[cfg(not(feature = "single-precision"))]
    const EPS: Real = 1e-8;

    let mut stack: i32 = 0;

    for _ in 0..100 {
        let node = usize::try_from(stack).ok()?;
        if 6 * node + 6 > oct_aabb.len() || 8 * node + 8 > oct_child.len() {
            return None;
        }

        let mut vmin = [0.0 as Real; 3];
        let mut vmax = [0.0 as Real; 3];
        for j in 0..3 {
            vmin[j] = oct_aabb[6 * node + j] - oct_aabb[6 * node + 3 + j];
            vmax[j] = oct_aabb[6 * node + j] + oct_aabb[6 * node + 3 + j];
        }

        // Reject points outside the node AABB (including NaN coordinates).
        if !(p[0] + EPS >= vmin[0]
            && p[0] - EPS <= vmax[0]
            && p[1] + EPS >= vmin[1]
            && p[1] - EPS <= vmax[1]
            && p[2] + EPS >= vmin[2]
            && p[2] - EPS <= vmax[2])
        {
            return None;
        }

        let coord = [
            (p[0] - vmin[0]) / (vmax[0] - vmin[0]),
            (p[1] - vmin[1]) / (vmax[1] - vmin[1]),
            (p[2] - vmin[2]) / (vmax[2] - vmin[2]),
        ];

        let ch = &oct_child[8 * node..8 * node + 8];
        if ch[0] == -1
            && ch[1] == -1
            && ch[2] == -1
            && ch[3] == -1
            && ch[4] == -1
            && ch[5] == -1
            && ch[6] == -1
            && ch[7] == -1
        {
            let inv_cell = [
                1.0 / (vmax[0] - vmin[0]),
                1.0 / (vmax[1] - vmin[1]),
                1.0 / (vmax[2] - vmin[2]),
            ];
            for j in 0..8 {
                let fx = if (j & 1) == 0 {
                    1.0 - coord[0]
                } else {
                    coord[0]
                };
                let fy = if (j & 2) == 0 {
                    1.0 - coord[1]
                } else {
                    coord[1]
                };
                let fz = if (j & 4) == 0 {
                    1.0 - coord[2]
                } else {
                    coord[2]
                };
                if let Some(ref mut w_out) = w {
                    w_out[j] = fx * fy * fz;
                }
                if let Some(ref mut dw_out) = dw {
                    let sx: Real = if (j & 1) == 0 { -1.0 } else { 1.0 };
                    let sy: Real = if (j & 2) == 0 { -1.0 } else { 1.0 };
                    let sz: Real = if (j & 4) == 0 { -1.0 } else { 1.0 };
                    dw_out[j][0] = sx * fy * fz * inv_cell[0];
                    dw_out[j][1] = fx * sy * fz * inv_cell[1];
                    dw_out[j][2] = fx * fy * sz * inv_cell[2];
                }
            }
            return Some(node);
        }

        let x = usize::from(coord[0] >= 0.5);
        let y = usize::from(coord[1] >= 0.5);
        let z = usize::from(coord[2] >= 0.5);
        stack = ch[4 * z + 2 * y + x];
    }

    None
}

/// Evaluate trilinearly interpolated mesh-octree signed distance at local point `p` (`oct_distance`).
fn oct_distance(model: &MjModel, p: &[Real; 3], mesh_id: i32) -> Real {
    let Ok(mid) = usize::try_from(mesh_id) else {
        return 0.0;
    };
    let Some(&octadr_i32) = model.mesh_octadr.get(mid) else {
        return 0.0;
    };
    let Ok(octadr) = usize::try_from(octadr_i32) else {
        return 0.0;
    };
    if 6 * octadr + 6 > model.oct_aabb.len()
        || 8 * octadr > model.oct_child.len()
        || 8 * octadr > model.oct_coeff.len()
    {
        return 0.0;
    }

    let oct_child = &model.oct_child[8 * octadr..];
    let oct_aabb = &model.oct_aabb[6 * octadr..];
    let oct_coeff = &model.oct_coeff[8 * octadr..];
    let root_box = slice6(oct_aabb, 0);

    let mut point = *p;
    let box_dist = box_projection(&mut point, &root_box);
    let mut w = [0.0 as Real; 8];
    let Some(node) = find_oct(Some(&mut w), None, oct_aabb, oct_child, &point) else {
        return if box_dist > 0.0 { box_dist } else { 0.0 };
    };
    if 8 * node + 8 > oct_coeff.len() {
        return if box_dist > 0.0 { box_dist } else { 0.0 };
    }

    let mut sdf_val: Real = 0.0;
    for (i, &wi) in w.iter().enumerate() {
        sdf_val += wi * oct_coeff[8 * node + i];
    }
    if box_dist > 0.0 {
        sdf_val + box_dist
    } else {
        sdf_val
    }
}

/// Evaluate mesh-octree signed distance gradient at local `point` (`oct_gradient`).
fn oct_gradient(model: &MjModel, point: &[Real; 3], mesh_id: i32) -> [Real; 3] {
    #[cfg(feature = "single-precision")]
    const EPS: Real = 1e-4;
    #[cfg(not(feature = "single-precision"))]
    const EPS: Real = 1e-8;

    let mut grad = [0.0 as Real; 3];
    let Ok(mid) = usize::try_from(mesh_id) else {
        return grad;
    };
    let Some(&octadr_i32) = model.mesh_octadr.get(mid) else {
        return grad;
    };
    let Ok(octadr) = usize::try_from(octadr_i32) else {
        return grad;
    };
    if 6 * octadr + 6 > model.oct_aabb.len()
        || 8 * octadr > model.oct_child.len()
        || 8 * octadr > model.oct_coeff.len()
    {
        return grad;
    }

    let oct_child = &model.oct_child[8 * octadr..];
    let oct_aabb = &model.oct_aabb[6 * octadr..];
    let oct_coeff = &model.oct_coeff[8 * octadr..];
    let root_box = slice6(oct_aabb, 0);

    let mut p = *point;
    if box_projection(&mut p, &root_box) <= 0.0 {
        let mut dw = [[0.0 as Real; 3]; 8];
        let Some(node) = find_oct(None, Some(&mut dw), oct_aabb, oct_child, &p) else {
            return grad;
        };
        if 8 * node + 8 > oct_coeff.len() {
            return grad;
        }
        for (i, dwi) in dw.iter().enumerate() {
            let coeff = oct_coeff[8 * node + i];
            grad[0] += dwi[0] * coeff;
            grad[1] += dwi[1] * coeff;
            grad[2] += dwi[2] * coeff;
        }
        return grad;
    }

    let dist0 = oct_distance(model, point, mesh_id);
    let point_x = [point[0] + EPS, point[1], point[2]];
    let dist_x = oct_distance(model, &point_x, mesh_id);
    let point_y = [point[0], point[1] + EPS, point[2]];
    let dist_y = oct_distance(model, &point_y, mesh_id);
    let point_z = [point[0], point[1], point[2] + EPS];
    let dist_z = oct_distance(model, &point_z, mesh_id);

    grad[0] = (dist_x - dist0) / EPS;
    grad[1] = (dist_y - dist0) / EPS;
    grad[2] = (dist_z - dist0) / EPS;
    grad
}

// ----------------------------------------- Primitives SDF -----------------------------------------

fn radial_field_3d(a: &[Real; 3], x: &[Real; 3], size: &[Real; 3]) -> [Real; 3] {
    let mut field = [-size[0] / a[0], -size[1] / a[1], -size[2] / a[2]];
    let _ = normalize3(&mut field);
    if x[0] < 0.0 {
        field[0] = -field[0];
    }
    if x[1] < 0.0 {
        field[1] = -field[1];
    }
    if x[2] < 0.0 {
        field[2] = -field[2];
    }
    field
}

/// Signed distance to geom/mesh/plugin `i` of `geom_type` at local point `x` (`geomDistance`).
fn geom_distance(
    model: &MjModel,
    _data: &MjData,
    plugin: Option<&Arc<dyn SdfPlugin>>,
    i: i32,
    x: &[Real; 3],
    geom_type: GeomType,
) -> Real {
    match geom_type {
        GeomType::Plane => x[2],

        GeomType::Sphere => {
            let size = model.geom_size_at(idx(i));
            norm3(x) - size[0]
        }

        GeomType::Box => {
            let size = model.geom_size_at(idx(i));
            let a = [
                x[0].abs() - size[0],
                x[1].abs() - size[1],
                x[2].abs() - size[2],
            ];
            if a[0] >= 0.0 || a[1] >= 0.0 || a[2] >= 0.0 {
                let b = [mju_max(a[0], 0.0), mju_max(a[1], 0.0), mju_max(a[2], 0.0)];
                return norm3(&b) + mju_min(mju_max(a[0], mju_max(a[1], a[2])), 0.0);
            }
            let b = radial_field_3d(&a, x, size);
            let t = [-a[0] / b[0].abs(), -a[1] / b[1].abs(), -a[2] / b[2].abs()];
            -mju_min(t[0], mju_min(t[1], t[2])) * norm3(&b)
        }

        GeomType::Capsule => {
            let size = model.geom_size_at(idx(i));
            let a = [x[0], x[1], x[2] - mju_clip(x[2], -size[1], size[1])];
            norm3(&a) - size[0]
        }

        GeomType::Ellipsoid => {
            let size = model.geom_size_at(idx(i));
            let a = [x[0] / size[0], x[1] / size[1], x[2] / size[2]];
            let b = [a[0] / size[0], a[1] / size[1], a[2] / size[2]];
            let k0 = norm3(&a);
            let k1 = norm3(&b);
            if k1 < MJ_MINVAL {
                return -mju_min(size[0], mju_min(size[1], size[2]));
            }
            k0 * (k0 - 1.0) / k1
        }

        GeomType::Cylinder => {
            let size = model.geom_size_at(idx(i));
            let a0 = (x[0] * x[0] + x[1] * x[1]).sqrt() - size[0];
            let a1 = x[2].abs() - size[1];
            let b0 = mju_max(a0, 0.0);
            let b1 = mju_max(a1, 0.0);
            mju_min(mju_max(a0, a1), 0.0) + (b0 * b0 + b1 * b1).sqrt()
        }

        GeomType::Sdf => {
            if let Some(p) = plugin {
                p.distance(*x)
            } else {
                oct_distance(model, x, i)
            }
        }

        GeomType::Mesh => oct_distance(model, x, i),

        _ => 0.0,
    }
}

/// Gradient of signed distance to geom/mesh/plugin `i` of `geom_type` at local point `x` (`geomGradient`).
#[allow(clippy::float_cmp)]
fn geom_gradient(
    model: &MjModel,
    _data: &MjData,
    plugin: Option<&Arc<dyn SdfPlugin>>,
    i: i32,
    x: &[Real; 3],
    geom_type: GeomType,
) -> [Real; 3] {
    match geom_type {
        GeomType::Plane => [0.0, 0.0, 1.0],

        GeomType::Sphere => {
            let mut grad = *x;
            let c = mju_max(norm3(x), 1.0 / MJ_MAXVAL);
            let inv_c = 1.0 / c;
            grad[0] *= inv_c;
            grad[1] *= inv_c;
            grad[2] *= inv_c;
            grad
        }

        GeomType::Box => {
            let size = model.geom_size_at(idx(i));
            let mut grad = [0.0 as Real; 3];
            let a = [
                x[0].abs() - size[0],
                x[1].abs() - size[1],
                x[2].abs() - size[2],
            ];
            #[allow(clippy::bool_to_int_with_if)]
            let k = if a[0] > a[1] { 0 } else { 1 };
            let l = if a[2] > a[k] { 2 } else { k };
            if a[l] < 0.0 {
                radial_field_3d(&a, x, size)
            } else {
                let b = [mju_max(a[0], 0.0), mju_max(a[1], 0.0), mju_max(a[2], 0.0)];
                let c = norm3(&b);
                if c == 0.0 {
                    for j in 0..3 {
                        if a[j] == 0.0 {
                            grad[j] = if x[j] < 0.0 { -1.0 } else { 1.0 };
                        }
                    }
                    let _ = normalize3(&mut grad);
                } else {
                    grad[0] = if a[0] > 0.0 {
                        b[0] / c * x[0] / x[0].abs()
                    } else {
                        0.0
                    };
                    grad[1] = if a[1] > 0.0 {
                        b[1] / c * x[1] / x[1].abs()
                    } else {
                        0.0
                    };
                    grad[2] = if a[2] > 0.0 {
                        b[2] / c * x[2] / x[2].abs()
                    } else {
                        0.0
                    };
                }
                grad
            }
        }

        GeomType::Capsule => {
            let size = model.geom_size_at(idx(i));
            let a = [x[0], x[1], x[2] - mju_clip(x[2], -size[1], size[1])];
            let c = mju_max(norm3(&a), 1.0 / MJ_MAXVAL);
            [a[0] / c, a[1] / c, a[2] / c]
        }

        GeomType::Ellipsoid => {
            let size = model.geom_size_at(idx(i));
            let a = [x[0] / size[0], x[1] / size[1], x[2] / size[2]];
            let b = [a[0] / size[0], a[1] / size[1], a[2] / size[2]];
            let k0 = norm3(&a);
            let k1 = norm3(&b);
            if k0 < MJ_MINVAL || k1 < MJ_MINVAL {
                return [0.0; 3];
            }
            let inv_k0 = 1.0 / k0;
            let inv_k1 = 1.0 / k1;
            let gk0 = [b[0] * inv_k0, b[1] * inv_k0, b[2] * inv_k0];
            let gk1 = [
                b[0] * inv_k1 / (size[0] * size[0]),
                b[1] * inv_k1 / (size[1] * size[1]),
                b[2] * inv_k1 / (size[2] * size[2]),
            ];
            let df_dk0 = (2.0 * k0 - 1.0) * inv_k1;
            let df_dk1 = k0 * (k0 - 1.0) * inv_k1 * inv_k1;
            let mut grad = [
                gk0[0] * df_dk0 - gk1[0] * df_dk1,
                gk0[1] * df_dk0 - gk1[1] * df_dk1,
                gk0[2] * df_dk0 - gk1[2] * df_dk1,
            ];
            if norm3(&grad) < MJ_MINVAL {
                [0.0; 3]
            } else {
                let _ = normalize3(&mut grad);
                grad
            }
        }

        GeomType::Cylinder => {
            let size = model.geom_size_at(idx(i));
            let c = (x[0] * x[0] + x[1] * x[1]).sqrt();
            let e = x[2].abs();
            let a0 = c - size[0];
            let a1 = e - size[1];
            let c_denom = mju_max(c, 1.0 / MJ_MAXVAL);
            let e_denom = mju_max(e, 1.0 / MJ_MAXVAL);
            let grada = [x[0] / c_denom, x[1] / c_denom, x[2] / e_denom];
            let (j, aj) = if a0 > a1 {
                (0_usize, a0)
            } else {
                (1_usize, a1)
            };
            if aj <= 0.0 {
                [
                    if j == 0 { grada[0] } else { 0.0 },
                    if j == 0 { grada[1] } else { 0.0 },
                    if j == 1 { grada[2] } else { 0.0 },
                ]
            } else {
                let b0 = mju_max(a0, 0.0);
                let b1 = mju_max(a1, 0.0);
                let bnorm = mju_max((b0 * b0 + b1 * b1).sqrt(), 1.0 / MJ_MAXVAL);
                [
                    grada[0] * b0 / bnorm,
                    grada[1] * b0 / bnorm,
                    grada[2] * b1 / bnorm,
                ]
            }
        }

        GeomType::Sdf => {
            if let Some(p) = plugin {
                p.gradient(*x)
            } else {
                oct_gradient(model, x, i)
            }
        }

        GeomType::Mesh => oct_gradient(model, x, i),

        _ => [0.0; 3],
    }
}

// ---------------------------------------- Public SDF query API ----------------------------------------

/// Initialize an [`MjSdf`] descriptor for a single `GeomType::Sdf` geom `g` (`mjc_initSingleSDF`).
#[must_use]
pub fn init_single_sdf(model: &MjModel, g: usize) -> MjSdf {
    let inst = model.geom_plugin[g];
    let plugin0 = model.geom_sdf_plugin(g).cloned();
    let id0 = if plugin0.is_some() && inst >= 0 {
        inst
    } else {
        model.geom_dataid[g]
    };
    MjSdf {
        plugin: [plugin0, None],
        id: [id0, -1],
        sdf_type: SdfType::Single,
        relpos: [0.0; 3],
        relmat: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        geomtype: [GeomType::Sdf, GeomType::None],
    }
}

/// Evaluate the signed distance field `s` at local point `x` (`mjc_distance`).
#[must_use]
pub fn distance(model: &MjModel, data: &MjData, s: &MjSdf, x: &[Real; 3]) -> Real {
    match s.sdf_type {
        SdfType::Single => {
            geom_distance(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0])
        }

        SdfType::Intersection => {
            let mut y = mul_mat_vec3(&s.relmat, x);
            add_to3(&mut y, &s.relpos);
            mju_max(
                geom_distance(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0]),
                geom_distance(
                    model,
                    data,
                    s.plugin[1].as_ref(),
                    s.id[1],
                    &y,
                    s.geomtype[1],
                ),
            )
        }

        SdfType::MidSurface => {
            let mut y = mul_mat_vec3(&s.relmat, x);
            add_to3(&mut y, &s.relpos);
            geom_distance(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0])
                - geom_distance(
                    model,
                    data,
                    s.plugin[1].as_ref(),
                    s.id[1],
                    &y,
                    s.geomtype[1],
                )
        }

        SdfType::Collision => {
            let mut y = mul_mat_vec3(&s.relmat, x);
            add_to3(&mut y, &s.relpos);
            let a = geom_distance(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0]);
            let b = geom_distance(
                model,
                data,
                s.plugin[1].as_ref(),
                s.id[1],
                &y,
                s.geomtype[1],
            );
            a + b + mju_max(a, b).abs()
        }
    }
}

/// Evaluate the spatial gradient of signed distance field `s` at local point `x` (`mjc_gradient`).
#[must_use]
pub fn gradient(model: &MjModel, data: &MjData, s: &MjSdf, x: &[Real; 3]) -> [Real; 3] {
    match s.sdf_type {
        SdfType::Single => {
            geom_gradient(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0])
        }

        SdfType::Intersection => {
            let mut y = mul_mat_vec3(&s.relmat, x);
            add_to3(&mut y, &s.relpos);
            let d0 = geom_distance(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0]);
            let d1 = geom_distance(
                model,
                data,
                s.plugin[1].as_ref(),
                s.id[1],
                &y,
                s.geomtype[1],
            );
            if d0 > d1 {
                geom_gradient(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0])
            } else {
                let g1 = geom_gradient(
                    model,
                    data,
                    s.plugin[1].as_ref(),
                    s.id[1],
                    &y,
                    s.geomtype[1],
                );
                mul_mat_t_vec3(&s.relmat, &g1)
            }
        }

        SdfType::MidSurface => {
            let mut y = mul_mat_vec3(&s.relmat, x);
            add_to3(&mut y, &s.relpos);
            let mut grad1 =
                geom_gradient(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0]);
            let _ = normalize3(&mut grad1);
            let g2_local = geom_gradient(
                model,
                data,
                s.plugin[1].as_ref(),
                s.id[1],
                &y,
                s.geomtype[1],
            );
            let mut grad2 = mul_mat_t_vec3(&s.relmat, &g2_local);
            let _ = normalize3(&mut grad2);
            let mut grad = sub3(&grad1, &grad2);
            let _ = normalize3(&mut grad);
            grad
        }

        SdfType::Collision => {
            let mut y = mul_mat_vec3(&s.relmat, x);
            add_to3(&mut y, &s.relpos);
            let a = geom_distance(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0]);
            let b = geom_distance(
                model,
                data,
                s.plugin[1].as_ref(),
                s.id[1],
                &y,
                s.geomtype[1],
            );
            let grad1 = geom_gradient(model, data, s.plugin[0].as_ref(), s.id[0], x, s.geomtype[0]);
            let g2_local = geom_gradient(
                model,
                data,
                s.plugin[1].as_ref(),
                s.id[1],
                &y,
                s.geomtype[1],
            );
            let grad2 = mul_mat_t_vec3(&s.relmat, &g2_local);
            let mut grad = [
                grad1[0] + grad2[0],
                grad1[1] + grad2[1],
                grad1[2] + grad2[2],
            ];
            let chosen = if a > b { &grad1 } else { &grad2 };
            let sgn: Real = if mju_max(a, b) > 0.0 { 1.0 } else { -1.0 };
            add_to_scl3(&mut grad, chosen, sgn);
            grad
        }
    }
}

/// Scratch byte footprint per narrowphase worker used by C's `mjc_sdfBufferSize`.
#[inline]
#[must_use]
pub const fn sdf_buffer_size() -> usize {
    (MAX_SDF_SEEDS + MAX_SDF_CAND) * core::mem::size_of::<SdfSeed>()
}

// ------------------------------------ Unified 4.1 SDF narrowphase ------------------------------------

/// Relative contact deduplication tolerance matching convex collision filtering (`contactTol`).
#[inline]
fn contact_tol(r1: Real, r2: Real) -> Real {
    let r = if r1 > 0.0 && r2 > 0.0 {
        mju_min(r1, r2)
    } else {
        mju_max(r1, r2)
    };
    mju_max(MJ_MINVAL, f64_to_real(1e-3) * r)
}

/// Lightweight geom-SDF descriptor (`SdfGeom`).
#[derive(Clone, Copy)]
struct SdfGeom<'a> {
    g: usize,
    id: i32,
    meshid: i32,
    geom_type: GeomType,
    plugin: Option<&'a Arc<dyn SdfPlugin>>,
    pos: [Real; 3],
    mat: [Real; 9],
    aabb: [Real; 6],
    rbound: Real,
}

/// Surface-seeded contact candidate carrying source-surface state for local polish (`SdfSeed`).
#[derive(Clone, Copy, Debug, Default)]
struct SdfSeed {
    pos: [Real; 3],
    normal: [Real; 3],
    dist: Real,
    x_src: [Real; 3],
    n_src: [Real; 3],
    h_local: Real,
    side: usize,
    elem: i32,
}

/// Reusable per-`MjData` seed and polish candidate buffers for SDF narrowphase collision.
#[derive(Default)]
struct SdfScratch {
    raw: Vec<SdfSeed>,
    cand: Vec<SdfSeed>,
}

/// Bounded seed accumulator with `O(1)` rejection of shallower entries once full (`SdfSeedBuf`).
struct SdfSeedBuf<'a> {
    data: &'a mut [SdfSeed],
    count: usize,
    worst: usize,
    worst_dist: Real,
}

impl<'a> SdfSeedBuf<'a> {
    #[inline]
    fn new(data: &'a mut [SdfSeed]) -> Self {
        Self {
            data,
            count: 0,
            worst: 0,
            worst_dist: -MJ_MAXVAL,
        }
    }

    fn push(&mut self, item: &SdfSeed) {
        let cap = self.data.len();
        if cap == 0 {
            return;
        }
        if self.count < cap {
            let slot = self.count;
            self.count += 1;
            self.data[slot] = *item;
            if slot == 0 || item.dist > self.worst_dist {
                self.worst = slot;
                self.worst_dist = item.dist;
            }
            return;
        }
        if item.dist >= self.worst_dist {
            return;
        }
        self.data[self.worst] = *item;
        let mut worst = 0_usize;
        let mut wdist = self.data[0].dist;
        for (i, entry) in self.data.iter().enumerate().skip(1) {
            if entry.dist > wdist {
                worst = i;
                wdist = entry.dist;
            }
        }
        self.worst = worst;
        self.worst_dist = wdist;
    }
}

/// Relative transform and two-sided AABB/OBB culling state from `src` local frame to `dst` local frame (`BoxCull`).
#[derive(Clone, Copy)]
struct BoxCull {
    rot: [Real; 9],
    trans: [Real; 3],
    smin: [Real; 3],
    smax: [Real; 3],
    dmin: [Real; 3],
    dmax: [Real; 3],
    active: bool,
}

fn init_sdf_geom<'a>(model: &'a MjModel, data: &MjData, g: usize) -> SdfGeom<'a> {
    let geom_type = GeomType::try_from(model.geom_type[g]).unwrap_or(GeomType::None);
    let pos = slice3(&data.geom_xpos, 3 * g);
    let mat = slice9(&data.geom_xmat, 9 * g);
    let mut aabb = slice6(&model.geom_aabb, 6 * g);
    let mut rbound = model.geom_rbound[g];
    let meshid = if matches!(geom_type, GeomType::Sdf | GeomType::Mesh) {
        model.geom_dataid[g]
    } else {
        -1
    };

    let (plugin, id) = match geom_type {
        GeomType::Sdf => {
            let inst = model.geom_plugin[g];
            let plug = model.geom_sdf_plugin(g);
            if let Some(p) = plug
                && aabb[3] <= 0.0
                && aabb[4] <= 0.0
                && aabb[5] <= 0.0
            {
                let b = p.aabb();
                for k in 0..3 {
                    aabb[k] = f64_to_real(0.5) * (b.min[k] + b.max[k]);
                    aabb[k + 3] = f64_to_real(0.5) * (b.max[k] - b.min[k]);
                }
                let mx = mju_max(b.min[0].abs(), b.max[0].abs());
                let my = mju_max(b.min[1].abs(), b.max[1].abs());
                let mz = mju_max(b.min[2].abs(), b.max[2].abs());
                rbound = (mx * mx + my * my + mz * mz).sqrt();
            }
            let id_val = if plug.is_some() && inst >= 0 {
                inst
            } else {
                model.geom_dataid[g]
            };
            (plug, id_val)
        }
        GeomType::Mesh => (None, model.geom_dataid[g]),
        _ => (None, to_i32(g)),
    };

    SdfGeom {
        g,
        id,
        meshid,
        geom_type,
        plugin,
        pos,
        mat,
        aabb,
        rbound,
    }
}

#[inline]
fn transform_box_to_dst_aabb(cull: &BoxCull, node_box: &[Real; 6]) -> Aabb {
    let c = [node_box[0], node_box[1], node_box[2]];
    let mut dst_c = mul_mat_vec3(&cull.rot, &c);
    add_to3(&mut dst_c, &cull.trans);
    let h = [node_box[3], node_box[4], node_box[5]];
    let r = &cull.rot;
    let dst_h = [
        r[0].abs() * h[0] + r[1].abs() * h[1] + r[2].abs() * h[2],
        r[3].abs() * h[0] + r[4].abs() * h[1] + r[5].abs() * h[2],
        r[6].abs() * h[0] + r[7].abs() * h[1] + r[8].abs() * h[2],
    ];
    Aabb::new(
        [
            dst_c[0] - dst_h[0],
            dst_c[1] - dst_h[1],
            dst_c[2] - dst_h[2],
        ],
        [
            dst_c[0] + dst_h[0],
            dst_c[1] + dst_h[1],
            dst_c[2] + dst_h[2],
        ],
    )
}

/// True when target geom is a triangle mesh without a compiled octree (`useMeshBvhTarget`).
#[inline]
fn use_mesh_bvh_target(model: &MjModel, sg: &SdfGeom<'_>) -> bool {
    if sg.geom_type != GeomType::Mesh {
        return false;
    }
    usize::try_from(sg.meshid)
        .ok()
        .and_then(|mid| model.mesh_octadr.get(mid).copied())
        .is_none_or(|adr| adr < 0)
}

#[inline]
fn sdf_geom_dist(model: &MjModel, data: &MjData, sg: &SdfGeom<'_>, p: &[Real; 3]) -> Real {
    geom_distance(model, data, sg.plugin, sg.id, p, sg.geom_type)
}

#[inline]
fn sdf_geom_grad(model: &MjModel, data: &MjData, sg: &SdfGeom<'_>, p: &[Real; 3]) -> [Real; 3] {
    geom_gradient(model, data, sg.plugin, sg.id, p, sg.geom_type)
}

#[inline]
fn is_valid_vec3(v: &[Real; 3]) -> bool {
    !is_bad(v[0]) && !is_bad(v[1]) && !is_bad(v[2])
}

fn init_box_cull(
    pos_src: &[Real; 3],
    mat_src: &[Real; 9],
    dst: &SdfGeom<'_>,
    pad: Real,
) -> BoxCull {
    let dp = sub3(pos_src, &dst.pos);
    let rot = mul_mat_t_mat3(&dst.mat, mat_src);
    let trans = mul_mat_t_vec3(&dst.mat, &dp);
    let active = dst.geom_type != GeomType::Plane;
    if !active {
        return BoxCull {
            rot,
            trans,
            smin: [0.0; 3],
            smax: [0.0; 3],
            dmin: [0.0; 3],
            dmax: [0.0; 3],
            active: false,
        };
    }

    let mut dmin = [0.0 as Real; 3];
    let mut dmax = [0.0 as Real; 3];
    let mut cd = [0.0 as Real; 3];
    let mut hd = [0.0 as Real; 3];
    for i in 0..3 {
        dmin[i] = dst.aabb[i] - dst.aabb[3 + i] - pad;
        dmax[i] = dst.aabb[i] + dst.aabb[3 + i] + pad;
        cd[i] = dst.aabb[i] - trans[i];
        hd[i] = dst.aabb[3 + i] + pad;
    }
    let cs = mul_mat_t_vec3(&rot, &cd);
    let mut smin = [0.0 as Real; 3];
    let mut smax = [0.0 as Real; 3];
    for i in 0..3 {
        let hs = rot[i].abs() * hd[0] + rot[3 + i].abs() * hd[1] + rot[6 + i].abs() * hd[2];
        smin[i] = cs[i] - hs;
        smax[i] = cs[i] + hs;
    }

    BoxCull {
        rot,
        trans,
        smin,
        smax,
        dmin,
        dmax,
        active: true,
    }
}

fn box_cull_overlaps_dst(c: &BoxCull, box_aabb: &[Real; 6]) -> bool {
    let box_center = [box_aabb[0], box_aabb[1], box_aabb[2]];
    let mut cd = mul_mat_vec3(&c.rot, &box_center);
    add_to3(&mut cd, &c.trans);
    for i in 0..3 {
        let hd = c.rot[3 * i].abs() * box_aabb[3]
            + c.rot[3 * i + 1].abs() * box_aabb[4]
            + c.rot[3 * i + 2].abs() * box_aabb[5];
        if cd[i] + hd < c.dmin[i] || cd[i] - hd > c.dmax[i] {
            return false;
        }
    }
    true
}

#[inline]
fn box_cull_overlaps(c: &BoxCull, box_aabb: &[Real; 6]) -> bool {
    if !c.active {
        return true;
    }
    if box_aabb[0] + box_aabb[3] < c.smin[0]
        || box_aabb[0] - box_aabb[3] > c.smax[0]
        || box_aabb[1] + box_aabb[4] < c.smin[1]
        || box_aabb[1] - box_aabb[4] > c.smax[1]
        || box_aabb[2] + box_aabb[5] < c.smin[2]
        || box_aabb[2] - box_aabb[5] > c.smax[2]
    {
        return false;
    }
    box_cull_overlaps_dst(c, box_aabb)
}

/// Load mesh triangle vertices (and unit face normal when `fn_out` is `Some`), returning `false` if degenerate.
#[inline]
fn load_mesh_tri(
    tri: &mut [[Real; 3]; 3],
    fn_out: Option<&mut [Real; 3]>,
    model: &MjModel,
    meshid: usize,
    fid: usize,
) -> bool {
    let vadr = idx(model.mesh_vertadr[meshid]);
    let mv = &model.mesh_vert;
    let fbase = 3 * (idx(model.mesh_faceadr[meshid]) + fid);
    let f = &model.mesh_face[fbase..fbase + 3];
    for v in 0..3 {
        let vi = 3 * (vadr + idx(f[v]));
        tri[v] = [
            f32_to_real(mv[vi]),
            f32_to_real(mv[vi + 1]),
            f32_to_real(mv[vi + 2]),
        ];
    }
    let Some(fn_vec) = fn_out else {
        return true;
    };
    let e1 = sub3(&tri[1], &tri[0]);
    let e2 = sub3(&tri[2], &tri[0]);
    *fn_vec = cross(&e1, &e2);
    normalize3(fn_vec) >= MJ_MINVAL
}

/// Damped Newton projection of `x` onto `phi_sg = 0`; returns `true` if converged within `tol_out`.
fn project_to_surface(
    model: &MjModel,
    data: &MjData,
    sg: &SdfGeom<'_>,
    x: &mut [Real; 3],
    r_ref: Real,
    max_step: Real,
    max_it: usize,
    tol_out: Real,
) -> bool {
    let mut phi = sdf_geom_dist(model, data, sg, x);
    if is_bad(phi) {
        return false;
    }

    let tol = f64_to_real(1e-5) * r_ref;
    let min_g2 = f64_to_real(1e-12);
    let mut it = 0_usize;
    while it < max_it && phi.abs() > tol {
        let g = sdf_geom_grad(model, data, sg, x);
        if !is_valid_vec3(&g) {
            return false;
        }
        let g2 = dot3(&g, &g);
        if g2 < min_g2 {
            return false;
        }
        add_to_scl3(x, &g, -mju_clip(phi / g2, -max_step, max_step));
        phi = sdf_geom_dist(model, data, sg, x);
        if is_bad(phi) {
            return false;
        }
        it += 1;
    }
    phi.abs() <= tol_out
}

/// Evaluate signed distance and unit outward gradient of target geom (`queryTargetDistGrad`).
fn query_target_dist_grad(
    model: &MjModel,
    data: &MjData,
    dst: &SdfGeom<'_>,
    p_dst: &[Real; 3],
    max_dist: Real,
    r_ref: Real,
    dist_out: &mut Real,
    g_out: &mut [Real; 3],
) -> bool {
    if use_mesh_bvh_target(model, dst) {
        let t_back = f64_to_real(0.25) * r_ref;
        let mut dist: Real = 0.0;
        if !mesh_closest_signed_point(model, dst.meshid, p_dst, max_dist, r_ref, &mut dist, g_out) {
            return false;
        }
        if is_bad(dist) || dist < -t_back {
            return false;
        }
        *dist_out = dist;
        return true;
    }

    let dist = sdf_geom_dist(model, data, dst, p_dst);
    if is_bad(dist) || dist > max_dist {
        return false;
    }
    *g_out = sdf_geom_grad(model, data, dst, p_dst);
    if !is_valid_vec3(g_out) || normalize3(g_out) < MJ_MINVAL {
        return false;
    }
    *dist_out = dist;
    true
}

/// Populate world contact position, normal, and distance on `sc` from `dst`-local query (`setSeedContact`).
fn set_seed_contact(
    sc: &mut SdfSeed,
    dst: &SdfGeom<'_>,
    p_dst: &[Real; 3],
    g_dst: &[Real; 3],
    dist: Real,
    is_side2: bool,
) {
    let (n_dst, shift) = if is_side2 {
        (*g_dst, f64_to_real(-0.5) * dist)
    } else {
        (scl3(g_dst, -1.0), f64_to_real(0.5) * dist)
    };
    let pos_dst = add_scl3(p_dst, &n_dst, shift);
    sc.pos = mul_mat_vec3(&dst.mat, &pos_dst);
    add_to3(&mut sc.pos, &dst.pos);
    sc.normal = mul_mat_vec3(&dst.mat, &n_dst);
    sc.dist = dist;
}

/// Evaluate a surface seed `(x_src_in, n_src_in)` on `src` against `dst` (`evalSeedAgainstTarget`).
fn eval_seed_against_target(
    model: &MjModel,
    data: &MjData,
    src: &SdfGeom<'_>,
    dst: &SdfGeom<'_>,
    cull: &BoxCull,
    x_src_in: &[Real; 3],
    n_src_in: &[Real; 3],
    h_local: Real,
    r_ref: Real,
    margin: Real,
    n_polish: usize,
    is_side2: bool,
    buf: &mut SdfSeedBuf<'_>,
) {
    let mut x_src = *x_src_in;
    let mut n_src = *n_src_in;
    let mut p_dst = mul_mat_vec3(&cull.rot, &x_src);
    add_to3(&mut p_dst, &cull.trans);

    let pad_cand = if n_polish > 0 {
        mju_min(f64_to_real(0.15) * h_local, f64_to_real(0.015) * r_ref)
    } else {
        0.0
    };
    let qm = margin + pad_cand;
    if cull.active {
        let pad = mju_max(0.0, qm);
        if (p_dst[0] - dst.aabb[0]).abs() > dst.aabb[3] + pad
            || (p_dst[1] - dst.aabb[1]).abs() > dst.aabb[4] + pad
            || (p_dst[2] - dst.aabb[2]).abs() > dst.aabb[5] + pad
        {
            return;
        }
    }

    let is_bvh_dst = use_mesh_bvh_target(model, dst);
    let max_dist = if is_bvh_dst {
        mju_max(mju_max(0.0, qm), f64_to_real(0.25) * r_ref)
    } else {
        qm
    };
    let mut dist: Real = 0.0;
    let mut g_dst = [0.0 as Real; 3];
    if !query_target_dist_grad(
        model, data, dst, &p_dst, max_dist, r_ref, &mut dist, &mut g_dst,
    ) || is_bad(qm)
        || dist >= qm
    {
        return;
    }

    // For SDF sources, verify x_src lies on phi_src = 0 and project onto the zero level set if needed.
    if src.geom_type == GeomType::Sdf {
        let phi_s = sdf_geom_dist(model, data, src, &x_src);
        if is_bad(phi_s) {
            return;
        }
        if phi_s.abs() > f64_to_real(1e-4) * r_ref {
            let max_step = if h_local > MJ_MINVAL {
                f64_to_real(0.5) * h_local
            } else {
                f64_to_real(0.05) * r_ref
            };
            if !project_to_surface(
                model,
                data,
                src,
                &mut x_src,
                r_ref,
                max_step,
                3,
                f64_to_real(2e-4) * r_ref,
            ) {
                return;
            }
            let mut gs = sdf_geom_grad(model, data, src, &x_src);
            if is_valid_vec3(&gs) && normalize3(&mut gs) >= MJ_MINVAL {
                n_src = gs;
            }
            p_dst = mul_mat_vec3(&cull.rot, &x_src);
            add_to3(&mut p_dst, &cull.trans);
            if !query_target_dist_grad(
                model, data, dst, &p_dst, max_dist, r_ref, &mut dist, &mut g_dst,
            ) || is_bad(qm)
                || dist >= qm
            {
                return;
            }
        }
    }

    // Reject back-facing surface pairs.
    let n_src_dst = mul_mat_vec3(&cull.rot, &n_src);
    let face_thresh = if is_bvh_dst {
        f64_to_real(-0.25)
    } else {
        f64_to_real(0.25)
    };
    if dot3(&n_src_dst, &g_dst) >= face_thresh {
        return;
    }

    let mut sc = SdfSeed {
        pos: [0.0; 3],
        normal: [0.0; 3],
        dist: 0.0,
        x_src,
        n_src,
        h_local,
        side: usize::from(is_side2),
        elem: -1,
    };
    set_seed_contact(&mut sc, dst, &p_dst, &g_dst, dist, is_side2);
    buf.push(&sc);
}

/// Fetch one surface vertex and face normal from a mesh BVH subtree (`bvhSubtreeSample`).
fn bvh_subtree_sample(
    x_out: &mut [Real; 3],
    n_out: &mut [Real; 3],
    model: &MjModel,
    meshid: usize,
    node: usize,
) -> bool {
    let bvhadr = idx(model.mesh_bvhadr[meshid]);
    let nodeid = &model.bvh_nodeid[bvhadr..];
    let child = &model.bvh_child[2 * bvhadr..];
    let mut u = to_i32(node);
    let mut guard = 64_i32;
    while u >= 0 && nodeid[idx(u)] < 0 && guard > 0 {
        guard -= 1;
        let uu = idx(u);
        u = if child[2 * uu] >= 0 {
            child[2 * uu]
        } else {
            child[2 * uu + 1]
        };
    }
    if u < 0 {
        return false;
    }
    let fid_i32 = nodeid[idx(u)];
    if fid_i32 < 0 {
        return false;
    }
    let mut tri = [[0.0 as Real; 3]; 3];
    if !load_mesh_tri(&mut tri, Some(n_out), model, meshid, idx(fid_i32)) {
        return false;
    }
    *x_out = tri[0];
    true
}

/// Project octree node center onto trilinear zero-isosurface using local `oct_coeff` (`octNodeZeroSample`).
fn oct_node_zero_sample(
    x_out: &mut [Real; 3],
    n_out: &mut [Real; 3],
    box_aabb: &[Real; 6],
    cf: &[Real; 8],
) -> bool {
    let eighth = f64_to_real(0.125);
    let phi0 = eighth * (cf[0] + cf[1] + cf[2] + cf[3] + cf[4] + cf[5] + cf[6] + cf[7]);
    let inv_dx = eighth / mju_max(box_aabb[3], MJ_MINVAL);
    let inv_dy = eighth / mju_max(box_aabb[4], MJ_MINVAL);
    let inv_dz = eighth / mju_max(box_aabb[5], MJ_MINVAL);

    let g = [
        ((cf[1] - cf[0]) + (cf[3] - cf[2]) + (cf[5] - cf[4]) + (cf[7] - cf[6])) * inv_dx,
        ((cf[2] - cf[0]) + (cf[3] - cf[1]) + (cf[6] - cf[4]) + (cf[7] - cf[5])) * inv_dy,
        ((cf[4] - cf[0]) + (cf[5] - cf[1]) + (cf[6] - cf[2]) + (cf[7] - cf[3])) * inv_dz,
    ];

    let g2 = dot3(&g, &g);
    if g2 < f64_to_real(1e-12) {
        return false;
    }

    let r_node = norm3(&[box_aabb[3], box_aabb[4], box_aabb[5]]);
    let step = mju_clip(phi0 / g2, -r_node, r_node);
    for i in 0..3 {
        x_out[i] = mju_clip(
            box_aabb[i] - step * g[i],
            box_aabb[i] - box_aabb[3 + i],
            box_aabb[i] + box_aabb[3 + i],
        );
    }
    let inv_gn = 1.0 / g2.sqrt();
    *n_out = scl3(&g, inv_gn);
    true
}

/// Emit deterministic analytic surface seeds for primitive geom `src` against `dst` (`seedPrimitiveAgainstSdf`).
#[allow(clippy::approx_constant, clippy::excessive_precision)]
fn seed_primitive_against_sdf(
    model: &MjModel,
    data: &MjData,
    src: &SdfGeom<'_>,
    dst: &SdfGeom<'_>,
    cull: &BoxCull,
    r_ref: Real,
    margin: Real,
    n_polish: usize,
    is_side2: bool,
    buf: &mut SdfSeedBuf<'_>,
) {
    let sz = model.geom_size_at(src.g);
    let h_est = f64_to_real(0.25) * r_ref;

    match src.geom_type {
        GeomType::Sphere | GeomType::Ellipsoid => {
            const NPTS: usize = 64;
            let ga = f64_to_real(2.399_963_229_728_653_32);
            let rx = sz[0];
            let ry = if src.geom_type == GeomType::Ellipsoid {
                sz[1]
            } else {
                sz[0]
            };
            let rz = if src.geom_type == GeomType::Ellipsoid {
                sz[2]
            } else {
                sz[0]
            };
            for i in 0..NPTS {
                let z = 1.0 - 2.0 * (usize_to_real(i) + 0.5) / usize_to_real(NPTS);
                let rxy = mju_max(0.0, 1.0 - z * z).sqrt();
                let angle = ga * usize_to_real(i);
                let dir = [rxy * angle.cos(), rxy * angle.sin(), z];
                let x = [rx * dir[0], ry * dir[1], rz * dir[2]];
                let mut n = [
                    dir[0] / mju_max(rx, MJ_MINVAL),
                    dir[1] / mju_max(ry, MJ_MINVAL),
                    dir[2] / mju_max(rz, MJ_MINVAL),
                ];
                let _ = normalize3(&mut n);
                eval_seed_against_target(
                    model, data, src, dst, cull, &x, &n, h_est, r_ref, margin, n_polish, is_side2,
                    buf,
                );
            }
        }

        GeomType::Box => {
            const NG: usize = 4;
            for axis in 0..3 {
                let a1 = (axis + 1) % 3;
                let a2 = (axis + 2) % 3;
                for sgn_i in [-1_i32, 1_i32] {
                    let sgn = i32_to_real(sgn_i);
                    let mut n = [0.0 as Real; 3];
                    n[axis] = sgn;
                    for i in 0..NG {
                        for j in 0..NG {
                            let mut x = [0.0 as Real; 3];
                            x[axis] = sgn * sz[axis];
                            x[a1] =
                                (-1.0 + 2.0 * usize_to_real(i) / usize_to_real(NG - 1)) * sz[a1];
                            x[a2] =
                                (-1.0 + 2.0 * usize_to_real(j) / usize_to_real(NG - 1)) * sz[a2];
                            eval_seed_against_target(
                                model, data, src, dst, cull, &x, &n, h_est, r_ref, margin,
                                n_polish, is_side2, buf,
                            );
                        }
                    }
                }
            }
        }

        GeomType::Capsule | GeomType::Cylinder => {
            const NRING: usize = 12;
            const NZ: usize = 5;
            let r = sz[0];
            let hl = sz[1];
            let pi = MJ_PI;
            for iz in 0..NZ {
                let z = -hl + 2.0 * hl * usize_to_real(iz) / usize_to_real(NZ - 1);
                for k in 0..NRING {
                    let th = 2.0 * pi * usize_to_real(k) / usize_to_real(NRING);
                    let n = [th.cos(), th.sin(), 0.0];
                    let x = [r * n[0], r * n[1], z];
                    eval_seed_against_target(
                        model, data, src, dst, cull, &x, &n, h_est, r_ref, margin, n_polish,
                        is_side2, buf,
                    );
                }
            }
            let s45 = f64_to_real(0.707_106_781_186_547_5);
            let is_cap = src.geom_type == GeomType::Capsule;
            for sgn_i in [-1_i32, 1_i32] {
                let sgn = i32_to_real(sgn_i);
                let npole = [0.0, 0.0, sgn];
                let xpole = [0.0, 0.0, sgn * (hl + if is_cap { r } else { 0.0 })];
                eval_seed_against_target(
                    model, data, src, dst, cull, &xpole, &npole, h_est, r_ref, margin, n_polish,
                    is_side2, buf,
                );
                for k in 0..NRING {
                    let th = 2.0 * pi * usize_to_real(k) / usize_to_real(NRING);
                    let c = th.cos();
                    let s = th.sin();
                    let n = if is_cap {
                        [s45 * c, s45 * s, sgn * s45]
                    } else {
                        [0.0, 0.0, sgn]
                    };
                    let x = if is_cap {
                        [r * n[0], r * n[1], sgn * hl + r * n[2]]
                    } else {
                        [r * c, r * s, sgn * hl]
                    };
                    eval_seed_against_target(
                        model, data, src, dst, cull, &x, &n, h_est, r_ref, margin, n_polish,
                        is_side2, buf,
                    );
                }
            }
        }

        _ => {}
    }
}

/// Zero-storage surface seeding of `src` (mesh BVH, primitive, mesh-octree SDF, or plugin MC-BVH)
/// against `dst` (`seedGeomAgainstTarget`).
fn seed_geom_against_target(
    model: &MjModel,
    data: &mut MjData,
    src: &SdfGeom<'_>,
    dst: &SdfGeom<'_>,
    r_ref: Real,
    margin: Real,
    n_polish: usize,
    is_side2: bool,
    buf: &mut SdfSeedBuf<'_>,
) {
    let h_target = r_ref / f64_to_real(12.0);
    let max_pad = if n_polish > 0 {
        f64_to_real(0.015) * r_ref
    } else {
        0.0
    };
    let aabb_pad = mju_max(0.0, margin)
        + if src.geom_type == GeomType::Mesh {
            0.0
        } else {
            max_pad
        };

    let cull = init_box_cull(&src.pos, &src.mat, dst, aabb_pad);

    // Path A: non-SDF triangle mesh (static BVH deepest seed per triangle).
    if src.geom_type == GeomType::Mesh {
        let Ok(mid) = usize::try_from(src.meshid) else {
            return;
        };
        let Ok(bvhadr) = usize::try_from(model.mesh_bvhadr[mid]) else {
            return;
        };
        let mark_bvh = model.vis.global.bvactive != 0;

        let mut stk = [0_usize; MAX_TREE_STACK];
        let mut sp = 1_usize;
        stk[0] = 0;

        while sp > 0 {
            sp -= 1;
            let u = stk[sp];
            let node_box = slice6(&model.bvh_aabb, 6 * (bvhadr + u));
            if !box_cull_overlaps(&cull, &node_box) {
                continue;
            }

            let fid_i32 = model.bvh_nodeid[bvhadr + u];
            if let Ok(fid) = usize::try_from(fid_i32) {
                let mut tri = [[0.0 as Real; 3]; 3];
                let mut fn_vec = [0.0 as Real; 3];
                if !load_mesh_tri(&mut tri, Some(&mut fn_vec), model, mid, fid) {
                    continue;
                }
                let cen = [
                    (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0,
                    (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0,
                    (tri[0][2] + tri[1][2] + tri[2][2]) / 3.0,
                ];
                let pts = [cen, tri[0], tri[1], tri[2]];
                let mut best_v: Option<usize> = None;
                let mut best_d = margin;
                let pad = mju_max(0.0, margin);
                for (v, pt) in pts.iter().enumerate() {
                    let mut p_dst = mul_mat_vec3(&cull.rot, pt);
                    add_to3(&mut p_dst, &cull.trans);
                    if cull.active
                        && ((p_dst[0] - dst.aabb[0]).abs() > dst.aabb[3] + pad
                            || (p_dst[1] - dst.aabb[1]).abs() > dst.aabb[4] + pad
                            || (p_dst[2] - dst.aabb[2]).abs() > dst.aabb[5] + pad)
                    {
                        continue;
                    }
                    let dist = sdf_geom_dist(model, data, dst, &p_dst);
                    if !is_bad(dist) && dist < best_d {
                        best_d = dist;
                        best_v = Some(v);
                    }
                }
                if let Some(bv) = best_v {
                    let nbefore = buf.count;
                    eval_seed_against_target(
                        model, data, src, dst, &cull, &pts[bv], &fn_vec, 0.0, r_ref, margin, 0,
                        is_side2, buf,
                    );
                    if mark_bvh && buf.count > nbefore {
                        data.bvh_active[bvhadr + u] = true;
                    }
                }
                continue;
            }

            if mark_bvh {
                data.bvh_active[bvhadr + u] = true;
            }
            let c0 = model.bvh_child[2 * (bvhadr + u)];
            let c1 = model.bvh_child[2 * (bvhadr + u) + 1];
            if let Ok(c0u) = usize::try_from(c0)
                && sp < MAX_TREE_STACK
            {
                stk[sp] = c0u;
                sp += 1;
            }
            if let Ok(c1u) = usize::try_from(c1)
                && sp < MAX_TREE_STACK
            {
                stk[sp] = c1u;
                sp += 1;
            }
        }
        return;
    }

    // Path B: analytic primitive source.
    if src.geom_type != GeomType::Sdf {
        seed_primitive_against_sdf(
            model, data, src, dst, &cull, r_ref, margin, n_polish, is_side2, buf,
        );
        return;
    }

    // Path C: mesh-octree SDF (traverse existing octree up to OCT_STOP_DEPTH).
    if src.plugin.is_none()
        && let Ok(mid) = usize::try_from(src.meshid)
        && let Some(&octadr_i32) = model.mesh_octadr.get(mid)
        && let Ok(octadr) = usize::try_from(octadr_i32)
    {
        let oct_aabb = &model.oct_aabb[6 * octadr..];
        let oct_child = &model.oct_child[8 * octadr..];
        let oct_coeff = &model.oct_coeff[8 * octadr..];

        let mut stk_node = [0_usize; MAX_TREE_STACK];
        let mut stk_depth = [0_i32; MAX_TREE_STACK];
        let mut sp = 1_usize;
        stk_node[0] = 0;
        stk_depth[0] = 0;

        while sp > 0 {
            sp -= 1;
            let u = stk_node[sp];
            let depth = stk_depth[sp];
            let node_box = slice6(oct_aabb, 6 * u);
            if !box_cull_overlaps(&cull, &node_box) {
                continue;
            }

            let cf = slice8(oct_coeff, 8 * u);
            let mut cmin = cf[0];
            let mut cmax = cf[0];
            for &cval in &cf[1..] {
                cmin = mju_min(cmin, cval);
                cmax = mju_max(cmax, cval);
            }
            let r_node = norm3(&[node_box[3], node_box[4], node_box[5]]);
            if cmin > r_node || cmax < -r_node {
                continue;
            }

            let ch = &oct_child[8 * u..8 * u + 8];
            let has_child = ch.iter().any(|&c| c >= 0);

            if !has_child || depth >= OCT_STOP_DEPTH {
                let mut x_src = [0.0 as Real; 3];
                let mut n_src = [0.0 as Real; 3];
                if cmin <= 0.0
                    && cmax >= 0.0
                    && oct_node_zero_sample(&mut x_src, &mut n_src, &node_box, &cf)
                {
                    let h_node = 2.0 * mju_max(node_box[3], mju_max(node_box[4], node_box[5]));
                    eval_seed_against_target(
                        model, data, src, dst, &cull, &x_src, &n_src, h_node, r_ref, margin,
                        n_polish, is_side2, buf,
                    );
                }
                continue;
            }

            for &child_idx in ch {
                if let Ok(cu) = usize::try_from(child_idx)
                    && sp < MAX_TREE_STACK
                {
                    stk_node[sp] = cu;
                    stk_depth[sp] = depth + 1;
                    sp += 1;
                }
            }
        }
        return;
    }

    // Path D: plugin SDF (traverse compiled Marching-Cubes mesh BVH).
    if let Ok(mid) = usize::try_from(src.meshid)
        && let Some(&bvhadr_i32) = model.mesh_bvhadr.get(mid)
        && let Ok(bvhadr) = usize::try_from(bvhadr_i32)
    {
        let bvh_aabb = &model.bvh_aabb[6 * bvhadr..];
        let bvh_child = &model.bvh_child[2 * bvhadr..];
        let bvh_nodeid = &model.bvh_nodeid[bvhadr..];

        let mut stk = [0_usize; MAX_TREE_STACK];
        let mut sp = 1_usize;
        stk[0] = 0;

        while sp > 0 {
            sp -= 1;
            let u = stk[sp];
            let node_box = slice6(bvh_aabb, 6 * u);
            if !box_cull_overlaps(&cull, &node_box) {
                continue;
            }

            let max_h = mju_max(node_box[3], mju_max(node_box[4], node_box[5]));
            let r_node = norm3(&[node_box[3], node_box[4], node_box[5]]);
            let c0 = bvh_child[2 * u];
            let c1 = bvh_child[2 * u + 1];

            if bvh_nodeid[u] >= 0 || (c0 < 0 && c1 < 0) || 2.0 * max_h <= h_target {
                let mut x_src = [0.0 as Real; 3];
                let mut n_src = [0.0 as Real; 3];
                if bvh_subtree_sample(&mut x_src, &mut n_src, model, mid, u) {
                    let h_eff = mju_max(2.0 * max_h, f64_to_real(0.5) * h_target);
                    eval_seed_against_target(
                        model, data, src, dst, &cull, &x_src, &n_src, h_eff, r_ref, margin,
                        n_polish, is_side2, buf,
                    );
                }
                continue;
            }

            // Mid-tree Lipschitz SDF culling when dst has an SDF or primitive field.
            if !use_mesh_bvh_target(model, dst) && r_node <= f64_to_real(0.35) * r_ref {
                let box_center = [node_box[0], node_box[1], node_box[2]];
                let mut p_dst_c = mul_mat_vec3(&cull.rot, &box_center);
                add_to3(&mut p_dst_c, &cull.trans);
                let d_c = sdf_geom_dist(model, data, dst, &p_dst_c);
                if !is_bad(d_c) && d_c > margin + f64_to_real(1.5) * r_node + max_pad {
                    continue;
                }
            }

            if let Ok(c0u) = usize::try_from(c0)
                && sp < MAX_TREE_STACK
            {
                stk[sp] = c0u;
                sp += 1;
            }
            if let Ok(c1u) = usize::try_from(c1)
                && sp < MAX_TREE_STACK
            {
                stk[sp] = c1u;
                sp += 1;
            }
        }
        return;
    }

    // Path E: analytic meshless `SdfPlugin` (adaptive octree zero-isosurface seeding with
    // optional `SdfPlugin::evaluate_interval` pruning on both source and target).
    if let Some(plugin) = src.plugin {
        const PLUGIN_MAX_DEPTH: i32 = 5;
        let root_box = src.aabb;
        if root_box[3] <= 0.0 || root_box[4] <= 0.0 || root_box[5] <= 0.0 {
            return;
        }
        let mut stk_box = [[0.0 as Real; 6]; MAX_TREE_STACK];
        let mut stk_depth = [0_i32; MAX_TREE_STACK];
        let mut sp = 1_usize;
        stk_box[0] = root_box;
        stk_depth[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node_box = stk_box[sp];
            let depth = stk_depth[sp];
            if !box_cull_overlaps(&cull, &node_box) {
                continue;
            }

            let c = [node_box[0], node_box[1], node_box[2]];
            let h = [node_box[3], node_box[4], node_box[5]];
            let r_node = norm3(&h);
            let cell_aabb = Aabb::new(
                [c[0] - h[0], c[1] - h[1], c[2] - h[2]],
                [c[0] + h[0], c[1] + h[1], c[2] + h[2]],
            );

            // Prune source cells guaranteed not to contain the zero isosurface.
            if let Some((dmin, dmax)) = plugin.evaluate_interval(&cell_aabb) {
                if is_bad(dmin) || is_bad(dmax) || dmin > 0.0 || dmax < 0.0 {
                    continue;
                }
            } else {
                let d_src = plugin.distance(c);
                if is_bad(d_src) || d_src.abs() > f64_to_real(1.05) * r_node {
                    continue;
                }
            }

            // Prune against target via target interval evaluation or mid-tree Lipschitz check.
            if !use_mesh_bvh_target(model, dst) {
                if let Some(dst_plug) = dst.plugin {
                    let dst_aabb = transform_box_to_dst_aabb(&cull, &node_box);
                    if let Some((dst_min, _)) = dst_plug.evaluate_interval(&dst_aabb)
                        && !is_bad(dst_min)
                        && dst_min > margin + max_pad
                    {
                        continue;
                    }
                }
                if r_node <= f64_to_real(0.35) * r_ref {
                    let mut p_dst_c = mul_mat_vec3(&cull.rot, &c);
                    add_to3(&mut p_dst_c, &cull.trans);
                    let d_c = sdf_geom_dist(model, data, dst, &p_dst_c);
                    if !is_bad(d_c) && d_c > margin + f64_to_real(1.5) * r_node + max_pad {
                        continue;
                    }
                }
            }

            let max_h = mju_max(h[0], mju_max(h[1], h[2]));
            if depth >= PLUGIN_MAX_DEPTH || 2.0 * max_h <= h_target {
                let mut x_src = c;
                let tol_out = mju_max(f64_to_real(1e-3) * r_ref, f64_to_real(0.1) * max_h);
                if project_to_surface(model, data, src, &mut x_src, r_ref, r_node, 4, tol_out) {
                    let near_tol = f64_to_real(1e-4) * r_ref;
                    let inside_nbhd = (x_src[0] - c[0]).abs() <= f64_to_real(1.5) * h[0] + near_tol
                        && (x_src[1] - c[1]).abs() <= f64_to_real(1.5) * h[1] + near_tol
                        && (x_src[2] - c[2]).abs() <= f64_to_real(1.5) * h[2] + near_tol;
                    if inside_nbhd {
                        let mut n_src = sdf_geom_grad(model, data, src, &x_src);
                        if is_valid_vec3(&n_src) && normalize3(&mut n_src) >= MJ_MINVAL {
                            let h_eff = mju_max(2.0 * max_h, f64_to_real(0.5) * h_target);
                            eval_seed_against_target(
                                model, data, src, dst, &cull, &x_src, &n_src, h_eff, r_ref, margin,
                                n_polish, is_side2, buf,
                            );
                        }
                    }
                }
                continue;
            }

            let half = f64_to_real(0.5);
            let h2 = [half * h[0], half * h[1], half * h[2]];
            for oct in 0..8_u8 {
                if sp >= MAX_TREE_STACK {
                    break;
                }
                let sx = if (oct & 1) != 0 { h2[0] } else { -h2[0] };
                let sy = if (oct & 2) != 0 { h2[1] } else { -h2[1] };
                let sz = if (oct & 4) != 0 { h2[2] } else { -h2[2] };
                stk_box[sp] = [c[0] + sx, c[1] + sy, c[2] + sz, h2[0], h2[1], h2[2]];
                stk_depth[sp] = depth + 1;
                sp += 1;
            }
        }
    }
}

/// Secant-curvature tangent polish on `phi_src = 0` minimizing distance to `dst` (`polishSeed`).
fn polish_seed(
    model: &MjModel,
    data: &MjData,
    src: &SdfGeom<'_>,
    dst: &SdfGeom<'_>,
    is_side2: bool,
    r_ref: Real,
    margin: Real,
    n_polish: usize,
    sc: &mut SdfSeed,
) {
    if n_polish == 0 || src.geom_type == GeomType::Mesh {
        return;
    }

    let h_s = if sc.h_local > MJ_MINVAL {
        sc.h_local
    } else {
        f64_to_real(0.08) * r_ref
    };
    let tr_rad = 4.0 * h_s;
    let tr_rad2 = tr_rad * tr_rad;
    let is_bvh_dst = use_mesh_bvh_target(model, dst);
    let max_dist = if is_bvh_dst {
        mju_max(mju_max(margin + tr_rad, 0.0), f64_to_real(0.25) * r_ref)
    } else {
        MJ_MAXVAL
    };
    let face_lim = if is_bvh_dst {
        f64_to_real(-0.25)
    } else {
        f64_to_real(0.25)
    };

    let cull = init_box_cull(&src.pos, &src.mat, dst, 0.0);

    let x_src0 = sc.x_src;
    let mut x_src = x_src0;
    let n_src0 = sc.n_src;
    let mut n_src = n_src0;
    let mut x_dst = mul_mat_vec3(&cull.rot, &x_src);
    add_to3(&mut x_dst, &cull.trans);

    let mut dist: Real = 0.0;
    let mut g_dst = [0.0 as Real; 3];
    if !query_target_dist_grad(
        model, data, dst, &x_dst, max_dist, r_ref, &mut dist, &mut g_dst,
    ) {
        return;
    }

    let mut have_prev = false;
    let mut prev_dir = [0.0 as Real; 3];
    let mut prev_slope: Real = 0.0;
    let mut prev_step: Real = 0.0;

    for _ in 0..n_polish {
        let g_dst_src = mul_mat_t_vec3(&cull.rot, &g_dst);
        let gn = dot3(&g_dst_src, &n_src);
        let mut t_src = add_scl3(&g_dst_src, &n_src, -gn);
        t_src = scl3(&t_src, -1.0);
        let t_norm = norm3(&t_src);
        if t_norm < f64_to_real(1e-3) {
            break;
        }

        let dir_src = [t_src[0] / t_norm, t_src[1] / t_norm, t_src[2] / t_norm];
        let mut alpha = if have_prev && prev_step > POLISH_IMPROVE_EPS * r_ref {
            let curv = (dot3(&g_dst_src, &prev_dir) - prev_slope) / prev_step;
            if curv > f64_to_real(1e-6) / r_ref {
                t_norm / curv
            } else {
                mju_min(tr_rad, f64_to_real(1.5) * prev_step)
            }
        } else {
            mju_min(f64_to_real(0.4) * h_s, r_ref * t_norm)
        };
        alpha = mju_clip(alpha, f64_to_real(1e-5) * h_s, tr_rad);

        let mut accepted = false;
        for _ in 0..2 {
            let mut xc = add_scl3(&x_src, &dir_src, alpha);
            let mut dx0 = sub3(&xc, &x_src0);
            let d0_2 = dot3(&dx0, &dx0);
            if d0_2 > tr_rad2 {
                xc = add_scl3(&x_src0, &dx0, tr_rad / d0_2.sqrt());
            }

            if project_to_surface(
                model,
                data,
                src,
                &mut xc,
                r_ref,
                f64_to_real(0.5) * h_s,
                2,
                f64_to_real(2e-4) * r_ref,
            ) {
                dx0 = sub3(&xc, &x_src0);
                if dot3(&dx0, &dx0) <= f64_to_real(1.25) * tr_rad2 {
                    let mut xdc = mul_mat_vec3(&cull.rot, &xc);
                    add_to3(&mut xdc, &cull.trans);
                    let mut dc: Real = 0.0;
                    let mut gdc = [0.0 as Real; 3];
                    if query_target_dist_grad(
                        model, data, dst, &xdc, max_dist, r_ref, &mut dc, &mut gdc,
                    ) && dc < dist - POLISH_IMPROVE_EPS * r_ref
                    {
                        let mut nsc = sdf_geom_grad(model, data, src, &xc);
                        if is_valid_vec3(&nsc)
                            && normalize3(&mut nsc) >= MJ_MINVAL
                            && dot3(&nsc, &n_src0) >= f64_to_real(0.25)
                        {
                            let nsc_dst = mul_mat_vec3(&cull.rot, &nsc);
                            if dot3(&nsc_dst, &gdc) < face_lim {
                                let moved = sub3(&xc, &x_src);
                                prev_step = norm3(&moved);
                                if prev_step > MJ_MINVAL {
                                    prev_dir = scl3(&moved, 1.0 / prev_step);
                                    prev_slope = dot3(&g_dst_src, &prev_dir);
                                    have_prev = true;
                                }
                                x_src = xc;
                                n_src = nsc;
                                x_dst = xdc;
                                g_dst = gdc;
                                dist = dc;
                                accepted = true;
                            }
                        }
                    }
                }
            }
            if accepted {
                break;
            }
            alpha *= f64_to_real(0.4);
        }
        if !accepted {
            break;
        }
    }

    set_seed_contact(sc, dst, &x_dst, &g_dst, dist, is_side2);
}

/// Voronoi-region closest point `q` on triangle `(a, b, c)` to `p`, returning the active feature
/// code (`0`: face interior, `1..=3`: edge, `4..=6`: vertex; `closestPointTriangle`).
fn closest_point_triangle(
    q: &mut [Real; 3],
    p: &[Real; 3],
    a: &[Real; 3],
    b: &[Real; 3],
    c: &[Real; 3],
) -> i32 {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(&ab, &ap);
    let d2 = dot3(&ac, &ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        *q = *a;
        return 4;
    }

    let bp = sub3(p, b);
    let d3 = dot3(&ab, &bp);
    let d4 = dot3(&ac, &bp);
    if d3 >= 0.0 && d4 <= d3 {
        *q = *b;
        return 5;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 < 0.0 {
        let v = d1 / (d1 - d3);
        *q = add_scl3(a, &ab, v);
        return 1;
    }

    let cp = sub3(p, c);
    let d5 = dot3(&ab, &cp);
    let d6 = dot3(&ac, &cp);
    if d6 >= 0.0 && d5 <= d6 {
        *q = *c;
        return 6;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 < 0.0 {
        let w = d2 / (d2 - d6);
        *q = add_scl3(a, &ac, w);
        return 3;
    }

    let va = d3 * d6 - d5 * d4;
    let denom_bc = (d4 - d3) + (d5 - d6);
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 && denom_bc > 0.0 {
        let w = (d4 - d3) / denom_bc;
        let bc = sub3(c, b);
        *q = add_scl3(b, &bc, w);
        return 2;
    }

    let sum = va + vb + vc;
    if sum <= 0.0 {
        *q = *a;
        return 4;
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    *q = [
        a[0] + ab[0] * v + ac[0] * w,
        a[1] + ab[1] * v + ac[1] * w,
        a[2] + ab[2] * v + ac[2] * w,
    ];
    0
}

#[inline]
fn point_box_dist2(p: &[Real; 3], box_aabb: &[Real; 6]) -> Real {
    let mut d2: Real = 0.0;
    for i in 0..3 {
        let d = (p[i] - box_aabb[i]).abs() - box_aabb[3 + i];
        if d > 0.0 {
            d2 += d * d;
        }
    }
    d2
}

/// Closest signed point on a mesh via static BVH with angle-weighted pseudonormal (`meshClosestSignedPoint`).
fn mesh_closest_signed_point(
    model: &MjModel,
    meshid: i32,
    p: &[Real; 3],
    max_dist: Real,
    r_ref: Real,
    dist_out: &mut Real,
    n_out: &mut [Real; 3],
) -> bool {
    let Ok(mid) = usize::try_from(meshid) else {
        return false;
    };
    let Some(&bvhadr_i32) = model.mesh_bvhadr.get(mid) else {
        return false;
    };
    let Ok(bvhadr) = usize::try_from(bvhadr_i32) else {
        return false;
    };

    let bvh_aabb = &model.bvh_aabb[6 * bvhadr..];
    let bvh_child = &model.bvh_child[2 * bvhadr..];
    let bvh_nodeid = &model.bvh_nodeid[bvhadr..];

    let mut best_d2 = max_dist * max_dist;
    let eps_q = f64_to_real(1e-5) * r_ref;
    let eps_q2 = eps_q * eps_q;
    let mut eps_d2 = f64_to_real(1e-6) * best_d2 + 2.0 * max_dist * eps_q + eps_q2;
    let mut best_q = [0.0 as Real; 3];
    let mut best_n = [0.0 as Real; 3];
    let mut best_feat = -1_i32;
    let mut best_count = 0_usize;

    let mut stk = [0_usize; MAX_TREE_STACK];
    let mut sp = 0_usize;
    let root_box = slice6(bvh_aabb, 0);
    if point_box_dist2(p, &root_box) <= best_d2 + eps_d2 {
        stk[sp] = 0;
        sp += 1;
    }

    while sp > 0 {
        sp -= 1;
        let u = stk[sp];
        let node_box = slice6(bvh_aabb, 6 * u);
        if point_box_dist2(p, &node_box) > best_d2 + eps_d2 {
            continue;
        }

        let fid_i32 = bvh_nodeid[u];
        if let Ok(fid) = usize::try_from(fid_i32) {
            let mut tri = [[0.0 as Real; 3]; 3];
            let _ = load_mesh_tri(&mut tri, None, model, mid, fid);
            let mut q = [0.0 as Real; 3];
            let feat = closest_point_triangle(&mut q, p, &tri[0], &tri[1], &tri[2]);
            let diff = sub3(p, &q);
            let d2 = dot3(&diff, &diff);
            if d2 > best_d2 + eps_d2 {
                continue;
            }

            let e1 = sub3(&tri[1], &tri[0]);
            let e2 = sub3(&tri[2], &tri[0]);
            let mut fn_vec = cross(&e1, &e2);
            if normalize3(&mut fn_vec) < MJ_MINVAL {
                continue;
            }

            // Angle weight at vertices for pseudonormal accumulation.
            let mut w: Real = 1.0;
            let mut corner: Option<usize> = None;
            for (vi, tv) in tri.iter().enumerate() {
                let dv = sub3(&q, tv);
                if dot3(&dv, &dv) <= eps_q2 {
                    corner = Some(vi);
                    break;
                }
            }
            if let Some(c_idx) = corner {
                let i1 = (c_idx + 1) % 3;
                let i2 = (c_idx + 2) % 3;
                let mut u1 = sub3(&tri[i1], &tri[c_idx]);
                let mut u2 = sub3(&tri[i2], &tri[c_idx]);
                if normalize3(&mut u1) >= MJ_MINVAL && normalize3(&mut u2) >= MJ_MINVAL {
                    w = mju_clip(dot3(&u1, &u2), -1.0, 1.0).acos();
                }
            }

            let dq = sub3(&q, &best_q);
            if best_count > 0 && d2 >= best_d2 - eps_d2 && dot3(&dq, &dq) <= eps_q2 {
                add_to_scl3(&mut best_n, &fn_vec, w);
                best_count += 1;
                if d2 < best_d2 {
                    best_d2 = d2;
                    eps_d2 = f64_to_real(1e-6) * best_d2 + 2.0 * best_d2.sqrt() * eps_q + eps_q2;
                }
            } else if best_count == 0 || d2 < best_d2 {
                best_d2 = d2;
                eps_d2 = f64_to_real(1e-6) * best_d2 + 2.0 * best_d2.sqrt() * eps_q + eps_q2;
                best_q = q;
                best_n = scl3(&fn_vec, w);
                best_feat = feat;
                best_count = 1;
            }
            continue;
        }

        let c0 = bvh_child[2 * u];
        let c1 = bvh_child[2 * u + 1];
        let d0 = usize::try_from(c0).ok().map_or(MJ_MAXVAL, |c0u| {
            point_box_dist2(p, &slice6(bvh_aabb, 6 * c0u))
        });
        let d1 = usize::try_from(c1).ok().map_or(MJ_MAXVAL, |c1u| {
            point_box_dist2(p, &slice6(bvh_aabb, 6 * c1u))
        });
        let (far_c, near_c, far_d, near_d) = if d0 <= d1 {
            (c1, c0, d1, d0)
        } else {
            (c0, c1, d0, d1)
        };
        if let Ok(far_u) = usize::try_from(far_c)
            && far_d <= best_d2 + eps_d2
            && sp < MAX_TREE_STACK
        {
            stk[sp] = far_u;
            sp += 1;
        }
        if let Ok(near_u) = usize::try_from(near_c)
            && near_d <= best_d2 + eps_d2
            && sp < MAX_TREE_STACK
        {
            stk[sp] = near_u;
            sp += 1;
        }
    }

    if best_count == 0 || normalize3(&mut best_n) < MJ_MINVAL {
        return false;
    }

    let diff = sub3(p, &best_q);
    let dot = dot3(&diff, &best_n);

    // Reject open-sheet boundary overhang (single incident face with tangential offset).
    if best_count == 1 && best_feat != 0 {
        let tang = add_scl3(&diff, &best_n, -dot);
        if norm3(&tang) > f64_to_real(1e-5) * r_ref {
            return false;
        }
    }

    let dabs = best_d2.sqrt();
    *dist_out = if dot >= 0.0 { dabs } else { -dabs };
    *n_out = best_n;
    true
}

/// Depth-first deduplication and farthest-point sampling (FPS) on `seeds` (`reduceSeedsFPS`).
fn reduce_seeds_fps(
    seeds: &[SdfSeed],
    r_merge: Real,
    k_max: usize,
    out_idx: &mut [usize],
) -> usize {
    let n_in = seeds.len().min(MAX_SDF_SEEDS);
    let k_lim = k_max.min(out_idx.len());
    if n_in == 0 || k_lim == 0 {
        return 0;
    }

    let mut order = [0_usize; MAX_SDF_SEEDS];
    let mut kept = [0_usize; MAX_SDF_SEEDS];
    let mut nkept = 0_usize;
    let r2 = r_merge * r_merge;

    // Insertion sort indices by dist ascending.
    for i in 0..n_in {
        let mut j = i;
        while j > 0 && seeds[order[j - 1]].dist > seeds[i].dist {
            order[j] = order[j - 1];
            j -= 1;
        }
        order[j] = i;
    }

    for &candidate_idx in &order[..n_in] {
        let mut merged = false;
        for &kept_idx in &kept[..nkept] {
            let dpos = sub3(&seeds[candidate_idx].pos, &seeds[kept_idx].pos);
            if dot3(&dpos, &dpos) <= r2
                && dot3(&seeds[candidate_idx].normal, &seeds[kept_idx].normal) >= f64_to_real(0.90)
            {
                merged = true;
                break;
            }
        }
        if !merged {
            kept[nkept] = candidate_idx;
            nkept += 1;
        }
    }

    if nkept <= k_lim {
        out_idx[..nkept].copy_from_slice(&kept[..nkept]);
        return nkept;
    }

    // Farthest-point sampling starting from deepest kept contact.
    let mut used = [false; MAX_SDF_SEEDS];
    let mut min_d2 = [MJ_MAXVAL; MAX_SDF_SEEDS];

    let mut nsel = 0_usize;
    let mut best_opt: Option<usize> = Some(0);
    while nsel < k_lim
        && let Some(best) = best_opt
    {
        used[best] = true;
        out_idx[nsel] = kept[best];
        nsel += 1;

        let mut next: Option<usize> = None;
        let mut next_d2: Real = -1.0;
        for i in 1..nkept {
            if used[i] {
                continue;
            }
            let dpos = sub3(&seeds[kept[i]].pos, &seeds[kept[best]].pos);
            let d2 = dot3(&dpos, &dpos);
            if d2 < min_d2[i] {
                min_d2[i] = d2;
            }
            if min_d2[i] > next_d2 {
                next_d2 = min_d2[i];
                next = Some(i);
            }
        }
        best_opt = next;
    }
    nsel
}

/// Partition `raw` seeds in-place so active (`dist < margin`) seeds take FPS priority (`selectPolishCandidates`).
fn select_polish_candidates(
    raw: &mut [SdfSeed],
    margin: Real,
    r_merge: Real,
    k_max: usize,
    cand: &mut [SdfSeed],
) -> usize {
    let nraw = raw.len();
    let mut nraw_act = 0_usize;
    for i in 0..nraw {
        if raw[i].dist < margin {
            if i != nraw_act {
                raw.swap(nraw_act, i);
            }
            nraw_act += 1;
        }
    }

    let mut ncand = 0_usize;
    let mut idx_buf = [0_usize; MAX_SDF_CAND];
    if nraw_act > 0 {
        let cap_act = MAX_SDF_CAND.min(k_max + 8).min(cand.len());
        let nsel = reduce_seeds_fps(&raw[..nraw_act], r_merge, cap_act, &mut idx_buf);
        for &sel in &idx_buf[..nsel] {
            cand[ncand] = raw[sel];
            ncand += 1;
        }
    }

    let rem_cand = MAX_SDF_CAND.min(cand.len()).saturating_sub(ncand);
    let near_budget = 12_usize
        .min(rem_cand)
        .min((k_max + 4).saturating_sub(ncand));
    if nraw > nraw_act && near_budget > 0 {
        let nsel = reduce_seeds_fps(&raw[nraw_act..], r_merge, near_budget, &mut idx_buf);
        for &sel in &idx_buf[..nsel] {
            cand[ncand] = raw[nraw_act + sel];
            ncand += 1;
        }
    }
    ncand
}

/// FPS-reduce and emit surviving [`SdfSeed`] entries into `con` (and optional `elem` array; `reduceAndEmit`).
fn reduce_and_emit(
    con: &mut [MjPreContact],
    mut elem: Option<&mut [i32]>,
    seeds: &[SdfSeed],
    margin: Real,
    tol: Real,
    r_merge: Real,
    k_max: usize,
) -> usize {
    let elem_cap = elem.as_ref().map_or(usize::MAX, |e| e.len());
    let cap = k_max.min(MJ_MAXCONPAIR).min(con.len()).min(elem_cap);
    if cap == 0 {
        return 0;
    }

    let mut idx_buf = [0_usize; MJ_MAXCONPAIR];
    let nsel = reduce_seeds_fps(seeds, r_merge, cap, &mut idx_buf);

    let mut seen = [[0.0 as Real; 3]; MJ_MAXCONPAIR];
    let mut cnt = 0_usize;
    for &sel in &idx_buf[..nsel] {
        if cnt >= cap {
            break;
        }
        let sc = &seeds[sel];
        if is_bad(sc.dist) || sc.dist > margin {
            continue;
        }

        let mut norm = sc.normal;
        if !is_valid_vec3(&norm) || normalize3(&mut norm) < MJ_MINVAL {
            continue;
        }

        // Unshifted surface point for deduplication matching `contact_tol` contract.
        let surf = add_scl3(&sc.pos, &norm, f64_to_real(-0.5) * sc.dist);
        if seen[..cnt].iter().any(|prev| dist3(&surf, prev) < tol) {
            continue;
        }

        seen[cnt] = surf;
        con[cnt].dist = sc.dist;
        con[cnt].pos = sc.pos;
        con[cnt].normal = norm;
        zero3(&mut con[cnt].tangent);
        if let Some(ref mut elem_out) = elem {
            elem_out[cnt] = sc.elem;
        }
        cnt += 1;
    }
    cnt
}

/// Exact minimum half-width of `sg`'s local AABB projected onto the tangent plane orthogonal to `n_world`.
fn min_tangent_half_width(sg: &SdfGeom<'_>, n_world: &[Real; 3]) -> Real {
    if sg.geom_type == GeomType::Plane {
        return MJ_MAXVAL;
    }
    let n = mul_mat_t_vec3(&sg.mat, n_world);
    let h = [sg.aabb[3], sg.aabb[4], sg.aabb[5]];
    let mut wmin = if sg.rbound > MJ_MINVAL {
        sg.rbound
    } else {
        MJ_MAXVAL
    };
    for k in 0..3 {
        let i1 = (k + 1) % 3;
        let i2 = (k + 2) % 3;
        let len = (n[i1] * n[i1] + n[i2] * n[i2]).sqrt();
        if len > f64_to_real(1e-4) {
            let w = (n[i2].abs() * h[i1] + n[i1].abs() * h[i2]) / len;
            wmin = mju_min(wmin, w);
        }
    }
    wmin
}

/// Unified narrowphase for SDF-SDF, primitive-SDF, and mesh-SDF pairs (`collideSdfPair`).
fn collide_sdf_pair(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    if model.geom_type[g2] != (GeomType::Sdf as i32) {
        return 0;
    }

    let sg1 = init_sdf_geom(model, data, g1);
    let sg2 = init_sdf_geom(model, data, g2);

    // Quick OBB or plane half-space overlap check in g1 frame.
    let cull = init_box_cull(&sg2.pos, &sg2.mat, &sg1, mju_max(0.0, margin));
    if !box_cull_overlaps(&cull, &sg2.aabb) {
        return 0;
    }

    let mut r_ref = if sg1.rbound > 0.0 && sg2.rbound > 0.0 {
        mju_min(sg1.rbound, sg2.rbound)
    } else {
        mju_max(sg1.rbound, sg2.rbound)
    };
    if r_ref < MJ_MINVAL {
        r_ref = 1.0;
    }

    let n_polish = usize::try_from(model.opt.sdf_iterations)
        .unwrap_or(0)
        .min(MAX_SDF_POLISH);
    let tol = contact_tol(sg1.rbound, sg2.rbound);
    let mut r_merge = mju_max(tol, f64_to_real(0.03) * r_ref);

    with_slot::<SdfScratch, _>(data, SLOT_GJK, |data, sc| {
        if sc.raw.len() < MAX_SDF_SEEDS {
            sc.raw.resize(MAX_SDF_SEEDS, SdfSeed::default());
        }
        let half_cap = MAX_SDF_SEEDS / 2;

        // Reserve half the raw seed pool per side so one side cannot crowd out the other.
        let n1 = {
            let mut buf1 = SdfSeedBuf::new(&mut sc.raw[..half_cap]);
            seed_geom_against_target(
                model, data, &sg1, &sg2, r_ref, margin, n_polish, false, &mut buf1,
            );
            buf1.count
        };
        let n2 = {
            let mut buf2 = SdfSeedBuf::new(&mut sc.raw[n1..n1 + half_cap]);
            seed_geom_against_target(
                model, data, &sg2, &sg1, r_ref, margin, n_polish, true, &mut buf2,
            );
            buf2.count
        };
        let nraw = n1 + n2;
        if nraw == 0 {
            return 0;
        }

        let mut best_i = 0_usize;
        for i in 1..nraw {
            if sc.raw[i].dist < sc.raw[best_i].dist {
                best_i = i;
            }
        }
        let w_tan = mju_min(
            min_tangent_half_width(&sg1, &sc.raw[best_i].normal),
            min_tangent_half_width(&sg2, &sc.raw[best_i].normal),
        );
        if w_tan < MJ_MAXVAL {
            r_merge = mju_max(tol, mju_min(r_merge, f64_to_real(0.8) * w_tan));
        }

        if n_polish == 0 {
            return reduce_and_emit(
                con,
                None,
                &sc.raw[..nraw],
                margin,
                tol,
                r_merge,
                MJ_MAXCONPAIR,
            );
        }

        if sc.cand.len() < MAX_SDF_CAND {
            sc.cand.resize(MAX_SDF_CAND, SdfSeed::default());
        }
        let ncand = select_polish_candidates(
            &mut sc.raw[..nraw],
            margin,
            r_merge,
            MJ_MAXCONPAIR,
            &mut sc.cand[..MAX_SDF_CAND],
        );
        let mut nactive = 0_usize;
        for k in 0..ncand {
            let mut seed = sc.cand[k];
            let is_side2 = seed.side != 0;
            let (src, dst) = if is_side2 { (&sg2, &sg1) } else { (&sg1, &sg2) };
            polish_seed(
                model, data, src, dst, is_side2, r_ref, margin, n_polish, &mut seed,
            );
            if !is_bad(seed.dist) && seed.dist < margin {
                sc.cand[nactive] = seed;
                nactive += 1;
            }
        }
        if nactive == 0 {
            0
        } else {
            reduce_and_emit(
                con,
                None,
                &sc.cand[..nactive],
                margin,
                tol,
                r_merge,
                MJ_MAXCONPAIR,
            )
        }
    })
}

/// Test a heightfield geom `g1` and an SDF geom `g2` for collision (`mjc_HFieldSDF`).
///
/// Heightfield-vs-SDF narrowphase is currently unsupported and returns `0` contacts.
pub fn hfield_sdf(
    _model: &MjModel,
    _data: &mut MjData,
    _con: &mut [MjPreContact],
    _g1: usize,
    _g2: usize,
    _margin: Real,
) -> usize {
    0
}

/// Test a triangle mesh geom `g1` and an SDF geom `g2` for collision (`mjc_MeshSDF`).
pub fn mesh_sdf(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    collide_sdf_pair(model, data, con, g1, g2, margin)
}

/// Test a primitive or SDF geom `g1` against an SDF geom `g2` for collision (`mjc_SDF`).
pub fn sdf(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    collide_sdf_pair(model, data, con, g1, g2, margin)
}

/// Seed a single `dim == 2` triangle or `dim == 3` tetrahedron flex element against `sg` (`evalFlexElem`).
fn eval_flex_elem(
    model: &MjModel,
    data: &MjData,
    sg: &SdfGeom<'_>,
    f: usize,
    dim: usize,
    elem_idx: usize,
    r_ref: Real,
    margin: Real,
    n_polish: usize,
    buf: &mut SdfSeedBuf<'_>,
) -> bool {
    if dim == 3
        && model.flex_elemlayer[idx(model.flex_elemadr[f]) + elem_idx] >= model.flex_activelayers[f]
    {
        return false;
    }

    let vadr = idx(model.flex_vertadr[f]);
    let ebase = idx(model.flex_elemdataadr[f]) + elem_idx * (dim + 1);
    let edata = &model.flex_elem[ebase..=(ebase + dim)];

    let mut v = [[0.0 as Real; 3]; 4];
    let mut cen = [[0.0 as Real; 3]; 4];
    for (i, &ev) in edata.iter().enumerate() {
        let vworld = slice3(&data.flexvert_xpos, 3 * (vadr + idx(ev)));
        let dp = sub3(&vworld, &sg.pos);
        v[i] = mul_mat_t_vec3(&sg.mat, &dp);
    }

    let mut best_d = MJ_MAXVAL;
    let mut best_x = [0.0 as Real; 3];
    let mut vdist = [MJ_MAXVAL; 4];
    let mut best_fi = 0_usize;
    let mut best_vi: Option<usize> = None;

    for i in 0..=dim {
        let dist = sdf_geom_dist(model, data, sg, &v[i]);
        if !is_bad(dist) {
            vdist[i] = dist;
            if dist < best_d {
                best_d = dist;
                best_x = v[i];
                best_vi = Some(i);
            }
        }
    }

    if dim == 3
        && let Some(bvi) = best_vi
    {
        // TET_FACES[3 - worst] is the unique face omitting vertex `worst`.
        let mut worst = usize::from(bvi == 0);
        for (i, &vd) in vdist.iter().enumerate() {
            if i != bvi && vd > vdist[worst] {
                worst = i;
            }
        }
        best_fi = 3 - worst;
    }

    let nfaces = if dim == 3 { 4 } else { 1 };
    for fi in 0..nfaces {
        let face = &TET_FACES[fi];
        for k in 0..3 {
            cen[fi][k] = (v[face[0]][k] + v[face[1]][k] + v[face[2]][k]) / 3.0;
        }
        let dist = sdf_geom_dist(model, data, sg, &cen[fi]);
        if !is_bad(dist) && dist < best_d {
            best_d = dist;
            best_x = cen[fi];
            best_fi = fi;
        }
    }

    let mut pad_tri: Real = 0.0;
    if n_polish > 0 {
        let face = &TET_FACES[best_fi];
        let mut r2: Real = 0.0;
        for &fv in face {
            let dv = sub3(&v[fv], &cen[best_fi]);
            r2 = mju_max(r2, dot3(&dv, &dv));
        }
        pad_tri = mju_min(r2.sqrt(), f64_to_real(0.25) * r_ref);
    }

    let dist_lim = margin + pad_tri;
    if is_bad(best_d) || is_bad(dist_lim) || best_d >= dist_lim {
        return false;
    }

    let mut g_sdf = sdf_geom_grad(model, data, sg, &best_x);
    if !is_valid_vec3(&g_sdf) || normalize3(&mut g_sdf) < MJ_MINVAL {
        return false;
    }

    let mut sc = SdfSeed {
        pos: [0.0; 3],
        normal: [0.0; 3],
        dist: 0.0,
        x_src: best_x,
        n_src: [0.0; 3],
        h_local: pad_tri,
        side: best_fi,
        elem: to_i32(elem_idx),
    };
    set_seed_contact(&mut sc, sg, &best_x, &g_sdf, best_d, true);
    buf.push(&sc);
    true
}

/// Projected-gradient polish of a flex seed on its element face triangle against `sg` (`polishFlexSeed`).
fn polish_flex_seed(
    model: &MjModel,
    data: &MjData,
    sg: &SdfGeom<'_>,
    f: usize,
    dim: usize,
    n_polish: usize,
    r_ref: Real,
    sc: &mut SdfSeed,
) {
    let vadr = idx(model.flex_vertadr[f]);
    let ebase = idx(model.flex_elemdataadr[f]) + idx(sc.elem) * (dim + 1);
    let edata = &model.flex_elem[ebase..=(ebase + dim)];
    let face = &TET_FACES[sc.side];

    let mut tri = [[0.0 as Real; 3]; 3];
    for (i, &fv) in face.iter().enumerate() {
        let vworld = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[fv])));
        let dp = sub3(&vworld, &sg.pos);
        tri[i] = mul_mat_t_vec3(&sg.mat, &dp);
    }
    let e01 = sub3(&tri[1], &tri[0]);
    let e02 = sub3(&tri[2], &tri[0]);
    let h_tri = mju_max(norm3(&e01), norm3(&e02));
    if h_tri < MJ_MINVAL {
        return;
    }

    let mut x = sc.x_src;
    let mut dist = sc.dist;
    for _ in 0..n_polish {
        let g = sdf_geom_grad(model, data, sg, &x);
        let g_norm = if is_valid_vec3(&g) { norm3(&g) } else { 0.0 };
        if g_norm < MJ_MINVAL {
            break;
        }

        let mut alpha = mju_min(
            f64_to_real(0.5) * h_tri,
            mju_max(dist.abs(), f64_to_real(0.1) * h_tri),
        );
        let mut accepted = false;
        for _ in 0..3 {
            let trial = add_scl3(&x, &g, -alpha / g_norm);
            let mut proj = [0.0 as Real; 3];
            let _ = closest_point_triangle(&mut proj, &trial, &tri[0], &tri[1], &tri[2]);
            let dc = sdf_geom_dist(model, data, sg, &proj);
            if !is_bad(dc) && dc < dist - POLISH_IMPROVE_EPS * r_ref {
                x = proj;
                dist = dc;
                accepted = true;
                break;
            }
            alpha *= f64_to_real(0.35);
        }
        if !accepted {
            break;
        }
    }

    let mut g = sdf_geom_grad(model, data, sg, &x);
    if is_valid_vec3(&g) && normalize3(&mut g) >= MJ_MINVAL {
        set_seed_contact(sc, sg, &x, &g, dist, true);
    }
}

/// Collide an entire `dim == 2` or `dim == 3` flex `f` against SDF geom `g`, writing emitted
/// pre-contacts to `con` and corresponding flex element indices to `elem` (`mjc_FlexSDF`).
pub fn flex_sdf(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    elem: &mut [i32],
    g: usize,
    f: usize,
    margin: Real,
) -> usize {
    let dim_i32 = model.flex_dim[f];
    if dim_i32 != 2 && dim_i32 != 3 {
        return 0;
    }
    let dim = idx(dim_i32);

    let sg = init_sdf_geom(model, data, g);
    let bvhadr_i32 = model.flex_bvhadr[f];
    let vadr = idx(model.flex_vertadr[f]);
    let vertnum = idx(model.flex_vertnum[f]);

    // Estimate flex bounding radius so fine cloths on large SDFs keep an appropriate merge radius.
    let mut flex_r: Real = 0.0;
    if let Ok(bvhadr) = usize::try_from(bvhadr_i32) {
        let nbvhstatic = mjsize_usize(model.nbvhstatic);
        let dyn_idx = bvhadr.saturating_sub(nbvhstatic);
        let root_half = slice3(&data.bvh_aabb_dyn, 6 * dyn_idx + 3);
        flex_r = norm3(&root_half);
    } else if vertnum > 0 {
        let mut vmin = slice3(&data.flexvert_xpos, 3 * vadr);
        let mut vmax = vmin;
        for i in 1..vertnum {
            let vp = slice3(&data.flexvert_xpos, 3 * (vadr + i));
            for k in 0..3 {
                vmin[k] = mju_min(vmin[k], vp[k]);
                vmax[k] = mju_max(vmax[k], vp[k]);
            }
        }
        flex_r = f64_to_real(0.5) * dist3(&vmin, &vmax);
    }

    let mut r_ref = if sg.rbound > MJ_MINVAL && flex_r > MJ_MINVAL {
        mju_min(sg.rbound, flex_r)
    } else {
        mju_max(sg.rbound, flex_r)
    };
    if r_ref < MJ_MINVAL {
        r_ref = 1.0;
    }

    let n_polish = usize::try_from(model.opt.sdf_iterations)
        .unwrap_or(0)
        .min(MAX_SDF_POLISH);
    let tol = contact_tol(sg.rbound, flex_r);
    let mut r_merge = mju_max(tol, f64_to_real(0.03) * r_ref);

    with_slot::<SdfScratch, _>(data, SLOT_GJK, |data, sc| {
        if sc.raw.len() < MAX_SDF_SEEDS {
            sc.raw.resize(MAX_SDF_SEEDS, SdfSeed::default());
        }
        let nraw = {
            let mut buf = SdfSeedBuf::new(&mut sc.raw[..MAX_SDF_SEEDS]);
            if let Ok(bvhadr) = usize::try_from(bvhadr_i32) {
                let world_pos = [0.0 as Real; 3];
                let world_mat: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                let cull = init_box_cull(&world_pos, &world_mat, &sg, mju_max(0.0, margin));

                let nbvhstatic = mjsize_usize(model.nbvhstatic);
                let dyn_base = 6 * bvhadr.saturating_sub(nbvhstatic);
                let mark_bvh = model.vis.global.bvactive != 0;

                let mut stk = [0_usize; MAX_TREE_STACK];
                let mut sp = 1_usize;
                stk[0] = 0;

                while sp > 0 {
                    sp -= 1;
                    let u = stk[sp];
                    let node_box = slice6(&data.bvh_aabb_dyn, dyn_base + 6 * u);
                    if !box_cull_overlaps(&cull, &node_box) {
                        continue;
                    }

                    let elemid_i32 = model.bvh_nodeid[bvhadr + u];
                    if let Ok(elem_u) = usize::try_from(elemid_i32) {
                        let active = eval_flex_elem(
                            model, data, &sg, f, dim, elem_u, r_ref, margin, n_polish, &mut buf,
                        );
                        if mark_bvh && active {
                            data.bvh_active[bvhadr + u] = true;
                        }
                        continue;
                    }

                    if mark_bvh {
                        data.bvh_active[bvhadr + u] = true;
                    }
                    let c0 = model.bvh_child[2 * (bvhadr + u)];
                    let c1 = model.bvh_child[2 * (bvhadr + u) + 1];
                    if let Ok(c0u) = usize::try_from(c0)
                        && sp < MAX_TREE_STACK
                    {
                        stk[sp] = c0u;
                        sp += 1;
                    }
                    if let Ok(c1u) = usize::try_from(c1)
                        && sp < MAX_TREE_STACK
                    {
                        stk[sp] = c1u;
                        sp += 1;
                    }
                }
            } else {
                let elemnum = idx(model.flex_elemnum[f]);
                for e in 0..elemnum {
                    let _ = eval_flex_elem(
                        model, data, &sg, f, dim, e, r_ref, margin, n_polish, &mut buf,
                    );
                }
            }
            buf.count
        };

        if nraw == 0 {
            return 0;
        }

        let mut best_i = 0_usize;
        for i in 1..nraw {
            if sc.raw[i].dist < sc.raw[best_i].dist {
                best_i = i;
            }
        }
        let w_tan = min_tangent_half_width(&sg, &sc.raw[best_i].normal);
        if w_tan < MJ_MAXVAL {
            r_merge = mju_max(tol, mju_min(r_merge, f64_to_real(0.8) * w_tan));
        }

        if n_polish == 0 {
            return reduce_and_emit(
                con,
                Some(elem),
                &sc.raw[..nraw],
                margin,
                tol,
                r_merge,
                MJ_MAXCONPAIR,
            );
        }

        if sc.cand.len() < MAX_SDF_CAND {
            sc.cand.resize(MAX_SDF_CAND, SdfSeed::default());
        }
        let ncand = select_polish_candidates(
            &mut sc.raw[..nraw],
            margin,
            r_merge,
            MJ_MAXCONPAIR,
            &mut sc.cand[..MAX_SDF_CAND],
        );
        let mut nactive = 0_usize;
        for k in 0..ncand {
            let mut seed = sc.cand[k];
            polish_flex_seed(model, data, &sg, f, dim, n_polish, r_ref, &mut seed);
            if !is_bad(seed.dist) && seed.dist < margin {
                sc.cand[nactive] = seed;
                nactive += 1;
            }
        }
        if nactive == 0 {
            0
        } else {
            reduce_and_emit(
                con,
                Some(elem),
                &sc.cand[..nactive],
                margin,
                tol,
                r_merge,
                MJ_MAXCONPAIR,
            )
        }
    })
}

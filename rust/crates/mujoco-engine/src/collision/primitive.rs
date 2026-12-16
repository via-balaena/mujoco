// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Analytic primitive narrowphase collision functions for planes, spheres, capsules, cylinders,
//! and plane-box pairs (`src/engine/engine_collision_primitive.c` port).

#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use mujoco_types::{MJ_MINVAL, MjData, MjModel, MjPreContact, Real};

use crate::core_util::seg_weights;
use crate::math::{
    add_scl3, add_to_scl3, add_to3, add3, dot3, mju_clip, mul_mat_vec3, normalize3, scl3,
    sub_from3, sub3, zero3,
};
use crate::spatial::cross;

#[inline]
const fn slice3(buf: &[Real], base: usize) -> [Real; 3] {
    [buf[base], buf[base + 1], buf[base + 2]]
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

// ------------------------------ Plane collisions ------------------------------

/// Collide a raw infinite plane `(pos1, mat1)` against a sphere `(pos2, size2[0])` (`mjraw_PlaneSphere`).
///
/// Writes at most `1` pre-contact into `con` and returns the contact count (`0` or `1`).
pub fn raw_plane_sphere(
    con: &mut [MjPreContact],
    margin: Real,
    pos1: &[Real; 3],
    mat1: &[Real; 9],
    size1: &[Real; 3],
    pos2: &[Real; 3],
    mat2: &[Real; 9],
    size2: &[Real; 3],
) -> usize {
    let _ = (size1, mat2);
    if con.is_empty() {
        return 0;
    }

    // Plane normal is the local +Z column of `mat1`.
    con[0].normal = [mat1[2], mat1[5], mat1[8]];

    // Signed normal distance from plane origin to sphere center.
    let mut tmp = [pos2[0] - pos1[0], pos2[1] - pos1[1], pos2[2] - pos1[2]];
    let cdist = dot3(&tmp, &con[0].normal);
    if cdist > margin + size2[0] {
        return 0;
    }

    // Depth and midpoint position.
    con[0].dist = cdist - size2[0];
    tmp = scl3(&con[0].normal, -con[0].dist / 2.0 - size2[0]);
    con[0].pos = add3(pos2, &tmp);
    zero3(&mut con[0].tangent);
    1
}

/// Collide plane geom `g1` against sphere geom `g2` (`mjc_PlaneSphere`).
pub fn plane_sphere(
    model: &MjModel,
    data: &MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);
    let size1 = slice3(&model.geom_size, 3 * g1);
    let size2 = slice3(&model.geom_size, 3 * g2);
    raw_plane_sphere(con, margin, &pos1, &mat1, &size1, &pos2, &mat2, &size2)
}

/// Collide plane geom `g1` against capsule geom `g2`, testing both capsule endpoints and aligning
/// contact tangents with the capsule axis (`mjc_PlaneCapsule`).
pub fn plane_capsule(
    model: &MjModel,
    data: &MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);
    let size1 = slice3(&model.geom_size, 3 * g1);
    let size2 = slice3(&model.geom_size, 3 * g2);

    // Capsule axis and half-segment offset.
    let axis = [mat2[2], mat2[5], mat2[8]];
    let segment = [size2[1] * axis[0], size2[1] * axis[1], size2[1] * axis[2]];

    // Endpoint 1.
    let endpoint1 = add3(&pos2, &segment);
    let n1 = raw_plane_sphere(con, margin, &pos1, &mat1, &size1, &endpoint1, &mat2, &size2);

    // Endpoint 2.
    let endpoint2 = sub3(&pos2, &segment);
    let n2 = raw_plane_sphere(
        &mut con[n1..],
        margin,
        &pos1,
        &mat1,
        &size1,
        &endpoint2,
        &mat2,
        &size2,
    );

    // Align contact frames with capsule axis.
    if n1 > 0 {
        con[0].tangent = axis;
    }
    if n2 > 0 {
        con[n1].tangent = axis;
    }

    n1 + n2
}

/// Collide plane geom `g1` against cylinder geom `g2`, emitting up to `4` contacts on the rim
/// and nearer cap triangle (`mjc_PlaneCylinder`).
pub fn plane_cylinder(
    model: &MjModel,
    data: &MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    #[cfg(feature = "single-precision")]
    const EPS_SQR: Real = 1e-12;
    #[cfg(not(feature = "single-precision"))]
    const EPS_SQR: Real = MJ_MINVAL * MJ_MINVAL;

    if con.is_empty() {
        return 0;
    }

    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);
    let size2 = slice3(&model.geom_size, 3 * g2);

    let normal = [mat1[2], mat1[5], mat1[8]];
    let mut axis = [mat2[2], mat2[5], mat2[8]];

    // Orient cylinder axis toward the plane.
    let mut prjaxis = dot3(&normal, &axis);
    if prjaxis > 0.0 {
        axis = scl3(&axis, -1.0);
        prjaxis = -prjaxis;
    }

    // Normal distance from plane to cylinder center.
    let mut vec = [pos2[0] - pos1[0], pos2[1] - pos1[1], pos2[2] - pos1[2]];
    let dist0 = dot3(&vec, &normal);

    // Remove component of `-normal` along `axis` via double cross product.
    let tmp = cross(&axis, &normal);
    vec = cross(&axis, &tmp);
    let len_sqr = dot3(&vec, &vec);

    if len_sqr >= EPS_SQR {
        let scl = size2[0] / len_sqr.sqrt();
        vec[0] *= scl;
        vec[1] *= scl;
        vec[2] *= scl;
    } else {
        // Disk parallel to plane: fall back to cylinder local +X axis scaled by radius.
        vec[0] = mat2[0] * size2[0];
        vec[1] = mat2[3] * size2[0];
        vec[2] = mat2[6] * size2[0];
    }

    let prjvec = dot3(&vec, &normal);

    // Scale axis by cylinder half-length.
    axis = scl3(&axis, size2[1]);
    prjaxis *= size2[1];

    // Check nearest rim point first.
    let mut cnt = 0_usize;
    if dist0 + prjaxis + prjvec <= margin {
        let d = dist0 + prjaxis + prjvec;
        con[cnt].dist = d;
        let mut p = add3(&pos2, &vec);
        add_to3(&mut p, &axis);
        add_to_scl3(&mut p, &normal, -d / 2.0);
        con[cnt].pos = p;
        con[cnt].normal = normal;
        zero3(&mut con[cnt].tangent);
        cnt += 1;
    } else {
        return 0;
    }

    // Opposite-cap rim point along the generator line.
    if dist0 - prjaxis + prjvec <= margin && cnt < con.len() {
        let d = dist0 - prjaxis + prjvec;
        con[cnt].dist = d;
        let mut p = add3(&pos2, &vec);
        sub_from3(&mut p, &axis);
        add_to_scl3(&mut p, &normal, -d / 2.0);
        con[cnt].pos = p;
        con[cnt].normal = normal;
        zero3(&mut con[cnt].tangent);
        cnt += 1;
    }

    // Inscribed-triangle support points on the cap closer to the plane.
    let prjvec1 = -prjvec / 2.0;
    if dist0 + prjaxis + prjvec1 <= margin {
        let three: Real = 3.0;
        let mut vec1 = cross(&vec, &axis);
        let _ = normalize3(&mut vec1);
        vec1 = scl3(&vec1, size2[0] * three.sqrt() / 2.0);

        let d = dist0 + prjaxis + prjvec1;
        if cnt < con.len() {
            con[cnt].dist = d;
            let mut p = add3(&pos2, &vec1);
            add_to3(&mut p, &axis);
            add_to_scl3(&mut p, &vec, -0.5);
            add_to_scl3(&mut p, &normal, -d / 2.0);
            con[cnt].pos = p;
            con[cnt].normal = normal;
            zero3(&mut con[cnt].tangent);
            cnt += 1;
        }

        if cnt < con.len() {
            con[cnt].dist = d;
            let mut p = sub3(&pos2, &vec1);
            add_to3(&mut p, &axis);
            add_to_scl3(&mut p, &vec, -0.5);
            add_to_scl3(&mut p, &normal, -d / 2.0);
            con[cnt].pos = p;
            con[cnt].normal = normal;
            zero3(&mut con[cnt].tangent);
            cnt += 1;
        }
    }

    cnt
}

/// Collide plane geom `g1` against box geom `g2`, emitting at most `4` bottom corners (`mjc_PlaneBox`).
pub fn plane_box(
    model: &MjModel,
    data: &MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    if con.is_empty() {
        return 0;
    }

    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);
    let size2 = slice3(&model.geom_size, 3 * g2);

    let norm = [mat1[2], mat1[5], mat1[8]];
    let dif = [pos2[0] - pos1[0], pos2[1] - pos1[1], pos2[2] - pos1[2]];
    let dist = dot3(&dif, &norm);

    let max_out = con.len().min(4);
    let mut cnt = 0_usize;
    for i in 0..8_usize {
        let local = [
            if (i & 1) != 0 { size2[0] } else { -size2[0] },
            if (i & 2) != 0 { size2[1] } else { -size2[1] },
            if (i & 4) != 0 { size2[2] } else { -size2[2] },
        ];

        let mut corner = mul_mat_vec3(&mat2, &local);
        let ldist = dot3(&norm, &corner);
        if dist + ldist > margin || ldist > 0.0 {
            continue;
        }

        let d = dist + ldist;
        con[cnt].dist = d;
        con[cnt].normal = norm;
        add_to3(&mut corner, &pos2);
        let offset = scl3(&norm, -d / 2.0);
        con[cnt].pos = add3(&corner, &offset);
        zero3(&mut con[cnt].tangent);

        cnt += 1;
        if cnt >= max_out {
            return cnt;
        }
    }

    cnt
}

// ------------------------------ Sphere and capsule collisions ------------------------------

/// Collide two raw spheres `(pos1, mat1, size1[0])` and `(pos2, mat2, size2[0])` (`mjraw_SphereSphere`).
///
/// Writes at most `1` pre-contact into `con` and returns the contact count (`0` or `1`).
pub fn raw_sphere_sphere(
    con: &mut [MjPreContact],
    margin: Real,
    pos1: &[Real; 3],
    mat1: &[Real; 9],
    size1: &[Real; 3],
    pos2: &[Real; 3],
    mat2: &[Real; 9],
    size2: &[Real; 3],
) -> usize {
    if con.is_empty() {
        return 0;
    }

    let dif = [pos1[0] - pos2[0], pos1[1] - pos2[1], pos1[2] - pos2[2]];
    let cdist_sqr = dot3(&dif, &dif);
    let min_dist = margin + size1[0] + size2[0];
    if cdist_sqr > min_dist * min_dist {
        return 0;
    }

    con[0].dist = cdist_sqr.sqrt() - size1[0] - size2[0];
    con[0].normal = sub3(pos2, pos1);
    let len = normalize3(&mut con[0].normal);

    // Coincident centers: use cross product of local +Z axes (falling back to `[1, 0, 0]`).
    if len < MJ_MINVAL {
        let axis1 = [mat1[2], mat1[5], mat1[8]];
        let axis2 = [mat2[2], mat2[5], mat2[8]];
        con[0].normal = cross(&axis1, &axis2);
        let _ = normalize3(&mut con[0].normal);
    }

    con[0].pos = scl3(&con[0].normal, size1[0] + con[0].dist / 2.0);
    add_to3(&mut con[0].pos, pos1);
    zero3(&mut con[0].tangent);
    1
}

/// Collide sphere geom `g1` against sphere geom `g2` (`mjc_SphereSphere`).
pub fn sphere_sphere(
    model: &MjModel,
    data: &MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let size1 = slice3(&model.geom_size, 3 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);
    let size2 = slice3(&model.geom_size, 3 * g2);
    raw_sphere_sphere(con, margin, &pos1, &mat1, &size1, &pos2, &mat2, &size2)
}

/// Collide a raw sphere `(pos1, mat1, size1[0])` against a capsule `(pos2, mat2, size2)` (`mjraw_SphereCapsule`).
pub fn raw_sphere_capsule(
    con: &mut [MjPreContact],
    margin: Real,
    pos1: &[Real; 3],
    mat1: &[Real; 9],
    size1: &[Real; 3],
    pos2: &[Real; 3],
    mat2: &[Real; 9],
    size2: &[Real; 3],
) -> usize {
    let len = size2[1];
    let axis = [mat2[2], mat2[5], mat2[8]];

    let mut vec = [pos1[0] - pos2[0], pos1[1] - pos2[1], pos1[2] - pos2[2]];
    let x = mju_clip(dot3(&axis, &vec), -len, len);

    vec = scl3(&axis, x);
    add_to3(&mut vec, pos2);
    raw_sphere_sphere(con, margin, pos1, mat1, size1, &vec, mat2, size2)
}

/// Collide sphere geom `g1` against capsule geom `g2` (`mjc_SphereCapsule`).
pub fn sphere_capsule(
    model: &MjModel,
    data: &MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);
    let size1 = slice3(&model.geom_size, 3 * g1);
    let size2 = slice3(&model.geom_size, 3 * g2);
    raw_sphere_capsule(con, margin, &pos1, &mat1, &size1, &pos2, &mat2, &size2)
}

/// Collide sphere geom `g1` against cylinder geom `g2`, handling side, flat cap, and rim-circle
/// regions (`mjc_SphereCylinder`).
pub fn sphere_cylinder(
    model: &MjModel,
    data: &MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);
    let size1 = slice3(&model.geom_size, 3 * g1);
    let size2 = slice3(&model.geom_size, 3 * g2);

    let radius = size2[0];
    let height = size2[1];
    let axis = [mat2[2], mat2[5], mat2[8]];

    let mut vec = [pos1[0] - pos2[0], pos1[1] - pos2[1], pos1[2] - pos2[2]];
    let x = dot3(&axis, &vec);
    let mut a_proj = scl3(&axis, x);
    let mut p_proj = sub3(&vec, &a_proj);
    let p_proj_sqr = dot3(&p_proj, &p_proj);

    let mut collide_side = x.abs() < height;
    let mut collide_cap = p_proj_sqr < radius * radius;
    if collide_side && collide_cap {
        let dist_cap = height - x.abs();
        let dist_radius = radius - p_proj_sqr.sqrt();
        if dist_cap < dist_radius {
            collide_side = false;
        } else {
            collide_cap = false;
        }
    }

    // Side collision: reduce to sphere-sphere against projected axis point.
    if collide_side {
        add_to3(&mut a_proj, &pos2);
        return raw_sphere_sphere(con, margin, &pos1, &mat1, &size1, &a_proj, &mat2, &size2);
    }

    // Cap collision: reduce to plane-sphere and flip normal to point from sphere (`g1`) to cylinder (`g2`).
    if collide_cap {
        let flipmat = [
            -mat2[0], mat2[1], -mat2[2], -mat2[3], mat2[4], -mat2[5], -mat2[6], mat2[7], -mat2[8],
        ];
        let (pos_cap, mat_cap) = if x > 0.0 {
            (add_scl3(&pos2, &axis, height), &mat2)
        } else {
            (add_scl3(&pos2, &axis, -height), &flipmat)
        };
        let ncon = raw_plane_sphere(con, margin, &pos_cap, mat_cap, &size2, &pos1, &mat1, &size1);
        if ncon > 0 {
            con[0].normal = scl3(&con[0].normal, -1.0);
        }
        return ncon;
    }

    // Rim-corner collision: sphere against zero-radius point sphere on the circular cap rim.
    p_proj = if p_proj_sqr > 0.0 {
        scl3(&p_proj, size2[0] / p_proj_sqr.sqrt())
    } else {
        [0.0; 3]
    };
    vec = scl3(&axis, if x > 0.0 { height } else { -height });
    add_to3(&mut vec, &p_proj);
    add_to3(&mut vec, &pos2);

    let size_zero: [Real; 3] = [0.0; 3];
    raw_sphere_sphere(con, margin, &pos1, &mat1, &size1, &vec, &mat2, &size_zero)
}

/// Collide two raw capsules `(pos1, mat1, size1)` and `(pos2, mat2, size2)`, emitting `1` contact
/// for skew segments or up to `2` contacts for near-parallel segments (`mjraw_CapsuleCapsule`).
pub fn raw_capsule_capsule(
    con: &mut [MjPreContact],
    margin: Real,
    pos1: &[Real; 3],
    mat1: &[Real; 9],
    size1: &[Real; 3],
    pos2: &[Real; 3],
    mat2: &[Real; 9],
    size2: &[Real; 3],
) -> usize {
    let axis1 = [mat1[2] * size1[1], mat1[5] * size1[1], mat1[8] * size1[1]];
    let axis2 = [mat2[2] * size2[1], mat2[5] * size2[1], mat2[8] * size2[1]];
    let p1 = sub3(pos1, &axis1);
    let p2 = add3(pos1, &axis1);
    let q1 = sub3(pos2, &axis2);
    let q2 = add3(pos2, &axis2);

    let mut w: [Real; 4] = [0.0; 4];
    let n = seg_weights(&mut w, &p1, &p2, &q1, &q2);

    let mut ncon = 0_usize;
    for i in 0..n {
        let mut vec1: [Real; 3] = [0.0; 3];
        let mut vec2: [Real; 3] = [0.0; 3];
        for k in 0..3 {
            vec1[k] = p1[k] + w[2 * i] * (p2[k] - p1[k]);
            vec2[k] = q1[k] + w[2 * i + 1] * (q2[k] - q1[k]);
        }
        ncon += raw_sphere_sphere(
            &mut con[ncon..],
            margin,
            &vec1,
            mat1,
            size1,
            &vec2,
            mat2,
            size2,
        );
    }
    ncon
}

/// Collide capsule geom `g1` against capsule geom `g2` (`mjc_CapsuleCapsule`).
pub fn capsule_capsule(
    model: &MjModel,
    data: &MjData,
    con: &mut [MjPreContact],
    g1: usize,
    g2: usize,
    margin: Real,
) -> usize {
    let pos1 = slice3(&data.geom_xpos, 3 * g1);
    let pos2 = slice3(&data.geom_xpos, 3 * g2);
    let mat1 = slice9(&data.geom_xmat, 9 * g1);
    let mat2 = slice9(&data.geom_xmat, 9 * g2);
    let size1 = slice3(&model.geom_size, 3 * g1);
    let size2 = slice3(&model.geom_size, 3 * g2);
    raw_capsule_capsule(con, margin, &pos1, &mat1, &size1, &pos2, &mat2, &size2)
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use mujoco_types::f64_to_real;

    use super::*;

    const EYE: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    #[test]
    fn primitive_raw_colliders_compute_exact_depth_and_normals() {
        let mut con = [MjPreContact::default(); 4];
        let p_origin: [Real; 3] = [0.0, 0.0, 0.0];
        let s_plane: [Real; 3] = [0.0, 0.0, 1.0];
        let p_sphere: [Real; 3] = [0.0, 0.0, f64_to_real(0.4)];
        let s_sphere: [Real; 3] = [f64_to_real(0.5), 0.0, 0.0];

        let n = raw_plane_sphere(
            &mut con, 0.0, &p_origin, &EYE, &s_plane, &p_sphere, &EYE, &s_sphere,
        );
        assert_eq!(n, 1);
        assert!((con[0].dist - f64_to_real(-0.1)).abs() < f64_to_real(1e-6));
        assert_eq!(con[0].normal, [0.0, 0.0, 1.0]);

        // Parallel capsules side-by-side produce 2 contacts.
        let s_cap = [f64_to_real(0.2), f64_to_real(0.5), 0.0];
        let p_cap2 = [f64_to_real(0.3), 0.0, 0.0];
        let n_cap = raw_capsule_capsule(
            &mut con, 0.0, &p_origin, &EYE, &s_cap, &p_cap2, &EYE, &s_cap,
        );
        assert_eq!(n_cap, 2);
        for c in &con[..2] {
            assert!((c.dist - f64_to_real(-0.1)).abs() < f64_to_real(1e-6));
            assert!((c.normal[0] - 1.0).abs() < f64_to_real(1e-6));
        }
    }
}

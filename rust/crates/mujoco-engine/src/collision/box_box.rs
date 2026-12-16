// Copyright 2016 Svetoslav Kolev
// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Analytic sphere-box, capsule-box, and separating-axis / Sutherland-Hodgman box-box narrowphase
//! collision functions (`src/engine/engine_collision_box.c` port).

#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::mut_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::trivially_copy_pass_by_ref
)]

use mujoco_types::{MJ_MAXVAL, MJ_MINVAL, MjData, MjModel, MjPreContact, Real, i32_to_real};

use crate::math::{
    add_scl3, add_to_scl3, add_to3, add3, dot3, mju_clip, mul_mat_t_mat3, mul_mat_t_vec3,
    mul_mat_vec3, normalize3, scl3, sub_from3, sub3, transpose, zero3,
};
use crate::spatial::cross;

/// Vertex capacity of polygons clipped by [`clip_half_plane`] (`mjBOXBOX_MAXVERT`).
///
/// A `4`-gon clipped by `4` half-planes yields at most `8` vertices, and a triangle clipped by
/// `6` half-planes yields at most `9`.
pub const MJ_BOXBOX_MAXVERT: usize = 12;

/// Conservative rounding slack for unnormalized fast-reject tests (`mjBOX_FASTEPS`).
#[cfg(feature = "single-precision")]
const MJ_BOX_FASTEPS: Real = 1e-4;
#[cfg(not(feature = "single-precision"))]
const MJ_BOX_FASTEPS: Real = 1e-10;

/// Separation test rounding slack multiplied by summed box half-sizes (`mjBOXBOX_SEPEPS`).
#[cfg(feature = "single-precision")]
const MJ_BOXBOX_SEPEPS: Real = 1e-6;
#[cfg(not(feature = "single-precision"))]
const MJ_BOXBOX_SEPEPS: Real = 1e-13;

/// Squared sine threshold below which an edge-cross axis is parallel noise (`mjBOXBOX_PAREPS`).
#[cfg(feature = "single-precision")]
const MJ_BOXBOX_PAREPS: Real = 1e-7;
#[cfg(not(feature = "single-precision"))]
const MJ_BOXBOX_PAREPS: Real = 1e-16;

/// Axis component threshold below which a supporting edge corner is sign-ambiguous (`mjBOXBOX_SGNEPS`).
#[cfg(feature = "single-precision")]
const MJ_BOXBOX_SGNEPS: Real = 1e-5;
#[cfg(not(feature = "single-precision"))]
const MJ_BOXBOX_SGNEPS: Real = 1e-9;

/// Squared relative radius for clipped polygon vertex deduplication (`mjBOXBOX_DUPEPS`).
#[cfg(feature = "single-precision")]
const MJ_BOXBOX_DUPEPS: Real = 1e-10;
#[cfg(not(feature = "single-precision"))]
const MJ_BOXBOX_DUPEPS: Real = 1e-14;

/// Relative penalty applied to edge-axis separation on near-ties with the best face axis (`mjBOXBOX_EDGEBIAS`).
const MJ_BOXBOX_EDGEBIAS: Real = 1e-6;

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

// ------------------------------ Sphere : Box ------------------------------

/// Collide a raw sphere `(pos1, size1[0])` against a box `(pos2, mat2, size2)` (`mjraw_SphereBox`).
///
/// Writes at most `1` pre-contact into `con` and returns the contact count (`0` or `1`).
pub fn raw_sphere_box(
    con: &mut [MjPreContact],
    margin: Real,
    pos1: &[Real; 3],
    mat1: &[Real; 9],
    size1: &[Real; 3],
    pos2: &[Real; 3],
    mat2: &[Real; 9],
    size2: &[Real; 3],
) -> usize {
    let _ = mat1;
    if con.is_empty() {
        return 0;
    }

    let mut tmp = sub3(pos1, pos2);
    let center = mul_mat_t_vec3(mat2, &tmp);

    // Clamp sphere center to box extents.
    let clamped = [
        if size2[0] > 0.0 {
            mju_clip(center[0], -size2[0], size2[0])
        } else {
            center[0]
        },
        if size2[1] > 0.0 {
            mju_clip(center[1], -size2[1], size2[1])
        } else {
            center[1]
        },
        if size2[2] > 0.0 {
            mju_clip(center[2], -size2[2], size2[2])
        } else {
            center[2]
        },
    ];

    // Fast reject before square root and division when clearly outside margin.
    tmp = sub3(&clamped, &center);
    let dist2 = dot3(&tmp, &tmp);
    let bound = margin + size1[0];
    if bound >= 0.0 {
        let bound_hi = bound + MJ_BOX_FASTEPS * (size1[0] + margin.abs());
        if dist2 > bound_hi * bound_hi {
            return 0;
        }
    }
    let mut dist = dist2.sqrt();
    if dist - size1[0] > margin {
        return 0;
    }

    let mut pos: [Real; 3];
    if dist <= MJ_MINVAL {
        // Sphere center lies inside box: pick nearest box face.
        let mut closest = (size2[0] + size2[1] + size2[2]) * 2.0;
        let mut k = 0_usize;
        for i in 0..6_usize {
            let sign: Real = if i % 2 != 0 { 1.0 } else { -1.0 };
            let face_dist = (sign * size2[i / 2] - center[i / 2]).abs();
            if closest > face_dist {
                closest = face_dist;
                k = i;
            }
        }

        let mut nearest: [Real; 3] = [0.0; 3];
        nearest[k / 2] = if k.is_multiple_of(2) { 1.0 } else { -1.0 };

        pos = center;
        add_to_scl3(&mut pos, &nearest, (size1[0] - closest) / 2.0);
        con[0].normal = mul_mat_vec3(mat2, &nearest);
        dist = -closest;
    } else {
        // Sphere center lies outside box: normalize direction and place contact midway.
        let norm_inv = 1.0 / dist;
        tmp[0] *= norm_inv;
        tmp[1] *= norm_inv;
        tmp[2] *= norm_inv;

        let mut deepest = center;
        add_to_scl3(&mut deepest, &tmp, size1[0]);
        pos = [0.0; 3];
        add_to_scl3(&mut pos, &clamped, 0.5);
        add_to_scl3(&mut pos, &deepest, 0.5);
        con[0].normal = mul_mat_vec3(mat2, &tmp);
    }

    tmp = mul_mat_vec3(mat2, &pos);
    con[0].pos = add3(&tmp, pos2);
    con[0].dist = dist - size1[0];
    zero3(&mut con[0].tangent);
    1
}

/// Collide sphere geom `g1` against box geom `g2` (`mjc_SphereBox`).
pub fn sphere_box(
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
    raw_sphere_box(con, margin, &pos1, &mat1, &size1, &pos2, &mat2, &size2)
}

// ------------------------------ Capsule : Box ------------------------------

/// Depth of segment `p + t * u`, `|t| <= half_len`, inside box `[-h, h]` (non-positive if
/// separated), writing the exit direction (nearest zonotope face normal) to `n` (`segmentBoxDepth`).
fn segment_box_depth(
    n: &mut [Real; 3],
    p: &[Real; 3],
    u: &[Real; 3],
    half_len: Real,
    h: &[Real; 3],
) -> Real {
    let mut depth = MJ_MAXVAL;
    for k in 0..6_usize {
        let mut e: [Real; 3] = [0.0; 3];
        let mut c: [Real; 3] = [0.0; 3];
        e[k % 3] = 1.0;
        c[k % 3] = 1.0;
        if k >= 3 {
            c = cross(&e, u);
            if normalize3(&mut c) < MJ_MINVAL {
                continue;
            }
        }
        let cp = dot3(&c, p);
        let d = (h[0] * c[0]).abs()
            + (h[1] * c[1]).abs()
            + (h[2] * c[2]).abs()
            + half_len * dot3(&c, u).abs()
            - cp.abs();
        if d < depth {
            depth = d;
            *n = scl3(&c, if cp < 0.0 { -1.0 } else { 1.0 });
        }
    }
    depth
}

fn raw_capsule_box_inner(
    con: &mut [MjPreContact],
    margin: Real,
    pos1: &[Real; 3],
    mat1: &[Real; 9],
    size1: &[Real; 3],
    pos2: &[Real; 3],
    mat2: &[Real; 9],
    size2: &[Real; 3],
    depth_left: u8,
) -> usize {
    let halflength = size1[1];
    let mut secondpos: Real = -4.0;

    // Express capsule center and axis in box-local frame.
    let mut tmp1 = sub3(pos1, pos2);
    let pos = mul_mat_t_vec3(mat2, &tmp1);

    tmp1 = [mat1[2], mat1[5], mat1[8]];
    let axis = mul_mat_t_vec3(mat2, &tmp1);
    let halfaxis = scl3(&axis, halflength);

    // Fast SAT separation check and interior test along the 6 zonotope face normals.
    let scale = 1.0
        + pos1[0].abs()
        + pos1[1].abs()
        + pos1[2].abs()
        + pos2[0].abs()
        + pos2[1].abs()
        + pos2[2].abs()
        + size1[0]
        + halflength
        + size2[0]
        + size2[1]
        + size2[2]
        + margin.abs();
    let thresh = margin + size1[0] + MJ_BOX_FASTEPS * scale;
    let thresh2 = if thresh > 0.0 { thresh * thresh } else { 0.0 };

    // Test the 3 box face normals (`e_0`, `e_1`, `e_2`).
    let d0 = size2[0].abs() + halflength * axis[0].abs() - pos[0].abs();
    let d1 = size2[1].abs() + halflength * axis[1].abs() - pos[1].abs();
    let d2 = size2[2].abs() + halflength * axis[2].abs() - pos[2].abs();
    if d0 < -thresh || d1 < -thresh || d2 < -thresh {
        return 0;
    }

    // Test the 3 edge-cross normals (`e_m x axis`).
    let mut inside = d0 > 0.0 && d1 > 0.0 && d2 > 0.0;
    for m in 0..3_usize {
        let m1 = (m + 1) % 3;
        let m2 = (m + 2) % 3;
        let cr1 = -axis[m2];
        let cr2 = axis[m1];
        let norm2 = cr1 * cr1 + cr2 * cr2;
        if norm2 < MJ_MINVAL * MJ_MINVAL {
            continue;
        }

        let cp = cr1 * pos[m1] + cr2 * pos[m2];
        let h_sum = (size2[m1] * cr1).abs() + (size2[m2] * cr2).abs();
        let du = h_sum - cp.abs();
        if du < 0.0 && (thresh <= 0.0 || du * du > thresh2 * norm2) {
            return 0;
        }
        if du < -MJ_BOX_FASTEPS * (h_sum + cp.abs()) {
            inside = false;
        }
    }

    // Centerline inside the box: shift out until touching, collide, and shift contacts back.
    if inside && depth_left > 0 {
        let mut out: [Real; 3] = [0.0; 3];
        let mut shift = segment_box_depth(&mut out, &pos, &axis, halflength, size2);
        if shift > 0.0 {
            shift += size1[0];
            let dif = mul_mat_vec3(mat2, &out);
            tmp1 = add_scl3(pos1, &dif, shift);
            let n = raw_capsule_box_inner(
                con,
                margin + shift,
                &tmp1,
                mat1,
                size1,
                pos2,
                mat2,
                size2,
                depth_left - 1,
            );
            for c in &mut con[..n] {
                c.dist -= shift;
                add_to_scl3(&mut c.pos, &dif, -shift / 2.0);
            }
            return n;
        }
    }

    let mut axisdir: i32 = 0;
    if halfaxis[0] > 0.0 {
        axisdir += 1;
    }
    if halfaxis[1] > 0.0 {
        axisdir += 2;
    }
    if halfaxis[2] > 0.0 {
        axisdir += 4;
    }

    let mut bestdistmax = margin + 2.0 * (size1[0] + halflength + size2[0] + size2[1] + size2[2]);
    bestdistmax *= bestdistmax;
    let mut bestdist = bestdistmax;
    let mut bestsegmentpos: Real = 0.0;
    let mut bestboxpos: Real = 0.0;

    let mut cltype: i32 = -4;
    let mut clface: i32 = -1;
    let mut clcorner: i32 = 0;
    let mut cledge = 0_usize;

    // Test whether a box face is closest to either capsule endpoint.
    for i in [-1_i32, 1_i32] {
        let i_real = i32_to_real(i);
        tmp1 = pos;
        add_to_scl3(&mut tmp1, &halfaxis, i_real);
        let tmp2 = tmp1;

        let mut c1 = 0_i32;
        let mut c2 = -1_i32;
        for j in 0..3_usize {
            if tmp1[j] < -size2[j] {
                c1 += 1;
                c2 = to_i32(j);
                tmp1[j] = -size2[j];
            } else if tmp1[j] > size2[j] {
                c1 += 1;
                c2 = to_i32(j);
                tmp1[j] = size2[j];
            }
        }

        if c1 > 1 {
            continue;
        }

        sub_from3(&mut tmp1, &tmp2);
        let dist = dot3(&tmp1, &tmp1);

        if dist < bestdist {
            bestdist = dist;
            bestsegmentpos = i_real;
            cltype = -2 + i;
            clface = c2;
        }
    }

    // Test all 12 box edges: minimize `|p_edge(x1) - p_cap(x2)|^2` for `x1, x2 in [-1, 1]`.
    let mc = halflength * halflength;
    for j in 0..3_usize {
        let ma = size2[j] * size2[j];
        let mb = -size2[j] * halfaxis[j];
        let det = ma * mc - mb * mb;
        if det.abs() < MJ_MINVAL {
            continue;
        }

        let idet = 1.0 / det;
        let ima = 1.0 / ma;
        let imc = 1.0 / mc;
        // `0.0 - pos[j]` preserves `+0.0` sign parity when `pos[j] == +0.0`.
        let dif_j: Real = 0.0 - pos[j];
        let u = -size2[j] * dif_j;
        let mcu = mc * u;
        let mbu = mb * u;
        let x1_p = (u - mb) * ima;
        let x1_m = (u + mb) * ima;

        let a = usize::from(j == 0);
        let b = if j == 2 { 1_usize } else { 2_usize };
        let sa = size2[a];
        let sb = size2[b];
        let i_vals: [i32; 4] = [0, 1_i32 << a, 1_i32 << b, (1_i32 << a) | (1_i32 << b)];
        let da_vals: [Real; 4] = [-sa - pos[a], sa - pos[a], -sa - pos[a], sa - pos[a]];
        let db_vals: [Real; 4] = [-sb - pos[b], -sb - pos[b], sb - pos[b], sb - pos[b]];

        for k in 0..4_usize {
            let mut dif: [Real; 3] = [0.0; 3];
            dif[a] = da_vals[k];
            dif[b] = db_vals[k];
            dif[j] = dif_j;

            let v = dot3(&halfaxis, &dif);
            let mut x1 = (mcu - mb * v) * idet;
            let mut x2 = (ma * v - mbu) * idet;

            let mut s1 = 1_i32;
            let mut s2 = 1_i32;
            if x1 > 1.0 {
                x1 = 1.0;
                s1 = 2;
                x2 = (v - mb) * imc;
            } else if x1 < -1.0 {
                x1 = -1.0;
                s1 = 0;
                x2 = (v + mb) * imc;
            }
            if x2 > 1.0 {
                x2 = 1.0;
                s2 = 2;
                x1 = x1_p;
                if x1 > 1.0 {
                    x1 = 1.0;
                    s1 = 2;
                } else if x1 < -1.0 {
                    x1 = -1.0;
                    s1 = 0;
                }
            } else if x2 < -1.0 {
                x2 = -1.0;
                s2 = 0;
                x1 = x1_m;
                if x1 > 1.0 {
                    x1 = 1.0;
                    s1 = 2;
                } else if x1 < -1.0 {
                    x1 = -1.0;
                    s1 = 0;
                }
            }

            add_to_scl3(&mut dif, &halfaxis, -x2);
            dif[j] += size2[j] * x1;
            let dist = dot3(&dif, &dif);

            if dist < bestdist - MJ_MINVAL {
                bestdist = dist;
                bestsegmentpos = x2;
                bestboxpos = x1;
                let c1 = s1 * 3 + s2;
                clcorner = i_vals[k] + (1_i32 << j) * (c1 / 6);
                cledge = j;
                cltype = c1;
            }
        }
    }

    if cltype == -4 {
        return 0;
    }

    'skip: {
        if cltype >= 0 && cltype / 3 != 1 {
            // Closest to a box corner.
            let mut c1 = axisdir ^ clcorner;
            if c1 == 0 || c1 == 7 {
                break 'skip;
            }

            let (mul, dp, de): (Real, Real, Real) = if c1 == 1 || c1 == 2 || c1 == 4 {
                (1.0, 1.0 + bestsegmentpos, 1.0 - bestsegmentpos)
            } else if c1 == 3 || c1 == 5 || c1 == 6 {
                c1 = 7 - c1;
                (-1.0, 1.0 - bestsegmentpos, 1.0 + bestsegmentpos)
            } else {
                (0.0, 0.0, 0.0)
            };

            let (ax, ax1, ax2) = match c1 {
                1 => (0_usize, 1_usize, 2_usize),
                2 => (1, 2, 0),
                4 => (2, 0, 1),
                _ => (0, 0, 0),
            };

            if 2.0 * axis[ax] * axis[ax] > 1.0 {
                secondpos = de;
                let e1 = 2.0 * size2[ax] / halfaxis[ax].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }
                secondpos *= mul;
            } else {
                secondpos = dp;

                let mut e1 = 2.0 * size2[ax1] / halfaxis[ax1].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }

                e1 = 2.0 * size2[ax2] / halfaxis[ax2].abs();
                if e1 < secondpos {
                    secondpos = e1;
                }

                secondpos *= -mul;
            }
        } else if cltype >= 0 && cltype / 3 == 1 {
            // Closest to a box edge interior.
            let mut c1 = axisdir ^ clcorner;
            c1 &= 7 - (1_i32 << cledge);
            if c1 != 1 && c1 != 2 && c1 != 4 {
                break 'skip;
            }

            let (mut ax1, mut ax2) = match cledge {
                0 => (1_usize, 2_usize),
                1 => (2, 0),
                _ => (0, 1),
            };
            let ax = cledge;

            if axis[ax1].abs() > axis[ax2].abs() {
                ax1 = ax2;
            }
            ax2 = 3 - ax - ax1;

            let mul: Real;
            if (c1 & (1_i32 << ax2)) != 0 {
                mul = 1.0;
                secondpos = 1.0 - bestsegmentpos;
            } else {
                mul = -1.0;
                secondpos = 1.0 + bestsegmentpos;
            }

            let mut e1 = 2.0 * size2[ax2] / halfaxis[ax2].abs();
            if e1 < secondpos {
                secondpos = e1;
            }

            let e2 = if ((axisdir & (1_i32 << ax)) != 0) == ((c1 & (1_i32 << ax2)) != 0) {
                1.0 - bestboxpos
            } else {
                1.0 + bestboxpos
            };

            e1 = size2[ax] * e2 / halfaxis[ax].abs();
            if e1 < secondpos {
                secondpos = e1;
            }

            secondpos *= mul;
        } else if cltype < 0 {
            // One capsule endpoint is closest to a box face.
            if clface == -1 {
                break 'skip;
            }
            let mul: Real = if cltype == -3 { 1.0 } else { -1.0 };
            secondpos = 2.0;

            tmp1 = pos;
            add_to_scl3(&mut tmp1, &halfaxis, -mul);

            for i in 0..3_usize {
                if to_i32(i) != clface {
                    let mut e1 = (size2[i] - tmp1[i]) / halfaxis[i] * mul;
                    if e1 > 0.0 && e1 < secondpos {
                        secondpos = e1;
                    }

                    e1 = (-size2[i] - tmp1[i]) / halfaxis[i] * mul;
                    if e1 > 0.0 && e1 < secondpos {
                        secondpos = e1;
                    }
                }
            }
            secondpos *= mul;
        }
    }

    // Collide sphere at first segment witness point against box.
    tmp1 = pos;
    add_to_scl3(&mut tmp1, &halfaxis, bestsegmentpos);
    let mut tmp2 = mul_mat_vec3(mat2, &tmp1);
    add_to3(&mut tmp2, pos2);

    let mut n = raw_sphere_box(con, margin, &tmp2, mat1, size1, pos2, mat2, size2);

    // Collide sphere at optional second witness point against box.
    if secondpos > -3.0 {
        tmp1 = pos;
        add_to_scl3(&mut tmp1, &halfaxis, secondpos + bestsegmentpos);
        tmp2 = mul_mat_vec3(mat2, &tmp1);
        add_to3(&mut tmp2, pos2);
        n += raw_sphere_box(&mut con[n..], margin, &tmp2, mat1, size1, pos2, mat2, size2);
    }

    n
}

/// Collide a raw capsule `(pos1, mat1, size1)` against a box `(pos2, mat2, size2)`, emitting up
/// to `2` contacts (`mjraw_CapsuleBox`).
pub fn raw_capsule_box(
    con: &mut [MjPreContact],
    margin: Real,
    pos1: &[Real; 3],
    mat1: &[Real; 9],
    size1: &[Real; 3],
    pos2: &[Real; 3],
    mat2: &[Real; 9],
    size2: &[Real; 3],
) -> usize {
    raw_capsule_box_inner(con, margin, pos1, mat1, size1, pos2, mat2, size2, 4)
}

/// Collide capsule geom `g1` against box geom `g2` (`mjc_CapsuleBox`).
pub fn capsule_box(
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
    raw_capsule_box(con, margin, &pos1, &mat1, &size1, &pos2, &mat2, &size2)
}

// ------------------------------ Polygon clipping & Box : Box ------------------------------

/// Clip polygon `cur` (`nin` vertices, at most [`MJ_BOXBOX_MAXVERT`]) against the half-plane
/// `sign * v[coord] <= limit` (`mjc_clipHalfPlane`).
///
/// When every vertex already lies inside the half-plane, `cur` and `spare` are left untouched;
/// otherwise the clipped polygon is written into `spare`, `cur` and `spare` are swapped, and the
/// new vertex count (`<= MJ_BOXBOX_MAXVERT`) is returned.
#[allow(clippy::mut_mut)]
pub fn clip_half_plane<'a>(
    nin: usize,
    cur: &mut &'a mut [[Real; 3]; MJ_BOXBOX_MAXVERT],
    spare: &mut &'a mut [[Real; 3]; MJ_BOXBOX_MAXVERT],
    coord: usize,
    sign: Real,
    limit: Real,
) -> usize {
    let nin = nin.min(MJ_BOXBOX_MAXVERT);
    let mut d: [Real; MJ_BOXBOX_MAXVERT] = [0.0; MJ_BOXBOX_MAXVERT];
    let mut all_inside = true;
    for k in 0..nin {
        d[k] = sign * cur[k][coord] - limit;
        all_inside &= d[k] <= 0.0;
    }
    if all_inside {
        return nin;
    }

    let mut nout = 0_usize;
    for k in 0..nin {
        let p = cur[k];
        let k1 = if k + 1 == nin { 0 } else { k + 1 };
        let dp = d[k];
        let dq = d[k1];

        // Emit vertex `p` if inside.
        if dp <= 0.0 && nout < MJ_BOXBOX_MAXVERT {
            spare[nout] = p;
            nout += 1;
        }

        // Emit edge-plane intersection if edge strictly crosses the plane.
        if ((dp < 0.0 && dq > 0.0) || (dp > 0.0 && dq < 0.0)) && nout < MJ_BOXBOX_MAXVERT {
            let q = cur[k1];
            let t = dp / (dp - dq);
            spare[nout] = [
                p[0] + t * (q[0] - p[0]),
                p[1] + t * (q[1] - p[1]),
                p[2] + t * (q[2] - p[2]),
            ];
            nout += 1;
        }
    }

    core::mem::swap(cur, spare);
    nout
}

/// Collide two raw boxes `(pos1, mat1, size1)` and `(pos2, mat2, size2)` via 15-axis `SAT` and
/// Sutherland-Hodgman incident-face clipping (`mjraw_BoxBox`).
///
/// Emits `1` contact for an edge-edge axis or up to [`MJ_BOXBOX_MAXVERT`] (`8` for two boxes)
/// contacts for a face axis.
pub fn raw_box_box(
    con: &mut [MjPreContact],
    margin: Real,
    pos1: &[Real; 3],
    mat1: &[Real; 9],
    size1: &[Real; 3],
    pos2: &[Real; 3],
    mat2: &[Real; 9],
    size2: &[Real; 3],
) -> usize {
    const CORNER_SIGN: [[Real; 2]; 4] = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];

    // Relative centers and relative rotation (`rot`: box2 axes in box1 frame).
    let pos21 = mul_mat_t_vec3(mat1, &sub3(pos2, pos1));
    let pos12 = mul_mat_t_vec3(mat2, &sub3(pos1, pos2));
    let rot = mul_mat_t_mat3(mat1, mat2);
    let mut rotabs: [Real; 9] = [0.0; 9];
    for i in 0..9 {
        rotabs[i] = rot[i].abs();
    }

    // Stage 1: separating-axis test across 6 face normals and 9 edge cross products.
    let septol = margin
        + MJ_BOXBOX_SEPEPS * (size1[0] + size1[1] + size1[2] + size2[0] + size2[1] + size2[2]);

    let mut sep_best = -MJ_MAXVAL;
    let mut code: i32 = -1;

    // Face axes of box1 (`0..3`).
    for i in 0..3_usize {
        let radius2 =
            rotabs[3 * i] * size2[0] + rotabs[3 * i + 1] * size2[1] + rotabs[3 * i + 2] * size2[2];
        let sep = pos21[i].abs() - size1[i] - radius2;
        if sep > septol {
            return 0;
        }
        if sep > sep_best {
            sep_best = sep;
            code = to_i32(i);
        }
    }

    // Face axes of box2 (`3..6`).
    for j in 0..3_usize {
        let radius1 = rotabs[j] * size1[0] + rotabs[3 + j] * size1[1] + rotabs[6 + j] * size1[2];
        let sep = pos12[j].abs() - size2[j] - radius1;
        if sep > septol {
            return 0;
        }
        if sep > sep_best {
            sep_best = sep;
            code = 3 + to_i32(j);
        }
    }
    let sep_face = sep_best;
    let code_face = code;

    // Edge-cross axes (`6 + 3 * i + j`).
    for i in 0..3_usize {
        for j in 0..3_usize {
            let i1 = (i + 1) % 3;
            let i2 = (i + 2) % 3;
            let mut ax1 = -rot[3 * i2 + j];
            let mut ax2 = rot[3 * i1 + j];

            let norm2 = ax1 * ax1 + ax2 * ax2;
            if norm2 < MJ_BOXBOX_PAREPS {
                continue;
            }
            let inv = 1.0 / norm2.sqrt();
            ax1 *= inv;
            ax2 *= inv;

            let radius1 = size1[i1] * ax1.abs() + size1[i2] * ax2.abs();

            let j1 = (j + 1) % 3;
            let j2 = (j + 2) % 3;
            let a2_1 = ax1 * rot[3 * i1 + j1] + ax2 * rot[3 * i2 + j1];
            let a2_2 = ax1 * rot[3 * i1 + j2] + ax2 * rot[3 * i2 + j2];
            let radius2 = size2[j1] * a2_1.abs() + size2[j2] * a2_2.abs();

            let sep = (ax1 * pos21[i1] + ax2 * pos21[i2]).abs() - radius1 - radius2;
            if sep > septol {
                return 0;
            }

            if sep - MJ_BOXBOX_EDGEBIAS * sep.abs() > sep_best && sep > sep_face {
                sep_best = sep;
                code = 6 + 3 * to_i32(i) + to_i32(j);
            }
        }
    }

    if code < 0 {
        return 0;
    }

    // Substitute the best face axis when a winning edge axis is nearly parallel to it (`> 0.99`)
    // and not separated by more than 5% of the face depth.
    let mut axis: [Real; 3] = [0.0; 3];
    if code >= 6 {
        let edge_code = idx(code - 6);
        let i = edge_code / 3;
        let j = edge_code % 3;
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        axis[i] = 0.0;
        axis[i1] = -rot[3 * i2 + j];
        axis[i2] = rot[3 * i1 + j];
        let _ = normalize3(&mut axis);
        let face_dot = if code_face < 3 {
            axis[idx(code_face)].abs()
        } else {
            let f = idx(code_face - 3);
            (axis[0] * rot[f] + axis[1] * rot[3 + f] + axis[2] * rot[6 + f]).abs()
        };
        let c099: Real = 0.99;
        let c005: Real = 0.05;
        if face_dot > c099 && sep_best < sep_face + c005 * sep_face.abs() + MJ_MINVAL {
            code = code_face;
        }
    }

    // Stage 2a: edge-edge contact.
    if code >= 6 {
        if con.is_empty() {
            return 0;
        }
        let edge_code = idx(code - 6);
        let i = edge_code / 3;
        let j = edge_code % 3;
        let i1 = (i + 1) % 3;
        let i2 = (i + 2) % 3;
        let j1 = (j + 1) % 3;
        let j2 = (j + 2) % 3;

        if dot3(&axis, &pos21) < 0.0 {
            axis[0] = -axis[0];
            axis[1] = -axis[1];
            axis[2] = -axis[2];
        }

        let a2 = [
            axis[0] * rot[0] + axis[1] * rot[3] + axis[2] * rot[6],
            axis[0] * rot[1] + axis[1] * rot[4] + axis[2] * rot[7],
            axis[0] * rot[2] + axis[1] * rot[5] + axis[2] * rot[8],
        ];
        let ambig = MJ_BOXBOX_SGNEPS;
        let amb1 = if axis[i1].abs() < ambig {
            Some(i1)
        } else if axis[i2].abs() < ambig {
            Some(i2)
        } else {
            None
        };
        let amb2 = if a2[j1].abs() < ambig {
            Some(j1)
        } else if a2[j2].abs() < ambig {
            Some(j2)
        } else {
            None
        };

        let d2 = [rot[j], rot[3 + j], rot[6 + j]];
        let b = d2[i];
        let denom = 1.0 - b * b;

        let mut w1: [Real; 3] = [0.0; 3];
        let mut w2: [Real; 3] = [0.0; 3];
        let mut best_d2 = MJ_MAXVAL;
        let n_v1 = if amb1.is_some() { 2_usize } else { 1_usize };
        let n_v2 = if amb2.is_some() { 2_usize } else { 1_usize };
        for v1 in 0..n_v1 {
            for v2 in 0..n_v2 {
                let mut c1: [Real; 3] = [0.0; 3];
                c1[i] = 0.0;
                c1[i1] = if axis[i1] >= 0.0 {
                    size1[i1]
                } else {
                    -size1[i1]
                };
                c1[i2] = if axis[i2] >= 0.0 {
                    size1[i2]
                } else {
                    -size1[i2]
                };
                if let Some(a1_idx) = amb1
                    && v1 != 0
                {
                    c1[a1_idx] = -c1[a1_idx];
                }

                let mut cc: [Real; 3] = [0.0; 3];
                cc[j] = 0.0;
                cc[j1] = if a2[j1] >= 0.0 { -size2[j1] } else { size2[j1] };
                cc[j2] = if a2[j2] >= 0.0 { -size2[j2] } else { size2[j2] };
                if let Some(a2_idx) = amb2
                    && v2 != 0
                {
                    cc[a2_idx] = -cc[a2_idx];
                }
                let mut c2 = mul_mat_vec3(&rot, &cc);
                add_to3(&mut c2, &pos21);

                let e = sub3(&c2, &c1);
                let d1e = e[i];
                let d2e = dot3(&d2, &e);
                let mut s = if denom < MJ_MINVAL {
                    0.0
                } else {
                    (d1e - b * d2e) / denom
                };

                s = mju_clip(s, -size1[i], size1[i]);
                let t = mju_clip(b * s - d2e, -size2[j], size2[j]);
                s = mju_clip(d1e + b * t, -size1[i], size1[i]);

                let mut p1 = c1;
                p1[i] += s;
                let mut p2 = c2;
                add_to_scl3(&mut p2, &d2, t);
                let gap = sub3(&p2, &p1);
                let gap2 = dot3(&gap, &gap);
                if gap2 < best_d2 {
                    best_d2 = gap2;
                    w1 = p1;
                    w2 = p2;
                }
            }
        }

        let gap = sub3(&w2, &w1);
        let dist = dot3(&gap, &axis);
        if dist > septol {
            return 0;
        }

        let mid = [
            (w1[0] + w2[0]) / 2.0,
            (w1[1] + w2[1]) / 2.0,
            (w1[2] + w2[2]) / 2.0,
        ];

        con[0].dist = dist;
        let tmp = mul_mat_vec3(mat1, &mid);
        con[0].pos = add3(&tmp, pos1);
        con[0].normal = mul_mat_vec3(mat1, &axis);
        zero3(&mut con[0].tangent);
        return 1;
    }

    // Stage 2b: face contact via Sutherland-Hodgman polygon clipping.
    let ref1 = code < 3;
    let a = if ref1 { idx(code) } else { idx(code - 3) };
    let sizeref = if ref1 { size1 } else { size2 };
    let sizeinc = if ref1 { size2 } else { size1 };
    let posref = if ref1 { pos1 } else { pos2 };
    let matref = if ref1 { mat1 } else { mat2 };
    let posoi = if ref1 { &pos21 } else { &pos12 };

    let rinc = if ref1 {
        rot
    } else {
        let mut tr: [Real; 9] = [0.0; 9];
        transpose(&mut tr, &rot, 3, 3);
        tr
    };

    let sgn: Real = if posoi[a] >= 0.0 { 1.0 } else { -1.0 };

    let mut binc = 0_usize;
    for k in 1..3_usize {
        if rinc[3 * a + k].abs() > rinc[3 * a + binc].abs() {
            binc = k;
        }
    }
    let tinc: Real = if sgn * rinc[3 * a + binc] > 0.0 {
        -1.0
    } else {
        1.0
    };

    let ax = (a + 1) % 3;
    let ay = (a + 2) % 3;
    let bu = (binc + 1) % 3;
    let bv = (binc + 2) % 3;
    let mut poly0: [[Real; 3]; MJ_BOXBOX_MAXVERT] = [[0.0; 3]; MJ_BOXBOX_MAXVERT];
    let mut poly1: [[Real; 3]; MJ_BOXBOX_MAXVERT] = [[0.0; 3]; MJ_BOXBOX_MAXVERT];

    let mut cx: [Real; 3] = [0.0; 3];
    let mut du: [Real; 3] = [0.0; 3];
    let mut dv: [Real; 3] = [0.0; 3];
    for r in 0..3_usize {
        let c = match r {
            0 => ax,
            1 => ay,
            _ => a,
        };
        cx[r] = posoi[c] + tinc * sizeinc[binc] * rinc[3 * c + binc];
        du[r] = sizeinc[bu] * rinc[3 * c + bu];
        dv[r] = sizeinc[bv] * rinc[3 * c + bv];
    }
    cx[2] = sgn * cx[2] - sizeref[a];
    du[2] *= sgn;
    dv[2] *= sgn;

    for k in 0..4_usize {
        let su = CORNER_SIGN[k][0];
        let sv = CORNER_SIGN[k][1];
        poly0[k][0] = cx[0] + su * du[0] + sv * dv[0];
        poly0[k][1] = cx[1] + su * du[1] + sv * dv[1];
        poly0[k][2] = cx[2] + su * du[2] + sv * dv[2];
    }

    let mut nvert = 4_usize;
    let mut cur = &mut poly0;
    let mut spare = &mut poly1;
    nvert = clip_half_plane(nvert, &mut cur, &mut spare, 0, 1.0, sizeref[ax]);
    nvert = clip_half_plane(nvert, &mut cur, &mut spare, 0, -1.0, sizeref[ax]);
    nvert = clip_half_plane(nvert, &mut cur, &mut spare, 1, 1.0, sizeref[ay]);
    nvert = clip_half_plane(nvert, &mut cur, &mut spare, 1, -1.0, sizeref[ay]);

    let mut accepted: [[Real; 3]; MJ_BOXBOX_MAXVERT] = [[0.0; 3]; MJ_BOXBOX_MAXVERT];
    let mut naccept = 0_usize;
    let dupe2 = MJ_BOXBOX_DUPEPS * (sizeref[ax] * sizeref[ax] + sizeref[ay] * sizeref[ay]);
    for k in 0..nvert {
        if cur[k][2] > margin {
            continue;
        }
        let mut dupe = false;
        for acc in &accepted[..naccept] {
            let dx = acc[0] - cur[k][0];
            let dy = acc[1] - cur[k][1];
            if dx * dx + dy * dy < dupe2 {
                dupe = true;
                break;
            }
        }
        if !dupe {
            accepted[naccept] = cur[k];
            naccept += 1;
        }
    }
    if naccept == 0 {
        return 0;
    }

    let nsign = if ref1 { sgn } else { -sgn };
    let normal = [
        nsign * matref[a],
        nsign * matref[3 + a],
        nsign * matref[6 + a],
    ];

    let count = naccept.min(con.len());
    for k in 0..count {
        let v = accepted[k];
        let mut posc: [Real; 3] = [0.0; 3];
        posc[ax] = v[0];
        posc[ay] = v[1];
        posc[a] = sgn * (sizeref[a] + v[2] / 2.0);

        con[k].dist = v[2];
        let tmp = mul_mat_vec3(matref, &posc);
        con[k].pos = add3(&tmp, posref);
        con[k].normal = normal;
        zero3(&mut con[k].tangent);
    }
    count
}

/// Collide box geom `g1` against box geom `g2` (`mjc_BoxBox`).
pub fn box_box(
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
    raw_box_box(con, margin, &pos1, &mat1, &size1, &pos2, &mat2, &size2)
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use mujoco_types::{MJ_PI, f64_to_real};

    use super::*;
    use crate::spatial::{axis_angle_2_quat, quat_2_mat};

    const EYE: [Real; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    #[test]
    fn clip_half_plane_preserves_buffer_when_all_inside_and_swaps_on_clip() {
        let mut buf_a: [[Real; 3]; MJ_BOXBOX_MAXVERT] = [[0.0; 3]; MJ_BOXBOX_MAXVERT];
        let mut buf_b: [[Real; 3]; MJ_BOXBOX_MAXVERT] = [[0.0; 3]; MJ_BOXBOX_MAXVERT];
        buf_a[0] = [-0.5, -0.5, 0.0];
        buf_a[1] = [0.5, -0.5, 0.0];
        buf_a[2] = [0.5, 0.5, 0.0];
        buf_a[3] = [-0.5, 0.5, 0.0];
        buf_b[0] = [99.0, 99.0, 99.0];

        let mut cur = &mut buf_a;
        let mut spare = &mut buf_b;
        let n_same = clip_half_plane(4, &mut cur, &mut spare, 0, 1.0, 1.0);
        assert_eq!(n_same, 4);
        assert!((spare[0][0] - 99.0).abs() < f64_to_real(1e-6));

        let n_clipped = clip_half_plane(4, &mut cur, &mut spare, 0, 1.0, 0.0);
        assert_eq!(n_clipped, 4);
        assert!(cur[..n_clipped].iter().all(|v| v[0] <= 0.0));
    }

    #[test]
    fn rotated_resting_boxes_emit_full_octagon_manifold() {
        let mut con = [MjPreContact::default(); MJ_BOXBOX_MAXVERT];
        let size = [f64_to_real(0.05), f64_to_real(0.05), f64_to_real(0.05)];
        let pos1: [Real; 3] = [0.0, 0.0, 0.0];
        let pos2 = [0.0 as Real, 0.0, f64_to_real(0.1 - 1e-4)];
        let rot_z = quat_2_mat(&axis_angle_2_quat(&[0.0, 0.0, 1.0], MJ_PI / 4.0));

        let n = raw_box_box(&mut con, 0.0, &pos1, &EYE, &size, &pos2, &rot_z, &size);
        assert_eq!(n, 8);
        for c in &con[..n] {
            assert!((c.dist - f64_to_real(-1e-4)).abs() < f64_to_real(1e-6));
            assert!((c.normal[2] - 1.0).abs() < f64_to_real(1e-6));
        }
    }

    #[test]
    fn interior_capsule_and_sphere_box_contacts_are_finite() {
        let mut con = [MjPreContact::default(); 4];
        let box_size: [Real; 3] = [1.0, 1.0, 1.0];
        let box_pos: [Real; 3] = [0.0, 0.0, 0.0];
        let sph_size = [f64_to_real(0.2), 0.0, 0.0];
        let sph_pos = [f64_to_real(0.7), 0.0, 0.0];

        let ns = raw_sphere_box(
            &mut con, 0.0, &sph_pos, &EYE, &sph_size, &box_pos, &EYE, &box_size,
        );
        assert_eq!(ns, 1);
        assert!((con[0].dist - f64_to_real(-0.5)).abs() < f64_to_real(1e-6));

        let cap_size = [f64_to_real(0.1), f64_to_real(0.3), 0.0];
        let cap_pos = [f64_to_real(0.6), 0.0, 0.0];
        let nc = raw_capsule_box(
            &mut con, 0.0, &cap_pos, &EYE, &cap_size, &box_pos, &EYE, &box_size,
        );
        assert_eq!(nc, 2);
        assert!(con[0].dist < 0.0 && con[0].dist.is_finite());
    }
}

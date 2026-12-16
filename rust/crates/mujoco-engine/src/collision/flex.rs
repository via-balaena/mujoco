// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Deformable flex narrowphase collision functions for planes, primitives vs. 1D/2D/3D flex
//! elements, interpolation cell-range sharing, and element-element pairs
//! (`src/engine/engine_collision_flex.h` and `src/engine/engine_collision_flex.c` port).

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

use mujoco_types::{
    DisableFlags, GeomType, MJ_MAXCONPAIR, MJ_MAXVAL, MJ_MINVAL, MjData, MjModel, MjPreContact,
    Real, f64_to_real, i32_to_real, usize_to_real,
};

use crate::collision::box_box::{
    MJ_BOXBOX_MAXVERT, clip_half_plane, raw_box_box, raw_capsule_box, raw_sphere_box,
};
use crate::collision::convex::{convex_elem, sub_convex_elem};
use crate::collision::primitive::{raw_capsule_capsule, raw_sphere_capsule};
use crate::core_util::{model_disabled, rod_box_size, rod_vert_elem, seg_weights, tri_weights};
use crate::flex_util::rod_box_elem;
use crate::math::{
    add_scl3, add_to_scl3, add_to3, add3, copy3, dot3, mul_mat_t_vec3, mul_mat_vec3, norm, norm3,
    normalize3, scl3, sub_from3, sub3, zero3,
};
use crate::spatial::{cross, quat_2_mat, quat_z_2_vec};

/// Relative touching distance tolerance for core separation vs. manifold transitions.
#[cfg(feature = "single-precision")]
const FLEX_TOUCH_REL: Real = 1e-6;
#[cfg(not(feature = "single-precision"))]
const FLEX_TOUCH_REL: Real = 1e-12;

/// Squared sine threshold below which a cross-product axis or triangle area is degenerate.
#[cfg(feature = "single-precision")]
const FLEX_PAREPS: Real = 1e-7;
#[cfg(not(feature = "single-precision"))]
const FLEX_PAREPS: Real = 1e-16;

/// Axis component threshold below which a supporting box edge corner is sign-ambiguous.
#[cfg(feature = "single-precision")]
const BOX_TRI_SGNEPS: Real = 1e-5;
#[cfg(not(feature = "single-precision"))]
const BOX_TRI_SGNEPS: Real = 1e-9;

/// Squared relative radius for clipped polygon vertex deduplication on a box face.
#[cfg(feature = "single-precision")]
const BOX_TRI_DUPEPS: Real = 1e-10;
#[cfg(not(feature = "single-precision"))]
const BOX_TRI_DUPEPS: Real = 1e-14;

/// Relative bias penalizing edge-axis exits against face or triangle-normal exits.
const FLEX_EDGEBIAS: Real = 1e-6;

/// Relative volume threshold below which a tetrahedron's face normals are ill-conditioned.
const TET_FLAT: Real = 1e-6;

/// Local vertex-index pairs of the 6 edges of a tetrahedron (`tetEdge`).
const TET_EDGE: [[usize; 2]; 6] = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];

#[inline]
fn mj_max(a: Real, b: Real) -> Real {
    if a > b { a } else { b }
}

#[inline]
fn mj_min(a: Real, b: Real) -> Real {
    if a < b { a } else { b }
}

#[inline]
const fn mj_max_i32(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

#[inline]
const fn mj_min_i32(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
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
#[allow(clippy::cast_possible_truncation)]
fn floor_to_i32(x: Real) -> i32 {
    x.floor() as i32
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

// ------------------------------ 2D Triangle Narrowphase ------------------------------

/// Sphere `(s, rs)` vs. inflated triangle `(t1, t2, t3)` with radius `rt` (`sphereTriangle`).
fn sphere_triangle(
    con: &mut [MjPreContact],
    margin: Real,
    s: &[Real; 3],
    rs: Real,
    t1: &[Real; 3],
    t2: &[Real; 3],
    t3: &[Real; 3],
    rt: Real,
) -> usize {
    if con.is_empty() {
        return 0;
    }
    let rbound = margin + rs + rt;
    let w = tri_weights(s, t1, t2, t3);
    let mut x = [0.0 as Real; 3];
    for k in 0..3 {
        x[k] = w[0] * t1[k] + w[1] * t2[k] + w[2] * t3[k];
    }

    // Compute contact normal and distance.
    let mut nrm = sub3(&x, s);
    let dst = normalize3(&mut nrm);
    if dst > rbound {
        return 0;
    }

    // Construct contact.
    con[0].dist = dst - rs - rt;
    con[0].pos = add_scl3(s, &nrm, rs + con[0].dist / 2.0);
    copy3(&mut con[0].normal, &nrm);
    zero3(&mut con[0].tangent);
    1
}

/// Populate `nbr[k]` with the opposite vertex position of the adjacent triangle across `Stencil2D`
/// edge `k`, or `None` on a boundary edge (`triNeighbors`).
fn tri_neighbors(
    model: &MjModel,
    flexvert_xpos: &[Real],
    vadr: usize,
    f: usize,
    e: usize,
    edata: &[i32; 4],
) -> [Option<[Real; 3]>; 3] {
    let mut nbr = [None; 3];
    if !model.flex_elemedge.is_empty()
        && !model.flex_edgeflap.is_empty()
        && model.flex_elemedgeadr[f] >= 0
    {
        let eedge_base = idx(model.flex_elemedgeadr[f]) + 3 * e;
        let eadr = idx(model.flex_edgeadr[f]);
        for k in 0..3 {
            let edge_id = idx(model.flex_elemedge[eedge_base + k]);
            let flap_base = 2 * (eadr + edge_id);
            let flap0 = model.flex_edgeflap[flap_base];
            let flap1 = model.flex_edgeflap[flap_base + 1];
            if flap0 >= 0 && flap1 >= 0 {
                let vnbr = if flap0 == edata[k] { flap1 } else { flap0 };
                nbr[k] = Some(slice3(flexvert_xpos, 3 * (vadr + idx(vnbr))));
            }
        }
    }
    nbr
}

/// Clip convex polygon `cur` (`nin` vertices, max [`MJ_BOXBOX_MAXVERT`]) against
/// `dot(nrm, x - pnt) <= 0`, writing into `spare` and swapping buffers (`clipPlane`).
#[allow(clippy::mut_mut)]
fn clip_plane<'a>(
    nin: usize,
    cur: &mut &'a mut [[Real; 3]; MJ_BOXBOX_MAXVERT],
    spare: &mut &'a mut [[Real; 3]; MJ_BOXBOX_MAXVERT],
    nrm: &[Real; 3],
    pnt: &[Real; 3],
) -> usize {
    let nin = nin.min(MJ_BOXBOX_MAXVERT);
    let mut d = [0.0 as Real; MJ_BOXBOX_MAXVERT];
    for k in 0..nin {
        let dif = sub3(&cur[k], pnt);
        d[k] = dot3(nrm, &dif);
    }

    let mut nout = 0_usize;
    for k in 0..nin {
        let k1 = if k + 1 == nin { 0 } else { k + 1 };

        // Emit the vertex if inside.
        if d[k] <= 0.0 && nout < MJ_BOXBOX_MAXVERT {
            copy3(&mut spare[nout], &cur[k]);
            nout += 1;
        }

        // Emit the intersection if the edge strictly crosses the plane.
        if ((d[k] < 0.0 && d[k1] > 0.0) || (d[k] > 0.0 && d[k1] < 0.0)) && nout < MJ_BOXBOX_MAXVERT
        {
            let dif = sub3(&cur[k1], &cur[k]);
            spare[nout] = add_scl3(&cur[k], &dif, d[k] / (d[k] - d[k1]));
            nout += 1;
        }
    }
    core::mem::swap(cur, spare);
    nout
}

/// Box `(pos, mat, size)` vs. inflated triangle `(t1, t2, t3)` with radius `rt` and optional
/// neighbor opposite vertices `nbr` across `Stencil2D` edges (`boxTriangle`).
fn box_triangle(
    con: &mut [MjPreContact],
    margin: Real,
    pos: &[Real; 3],
    mat: &[Real; 9],
    size: &[Real; 3],
    t1: &[Real; 3],
    t2: &[Real; 3],
    t3: &[Real; 3],
    rt: Real,
    nbr: &[Option<[Real; 3]>; 3],
) -> usize {
    let max_con = con.len().min(MJ_MAXCONPAIR);
    let rbound = rt + margin;

    // Transform triangle vertices to box-local frame.
    let tri = [*t1, *t2, *t3];
    let mut v = [[0.0 as Real; 3]; 3];
    let mut scale = mj_max(size[0], mj_max(size[1], size[2]));
    for i in 0..3 {
        let diff = sub3(&tri[i], pos);
        v[i] = mul_mat_t_vec3(mat, &diff);
        for j in 0..3 {
            let av = v[i][j].abs();
            if av > scale {
                scale = av;
            }
        }
    }
    let touch = FLEX_TOUCH_REL * scale;

    // 13-axis SAT in box-local frame; `maxgap` tracks true separation over all axes, while
    // `best_*` tracks the winning regime-2 exit axis.
    // `best_kind`: 0 = box face, 1 = triangle normal, 2 = box edge x triangle edge.
    let mut maxgap = -MJ_MAXVAL;
    let mut best_gap = -MJ_MAXVAL;
    let mut best_axis: [Real; 3] = [-1.0, 0.0, 0.0];
    let mut best_kind: usize = 0;
    let mut best_j: usize = 0;
    let mut best_s: i32 = -1;
    let mut best_imin: usize = 0;
    let mut best_a: usize = 0;
    let mut best_k: usize = 0;

    // 6 box face axes (- before + on exact ties).
    for j in 0..3 {
        for si in 0..2 {
            let s: Real = if si == 0 { -1.0 } else { 1.0 };
            let mut imin = 0_usize;
            let mut gmin = s * v[0][j];
            for i in 1..3 {
                let val = s * v[i][j];
                if val < gmin {
                    gmin = val;
                    imin = i;
                }
            }
            let gap = gmin - size[j];
            if gap > rbound {
                return 0;
            }
            if gap > maxgap {
                maxgap = gap;
            }
            if gap > best_gap {
                best_gap = gap;
                best_axis = [0.0, 0.0, 0.0];
                best_axis[j] = s;
                best_kind = 0;
                best_j = j;
                best_s = if si == 0 { -1 } else { 1 };
                best_imin = imin;
            }
        }
    }

    // Triangle plane normal (+-N) with full 3-vertex projection.
    let e1 = sub3(&v[1], &v[0]);
    let e2 = sub3(&v[2], &v[0]);
    let tn = cross(&e1, &e2);
    let tn2 = dot3(&tn, &tn);
    let valid_tri = tn2 > FLEX_PAREPS * dot3(&e1, &e1) * dot3(&e2, &e2);
    let mut plane_straddles = false;
    if valid_tri {
        let nh = scl3(&tn, 1.0 / tn2.sqrt());
        let rho = size[0] * nh[0].abs() + size[1] * nh[1].abs() + size[2] * nh[2].abs();
        let p0 = dot3(&nh, &v[0]);
        let p1 = dot3(&nh, &v[1]);
        let p2 = dot3(&nh, &v[2]);
        let pmin = mj_min(p0, mj_min(p1, p2));
        let pmax = mj_max(p0, mj_max(p1, p2));
        plane_straddles = pmin <= rho && pmax >= -rho;
        for si in 0..2 {
            let s: Real = if si == 0 { -1.0 } else { 1.0 };
            let gap = if si == 0 { -pmax - rho } else { pmin - rho };
            if gap > rbound {
                return 0;
            }
            if gap > maxgap {
                maxgap = gap;
            }
            if gap > best_gap {
                best_gap = gap;
                best_axis = scl3(&nh, s);
                best_kind = 1;
            }
        }
    }
    let best_face_gap = best_gap;
    let best_face_axis = best_axis;
    let best_face_kind = best_kind;

    // 9 edge-cross axes: box axis `a` x Stencil2D triangle edge `k`.
    for a in 0..3 {
        let b = (a + 1) % 3;
        let c = (a + 2) % 3;
        for k in 0..3 {
            let te0 = &v[(k + 1) % 3];
            let te1 = &v[(k + 2) % 3];
            let opp = &v[k];
            let f = sub3(te1, te0);
            let mut ax: [Real; 3] = [0.0, 0.0, 0.0];
            ax[b] = -f[c];
            ax[c] = f[b];
            let ax2 = ax[b] * ax[b] + ax[c] * ax[c];
            if ax2 <= FLEX_PAREPS * dot3(&f, &f) {
                continue;
            }
            let inv = 1.0 / ax2.sqrt();
            ax[b] *= inv;
            ax[c] *= inv;
            let rho = size[b] * ax[b].abs() + size[c] * ax[c].abs();
            let pe0 = dot3(&ax, te0);
            let pe1 = dot3(&ax, te1);
            let peo = dot3(&ax, opp);
            let pmin = mj_min(peo, mj_min(pe0, pe1));
            let pmax = mj_max(peo, mj_max(pe0, pe1));
            for si in 0..2 {
                let s: Real = if si == 0 { -1.0 } else { 1.0 };
                let gap = if si == 0 { -pmax - rho } else { pmin - rho };
                if gap > rbound {
                    return 0;
                }
                if gap > maxgap {
                    maxgap = gap;
                }
                // Only edges whose edge (not opposite vertex) is supporting can win regime 2; an
                // interior edge is not an exit and can only win by separating the cores.
                if (nbr[k].is_none() || gap > 0.0) && s * (peo - pe0) >= -touch {
                    let thresh = if best_kind != 2 && best_face_gap < 0.0 {
                        best_gap + FLEX_EDGEBIAS * (-best_face_gap)
                    } else {
                        best_gap
                    };
                    if gap > thresh {
                        best_gap = gap;
                        best_axis = scl3(&ax, s);
                        best_kind = 2;
                        best_a = a;
                        best_k = k;
                    }
                }
            }
        }
    }

    // Substitute the best face axis when a winning edge axis is nearly parallel to it (within ~8
    // degrees) unless the edge is better by 5% of face depth, matching `raw_box_box`.
    if best_kind == 2
        && dot3(&best_axis, &best_face_axis) > 0.99
        && best_gap < best_face_gap + 0.05 * best_face_gap.abs() + MJ_MINVAL
    {
        best_kind = best_face_kind;
        best_gap = best_face_gap;
        best_axis = best_face_axis;
    }

    let mut cnt = 0_usize;

    // Regime 1: core box and core triangle are separated.
    if maxgap > touch {
        // (a) Triangle vertices vs. box: exact clamped Euclidean distance.
        for i in 0..3 {
            if cnt >= max_con {
                break;
            }
            let p = [
                mj_max(-size[0], mj_min(size[0], v[i][0])),
                mj_max(-size[1], mj_min(size[1], v[i][1])),
                mj_max(-size[2], mj_min(size[2], v[i][2])),
            ];
            let mut vec = sub3(&v[i], &p);
            let dst = normalize3(&mut vec);
            if dst <= MJ_MINVAL || dst > rbound {
                continue;
            }
            con[cnt].dist = dst - rt;
            con[cnt].normal = mul_mat_vec3(mat, &vec);
            con[cnt].pos = add_scl3(&tri[i], &con[cnt].normal, -(rt + con[cnt].dist / 2.0));
            zero3(&mut con[cnt].tangent);
            cnt += 1;
        }

        // (b) 8 box corners vs. triangle (in box-local frame).
        for i in 0..8_usize {
            if cnt >= max_con {
                break;
            }
            let corner = [
                if (i & 1) == 0 { -size[0] } else { size[0] },
                if (i & 2) == 0 { -size[1] } else { size[1] },
                if (i & 4) == 0 { -size[2] } else { size[2] },
            ];
            let w = tri_weights(&corner, &v[0], &v[1], &v[2]);
            let mut q = [0.0 as Real; 3];
            for j in 0..3 {
                q[j] = w[0] * v[0][j] + w[1] * v[1][j] + w[2] * v[2][j];
            }
            let mut dif = sub3(&q, &corner);
            let dst = normalize3(&mut dif);
            if dst > rbound {
                continue;
            }
            con[cnt].dist = dst - rt;
            con[cnt].normal = mul_mat_vec3(mat, &dif);
            let cloc = add_scl3(&corner, &dif, con[cnt].dist / 2.0);
            con[cnt].pos = mul_mat_vec3(mat, &cloc);
            add_to3(&mut con[cnt].pos, pos);
            zero3(&mut con[cnt].tangent);
            cnt += 1;
        }

        // (c) 9 support box-edge x triangle-edge pairs with normal-cone filtering.
        for a in 0..3 {
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            for k in 0..3 {
                let te0 = &v[(k + 1) % 3];
                let te1 = &v[(k + 2) % 3];
                let f = sub3(te1, te0);
                let mut ax: [Real; 3] = [0.0, 0.0, 0.0];
                ax[b] = -f[c];
                ax[c] = f[b];
                let ax2 = ax[b] * ax[b] + ax[c] * ax[c];
                if ax2 <= FLEX_PAREPS * dot3(&f, &f) {
                    continue;
                }
                let inv = 1.0 / ax2.sqrt();
                ax[b] *= inv;
                ax[c] *= inv;
                let pe = dot3(&ax, te0);
                if pe < 0.0 {
                    ax[b] = -ax[b];
                    ax[c] = -ax[c];
                }

                // Select support box edge signs (both signs if component is near zero).
                let mut sbs: [Real; 2] = [0.0, 0.0];
                let mut scs: [Real; 2] = [0.0, 0.0];
                let mut nsb = 1_usize;
                let mut nsc = 1_usize;
                if ax[b].abs() <= BOX_TRI_SGNEPS {
                    sbs[0] = -1.0;
                    sbs[1] = 1.0;
                    nsb = 2;
                } else {
                    sbs[0] = if ax[b] > 0.0 { 1.0 } else { -1.0 };
                }
                if ax[c].abs() <= BOX_TRI_SGNEPS {
                    scs[0] = -1.0;
                    scs[1] = 1.0;
                    nsc = 2;
                } else {
                    scs[0] = if ax[c] > 0.0 { 1.0 } else { -1.0 };
                }

                for &sb in &sbs[..nsb] {
                    for &sc in &scs[..nsc] {
                        if cnt >= max_con {
                            break;
                        }
                        let mut be0 = [0.0 as Real; 3];
                        let mut be1 = [0.0 as Real; 3];
                        be0[a] = -size[a];
                        be1[a] = size[a];
                        be0[b] = sb * size[b];
                        be1[b] = sb * size[b];
                        be0[c] = sc * size[c];
                        be1[c] = sc * size[c];
                        let mut w = [0.0 as Real; 4];
                        let nseg = seg_weights(&mut w, &be0, &be1, te0, te1);
                        if nseg != 1
                            || w[0] <= MJ_MINVAL
                            || w[0] >= 1.0 - MJ_MINVAL
                            || w[1] <= MJ_MINVAL
                            || w[1] >= 1.0 - MJ_MINVAL
                        {
                            continue;
                        }
                        let mut p = [0.0 as Real; 3];
                        let mut q = [0.0 as Real; 3];
                        for j in 0..3 {
                            p[j] = be0[j] + w[0] * (be1[j] - be0[j]);
                            q[j] = te0[j] + w[1] * (te1[j] - te0[j]);
                        }
                        let mut vec = sub3(&q, &p);
                        // Normal-cone check: `vec` must point outward from the box edge.
                        if vec[b] * sb < -touch || vec[c] * sc < -touch {
                            continue;
                        }
                        let dst = normalize3(&mut vec);
                        if dst <= MJ_MINVAL || dst > rbound {
                            continue;
                        }
                        // Skip interior edge pushed from the neighbor triangle's side when
                        // straddling the plane.
                        if let Some(ref nbr_k) = nbr[k]
                            && valid_tri
                            && plane_straddles
                        {
                            let ndiff = sub3(nbr_k, pos);
                            let nloc = mul_mat_t_vec3(mat, &ndiff);
                            let onbr = sub3(&nloc, &q);
                            if dot3(&vec, &onbr) < 0.0 {
                                continue;
                            }
                        }
                        con[cnt].dist = dst - rt;
                        con[cnt].normal = mul_mat_vec3(mat, &vec);
                        let cloc = add_scl3(&q, &vec, -(rt + con[cnt].dist / 2.0));
                        con[cnt].pos = mul_mat_vec3(mat, &cloc);
                        add_to3(&mut con[cnt].pos, pos);
                        zero3(&mut con[cnt].tangent);
                        cnt += 1;
                    }
                }
            }
        }
        return cnt;
    }

    // Regime 2: core shapes intersect or touch; emit manifold along `best_axis`.

    // Refine box face depths against the 4 lateral prism planes of each face.
    let mut lat_clipped = [[[0.0 as Real; 3]; MJ_BOXBOX_MAXVERT]; 3];
    let mut nlat = [0_usize; 3];

    let sat_gap = best_gap;
    let sat_kind = best_kind;
    let sat_axis = best_axis;
    for j in 0..3 {
        let ax0 = (j + 1) % 3;
        let ay0 = (j + 2) % 3;
        let mut buf0 = [[0.0 as Real; 3]; MJ_BOXBOX_MAXVERT];
        let mut buf1 = [[0.0 as Real; 3]; MJ_BOXBOX_MAXVERT];
        for i in 0..3 {
            copy3(&mut buf0[i], &v[i]);
        }
        let mut cur = &mut buf0;
        let mut spare = &mut buf1;
        let mut nj = 3_usize;
        nj = clip_half_plane(nj, &mut cur, &mut spare, ax0, 1.0, size[ax0]);
        nj = clip_half_plane(nj, &mut cur, &mut spare, ax0, -1.0, size[ax0]);
        nj = clip_half_plane(nj, &mut cur, &mut spare, ay0, 1.0, size[ay0]);
        nj = clip_half_plane(nj, &mut cur, &mut spare, ay0, -1.0, size[ay0]);
        nlat[j] = nj;
        if nj == 0 {
            continue;
        }
        lat_clipped[j][..nj].copy_from_slice(&cur[..nj]);

        for si in 0..2 {
            let s: Real = if si == 0 { -1.0 } else { 1.0 };
            let mut gmin = s * cur[0][j];
            for m in 1..nj {
                let val = s * cur[m][j];
                if val < gmin {
                    gmin = val;
                }
            }
            let gap = gmin - size[j];

            // Grazing cores: a prism part clear of its face is not an exit.
            if gap > touch {
                continue;
            }

            let prefer = sat_kind == 2
                && s * sat_axis[j] > 0.99
                && sat_gap < gap + 0.05 * gap.abs() + MJ_MINVAL;
            if gap > mj_max(best_gap, sat_gap) || (prefer && best_gap <= sat_gap) {
                best_gap = gap;
                best_axis = [0.0, 0.0, 0.0];
                best_axis[j] = s;
                best_kind = 0;
                best_j = j;
                best_s = if si == 0 { -1 } else { 1 };
            }
        }
    }

    let nrm = mul_mat_vec3(mat, &best_axis);

    if best_kind == 0 {
        // Box face axis `best_j` with sign `best_s`: vertices of triangle clipped to face prism.
        let ax0 = (best_j + 1) % 3;
        let ay0 = (best_j + 2) % 3;
        let cur = &lat_clipped[best_j];
        let mut accepted = [[0.0 as Real; 2]; MJ_BOXBOX_MAXVERT];
        let mut naccept = 0_usize;
        let dupe2 =
            BOX_TRI_DUPEPS * (size[ax0] * size[ax0] + size[ay0] * size[ay0]) + touch * touch;
        let s_real = i32_to_real(best_s);
        let mut m = 0_usize;
        while m < nlat[best_j] && cnt < max_con {
            let dist = s_real * cur[m][best_j] - size[best_j] - rt;
            if dist > margin {
                m += 1;
                continue;
            }
            let mut slot = cnt;
            for q in 0..naccept {
                let dx = cur[m][ax0] - accepted[q][0];
                let dy = cur[m][ay0] - accepted[q][1];
                if dx * dx + dy * dy <= dupe2 {
                    slot = q;
                    break;
                }
            }
            if slot < cnt {
                if dist >= con[slot].dist {
                    m += 1;
                    continue;
                }
            } else {
                accepted[naccept][0] = cur[m][ax0];
                accepted[naccept][1] = cur[m][ay0];
                naccept += 1;
                cnt += 1;
            }

            con[slot].dist = dist;
            con[slot].pos = mul_mat_vec3(mat, &cur[m]);
            add_to3(&mut con[slot].pos, pos);
            add_to_scl3(&mut con[slot].pos, &nrm, -(rt + dist / 2.0));
            copy3(&mut con[slot].normal, &nrm);
            zero3(&mut con[slot].tangent);
            m += 1;
        }

        // Fallback if the triangle misses the face prism: closest vertex found by the SAT.
        if cnt == 0 && cnt < max_con && best_gap - rt <= margin {
            let dist = best_gap - rt;
            con[cnt].dist = dist;
            con[cnt].pos = add_scl3(&tri[best_imin], &nrm, -(rt + dist / 2.0));
            copy3(&mut con[cnt].normal, &nrm);
            zero3(&mut con[cnt].tangent);
            cnt += 1;
        }
    } else if best_kind == 1 {
        // Triangle plane normal axis: emit box corners projecting inside triangle.
        let plane_d = mj_min(
            dot3(&best_axis, &v[0]),
            mj_min(dot3(&best_axis, &v[1]), dot3(&best_axis, &v[2])),
        );
        let mut hmin = MJ_MAXVAL;
        let mut i = 0_usize;
        while i < 8 && cnt < max_con {
            let corner = [
                if (i & 1) == 0 { -size[0] } else { size[0] },
                if (i & 2) == 0 { -size[1] } else { size[1] },
                if (i & 4) == 0 { -size[2] } else { size[2] },
            ];
            let h = plane_d - dot3(&best_axis, &corner);
            let dist = h - rt;
            if dist > margin {
                i += 1;
                continue;
            }
            let q_proj = add_scl3(&corner, &best_axis, h);
            let w = tri_weights(&q_proj, &v[0], &v[1], &v[2]);
            let mut q = [0.0 as Real; 3];
            for j in 0..3 {
                q[j] = w[0] * v[0][j] + w[1] * v[1][j] + w[2] * v[2][j];
            }
            let dif = sub3(&q_proj, &q);
            if dot3(&dif, &dif) <= touch * touch {
                hmin = mj_min(hmin, h);
                con[cnt].dist = dist;
                let cloc = add_scl3(&corner, &best_axis, dist / 2.0);
                con[cnt].pos = mul_mat_vec3(mat, &cloc);
                add_to3(&mut con[cnt].pos, pos);
                copy3(&mut con[cnt].normal, &nrm);
                zero3(&mut con[cnt].tangent);
                cnt += 1;
            }
            i += 1;
        }

        // Deepest box corner is not under the triangle: add the deepest box point under triangle.
        if cnt < max_con && (cnt == 0 || hmin > best_gap + touch) {
            let mut side = [[0.0 as Real; 3]; 3];
            for k in 0..3 {
                let edge = sub3(&v[(k + 2) % 3], &v[(k + 1) % 3]);
                let opp = sub3(&v[k], &v[(k + 1) % 3]);
                side[k] = cross(&edge, &best_axis);
                if dot3(&side[k], &opp) > 0.0 {
                    side[k] = cross(&best_axis, &edge);
                }
            }

            let mut fj = usize::from(best_axis[1].abs() > best_axis[0].abs() + BOX_TRI_SGNEPS);
            if best_axis[2].abs() > best_axis[fj].abs() + BOX_TRI_SGNEPS {
                fj = 2;
            }
            let mut hdeep = MJ_MAXVAL;
            let mut xdeep: [Real; 3] = [0.0, 0.0, 0.0];
            let mut ndeep = 0_usize;
            for jj in 0..3 {
                let j = (fj + jj) % 3;
                if best_axis[j].abs() <= BOX_TRI_SGNEPS {
                    continue;
                }
                let ja = (j + 1) % 3;
                let jb = (j + 2) % 3;
                let mut buf0 = [[0.0 as Real; 3]; MJ_BOXBOX_MAXVERT];
                let mut buf1 = [[0.0 as Real; 3]; MJ_BOXBOX_MAXVERT];
                let mut cur = &mut buf0;
                let mut spare = &mut buf1;
                for c_idx in 0..4 {
                    cur[c_idx][j] = if best_axis[j] > 0.0 {
                        size[j]
                    } else {
                        -size[j]
                    };
                    cur[c_idx][ja] = if c_idx == 1 || c_idx == 2 {
                        size[ja]
                    } else {
                        -size[ja]
                    };
                    cur[c_idx][jb] = if c_idx >= 2 { size[jb] } else { -size[jb] };
                }
                let mut npoly = 4_usize;
                for k in 0..3 {
                    npoly = clip_plane(npoly, &mut cur, &mut spare, &side[k], &v[(k + 1) % 3]);
                }

                let mut hface = MJ_MAXVAL;
                for m in 0..npoly {
                    hface = mj_min(hface, plane_d - dot3(&best_axis, &cur[m]));
                }
                if hface >= hdeep - touch {
                    continue;
                }
                hdeep = hface;
                ndeep = 0;
                zero3(&mut xdeep);
                for m in 0..npoly {
                    if plane_d - dot3(&best_axis, &cur[m]) <= hdeep + touch {
                        add_to3(&mut xdeep, &cur[m]);
                        ndeep += 1;
                    }
                }
            }

            if ndeep > 0 && hdeep < hmin - touch && hdeep - rt <= margin {
                let scl = 1.0 / usize_to_real(ndeep);
                let dist = hdeep - rt;
                let mut cloc = scl3(&xdeep, scl);
                add_to_scl3(&mut cloc, &best_axis, dist / 2.0);
                con[cnt].dist = dist;
                con[cnt].pos = mul_mat_vec3(mat, &cloc);
                add_to3(&mut con[cnt].pos, pos);
                copy3(&mut con[cnt].normal, &nrm);
                zero3(&mut con[cnt].tangent);
                cnt += 1;
            } else if cnt == 0 && best_gap - rt <= margin {
                // Fallback if no box face is under the triangle: point on triangle closest to
                // deepest box corner.
                let deep = [
                    if best_axis[0] >= 0.0 {
                        size[0]
                    } else {
                        -size[0]
                    },
                    if best_axis[1] >= 0.0 {
                        size[1]
                    } else {
                        -size[1]
                    },
                    if best_axis[2] >= 0.0 {
                        size[2]
                    } else {
                        -size[2]
                    },
                ];
                let w = tri_weights(&deep, &v[0], &v[1], &v[2]);
                let mut q_loc = [0.0 as Real; 3];
                for j in 0..3 {
                    q_loc[j] = w[0] * v[0][j] + w[1] * v[1][j] + w[2] * v[2][j];
                }
                let dist = best_gap - rt;
                con[cnt].dist = dist;
                con[cnt].pos = mul_mat_vec3(mat, &q_loc);
                add_to3(&mut con[cnt].pos, pos);
                add_to_scl3(&mut con[cnt].pos, &nrm, -(rt + dist / 2.0));
                copy3(&mut con[cnt].normal, &nrm);
                zero3(&mut con[cnt].tangent);
                cnt += 1;
            }
        }
    } else {
        // Edge axis: box edge along `best_a` x triangle edge `best_k`.
        let dist = best_gap - rt;
        if dist <= margin && cnt < max_con {
            let a = best_a;
            let b = (a + 1) % 3;
            let c = (a + 2) % 3;
            let sb: Real = if best_axis[b] >= 0.0 { 1.0 } else { -1.0 };
            let sc: Real = if best_axis[c] >= 0.0 { 1.0 } else { -1.0 };
            let mut be0 = [0.0 as Real; 3];
            let mut be1 = [0.0 as Real; 3];
            be0[a] = -size[a];
            be1[a] = size[a];
            be0[b] = sb * size[b];
            be1[b] = sb * size[b];
            be0[c] = sc * size[c];
            be1[c] = sc * size[c];
            let te0 = &v[(best_k + 1) % 3];
            let te1 = &v[(best_k + 2) % 3];
            let mut w = [0.0 as Real; 4];
            let nseg = seg_weights(&mut w, &be0, &be1, te0, te1);
            let ts = if nseg == 2 { (w[1] + w[3]) / 2.0 } else { w[1] };
            let mut q_loc = [0.0 as Real; 3];
            for j in 0..3 {
                q_loc[j] = te0[j] + ts * (te1[j] - te0[j]);
            }
            con[cnt].dist = dist;
            con[cnt].pos = mul_mat_vec3(mat, &q_loc);
            add_to3(&mut con[cnt].pos, pos);
            add_to_scl3(&mut con[cnt].pos, &nrm, -(rt + dist / 2.0));
            copy3(&mut con[cnt].normal, &nrm);
            zero3(&mut con[cnt].tangent);
            cnt += 1;
        }
    }

    cnt
}

/// Closest point to `p` on triangle `(0, u1, u2)` (`triClosest`).
#[inline]
fn tri_closest(p: &[Real; 3], u1: &[Real; 3], u2: &[Real; 3]) -> [Real; 3] {
    const U0: [Real; 3] = [0.0, 0.0, 0.0];
    let w = tri_weights(p, &U0, u1, u2);
    [
        w[1] * u1[0] + w[2] * u2[0],
        w[1] * u1[1] + w[2] * u2[1],
        w[1] * u1[2] + w[2] * u2[2],
    ]
}

/// Write a capsule-triangle pre-contact at capsule-axis point `p` (relative to `t1`) (`capsuleContact`).
#[inline]
fn capsule_contact(
    con: &mut MjPreContact,
    dist: Real,
    p: &[Real; 3],
    nrm: &[Real; 3],
    radius: Real,
    t1: &[Real; 3],
) {
    con.dist = dist;
    con.pos = add_scl3(p, nrm, radius + dist / 2.0);
    add_to3(&mut con.pos, t1);
    copy3(&mut con.normal, nrm);
    zero3(&mut con.tangent);
}

/// Capsule `(pos, mat, size)` vs. inflated triangle `(t1, t2, t3)` with radius `rt` and optional
/// neighbor opposite vertices `nbr` across `Stencil2D` edges (`capsuleTriangle`).
fn capsule_triangle(
    con: &mut [MjPreContact],
    margin: Real,
    pos: &[Real; 3],
    mat: &[Real; 9],
    size: &[Real; 3],
    t1: &[Real; 3],
    t2: &[Real; 3],
    t3: &[Real; 3],
    rt: Real,
    nbr: &[Option<[Real; 3]>; 3],
) -> usize {
    let max_con = con.len().min(MJ_MAXCONPAIR);

    // Work relative to `t1` to preserve precision far from the origin.
    let radius = size[0];
    let len = size[1];
    let rbound = radius + rt + margin;
    let axis = [mat[2], mat[5], mat[8]];
    let rel = sub3(pos, t1);
    let a = add_scl3(&rel, &axis, -len);
    let b = add_scl3(&rel, &axis, len);
    let ab = sub3(&b, &a);

    let u0: [Real; 3] = [0.0, 0.0, 0.0];
    let u1 = sub3(t2, t1);
    let u2 = sub3(t3, t1);
    let vert = [u0, u1, u2];

    // Coordinate scale and relative touching tolerance.
    let uu1 = dot3(&u1, &u1);
    let uu2 = dot3(&u2, &u2);
    let scale2 = mj_max(mj_max(uu1, uu2), mj_max(dot3(&a, &a), dot3(&b, &b)));
    let touch = FLEX_TOUCH_REL * scale2.sqrt();

    // Triangle plane normal and slab early-out.
    let mut nh = cross(&u1, &u2);
    let n2 = dot3(&nh, &nh);
    let valid_tri = n2 > FLEX_PAREPS * uu1 * uu2;
    let mut d1: Real = 0.0;
    let mut d2: Real = 0.0;
    if valid_tri {
        nh = scl3(&nh, 1.0 / n2.sqrt());
        d1 = dot3(&nh, &a);
        d2 = dot3(&nh, &b);
        if mj_min(d1, d2) > rbound || mj_max(d1, d2) < -rbound {
            return 0;
        }
    }

    let ab2 = dot3(&ab, &ab);
    let is_seg = ab2 > MJ_MINVAL;

    // Check whether the capsule axis crosses the triangle interior.
    let mut regime2 = false;
    let mut p_touch = a;
    if valid_tri && is_seg && d1 * d2 < 0.0 {
        let x = add_scl3(&a, &ab, d1 / (d1 - d2));
        let qx = tri_closest(&x, &u1, &u2);
        let dx = sub3(&x, &qx);
        if dot3(&dx, &dx) <= touch * touch {
            regime2 = true;
            copy3(&mut p_touch, &x);
        }
    }

    // Regime 1: closest-feature contacts when core shapes are separated.
    let mut cnt = 0_usize;
    if !regime2 {
        let range = mj_max(rbound, touch);
        let range2 = range * range;

        // Capsule endpoints against triangle (a zero-length capsule has a single end cap).
        let ends = [a, b];
        let n_ends = if is_seg { 2 } else { 1 };
        for end_i in &ends[..n_ends] {
            let q = tri_closest(end_i, &u1, &u2);
            let mut dif = sub3(&q, end_i);
            if dot3(&dif, &dif) > range2 {
                continue;
            }
            let dst = normalize3(&mut dif);
            if dst <= touch && valid_tri {
                regime2 = true;
                copy3(&mut p_touch, end_i);
                break;
            }
            if dst <= rbound && cnt < max_con {
                capsule_contact(&mut con[cnt], dst - radius - rt, end_i, &dif, radius, t1);
                cnt += 1;
            }
        }

        // Triangle vertices and edges against open capsule shaft.
        if is_seg && !regime2 {
            for vert_i in &vert {
                let mut vec = sub3(vert_i, &a);
                let t = dot3(&vec, &ab) / ab2;
                if t <= MJ_MINVAL || t >= 1.0 - MJ_MINVAL {
                    continue;
                }
                let closest = add_scl3(&a, &ab, t);
                vec = sub3(vert_i, &closest);
                if dot3(&vec, &vec) > range2 {
                    continue;
                }
                let dst = normalize3(&mut vec);
                if dst <= touch && valid_tri {
                    regime2 = true;
                    copy3(&mut p_touch, &closest);
                    break;
                }
                if dst > rbound || cnt >= max_con {
                    continue;
                }
                con[cnt].dist = dst - radius - rt;
                copy3(&mut con[cnt].normal, &vec);
                zero3(&mut con[cnt].tangent);
                con[cnt].pos = add3(&closest, vert_i);
                add_to_scl3(&mut con[cnt].pos, &vec, radius - rt);
                con[cnt].pos = scl3(&con[cnt].pos, 0.5);
                add_to3(&mut con[cnt].pos, t1);
                cnt += 1;
            }

            // Stencil2D edge `k` connects `vert[(k+1)%3]` and `vert[(k+2)%3]`, opposite `vert[k]`.
            let mut k = 0_usize;
            while k < 3 && !regime2 {
                let c = &vert[(k + 1) % 3];
                let e = &vert[(k + 2) % 3];
                let mut w = [0.0 as Real; 4];
                let n = seg_weights(&mut w, &a, &b, c, e);
                if n != 1
                    || w[0] <= MJ_MINVAL
                    || w[0] >= 1.0 - MJ_MINVAL
                    || w[1] <= MJ_MINVAL
                    || w[1] >= 1.0 - MJ_MINVAL
                {
                    k += 1;
                    continue;
                }
                let p = add_scl3(&a, &ab, w[0]);
                let mut q = [0.0 as Real; 3];
                for j in 0..3 {
                    q[j] = c[j] + w[1] * (e[j] - c[j]);
                }
                let mut dif = sub3(&q, &p);
                if dot3(&dif, &dif) > range2 {
                    k += 1;
                    continue;
                }
                let dst = normalize3(&mut dif);

                // Skip interior edge pushed from the neighbor triangle's side when crossing plane.
                if dst > touch
                    && let Some(ref nbr_k) = nbr[k]
                    && valid_tri
                    && d1 * d2 <= 0.0
                {
                    let mut onbr = sub3(nbr_k, t1);
                    sub_from3(&mut onbr, &q);
                    if dot3(&dif, &onbr) < 0.0 {
                        k += 1;
                        continue;
                    }
                }
                if dst <= touch && valid_tri {
                    regime2 = true;
                    copy3(&mut p_touch, &p);
                    break;
                }
                if dst > rbound || cnt >= max_con {
                    k += 1;
                    continue;
                }
                con[cnt].dist = dst - radius - rt;
                copy3(&mut con[cnt].normal, &dif);
                zero3(&mut con[cnt].tangent);
                con[cnt].pos = add3(&p, &q);
                add_to_scl3(&mut con[cnt].pos, &dif, radius - rt);
                con[cnt].pos = scl3(&con[cnt].pos, 0.5);
                add_to3(&mut con[cnt].pos, t1);
                cnt += 1;
                k += 1;
            }
        }

        if !regime2 {
            return cnt;
        }
        cnt = 0;
    }

    // Regime 2: minimum translation over the triangle normal and boundary edge axes.
    let depth_pos = mj_max(d1, d2);
    let depth_neg = -mj_min(d1, d2);
    let mut best_depth: Real;
    let mut nrm: [Real; 3];
    let near_end_is_a: bool;
    if depth_neg <= depth_pos {
        best_depth = depth_neg;
        nrm = scl3(&nh, -1.0);
        near_end_is_a = d1 <= d2;
    } else {
        best_depth = depth_pos;
        nrm = nh;
        near_end_is_a = d1 >= d2;
    }

    // Boundary edge axes: `ab x edge_k` (only boundary edges are valid exits of a cloth mesh).
    let mut win_edge: Option<usize> = None;
    let face_depth = best_depth;
    if is_seg {
        for k in 0..3 {
            if nbr[k].is_some() {
                continue;
            }
            let c = &vert[(k + 1) % 3];
            let e = &vert[(k + 2) % 3];
            let opp = &vert[k];
            let ed = sub3(e, c);
            let mut ax = cross(&ab, &ed);
            let ax2 = dot3(&ax, &ax);
            if ax2 <= FLEX_PAREPS * ab2 * dot3(&ed, &ed) {
                continue;
            }
            ax = scl3(&ax, 1.0 / ax2.sqrt());
            let oc = sub3(opp, c);
            if dot3(&ax, &oc) < 0.0 {
                ax = scl3(&ax, -1.0);
            }
            let s_max = mj_max(dot3(&ax, &a), dot3(&ax, &b));
            let t_min = mj_min(dot3(&ax, &u0), mj_min(dot3(&ax, &u1), dot3(&ax, &u2)));
            let dk = s_max - t_min;
            let bias: Real = if dot3(&ax, &nh).abs() > 0.99 {
                0.05
            } else {
                FLEX_EDGEBIAS
            };
            if dk < face_depth - mj_max(bias * face_depth.abs(), touch) && dk < best_depth {
                best_depth = dk;
                nrm = ax;
                win_edge = Some(k);
            }
        }
    }

    // Coplanar regime-2 exit along +-N: emit end caps projecting onto triangle, or `p_touch`.
    let dist = -best_depth - radius - rt;
    if win_edge.is_none() && (d1 - d2).abs() <= touch {
        if dist <= margin {
            let ends = [a, b];
            let n_ends = if is_seg { 2 } else { 1 };
            let mut nend = 0_usize;
            for end_i in &ends[..n_ends] {
                let q = tri_closest(end_i, &u1, &u2);
                let mut dif = sub3(&q, end_i);
                let d_nh = dot3(&dif, &nh);
                add_to_scl3(&mut dif, &nh, -d_nh);
                if dot3(&dif, &dif) <= touch * touch && cnt < max_con {
                    capsule_contact(&mut con[cnt], dist, end_i, &nrm, radius, t1);
                    cnt += 1;
                    nend += 1;
                }
            }
            if nend == 0 && cnt < max_con {
                capsule_contact(&mut con[cnt], dist, &p_touch, &nrm, radius, t1);
                cnt += 1;
            }
        }
        return cnt;
    }

    // Compute regime-2 witness on capsule axis.
    let p = if let Some(we) = win_edge {
        let c = &vert[(we + 1) % 3];
        let e = &vert[(we + 2) % 3];
        let mut w = [0.0 as Real; 4];
        let n = seg_weights(&mut w, &a, &b, c, e);
        let s = if n == 2 { (w[0] + w[2]) / 2.0 } else { w[0] };
        add_scl3(&a, &ab, s)
    } else if near_end_is_a {
        a
    } else {
        b
    };

    if dist <= margin && cnt < max_con {
        capsule_contact(&mut con[cnt], dist, &p, &nrm, radius, t1);
        cnt += 1;
    }

    // When exiting along +-N, keep the other end cap if it lies on the valid side.
    if win_edge.is_none() && is_seg && cnt < max_con {
        let other = if near_end_is_a { &b } else { &a };
        let q = tri_closest(other, &u1, &u2);
        let mut dif = sub3(&q, other);
        let dst = normalize3(&mut dif);
        if dst <= touch {
            copy3(&mut dif, &nrm);
        }
        if dst <= rbound && dot3(&dif, &nrm) > 0.0 {
            capsule_contact(&mut con[cnt], dst - radius - rt, other, &dif, radius, t1);
            cnt += 1;
        }
    }

    cnt
}

// ------------------------------ 3D Tetrahedron Narrowphase ------------------------------

/// Outward unit normals `nrm` and plane offsets `off` of the 4 faces of tetrahedron `v`, returning
/// `false` when the tetrahedron is nearly flat (`tetFaces`).
fn tet_faces(nrm: &mut [[Real; 3]; 4], off: &mut [Real; 4], v: &[[Real; 3]; 4]) -> bool {
    let e1 = sub3(&v[1], &v[0]);
    let e2 = sub3(&v[2], &v[0]);
    let e3 = sub3(&v[3], &v[0]);
    let e12 = cross(&e1, &e2);
    let vol6 = dot3(&e12, &e3);
    if vol6.abs() <= TET_FLAT * norm3(&e1) * norm3(&e2) * norm3(&e3) {
        return false;
    }

    for i in 0..4 {
        let a = &v[(i + 1) % 4];
        let ab = sub3(&v[(i + 2) % 4], a);
        let ac = sub3(&v[(i + 3) % 4], a);
        let ai = sub3(&v[i], a);
        nrm[i] = cross(&ab, &ac);
        normalize3(&mut nrm[i]);
        if dot3(&nrm[i], &ai) > 0.0 {
            nrm[i] = scl3(&nrm[i], -1.0);
        }
        off[i] = dot3(&nrm[i], a);
    }
    true
}

/// Closest points `p` on segment `AB` and `q` on triangle `t`, assuming `AB` does not cross `t`;
/// returns squared distance and exact-normal feature tag (`1` for triangle interior, `2 + i` for
/// edge `t[i]..t[(i+1)%3]` interior, `0` otherwise) (`segTriangle`).
#[allow(clippy::float_cmp)]
fn seg_triangle(
    p: &mut [Real; 3],
    q: &mut [Real; 3],
    feature: &mut usize,
    a: &[Real; 3],
    b: &[Real; 3],
    t: &[[Real; 3]; 3],
) -> Real {
    let mut best = MJ_MAXVAL;
    let ab = sub3(b, a);
    *feature = 0;

    // Segment endpoints vs. triangle (`1` point for a zero-length sphere segment).
    let point = ab[0] == 0.0 && ab[1] == 0.0 && ab[2] == 0.0;
    let end = [*a, *b];
    let n_end = if point { 1 } else { 2 };
    for end_i in &end[..n_end] {
        let tw = tri_weights(end_i, &t[0], &t[1], &t[2]);
        let mut y = [0.0 as Real; 3];
        for k in 0..3 {
            y[k] = tw[0] * t[0][k] + tw[1] * t[1][k] + tw[2] * t[2][k];
        }
        let dif = sub3(&y, end_i);
        let dist2 = dot3(&dif, &dif);
        if dist2 < best {
            best = dist2;
            copy3(p, end_i);
            copy3(q, &y);
            *feature = usize::from(tw[0] > 0.0 && tw[1] > 0.0 && tw[2] > 0.0);
        }
    }

    if point {
        return best;
    }

    for i in 0..3 {
        let c = &t[i];
        let e = &t[(i + 1) % 3];
        let mut w = [0.0 as Real; 4];
        let n = seg_weights(&mut w, a, b, c, e);
        for j in 0..n {
            let x = add_scl3(a, &ab, w[2 * j]);
            let mut y = [0.0 as Real; 3];
            for k in 0..3 {
                y[k] = c[k] + w[2 * j + 1] * (e[k] - c[k]);
            }
            let dif = sub3(&y, &x);
            let dist2 = dot3(&dif, &dif);
            if dist2 < best {
                best = dist2;
                copy3(p, &x);
                copy3(q, &y);
                let interior = n == 1 && w[0] > 0.0 && w[0] < 1.0 && w[1] > 0.0 && w[1] < 1.0;
                *feature = if interior { 2 + i } else { 0 };
            }
        }
    }

    best
}

/// Minimum translation of segment `AB` out of tetrahedron `v` over face normals and `AB x edge`
/// cross-product separating axes (`tetSepAxis`).
fn tet_sep_axis(
    nrm: &mut [Real; 3],
    edge: &mut Option<usize>,
    a: &[Real; 3],
    b: &[Real; 3],
    v: &[[Real; 3]; 4],
    fnrm: &[[Real; 3]; 4],
    sa: &[Real; 4],
    sb: &[Real; 4],
) -> Real {
    let mut depth = MJ_MAXVAL;
    let ab = sub3(b, a);
    *edge = None;

    // Face normals, translating out through face `i`.
    for i in 0..4 {
        let depth_i = -mj_min(sa[i], sb[i]);
        if depth_i < depth {
            depth = depth_i;
            *nrm = scl3(&fnrm[i], -1.0);
        }
    }

    // Segment x edges, skipping near-parallel pairs covered by face normals.
    for (k, &[e0, e1]) in TET_EDGE.iter().enumerate() {
        let e = sub3(&v[e1], &v[e0]);
        let mut axis = cross(&ab, &e);
        let norm2 = dot3(&axis, &axis);
        if norm2 <= MJ_MINVAL * dot3(&ab, &ab) * dot3(&e, &e) {
            continue;
        }
        axis = scl3(&axis, 1.0 / norm2.sqrt());

        let proja = dot3(&axis, a);
        let projb = dot3(&axis, b);
        let smin = mj_min(proja, projb);
        let smax = mj_max(proja, projb);
        let mut tmin = MJ_MAXVAL;
        let mut tmax = -MJ_MAXVAL;
        for vi in v {
            let proj = dot3(&axis, vi);
            tmin = mj_min(tmin, proj);
            tmax = mj_max(tmax, proj);
        }
        if tmax - smin < depth {
            depth = tmax - smin;
            *nrm = scl3(&axis, -1.0);
            *edge = Some(k);
        }
        if smax - tmin < depth {
            depth = smax - tmin;
            copy3(nrm, &axis);
            *edge = Some(k);
        }
    }

    depth
}

/// Analytic capsule (segment `pa..pb` with radius `r`, or sphere when `pa == pb`) vs. tetrahedron
/// `vert` with radius `rt` (`capsuleTetrahedron`).
///
/// Returns `Some(0 | 1)` for valid tetrahedra, or `None` when the tetrahedron is degenerate so the
/// caller falls back to `sub_convex_elem`.
fn capsule_tetrahedron(
    con: &mut [MjPreContact],
    margin: Real,
    pa: &[Real; 3],
    pb: &[Real; 3],
    r: Real,
    vert: &[[Real; 3]; 4],
    rt: Real,
) -> Option<usize> {
    // Work relative to `vert[0]` to limit rounding at large coordinates.
    let v = [
        sub3(&vert[0], &vert[0]),
        sub3(&vert[1], &vert[0]),
        sub3(&vert[2], &vert[0]),
        sub3(&vert[3], &vert[0]),
    ];
    let a = sub3(pa, &vert[0]);
    let b = sub3(pb, &vert[0]);

    let mut fnrm = [[0.0 as Real; 3]; 4];
    let mut foff = [0.0 as Real; 4];
    if !tet_faces(&mut fnrm, &mut foff, &v) {
        return None;
    }

    // Signed distances of `a` and `b` to the faces; clip `AB` to the tetrahedron.
    let mut sa = [0.0 as Real; 4];
    let mut sb = [0.0 as Real; 4];
    let mut t0: Real = 0.0;
    let mut t1: Real = 1.0;
    for i in 0..4 {
        sa[i] = dot3(&fnrm[i], &a) - foff[i];
        sb[i] = dot3(&fnrm[i], &b) - foff[i];
        if sa[i] > 0.0 && sb[i] > 0.0 {
            t0 = 1.0;
            t1 = 0.0;
        } else if sa[i] > 0.0 {
            t0 = mj_max(t0, sa[i] / (sa[i] - sb[i]));
        } else if sb[i] > 0.0 {
            t1 = mj_min(t1, sa[i] / (sa[i] - sb[i]));
        }
    }

    let dist: Real;
    let mut nrm: [Real; 3] = [0.0, 0.0, 0.0];
    let mut p = a;
    let ab = sub3(&b, &a);

    if t0 > t1 {
        // Separated: closest points between segment and outer-facing tetrahedron faces.
        let mut dist2 = MJ_MAXVAL;
        let mut q: [Real; 3] = [0.0, 0.0, 0.0];
        let mut face = 0_usize;
        let mut feature = 0_usize;
        for i in 0..4 {
            if sa[i] <= 0.0 && sb[i] <= 0.0 {
                continue;
            }
            let t = [v[(i + 1) % 4], v[(i + 2) % 4], v[(i + 3) % 4]];
            let mut pi = [0.0 as Real; 3];
            let mut qi = [0.0 as Real; 3];
            let mut fi = 0_usize;
            let di2 = seg_triangle(&mut pi, &mut qi, &mut fi, &a, &b, &t);
            if di2 < dist2 {
                dist2 = di2;
                face = i;
                feature = fi;
                copy3(&mut p, &pi);
                copy3(&mut q, &qi);
            }
        }
        dist = dist2.sqrt();

        match feature.cmp(&1) {
            core::cmp::Ordering::Equal => {
                // `q` inside the face: face normal.
                nrm = scl3(&fnrm[face], -1.0);
            }
            core::cmp::Ordering::Greater => {
                // `q` inside an edge and `p` inside the segment: cross product toward centroid.
                let j = feature - 2;
                let c = &v[(face + 1 + j) % 4];
                let e = &v[(face + 1 + (j + 1) % 3) % 4];
                let ce = sub3(e, c);
                nrm = cross(&ab, &ce);
                normalize3(&mut nrm);
                let mut cen = [0.0 as Real; 3];
                for k in 0..3 {
                    cen[k] = (v[0][k] + v[1][k] + v[2][k] + v[3][k]) / 4.0 - q[k];
                }
                if dot3(&nrm, &cen) < 0.0 {
                    nrm = scl3(&nrm, -1.0);
                }
            }
            core::cmp::Ordering::Less => {
                // Vertex or edge end: direction between closest points, or separating axis if touching.
                let scale2 = mj_max(
                    mj_max(dot3(&v[1], &v[1]), dot3(&v[2], &v[2])),
                    mj_max(dot3(&v[3], &v[3]), mj_max(dot3(&a, &a), dot3(&b, &b))),
                );
                if dist2 > FLEX_TOUCH_REL * FLEX_TOUCH_REL * scale2 {
                    nrm = sub3(&q, &p);
                    nrm = scl3(&nrm, 1.0 / dist);
                } else {
                    let mut edge = None;
                    let _ = tet_sep_axis(&mut nrm, &mut edge, &a, &b, &v, &fnrm, &sa, &sb);
                }
            }
        }
    } else {
        // Intersecting: minimum translation over the separating axes.
        let mut edge = None;
        dist = -tet_sep_axis(&mut nrm, &mut edge, &a, &b, &v, &fnrm, &sa, &sb);

        if let Some(ek) = edge {
            let mut w = [0.0 as Real; 4];
            let n = seg_weights(&mut w, &a, &b, &v[TET_EDGE[ek][0]], &v[TET_EDGE[ek][1]]);
            p = add_scl3(&a, &ab, if n == 2 { (w[0] + w[2]) / 2.0 } else { w[0] });
        } else {
            let da = dot3(&nrm, &a);
            let db = dot3(&nrm, &b);
            if da > db {
                copy3(&mut p, &a);
            } else if db > da {
                copy3(&mut p, &b);
            } else {
                p = add_scl3(&a, &ab, (t0 + t1) / 2.0);
            }
        }
    }

    // Construct contact.
    let cdist = dist - r - rt;
    if cdist >= margin || con.is_empty() {
        return Some(0);
    }
    con[0].dist = cdist;
    con[0].pos = add_scl3(&p, &nrm, r + cdist / 2.0);
    add_to3(&mut con[0].pos, &vert[0]);
    copy3(&mut con[0].normal, &nrm);
    zero3(&mut con[0].tangent);
    Some(1)
}

// ------------------------------ Midphase & Capsule Helpers ------------------------------

/// Filter contact using a sphere-as-box AABB test (`filterSphereBox`).
#[inline]
fn filter_sphere_box(s: &[Real; 3], bound: Real, aabb: &[Real; 6]) -> bool {
    if s[0] + bound < aabb[0] - aabb[3] {
        return true;
    }
    if s[1] + bound < aabb[1] - aabb[4] {
        return true;
    }
    if s[2] + bound < aabb[2] - aabb[5] {
        return true;
    }
    if s[0] - bound > aabb[0] + aabb[3] {
        return true;
    }
    if s[1] - bound > aabb[1] + aabb[4] {
        return true;
    }
    if s[2] - bound > aabb[2] + aabb[5] {
        return true;
    }
    false
}

/// Filter contact between two global `(center, halfsize)` AABBs (`filterBox`).
#[inline]
fn filter_box(aabb1: &[Real; 6], aabb2: &[Real; 6], margin: Real) -> bool {
    if aabb1[0] + aabb1[3] + margin < aabb2[0] - aabb2[3] {
        return true;
    }
    if aabb1[1] + aabb1[4] + margin < aabb2[1] - aabb2[4] {
        return true;
    }
    if aabb1[2] + aabb1[5] + margin < aabb2[2] - aabb2[5] {
        return true;
    }
    if aabb2[0] + aabb2[3] + margin < aabb1[0] - aabb1[3] {
        return true;
    }
    if aabb2[1] + aabb2[4] + margin < aabb1[1] - aabb1[4] {
        return true;
    }
    if aabb2[2] + aabb2[5] + margin < aabb1[2] - aabb1[5] {
        return true;
    }
    false
}

/// Construct a capsule `(pos, mat, size)` from two vertices of 1D flex `f` (`makeCapsule`).
fn make_capsule(
    model: &MjModel,
    data: &MjData,
    f: usize,
    vid0: i32,
    vid1: i32,
) -> ([Real; 3], [Real; 9], [Real; 3]) {
    let vadr = idx(model.flex_vertadr[f]);
    let v1 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(vid0)));
    let v2 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(vid1)));

    let mut dif = [v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]];
    let size = [model.flex_radius[f], normalize3(&mut dif) / 2.0, 0.0];

    let pos = scl3(&add3(&v1, &v2), 0.5);
    let quat = quat_z_2_vec(&dif);
    let mat = quat_2_mat(&quat);
    (pos, mat, size)
}

// ------------------------------ Public Flex Collision Entry Points ------------------------------

/// Collide plane geom `g` against all vertices (or box-section 1D DER rod cross-sections) of flex
/// `f`, recording participating flex-local vertex indices in `vert` (`mjc_PlaneFlex`).
pub fn plane_flex(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    vert: &mut [i32],
    g: usize,
    f: usize,
    margin: Real,
) -> usize {
    let cap = con.len().min(vert.len());
    let radius = model.flex_radius[f];
    let pos = slice3(&data.geom_xpos, 3 * g);
    let mat = slice9(&data.geom_xmat, 9 * g);
    let normal = [mat[2], mat[5], mat[8]];

    let flex_vertnum = idx(model.flex_vertnum[f]);
    let elemnum = model.flex_elemnum[f];
    let box_opt = if elemnum > 0 {
        rod_box_size(model, f)
    } else {
        None
    };
    let bound = if let Some(ref box_sz) = box_opt {
        norm(box_sz)
    } else {
        radius
    };

    let vadr = idx(model.flex_vertadr[f]);
    let mut ncon = 0_usize;
    for i in 0..flex_vertnum {
        if ncon >= cap {
            break;
        }
        let v = slice3(&data.flexvert_xpos, 3 * (vadr + i));

        // Distance from plane to vertex.
        let dif = [v[0] - pos[0], v[1] - pos[1], v[2] - pos[2]];
        let dist = dot3(&dif, &normal);

        // Quick reject by bounding radius.
        if dist > margin + bound {
            continue;
        }

        if let Some(box_sz) = box_opt {
            let vi = to_i32(i);
            let mut bpos = [0.0 as Real; 3];
            let mut em = [0.0 as Real; 9];
            let mut bsize = [0.0 as Real; 3];
            if let Some(e) = rod_vert_elem(model, f, vi)
                && rod_box_elem(model, data, f, e, &mut bpos, &mut em, &mut bsize)
            {
                let m1 = [em[0], em[3], em[6]];
                let m2 = [em[1], em[4], em[7]];
                let n1 = dot3(&normal, &m1);
                let n2 = dot3(&normal, &m2);
                let s1: Real = if n1 >= 0.0 { -1.0 } else { 1.0 };
                let s2: Real = if n2 >= 0.0 { -1.0 } else { 1.0 };
                let mut c1 = [s1 * box_sz[0], s1 * box_sz[0]];
                let mut c2 = [s2 * box_sz[1], s2 * box_sz[1]];
                if box_sz[0] * n1.abs() <= box_sz[1] * n2.abs() {
                    c1[1] = -c1[0];
                } else {
                    c2[1] = -c2[0];
                }
                for k in 0..2 {
                    if ncon >= cap {
                        break;
                    }
                    let mut corner = [0.0 as Real; 3];
                    for r in 0..3 {
                        corner[r] = c1[k] * m1[r] + c2[k] * m2[r];
                    }
                    let ldist = dot3(&corner, &normal);
                    if dist + ldist > margin || (k == 1 && ldist > 0.0) {
                        continue;
                    }
                    con[ncon].dist = dist + ldist;
                    con[ncon].pos = add3(&v, &corner);
                    add_to_scl3(&mut con[ncon].pos, &normal, -con[ncon].dist / 2.0);
                    copy3(&mut con[ncon].normal, &normal);
                    zero3(&mut con[ncon].tangent);
                    vert[ncon] = vi;
                    ncon += 1;
                }
                continue;
            }
        }

        // No contact.
        if dist > margin + radius {
            continue;
        }

        // Create contact.
        con[ncon].dist = dist - radius;
        con[ncon].pos = add_scl3(&v, &normal, -con[ncon].dist / 2.0 - radius);
        copy3(&mut con[ncon].normal, &normal);
        zero3(&mut con[ncon].tangent);
        vert[ncon] = to_i32(i);
        ncon += 1;
    }
    ncon
}

/// Collide geom `g` (or heightfield prism sub-geom `sub_g >= 0`) against element `e` of flex `f`,
/// returning the number of contacts written into `con` (`mjc_SubGeomElem`).
pub fn sub_geom_elem(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    g: usize,
    sub_g: i32,
    f: usize,
    e: usize,
    margin: Real,
) -> usize {
    let dim = idx(model.flex_dim[f]);
    let gtype = GeomType::try_from(model.geom_type[g]).ok();

    // Bounding sphere test: only when midphase is disabled.
    if model_disabled(model, DisableFlags::MIDPHASE) {
        let eglobal = idx(model.flex_elemadr[f]) + e;
        let gpos = slice3(&data.geom_xpos, 3 * g);
        let eaabb = slice6(&data.flexelem_aabb, 6 * eglobal);
        if filter_sphere_box(&gpos, model.geom_rbound[g] + margin, &eaabb) {
            return 0;
        }
    }

    // Skip if element has vertices on the same body as geom.
    let b = model.geom_bodyid[g];
    let ebase = idx(model.flex_elemdataadr[f]) + e * (dim + 1);
    let vadr = idx(model.flex_vertadr[f]);
    let mut edata = [0_i32; 4];
    for i in 0..=dim {
        edata[i] = model.flex_elem[ebase + i];
        if b >= 0 && b == model.flex_vertbodyid[vadr + idx(edata[i])] {
            return 0;
        }
    }

    // Sphere / capsule / box vs. 1D element (box or capsule).
    if dim == 1
        && matches!(
            gtype,
            Some(GeomType::Sphere | GeomType::Capsule | GeomType::Box)
        )
    {
        let gpos = slice3(&data.geom_xpos, 3 * g);
        let gmat = slice9(&data.geom_xmat, 9 * g);
        let gsize = slice3(&model.geom_size, 3 * g);

        let mut bpos = [0.0 as Real; 3];
        let mut bmat = [0.0 as Real; 9];
        let mut bsize = [0.0 as Real; 3];
        if rod_box_elem(model, data, f, e, &mut bpos, &mut bmat, &mut bsize) {
            return match gtype {
                Some(GeomType::Sphere) => {
                    raw_sphere_box(con, margin, &gpos, &gmat, &gsize, &bpos, &bmat, &bsize)
                }
                Some(GeomType::Capsule) => {
                    raw_capsule_box(con, margin, &gpos, &gmat, &gsize, &bpos, &bmat, &bsize)
                }
                Some(GeomType::Box) => {
                    raw_box_box(con, margin, &gpos, &gmat, &gsize, &bpos, &bmat, &bsize)
                }
                _ => 0,
            };
        }

        let (pos, mat, size) = make_capsule(model, data, f, edata[0], edata[1]);
        match gtype {
            Some(GeomType::Sphere) => {
                raw_sphere_capsule(con, margin, &gpos, &gmat, &gsize, &pos, &mat, &size)
            }
            Some(GeomType::Capsule) => {
                raw_capsule_capsule(con, margin, &gpos, &gmat, &gsize, &pos, &mat, &size)
            }
            Some(GeomType::Box) => {
                let ncon = raw_capsule_box(con, margin, &pos, &mat, &size, &gpos, &gmat, &gsize);
                for c in &mut con[..ncon] {
                    c.normal = scl3(&c.normal, -1.0);
                }
                ncon
            }
            _ => 0,
        }
    } else if gtype == Some(GeomType::Sphere) && dim == 2 {
        // Sphere vs. triangle.
        let gpos = slice3(&data.geom_xpos, 3 * g);
        let rs = model.geom_size[3 * g];
        let t1 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[0])));
        let t2 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[1])));
        let t3 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[2])));
        sphere_triangle(con, margin, &gpos, rs, &t1, &t2, &t3, model.flex_radius[f])
    } else if gtype == Some(GeomType::Box) && dim == 2 {
        // Box vs. triangle.
        let gpos = slice3(&data.geom_xpos, 3 * g);
        let gmat = slice9(&data.geom_xmat, 9 * g);
        let gsize = slice3(&model.geom_size, 3 * g);
        let t1 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[0])));
        let t2 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[1])));
        let t3 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[2])));
        let nbr = tri_neighbors(model, &data.flexvert_xpos, vadr, f, e, &edata);
        box_triangle(
            con,
            margin,
            &gpos,
            &gmat,
            &gsize,
            &t1,
            &t2,
            &t3,
            model.flex_radius[f],
            &nbr,
        )
    } else if gtype == Some(GeomType::Capsule) && dim == 2 {
        // Capsule vs. triangle.
        let gpos = slice3(&data.geom_xpos, 3 * g);
        let gmat = slice9(&data.geom_xmat, 9 * g);
        let gsize = slice3(&model.geom_size, 3 * g);
        let t1 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[0])));
        let t2 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[1])));
        let t3 = slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[2])));
        let nbr = tri_neighbors(model, &data.flexvert_xpos, vadr, f, e, &edata);
        capsule_triangle(
            con,
            margin,
            &gpos,
            &gmat,
            &gsize,
            &t1,
            &t2,
            &t3,
            model.flex_radius[f],
            &nbr,
        )
    } else if dim == 3 && matches!(gtype, Some(GeomType::Sphere | GeomType::Capsule)) {
        // Sphere / capsule vs. tetrahedron.
        let v = [
            slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[0]))),
            slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[1]))),
            slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[2]))),
            slice3(&data.flexvert_xpos, 3 * (vadr + idx(edata[3]))),
        ];
        let gpos = slice3(&data.geom_xpos, 3 * g);
        let gmat = slice9(&data.geom_xmat, 9 * g);
        let gsize = slice3(&model.geom_size, 3 * g);
        let len = if gtype == Some(GeomType::Capsule) {
            gsize[1]
        } else {
            0.0
        };
        let axis = [gmat[2], gmat[5], gmat[8]];
        let p1 = add_scl3(&gpos, &axis, -len);
        let p2 = add_scl3(&gpos, &axis, len);

        if let Some(ncon) =
            capsule_tetrahedron(con, margin, &p1, &p2, gsize[0], &v, model.flex_radius[f])
        {
            ncon
        } else {
            sub_convex_elem(
                model,
                data,
                con,
                to_i32(g),
                sub_g,
                -1,
                -1,
                -1,
                to_i32(f),
                to_i32(e),
                margin,
            )
        }
    } else {
        // General geom vs. elem.
        sub_convex_elem(
            model,
            data,
            con,
            to_i32(g),
            sub_g,
            -1,
            -1,
            -1,
            to_i32(f),
            to_i32(e),
            margin,
        )
    }
}

/// Per-axis `[lo, hi]` range of interpolation grid cells containing flex-local vertex `v` of flex
/// `f` (`mjc_vertCellRange`).
///
/// Vertices within `1e-6` cell widths of an internal cell boundary belong to both adjacent cells;
/// vertices falling in a pruned/empty cell return the active cell that extrapolates `v`.
#[must_use]
pub fn vert_cell_range(model: &MjModel, f: usize, v: usize) -> ([i32; 3], [i32; 3]) {
    let gv = idx(model.flex_vertadr[f]) + v;
    let coord = slice3(&model.flex_vert0, 3 * gv);
    let cellnum = [
        model.flex_cellnum[3 * f],
        model.flex_cellnum[3 * f + 1],
        model.flex_cellnum[3 * f + 2],
    ];
    let cell = model.flex_vertcell[gv];
    if cell >= 0 {
        let (cx, cy, cz) = (cellnum[0], cellnum[1], cellnum[2]);
        let ci = mj_max_i32(
            0,
            mj_min_i32(cx - 1, floor_to_i32(coord[0] * i32_to_real(cx))),
        );
        let cj = mj_max_i32(
            0,
            mj_min_i32(cy - 1, floor_to_i32(coord[1] * i32_to_real(cy))),
        );
        let ck = mj_max_i32(
            0,
            mj_min_i32(cz - 1, floor_to_i32(coord[2] * i32_to_real(cz))),
        );
        if cell != ci * cy * cz + cj * cz + ck {
            let c_lo = [cell / (cy * cz), (cell / cz) % cy, cell % cz];
            return (c_lo, c_lo);
        }
    }

    let mut lo = [0_i32; 3];
    let mut hi = [0_i32; 3];
    for i in 0..3 {
        let u = coord[i] * i32_to_real(cellnum[i]);
        let eps = f64_to_real(1e-6_f64 * f64::from(cellnum[i]));
        lo[i] = mj_max_i32(0, mj_min_i32(cellnum[i] - 1, floor_to_i32(u - eps)));
        hi[i] = mj_max_i32(0, mj_min_i32(cellnum[i] - 1, floor_to_i32(u + eps)));
    }
    (lo, hi)
}

/// True when cell ranges `[lo1, hi1]` and `[lo2, hi2]` are within distance `1` along every axis
/// (`mjc_cellRangeShared`).
#[inline]
#[must_use]
pub const fn cell_range_shared(
    lo1: &[i32; 3],
    hi1: &[i32; 3],
    lo2: &[i32; 3],
    hi2: &[i32; 3],
) -> bool {
    lo2[0] - hi1[0] <= 1
        && lo1[0] - hi2[0] <= 1
        && lo2[1] - hi1[1] <= 1
        && lo1[1] - hi2[1] <= 1
        && lo2[2] - hi1[2] <= 1
        && lo1[2] - hi2[2] <= 1
}

/// True when elements `e1` and `e2` of flex `f` share a driving node of its volumetric
/// interpolation grid or shrink-wrapped shell cage (`mjc_elemSharedNode`).
#[must_use]
pub fn elem_shared_node(model: &MjModel, f: usize, e1: usize, e2: usize) -> bool {
    let interp = model.flex_interp[f];
    if interp == 0 {
        return false;
    }

    let dim = idx(model.flex_dim[f]);
    let ebase = idx(model.flex_elemdataadr[f]);
    let edata1 = &model.flex_elem[ebase + e1 * (dim + 1)..=ebase + e1 * (dim + 1) + dim];
    let edata2 = &model.flex_elem[ebase + e2 * (dim + 1)..=ebase + e2 * (dim + 1) + dim];

    if interp < 0 {
        // Shell cage mode: shared primary cage triangle node between vertices of `e1` and `e2`.
        let vn_base = 4 * idx(model.flex_cagevertadr[f]);
        for &v1 in edata1 {
            let n1_base = vn_base + 4 * idx(v1);
            let n1 = &model.flex_vertnode[n1_base..n1_base + 3];
            for &v2 in edata2 {
                let n2_base = vn_base + 4 * idx(v2);
                let n2_0 = model.flex_vertnode[n2_base];
                let n2_1 = model.flex_vertnode[n2_base + 1];
                let n2_2 = model.flex_vertnode[n2_base + 2];
                for &n1_a in n1 {
                    if n1_a == n2_0 || n1_a == n2_1 || n1_a == n2_2 {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    let mut lo1 = [[0_i32; 3]; 4];
    let mut hi1 = [[0_i32; 3]; 4];
    let mut lo2 = [[0_i32; 3]; 4];
    let mut hi2 = [[0_i32; 3]; 4];
    for i in 0..=dim {
        (lo1[i], hi1[i]) = vert_cell_range(model, f, idx(edata1[i]));
        (lo2[i], hi2[i]) = vert_cell_range(model, f, idx(edata2[i]));
    }

    for i1 in 0..=dim {
        for i2 in 0..=dim {
            if cell_range_shared(&lo1[i1], &hi1[i1], &lo2[i2], &hi2[i2]) {
                return true;
            }
        }
    }
    false
}

/// Collide element `e1` of flex `f1` against element `e2` of flex `f2`, returning the number of
/// contacts written into `con` (`mjc_ElemElem`).
pub fn elem_elem(
    model: &MjModel,
    data: &mut MjData,
    con: &mut [MjPreContact],
    f1: usize,
    e1: usize,
    f2: usize,
    e2: usize,
    margin: Real,
) -> usize {
    let dim1 = idx(model.flex_dim[f1]);
    let dim2 = idx(model.flex_dim[f2]);

    // Ignore margin and gap in self-collisions.
    let margin = if f1 == f2 { 0.0 } else { margin };

    // Bounding box filter (not applied in midphase).
    let aabb1 = slice6(&data.flexelem_aabb, 6 * (idx(model.flex_elemadr[f1]) + e1));
    let aabb2 = slice6(&data.flexelem_aabb, 6 * (idx(model.flex_elemadr[f2]) + e2));
    if filter_box(&aabb1, &aabb2, margin) {
        return 0;
    }

    // Skip if elements have vertices on the same body.
    let ebase1 = idx(model.flex_elemdataadr[f1]) + e1 * (dim1 + 1);
    let ebase2 = idx(model.flex_elemdataadr[f2]) + e2 * (dim2 + 1);
    let vadr1 = idx(model.flex_vertadr[f1]);
    let vadr2 = idx(model.flex_vertadr[f2]);
    let mut edata1 = [0_i32; 4];
    let mut edata2 = [0_i32; 4];
    edata1[..=dim1].copy_from_slice(&model.flex_elem[ebase1..=(ebase1 + dim1)]);
    edata2[..=dim2].copy_from_slice(&model.flex_elem[ebase2..=(ebase2 + dim2)]);
    for &v1 in &edata1[..=dim1] {
        let b1 = model.flex_vertbodyid[vadr1 + idx(v1)];
        if b1 >= 0 {
            for &v2 in &edata2[..=dim2] {
                if b1 == model.flex_vertbodyid[vadr2 + idx(v2)] {
                    return 0;
                }
            }
        }
    }

    // 1D vs. 1D (box or capsule).
    if dim1 == 1 && dim2 == 1 {
        let mut bpos1 = [0.0 as Real; 3];
        let mut bmat1 = [0.0 as Real; 9];
        let mut bsize1 = [0.0 as Real; 3];
        let mut bpos2 = [0.0 as Real; 3];
        let mut bmat2 = [0.0 as Real; 9];
        let mut bsize2 = [0.0 as Real; 3];
        let box1 = rod_box_elem(model, data, f1, e1, &mut bpos1, &mut bmat1, &mut bsize1);
        let box2 = rod_box_elem(model, data, f2, e2, &mut bpos2, &mut bmat2, &mut bsize2);
        if box1 && box2 {
            return raw_box_box(
                con, margin, &bpos1, &bmat1, &bsize1, &bpos2, &bmat2, &bsize2,
            );
        }
        if box1 {
            let (pos2, mat2, size2) = make_capsule(model, data, f2, edata2[0], edata2[1]);
            let ncon = raw_capsule_box(con, margin, &pos2, &mat2, &size2, &bpos1, &bmat1, &bsize1);
            for c in &mut con[..ncon] {
                c.normal = scl3(&c.normal, -1.0);
            }
            return ncon;
        }
        if box2 {
            let (pos1, mat1, size1) = make_capsule(model, data, f1, edata1[0], edata1[1]);
            return raw_capsule_box(con, margin, &pos1, &mat1, &size1, &bpos2, &bmat2, &bsize2);
        }

        let (pos1, mat1, size1) = make_capsule(model, data, f1, edata1[0], edata1[1]);
        let (pos2, mat2, size2) = make_capsule(model, data, f2, edata2[0], edata2[1]);
        raw_capsule_capsule(con, margin, &pos1, &mat1, &size1, &pos2, &mat2, &size2)
    } else {
        // General convex collision.
        convex_elem(
            model,
            data,
            con,
            -1,
            to_i32(f1),
            to_i32(e1),
            -1,
            to_i32(f2),
            to_i32(e2),
            margin,
        )
    }
}

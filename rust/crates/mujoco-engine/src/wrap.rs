// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Spatial tendon obstacle wrapping: single sphere/cylinder and planar multi-cylinder/spool
//! chain wrapping (`src/engine/engine_util_misc.c` port).

#![allow(
    clippy::bool_to_int_with_if,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::trivially_copy_pass_by_ref
)]

use mujoco_types::{MJ_MAXVAL, MJ_MINVAL, MJ_PI, Real, WrapType, f64_to_real, i32_to_real};

use crate::math::{
    add_scl, add_to3, dot3, mju_clip, mju_max, mul_mat_t_vec3, mul_mat_vec3, norm, normalize,
    normalize3, scl, scl3, sub3,
};
use crate::scratch::{reuse_cap, reuse_fill, reuse_zero};
use crate::spatial::cross;

// ------------------------------ 2D single-obstacle helpers ------------------------------

/// Return `true` if 2D segments `p1 -> p2` and `p3 -> p4` intersect (`is_intersect`).
fn is_intersect(p1: &[Real; 2], p2: &[Real; 2], p3: &[Real; 2], p4: &[Real; 2]) -> bool {
    let u = [p2[0] - p1[0], p2[1] - p1[1]];
    let v = [p4[0] - p3[0], p4[1] - p3[1]];

    let det = v[1] * u[0] - v[0] * u[1];
    if det.abs() < MJ_MINVAL {
        return false;
    }

    let s: Real = if det > 0.0 { 1.0 } else { -1.0 };
    let w = [p1[0] - p3[0], p1[1] - p3[1]];
    let d = [p2[0] - p4[0], p2[1] - p4[1]];
    let a0 = (v[0] * w[1] - v[1] * w[0]) * s;
    let a1 = (v[0] * d[1] - v[1] * d[0]) * s;
    let b0 = (u[0] * w[1] - u[1] * w[0]) * s;
    let b1 = (u[0] * d[1] - u[1] * d[0]) * s;

    a0 >= 0.0 && a1 < 0.0 && b0 >= 0.0 && b1 < 0.0
}

/// 2D determinant `p[0]*q[1] - p[1]*q[0]` (`det2`).
#[inline]
fn det2(p: &[Real; 2], q: &[Real; 2]) -> Real {
    p[0] * q[1] - p[1] * q[0]
}

/// 2D inner product `p[0]*q[0] + p[1]*q[1]` (`dot2`).
#[inline]
fn dot2(p: &[Real; 2], q: &[Real; 2]) -> Real {
    p[0] * q[0] + p[1] * q[1]
}

/// Arc length along circle of `radius` between `p0` and `p1` for branch `ind` (`length_circle`).
fn length_circle(p0: &[Real; 2], p1: &[Real; 2], ind: usize, radius: Real) -> Real {
    let cross_val = det2(p1, p0);
    let mut angle = cross_val.abs().atan2(dot2(p0, p1));

    if angle > f64_to_real(1e-6) && ((cross_val > 0.0 && ind != 0) || (cross_val < 0.0 && ind == 0))
    {
        angle = 2.0 * MJ_PI - angle;
    }

    radius * angle
}

/// Signed angle swept from `p` to `q` around the origin in `(-pi, pi]` (`winding_angle`).
#[inline]
fn winding_angle(p: &[Real; 2], q: &[Real; 2]) -> Real {
    det2(p, q).atan2(dot2(p, q))
}

/// Bound `atan2(y, x)` inside `[oct * pi/4, (oct + 1) * pi/4]` for `oct` in `-4..=3`,
/// returning `None` for `(y == 0 && x <= 0)` or `NaN` so callers fall back to `atan2` (`winding_octant`).
#[inline]
fn winding_octant(y: Real, x: Real) -> Option<i32> {
    if y > 0.0 {
        if x >= 0.0 {
            Some(i32::from(y > x))
        } else if x < 0.0 {
            Some(if y >= -x { 2 } else { 3 })
        } else {
            None
        }
    } else if y < 0.0 {
        if x >= 0.0 {
            Some(if -y <= x { -1 } else { -2 })
        } else if x < 0.0 {
            Some(if -y >= -x { -3 } else { -4 })
        } else {
            None
        }
    } else if y == 0.0 && x > 0.0 {
        Some(0)
    } else {
        None
    }
}

/// Return `Some(winding(end0 -> side -> end1))` when `side` forces wrapping, or `None` (`wrap_side_winding`).
#[inline]
fn wrap_side_winding(end: &[Real; 4], side: &[Real; 2], clear: bool) -> Option<Real> {
    let end0 = [end[0], end[1]];
    let end1 = [end[2], end[3]];
    let y1 = det2(&end0, side);
    let x1 = dot2(&end0, side);
    let y2 = det2(side, &end1);
    let x2 = dot2(side, &end1);

    if clear {
        let y3 = det2(&end0, &end1);
        let x3 = dot2(&end0, &end1);
        let mut diff = 0_i32;
        let ok = if let (Some(o1), Some(o2), Some(o3)) = (
            winding_octant(y1, x1),
            winding_octant(y2, x2),
            winding_octant(y3, x3),
        ) {
            diff = o1 + o2 - o3;
            if (-2..=1).contains(&diff) {
                return None;
            }
            true
        } else {
            false
        };
        let wside = y1.atan2(x1) + y2.atan2(x2);
        if (!ok || (-6..=5).contains(&diff)) && (wside - y3.atan2(x3)).abs() < MJ_PI {
            return None;
        }
        return Some(wside);
    }

    Some(y1.atan2(x1) + y2.atan2(x2))
}

/// 2D exterior circle tangent wrap (`wrap_circle`), returning arc length or `-1.0` if no wrap.
fn wrap_circle(
    pnt: &mut [Real; 4],
    end: &[Real; 4],
    side: Option<&[Real; 2]>,
    radius: Real,
) -> Real {
    let sqlen0 = end[0] * end[0] + end[1] * end[1];
    let sqlen1 = end[2] * end[2] + end[3] * end[3];
    let sqrad = radius * radius;

    if sqlen0 < sqrad || sqlen1 < sqrad || radius < MJ_MINVAL {
        return -1.0;
    }

    let dif = [end[2] - end[0], end[3] - end[1]];
    let dd = dif[0] * dif[0] + dif[1] * dif[1];
    if dd < MJ_MINVAL {
        return -1.0;
    }

    let a = mju_clip(-(dif[0] * end[0] + dif[1] * end[1]) / dd, 0.0, 1.0);

    let tmp = [a * dif[0] + end[0], a * dif[1] + end[1]];
    let clear = tmp[0] * tmp[0] + tmp[1] * tmp[1] > sqrad;
    let end0 = [end[0], end[1]];
    let end1 = [end[2], end[3]];

    if let Some(side_pt) = side {
        let Some(wside) = wrap_side_winding(end, side_pt, clear) else {
            return -1.0;
        };

        let sqrt0 = (sqlen0 - sqrad).sqrt();
        let sqrt1 = (sqlen1 - sqrad).sqrt();
        let sgn: Real = if wside > 0.0 { -1.0 } else { 1.0 };
        pnt[0] = (end[0] * sqrad + sgn * radius * end[1] * sqrt0) / sqlen0;
        pnt[1] = (end[1] * sqrad - sgn * radius * end[0] * sqrt0) / sqlen0;
        pnt[2] = (end[2] * sqrad - sgn * radius * end[3] * sqrt1) / sqlen1;
        pnt[3] = (end[3] * sqrad + sgn * radius * end[2] * sqrt1) / sqlen1;

        let pnt0 = [pnt[0], pnt[1]];
        let pnt1 = [pnt[2], pnt[3]];
        if is_intersect(&end0, &pnt0, &end1, &pnt1) {
            return -1.0;
        }

        let arc = wside - winding_angle(&end0, &pnt0) - winding_angle(&pnt1, &end1);
        return radius * arc.abs();
    }

    if clear {
        return -1.0;
    }

    let sqrt0 = (sqlen0 - sqrad).sqrt();
    let sqrt1 = (sqlen1 - sqrad).sqrt();
    let mut sol: [[[Real; 2]; 2]; 2] = [[[0.0; 2]; 2]; 2];
    let mut good: [Real; 2] = [0.0; 2];
    let mut isect = [false; 2];
    for i in 0..2 {
        let sgn: Real = if i == 0 { 1.0 } else { -1.0 };

        sol[i][0][0] = (end[0] * sqrad + sgn * radius * end[1] * sqrt0) / sqlen0;
        sol[i][0][1] = (end[1] * sqrad - sgn * radius * end[0] * sqrt0) / sqlen0;
        sol[i][1][0] = (end[2] * sqrad - sgn * radius * end[3] * sqrt1) / sqlen1;
        sol[i][1][1] = (end[3] * sqrad + sgn * radius * end[2] * sqrt1) / sqlen1;

        let tx = sol[i][0][0] - sol[i][1][0];
        let ty = sol[i][0][1] - sol[i][1][1];
        good[i] = -(tx * tx + ty * ty);

        isect[i] = is_intersect(&end0, &sol[i][0], &end1, &sol[i][1]);
        if isect[i] {
            good[i] = -10_000.0;
        }
    }

    let best = if good[0] > good[1] { 0 } else { 1 };
    if isect[best] {
        return -1.0;
    }
    pnt[0] = sol[best][0][0];
    pnt[1] = sol[best][0][1];
    pnt[2] = sol[best][1][0];
    pnt[3] = sol[best][1][1];

    let pnt0 = [pnt[0], pnt[1]];
    let pnt1 = [pnt[2], pnt[3]];
    length_circle(&pnt0, &pnt1, best, radius)
}

/// 2D interior-sidesite reflection wrap (`wrap_inside`), returning `0.0` if wrapped or `-1.0` if not.
#[allow(clippy::too_many_lines)]
fn wrap_inside(pnt: &mut [Real; 4], end: &[Real; 4], radius: Real) -> Real {
    const MAXITER: usize = 20;
    const TOLERANCE: Real = 1e-6;

    let end0 = [end[0], end[1]];
    let end1 = [end[2], end[3]];
    let len0 = norm(&end0);
    let len1 = norm(&end1);
    let dif = [end[2] - end[0], end[3] - end[1]];
    let dd = dif[0] * dif[0] + dif[1] * dif[1];

    if len0 <= radius
        || len1 <= radius
        || radius < MJ_MINVAL
        || len0 < MJ_MINVAL
        || len1 < MJ_MINVAL
    {
        return -1.0;
    }

    if dd > MJ_MINVAL {
        let a = -(dif[0] * end[0] + dif[1] * end[1]) / dd;
        if a > 0.0 && a < 1.0 {
            let mut tmp: [Real; 2] = [0.0; 2];
            add_scl(&mut tmp, &end0, &dif, a);
            if norm(&tmp) <= radius {
                return -1.0;
            }
        }
    }

    let mut avg = [(end[0] + end[2]) / 2.0, (end[1] + end[3]) / 2.0];
    let _ = normalize(&mut avg);
    let mut avg_scaled: [Real; 2] = [0.0; 2];
    scl(&mut avg_scaled, &avg, radius);
    pnt[0] = avg_scaled[0];
    pnt[1] = avg_scaled[1];
    pnt[2] = avg_scaled[0];
    pnt[3] = avg_scaled[1];

    let a_coef = radius / len0;
    let b_coef = radius / len1;
    let cos_g = (len0 * len0 + len1 * len1 - dd) / (2.0 * len0 * len1);
    if cos_g < -1.0 + MJ_MINVAL {
        return -1.0;
    }
    if cos_g > 1.0 - MJ_MINVAL {
        return 0.0;
    }
    let g_ang = cos_g.acos();

    let mut phi = MJ_PI / 2.0;
    let mut z = phi.sin();
    let mut f = (a_coef * z).asin() + (b_coef * z).asin() - 2.0 * phi + g_ang;
    if f > 0.0 {
        return 0.0;
    }

    let mut iter = 0_usize;
    while iter < MAXITER && f.abs() > TOLERANCE {
        let term_a = a_coef / mju_max(MJ_MINVAL, (1.0 - z * z * a_coef * a_coef).sqrt());
        let term_b = b_coef / mju_max(MJ_MINVAL, (1.0 - z * z * b_coef * b_coef).sqrt());
        let df = phi.cos() * (term_a + term_b) - 2.0;
        if df > -MJ_MINVAL {
            return 0.0;
        }

        let phi1 = phi - f / df;
        if phi1 > phi {
            return 0.0;
        }

        phi = phi1;
        z = phi.sin();
        f = (a_coef * z).asin() + (b_coef * z).asin() - 2.0 * phi + g_ang;
        if f > TOLERANCE {
            return 0.0;
        }
        iter += 1;
    }

    if iter >= MAXITER {
        return 0.0;
    }

    let (mut vec, ang) = if end[0] * end[3] - end[1] * end[2] > 0.0 {
        (end0, phi - (a_coef * z).asin())
    } else {
        (end1, phi - (b_coef * z).asin())
    };
    let _ = normalize(&mut vec);
    let c = ang.cos();
    let s = ang.sin();
    pnt[0] = radius * (c * vec[0] - s * vec[1]);
    pnt[1] = radius * (s * vec[0] + c * vec[1]);
    pnt[2] = pnt[0];
    pnt[3] = pnt[1];
    0.0
}

/// Wrap a single spatial tendon segment `x0 -> x1` around a sphere or infinite cylinder (`mju_wrap`).
///
/// Writes the two world-frame tangent/touch points into `wpnt` and returns the wrapped arc/helical
/// length, or `-1.0` when no wrap occurs.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn wrap_single(
    wpnt: &mut [Real; 6],
    x0: &[Real; 3],
    x1: &[Real; 3],
    xpos: &[Real; 3],
    xmat: &[Real; 9],
    radius: Real,
    wrap_type: WrapType,
    side: Option<&[Real; 3]>,
) -> Real {
    if !matches!(wrap_type, WrapType::Sphere | WrapType::Cylinder) {
        return -1.0;
    }

    let p0 = mul_mat_t_vec3(xmat, &sub3(x0, xpos));
    let p1 = mul_mat_t_vec3(xmat, &sub3(x1, xpos));

    let minsq = MJ_MINVAL * MJ_MINVAL;
    if dot3(&p0, &p0) < minsq || dot3(&p1, &p1) < minsq {
        return -1.0;
    }

    let axis = if wrap_type == WrapType::Sphere {
        let mut ax0 = p0;
        let _ = normalize3(&mut ax0);

        let mut normal = cross(&p0, &p1);
        let nrm = normalize3(&mut normal);

        if nrm < MJ_MINVAL {
            let mut max_i = 0_usize;
            if ax0[1].abs() > ax0[0].abs() && ax0[1].abs() > ax0[2].abs() {
                max_i = 1;
            }
            if ax0[2].abs() > ax0[0].abs() && ax0[2].abs() > ax0[1].abs() {
                max_i = 2;
            }

            let mut ax1_tmp: [Real; 3] = [1.0, 1.0, 1.0];
            ax1_tmp[max_i] = 0.0;

            normal = cross(&ax0, &ax1_tmp);
            let _ = normalize3(&mut normal);
        }

        let mut ax1 = cross(&normal, &ax0);
        let _ = normalize3(&mut ax1);
        [ax0, ax1]
    } else {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    };

    let d = [
        dot3(&p0, &axis[0]),
        dot3(&p0, &axis[1]),
        dot3(&p1, &axis[0]),
        dot3(&p1, &axis[1]),
    ];

    let mut pnt: [Real; 4] = [0.0; 4];
    let mut wlen = if let Some(side_pos) = side {
        let s = mul_mat_t_vec3(xmat, &sub3(side_pos, xpos));
        if radius > 0.0 && dot3(&s, &s) < radius * radius {
            wrap_inside(&mut pnt, &d, radius)
        } else {
            let mut sd = [dot3(&s, &axis[0]), dot3(&s, &axis[1])];
            let _ = normalize(&mut sd);
            let mut sd_scaled: [Real; 2] = [0.0; 2];
            scl(&mut sd_scaled, &sd, radius);
            wrap_circle(&mut pnt, &d, Some(&sd_scaled), radius)
        }
    } else {
        wrap_circle(&mut pnt, &d, None, radius)
    };

    if wlen < 0.0 {
        return -1.0;
    }

    let mut res0 = scl3(&axis[0], pnt[0]);
    add_to3(&mut res0, &scl3(&axis[1], pnt[1]));
    let mut res1 = scl3(&axis[0], pnt[2]);
    add_to3(&mut res1, &scl3(&axis[1], pnt[3]));

    if wrap_type == WrapType::Cylinder {
        let dx0 = p0[0] - res0[0];
        let dy0 = p0[1] - res0[1];
        let dx1 = p1[0] - res1[0];
        let dy1 = p1[1] - res1[1];
        let l0 = (dx0 * dx0 + dy0 * dy0).sqrt();
        let l1 = (dx1 * dx1 + dy1 * dy1).sqrt();
        let total = l0 + wlen + l1;
        res0[2] = p0[2] + (p1[2] - p0[2]) * l0 / total;
        res1[2] = p0[2] + (p1[2] - p0[2]) * (l0 + wlen) / total;

        let height = (res1[2] - res0[2]).abs();
        wlen = (wlen * wlen + height * height).sqrt();
    }

    let mut w0 = mul_mat_vec3(xmat, &res0);
    let mut w1 = mul_mat_vec3(xmat, &res1);
    add_to3(&mut w0, xpos);
    add_to3(&mut w1, xpos);
    wpnt[0..3].copy_from_slice(&w0);
    wpnt[3..6].copy_from_slice(&w1);

    wlen
}

// ------------------------------ Planar multi-circle & spool chain wrapping ------------------------------

#[derive(Default)]
struct WrapDpScratch {
    nelem: Vec<usize>,
    nori: Vec<i32>,
    tan_ti: Vec<[Real; 2]>,
    tan_tj: Vec<[Real; 2]>,
    valid: Vec<bool>,
    best: Vec<Real>,
    arg: Vec<Option<usize>>,
}

/// Reusable scratch workspace for planar multi-circle tendon chain wrapping (`wrap_chain*`).
#[derive(Default)]
pub(crate) struct WrapChainScratch {
    poly: Vec<[Real; 2]>,
    pre: Vec<Real>,
    keep: Vec<bool>,
    orient: Vec<i32>,
    path_elem: Vec<usize>,
    path_ori: Vec<i32>,
    funnel_left: Vec<usize>,
    funnel_right: Vec<usize>,
    dp: WrapDpScratch,
}

struct WrapChain<'a> {
    m: usize,
    end: &'a [Real; 4],
    center: &'a [Real],
    radius: &'a [Real],
    poly: &'a [[Real; 2]],
    pre: &'a [Real],
    keep: &'a [bool],
    orient: &'a [i32],
    r0: Real,
    o0: i32,
}

impl WrapChain<'_> {
    #[inline]
    fn center_of(&self, i: usize) -> [Real; 2] {
        if i == 0 {
            [self.end[0], self.end[1]]
        } else if i > self.m {
            [self.end[2], self.end[3]]
        } else {
            let base = 2 * (i - 1);
            [self.center[base], self.center[base + 1]]
        }
    }

    #[inline]
    fn radius_of(&self, i: usize) -> Real {
        if i == 0 {
            self.r0
        } else if i > self.m {
            0.0
        } else {
            self.radius[i - 1]
        }
    }

    #[inline]
    fn orient_of(&self, i: usize) -> i32 {
        if i == 0 {
            self.o0
        } else if i > self.m {
            0
        } else {
            self.orient[i - 1]
        }
    }

    #[inline]
    fn winding(&self, k: usize, i: usize, j: usize) -> Real {
        let stride = self.m + 2;
        let row = &self.pre[(k - 1) * stride..k * stride];
        row[j] - row[i]
    }
}

/// Signed angle swept by segment `a -> b` around `c` in `(-pi, pi]` (`sweep`).
#[inline]
fn sweep(c: &[Real; 2], a: &[Real; 2], b: &[Real; 2]) -> Real {
    let p = [a[0] - c[0], a[1] - c[1]];
    let q = [b[0] - c[0], b[1] - c[1]];
    winding_angle(&p, &q)
}

/// Signed angle swept by `a -> b` around `c`, breaking antiparallel ties toward `o0 * pi` (`sweepSpool`).
#[inline]
fn sweep_spool(c: &[Real; 2], a: &[Real; 2], b: &[Real; 2], o0: i32) -> Real {
    const TOL: Real = 128.0 * Real::EPSILON;

    let p = [a[0] - c[0], a[1] - c[1]];
    let q = [b[0] - c[0], b[1] - c[1]];
    let cross_val = p[0] * q[1] - p[1] * q[0];
    let dot_val = p[0] * q[0] + p[1] * q[1];
    let mut ang = cross_val.atan2(dot_val);
    if dot_val < 0.0 && cross_val.abs() <= TOL * (-dot_val) {
        if o0 > 0 && ang < 0.0 {
            ang += 2.0 * MJ_PI;
        } else if o0 < 0 && ang > 0.0 {
            ang -= 2.0 * MJ_PI;
        }
    }
    ang
}

/// Euclidean distance between two 2D points (`dist2d`).
#[inline]
fn dist2d(a: &[Real; 2], b: &[Real; 2]) -> Real {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    (dx * dx + dy * dy).sqrt()
}

/// Squared Euclidean distance from 2D point `p` to segment `a -> b` (`seg_dist2`).
#[inline]
fn seg_dist2(p: &[Real; 2], a: &[Real; 2], b: &[Real; 2]) -> Real {
    let ab = [b[0] - a[0], b[1] - a[1]];
    let ap = [p[0] - a[0], p[1] - a[1]];
    let dd = ab[0] * ab[0] + ab[1] * ab[1];
    let t = if dd > 0.0 {
        mju_clip((ap[0] * ab[0] + ap[1] * ab[1]) / dd, 0.0, 1.0)
    } else {
        0.0
    };
    let e = [ap[0] - t * ab[0], ap[1] - t * ab[1]];
    e[0] * e[0] + e[1] * e[1]
}

/// Common tangent leaving element `i` with orientation `oi` and arriving at element `j` with
/// orientation `oj` (`1`: CCW, `-1`: CW, `0` for endpoints; `chain_tangent`).
#[allow(clippy::too_many_arguments)]
fn chain_tangent(
    ti: &mut [Real; 2],
    tj: &mut [Real; 2],
    u: &mut [Real; 2],
    c: &WrapChain<'_>,
    i: usize,
    oi: i32,
    j: usize,
    oj: i32,
) {
    let ci = c.center_of(i);
    let cj = c.center_of(j);
    let ri = c.radius_of(i);
    let rj = c.radius_of(j);
    let dif = [cj[0] - ci[0], cj[1] - ci[1]];
    let dist = (dif[0] * dif[0] + dif[1] * dif[1]).sqrt();

    let oi_r = i32_to_real(oi);
    let oj_r = i32_to_real(oj);
    let rho = oi_r * ri - oj_r * rj;
    let x: Real = if dist > MJ_MINVAL {
        rho / dist
    } else if rho < 0.0 {
        -2.0
    } else {
        2.0
    };
    let phi = dif[1].atan2(dif[0]) + mju_clip(x, -1.0, 1.0).asin();
    u[0] = phi.cos();
    u[1] = phi.sin();

    ti[0] = ci[0] + oi_r * ri * u[1];
    ti[1] = ci[1] - oi_r * ri * u[0];
    tj[0] = cj[0] + oj_r * rj * u[1];
    tj[1] = cj[1] - oj_r * rj * u[0];

    if x.abs() >= 1.0 && oi * oj < 0 && ri > 0.0 && rj > 0.0 {
        let rsum = ri + rj;
        let px = (rj * ci[0] + ri * cj[0]) / rsum;
        let py = (rj * ci[1] + ri * cj[1]) / rsum;
        *ti = [px, py];
        *tj = [px, py];
    }
}

/// Check straight piece `(i, ti) -> (j, tj)` for clearance and homotopy equivalence around circle `k` (`chain_check`).
fn chain_check(
    c: &WrapChain<'_>,
    k: usize,
    i: usize,
    ti: &[Real; 2],
    j: usize,
    tj: &[Real; 2],
) -> bool {
    let ck = c.center_of(k);
    let rk = c.radius[k - 1];
    if seg_dist2(&ck, ti, tj) < rk * rk {
        return false;
    }
    let w = sweep(&ck, &c.poly[i], ti) + sweep(&ck, ti, tj) + sweep(&ck, tj, &c.poly[j]);
    (w - c.winding(k, i, j)).abs() < MJ_PI
}

/// Validate straight piece `(i, ti) -> (j, tj)` against touchable circles (`chain_valid`).
fn chain_valid(
    c: &WrapChain<'_>,
    i: usize,
    ti: &[Real; 2],
    j: usize,
    tj: &[Real; 2],
    all: bool,
) -> bool {
    for k in 1..=c.m {
        if !c.keep[k - 1] || k == i || k == j || (!all && (k < i || k > j)) {
            continue;
        }
        if !chain_check(c, k, i, ti, j, tj) {
            return false;
        }
    }
    true
}

/// Signed arc angle on circle `a`, entered from element `h` and exited toward element `b` (`chain_angle`).
#[allow(clippy::too_many_arguments)]
fn chain_angle(
    c: &WrapChain<'_>,
    h: usize,
    th: &[Real; 2],
    tin: &[Real; 2],
    a: usize,
    tout: &[Real; 2],
    tb: &[Real; 2],
    b: usize,
) -> Real {
    let ca = c.center_of(a);
    let rest = sweep(&ca, &c.poly[h], th)
        + sweep(&ca, th, tin)
        + sweep(&ca, tout, tb)
        + sweep(&ca, tb, &c.poly[b]);
    c.winding(a, h, b) - rest
}

/// Return `true` if circle `k` is lifted off by the local-orientation tangent from `i` to `j` (`chain_lifted`).
fn chain_lifted(c: &WrapChain<'_>, k: usize, i: usize, j: usize) -> bool {
    let mut ti: [Real; 2] = [0.0; 2];
    let mut tj: [Real; 2] = [0.0; 2];
    let mut u: [Real; 2] = [0.0; 2];
    chain_tangent(
        &mut ti,
        &mut tj,
        &mut u,
        c,
        i,
        c.orient_of(i),
        j,
        c.orient_of(j),
    );
    chain_check(c, k, i, &ti, j, &tj)
}

/// Linear-time two-chain funnel over touchable circles using local orientations (`chain_funnel`).
fn chain_funnel(
    c: &WrapChain<'_>,
    elem: &mut Vec<usize>,
    left: &mut Vec<usize>,
    right: &mut Vec<usize>,
) {
    let cap = c.m + 2;
    reuse_zero(elem, cap);
    reuse_zero(left, cap);
    reuse_zero(right, cap);
    let mut npath = 0_usize;
    let mut nleft = 0_usize;
    let mut nright = 0_usize;
    let mut hleft = 0_usize;
    let mut hright = 0_usize;
    elem[npath] = 0;
    npath += 1;

    for v in 1..=(c.m + 1) {
        if v <= c.m && !c.keep[v - 1] {
            continue;
        }
        if c.orient_of(v) >= 0 {
            while nleft > hleft {
                let prev = if nleft - hleft > 1 {
                    left[nleft - 2]
                } else {
                    elem[npath - 1]
                };
                if !chain_lifted(c, left[nleft - 1], prev, v) {
                    break;
                }
                nleft -= 1;
            }
            if nleft == hleft {
                while nright > hright && !chain_lifted(c, right[hright], elem[npath - 1], v) {
                    elem[npath] = right[hright];
                    npath += 1;
                    hright += 1;
                }
            }
            left[nleft] = v;
            nleft += 1;
        } else {
            while nright > hright {
                let prev = if nright - hright > 1 {
                    right[nright - 2]
                } else {
                    elem[npath - 1]
                };
                if !chain_lifted(c, right[nright - 1], prev, v) {
                    break;
                }
                nright -= 1;
            }
            if nright == hright {
                while nleft > hleft && !chain_lifted(c, left[hleft], elem[npath - 1], v) {
                    elem[npath] = left[hleft];
                    npath += 1;
                    hleft += 1;
                }
            }
            right[nright] = v;
            nright += 1;
        }
    }

    for &lv in &left[hleft..nleft] {
        elem[npath] = lv;
        npath += 1;
    }
    elem.truncate(npath);
}

/// Shortest-path dynamic program over valid tangent pieces across both orientations per circle (`chain_dp`).
#[allow(clippy::too_many_lines)]
fn chain_dp(
    c: &WrapChain<'_>,
    all: bool,
    dp: &mut WrapDpScratch,
    out_elem: &mut Vec<usize>,
    out_ori: &mut Vec<i32>,
) -> bool {
    let m = c.m;
    reuse_cap(&mut dp.nelem, 2 * m + 2);
    reuse_cap(&mut dp.nori, 2 * m + 2);
    dp.nelem.push(0);
    dp.nori.push(c.o0);
    for k in 1..=m {
        if c.keep[k - 1] {
            dp.nelem.push(k);
            dp.nori.push(1);
            dp.nelem.push(k);
            dp.nori.push(-1);
        }
    }
    dp.nelem.push(m + 1);
    dp.nori.push(0);
    let n = dp.nelem.len();

    reuse_zero(&mut dp.tan_ti, n * n);
    reuse_zero(&mut dp.tan_tj, n * n);
    reuse_fill(&mut dp.valid, n * n, false);
    reuse_fill(&mut dp.best, n * n, MJ_MAXVAL);
    reuse_fill(&mut dp.arg, n * n, None);

    for a in 0..n {
        for b in 0..n {
            let ab = a * n + b;
            if dp.nelem[a] < dp.nelem[b] {
                let mut u: [Real; 2] = [0.0; 2];
                chain_tangent(
                    &mut dp.tan_ti[ab],
                    &mut dp.tan_tj[ab],
                    &mut u,
                    c,
                    dp.nelem[a],
                    dp.nori[a],
                    dp.nelem[b],
                    dp.nori[b],
                );
                dp.valid[ab] = chain_valid(
                    c,
                    dp.nelem[a],
                    &dp.tan_ti[ab],
                    dp.nelem[b],
                    &dp.tan_tj[ab],
                    all,
                );
            }
        }
    }

    for b in 1..n {
        if dp.valid[b] {
            dp.best[b] = dist2d(&dp.tan_ti[b], &dp.tan_tj[b]);
        }
    }

    for a in 1..(n - 1) {
        let ra = c.radius_of(dp.nelem[a]);
        for b in (a + 1)..n {
            let ab = a * n + b;
            if !dp.valid[ab] {
                continue;
            }
            let len = dist2d(&dp.tan_ti[ab], &dp.tan_tj[ab]);
            for h in 0..a {
                let ha = h * n + a;
                if dp.nelem[h] >= dp.nelem[a] || dp.best[ha] >= MJ_MAXVAL {
                    continue;
                }
                let alpha = chain_angle(
                    c,
                    dp.nelem[h],
                    &dp.tan_ti[ha],
                    &dp.tan_tj[ha],
                    dp.nelem[a],
                    &dp.tan_ti[ab],
                    &dp.tan_tj[ab],
                    dp.nelem[b],
                );
                if i32_to_real(dp.nori[a]) * alpha < -MJ_MINVAL {
                    continue;
                }
                let cand = dp.best[ha] + ra * alpha.abs() + len;
                if cand < dp.best[ab] {
                    dp.best[ab] = cand;
                    dp.arg[ab] = Some(h);
                }
            }
        }
    }

    let mut last: Option<usize> = None;
    let mut bestlen = MJ_MAXVAL;
    for a in 0..(n - 1) {
        let cost = dp.best[a * n + n - 1];
        if cost < bestlen {
            bestlen = cost;
            last = Some(a);
        }
    }
    let Some(last_idx) = last else {
        return false;
    };

    reuse_cap(out_elem, m + 2);
    reuse_cap(out_ori, m + 2);
    out_elem.push(m + 1);
    out_ori.push(0);
    let mut cur_a = Some(last_idx);
    let mut cur_b = n - 1;
    while let Some(a) = cur_a {
        out_elem.push(dp.nelem[a]);
        out_ori.push(dp.nori[a]);
        let h = dp.arg[a * n + cur_b];
        cur_b = a;
        cur_a = h;
    }
    out_elem.reverse();
    out_ori.reverse();
    true
}

/// Evaluate tangent points, arc angles, segment unit directions, consistency, and total planar
/// length for `elem` / `ori` (`chain_path`).
#[allow(clippy::too_many_arguments)]
fn chain_path(
    pnt: &mut [Real],
    angle: &mut [Real],
    active: &mut [bool],
    dir: &mut [Real],
    consistent: &mut bool,
    c: &WrapChain<'_>,
    elem: &[usize],
    ori: &[i32],
    mut start_out: Option<&mut [Real; 2]>,
) -> Real {
    if c.m > 0 {
        pnt[..4 * c.m].fill(0.0);
        angle[..c.m].fill(0.0);
        active[..c.m].fill(false);
    }

    let mut len: Real = 0.0;
    let mut prev_ti: [Real; 2] = [0.0; 2];
    let mut prev_tj: [Real; 2] = [0.0; 2];
    *consistent = true;

    for q in 0..elem.len().saturating_sub(1) {
        let mut cur_ti: [Real; 2] = [0.0; 2];
        let mut cur_tj: [Real; 2] = [0.0; 2];
        let mut u: [Real; 2] = [0.0; 2];
        chain_tangent(
            &mut cur_ti,
            &mut cur_tj,
            &mut u,
            c,
            elem[q],
            ori[q],
            elem[q + 1],
            ori[q + 1],
        );
        dir[2 * q] = u[0];
        dir[2 * q + 1] = u[1];
        len += dist2d(&cur_ti, &cur_tj);
        if q == 0
            && let Some(ref mut st) = start_out
        {
            **st = cur_ti;
        }
        if *consistent && !chain_valid(c, elem[q], &cur_ti, elem[q + 1], &cur_tj, true) {
            *consistent = false;
        }

        if q > 0 {
            let a = elem[q];
            let alpha = chain_angle(
                c,
                elem[q - 1],
                &prev_ti,
                &prev_tj,
                a,
                &cur_ti,
                &cur_tj,
                elem[q + 1],
            );
            if i32_to_real(ori[q]) * alpha < -MJ_MINVAL {
                *consistent = false;
            }
            len += c.radius[a - 1] * alpha.abs();
            angle[a - 1] = alpha;
            active[a - 1] = true;
            pnt[4 * (a - 1)] = prev_tj[0];
            pnt[4 * (a - 1) + 1] = prev_tj[1];
            pnt[4 * (a - 1) + 2] = cur_ti[0];
            pnt[4 * (a - 1) + 3] = cur_ti[1];
        }
        prev_ti = cur_ti;
        prev_tj = cur_tj;
    }

    len
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn wrap_chain_impl(
    pnt: &mut [Real],
    angle: &mut [Real],
    active: &mut [bool],
    dir: &mut [Real],
    end: &[Real; 4],
    m: usize,
    center: &[Real],
    radius: &[Real],
    side: &[Real],
    r0: Real,
    o0: i32,
    mut start: Option<&mut [Real; 2]>,
    poly0: Option<&[Real; 2]>,
    sc: &mut WrapChainScratch,
) -> Real {
    let end0 = [end[0], end[1]];
    let end1 = [end[2], end[3]];
    reuse_zero(&mut sc.poly, m + 2);
    sc.poly[0] = poly0.copied().unwrap_or(end0);
    sc.poly[m + 1] = end1;
    for k in 0..m {
        let mut dif = [
            side[2 * k] - center[2 * k],
            side[2 * k + 1] - center[2 * k + 1],
        ];
        let _ = normalize(&mut dif);
        sc.poly[k + 1] = [
            center[2 * k] + radius[k] * dif[0],
            center[2 * k + 1] + radius[k] * dif[1],
        ];
    }

    let stride = m + 2;
    reuse_zero(&mut sc.pre, m * stride);
    reuse_zero(&mut sc.orient, m);
    for k in 0..m {
        let ck = [center[2 * k], center[2 * k + 1]];
        let row = &mut sc.pre[k * stride..(k + 1) * stride];
        row[0] = 0.0;
        for q in 0..=m {
            let delta = if q == 0 && o0 != 0 {
                sweep_spool(&ck, &sc.poly[0], &sc.poly[1], o0)
            } else {
                sweep(&ck, &sc.poly[q], &sc.poly[q + 1])
            };
            row[q + 1] = row[q] + delta;
        }
        sc.orient[k] = if row[k + 2] - row[k] > 0.0 { 1 } else { -1 };
    }

    reuse_fill(&mut sc.keep, m, false);
    for k in 0..m {
        let ck = [center[2 * k], center[2 * k + 1]];
        let rk = radius[k];
        let mut touchable = rk >= MJ_MINVAL && dist2d(&end0, &ck) >= rk && dist2d(&end1, &ck) >= rk;
        for j in 0..m {
            if !touchable {
                break;
            }
            if j != k {
                let cj = [center[2 * j], center[2 * j + 1]];
                if dist2d(&ck, &cj) + rk <= radius[j] && (rk < radius[j] || j < k) {
                    touchable = false;
                }
            }
        }
        sc.keep[k] = touchable;
    }

    let chain = WrapChain {
        m,
        end,
        center,
        radius,
        poly: &sc.poly,
        pre: &sc.pre,
        keep: &sc.keep,
        orient: &sc.orient,
        r0,
        o0: if r0 > 0.0 { o0 } else { 0 },
    };

    // Fast path: O(m) two-chain funnel with local orientations, verified for global consistency.
    chain_funnel(
        &chain,
        &mut sc.path_elem,
        &mut sc.funnel_left,
        &mut sc.funnel_right,
    );
    reuse_cap(&mut sc.path_ori, sc.path_elem.len());
    for &e in &sc.path_elem {
        sc.path_ori.push(chain.orient_of(e));
    }
    let mut consistent = false;
    let len = chain_path(
        pnt,
        angle,
        active,
        dir,
        &mut consistent,
        &chain,
        &sc.path_elem,
        &sc.path_ori,
        start.as_deref_mut(),
    );
    if consistent {
        return len;
    }

    // Fallback: shortest valid path through the tangent DAG (all circles first, then in-order subset).
    for all in [true, false] {
        if chain_dp(&chain, all, &mut sc.dp, &mut sc.path_elem, &mut sc.path_ori) {
            return chain_path(
                pnt,
                angle,
                active,
                dir,
                &mut consistent,
                &chain,
                &sc.path_elem,
                &sc.path_ori,
                start.as_deref_mut(),
            );
        }
    }

    // Degenerate fallback (out-of-order geodesic or overlapping circles): visit all touchable circles.
    reuse_cap(&mut sc.path_elem, m + 2);
    sc.path_elem.push(0);
    for k in 1..=m {
        if chain.keep[k - 1] {
            sc.path_elem.push(k);
        }
    }
    sc.path_elem.push(m + 1);
    reuse_cap(&mut sc.path_ori, sc.path_elem.len());
    for &e in &sc.path_elem {
        sc.path_ori.push(chain.orient_of(e));
    }
    chain_path(
        pnt,
        angle,
        active,
        dir,
        &mut consistent,
        &chain,
        &sc.path_elem,
        &sc.path_ori,
        start,
    )
}

/// Zero-allocation scratch variant of [`wrap_chain`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn wrap_chain_with_scratch(
    pnt: &mut [Real],
    angle: &mut [Real],
    active: &mut [bool],
    dir: &mut [Real],
    end: &[Real; 4],
    m: usize,
    center: &[Real],
    radius: &[Real],
    side: &[Real],
    sc: &mut WrapChainScratch,
) -> Real {
    wrap_chain_impl(
        pnt, angle, active, dir, end, m, center, radius, side, 0.0, 0, None, None, sc,
    )
}

/// Zero-allocation scratch variant of [`wrap_chain_circle`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn wrap_chain_circle_with_scratch(
    pnt: &mut [Real],
    angle: &mut [Real],
    active: &mut [bool],
    dir: &mut [Real],
    start: Option<&mut [Real; 2]>,
    end: &[Real; 4],
    center0: &[Real; 2],
    r0: Real,
    o0: i32,
    m: usize,
    center: &[Real],
    radius: &[Real],
    side: &[Real],
    sc: &mut WrapChainScratch,
) -> Real {
    wrap_chain_impl(
        pnt,
        angle,
        active,
        dir,
        end,
        m,
        center,
        radius,
        side,
        r0,
        o0,
        start,
        Some(center0),
        sc,
    )
}

/// Compute the shortest planar path from `[end[0], end[1]]` to `[end[2], end[3]]` over a chain of
/// `m` circles that is homotopic to the sidesite polyline (`mju_wrapChain`).
///
/// Writes circle entry/exit points (`pnt[..4*m]`), signed arc angles (`angle[..m]`, CCW positive),
/// active circle flags (`active[..m]`), and straight-segment unit directions (`dir[..2*(m+1)]`),
/// returning the total planar path length.
#[allow(clippy::too_many_arguments)]
pub fn wrap_chain(
    pnt: &mut [Real],
    angle: &mut [Real],
    active: &mut [bool],
    dir: &mut [Real],
    end: &[Real; 4],
    m: usize,
    center: &[Real],
    radius: &[Real],
    side: &[Real],
) -> Real {
    let mut sc = WrapChainScratch::default();
    wrap_chain_impl(
        pnt, angle, active, dir, end, m, center, radius, side, 0.0, 0, None, None, &mut sc,
    )
}

/// Compute the shortest planar path over a chain of `m` circles starting on a spool/drum circle of
/// center `[end[0], end[1]]` and radius `r0` exited with orientation `o0` (`1`: CCW, `-1`: CW),
/// using `center0` as the sidesite polyline start (`mju_wrapChainCircle`).
///
/// When `r0 == 0.0`, starts at point `[end[0], end[1]]` while retaining `o0` to resolve
/// antiparallel tie-breaking on the first polyline segment. Writes the drum exit point to `start`
/// when `Some` and returns the total planar length from the drum exit (or start point) to `[end[2], end[3]]`.
#[allow(clippy::too_many_arguments)]
pub fn wrap_chain_circle(
    pnt: &mut [Real],
    angle: &mut [Real],
    active: &mut [bool],
    dir: &mut [Real],
    start: Option<&mut [Real; 2]>,
    end: &[Real; 4],
    center0: &[Real; 2],
    r0: Real,
    o0: i32,
    m: usize,
    center: &[Real],
    radius: &[Real],
    side: &[Real],
) -> Real {
    let mut sc = WrapChainScratch::default();
    wrap_chain_impl(
        pnt,
        angle,
        active,
        dir,
        end,
        m,
        center,
        radius,
        side,
        r0,
        o0,
        start,
        Some(center0),
        &mut sc,
    )
}

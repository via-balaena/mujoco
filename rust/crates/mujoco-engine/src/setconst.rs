// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Model constant computation (`mj_setConstGroups`, `mj_setConst`, `mj_setCompiledConst`):
//! frame alignment flags, geom/BVH bounds, 15-point Gauss-Kronrod fluid added mass & inertia,
//! kinematic tree/sleep policies, tendon/flex Jacobian sparsity, rest-state `qpos0` kinematics
//! and inverse weights, `qpos_spring` frames, model statistics, and actuator damping ratios
//! (`src/engine/engine_setconst.c` port).

#![allow(
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::trivially_copy_pass_by_ref
)]

use mujoco_types::{
    EnableFlags, EqualityType, GainType, GeomType, JointType, MJ_MAXVAL, MJ_MINVAL, MJ_NBIAS,
    MJ_NEQDATA, MJ_NFLUID, MJ_NGAIN, MJ_NPOLY, MJ_PI, MJ_TREE_AWAKE, MjData, MjModel, MjSize,
    ObjType, Real, SameFrame, SleepPolicy, TendonType, TrnType, WrapType, f64_to_real, i32_to_real,
    real_to_f64, usize_to_real,
};

use crate::core_util::{
    actuator_armature, body_lca, eff_flex_possible, geom_semi_axes, is_zero, jac_body_com,
    jac_dif_pair, local_2_global, rod_chain_twist_jnt, tendon_has_damping, tendon_has_stiffness,
    wrap_body_id,
};
use crate::math::{
    add_to, add3, copy, dist3, dot, dot3, fill, mju_max, mju_min, mju_round, mul_mat_mat_t,
    mul_mat_t_vec3, norm, norm3, normalize3, scl_in_place, scl3, sub_from3, sub3, zero,
};
use crate::sleep::update_sleep;
use crate::smooth::{
    com_pos, factor_m, flex_skip, kinematics, make_m, solve_m, tendon, transmission,
};
use crate::sparse::sparse2dense;
use crate::spatial::{cross, mul_inert_vec, mul_quat, neg_quat, rot_vec_quat};

/// Configuration-independent model constants (`mjSCGROUP_FIXED`).
pub const SCGROUP_FIXED: u32 = 1 << 0;

/// Kinematic constants evaluated in `qpos0` (`mjSCGROUP_KIN0`).
pub const SCGROUP_KIN0: u32 = 1 << 1;

/// Inertial constants evaluated in `qpos0` (`mjSCGROUP_INERT0`).
pub const SCGROUP_INERT0: u32 = 1 << 2;

/// Constants evaluated in `qpos_spring` (`mjSCGROUP_SPRING`).
pub const SCGROUP_SPRING: u32 = 1 << 3;

/// Bitmask selecting all four `mj_setConstGroups` constant groups (`mjSCGROUP_ALL`).
pub const SCGROUP_ALL: u32 = SCGROUP_FIXED | SCGROUP_KIN0 | SCGROUP_INERT0 | SCGROUP_SPRING;

/// Tolerance for frame alignment classification (`kSameFrameEps = 1e-6`).
const SAME_FRAME_EPS: Real = f64_to_real(1e-6);

/// Minimum bound/fluid denominator epsilon (`kBoundEps = 1e-14`), evaluated in `f64`.
const BOUND_EPS: f64 = 1e-14;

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
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn real_to_usize(x: Real) -> usize {
    if x > 0.0 { x as usize } else { 0 }
}

#[inline]
const fn sameframe_byte(sf: SameFrame) -> u8 {
    match sf {
        SameFrame::None => 0,
        SameFrame::Body => 1,
        SameFrame::Inertia => 2,
        SameFrame::BodyRot => 3,
        SameFrame::InertiaRot => 4,
    }
}

#[inline]
const fn slice3(s: &[Real], offset: usize) -> [Real; 3] {
    [s[offset], s[offset + 1], s[offset + 2]]
}

#[inline]
const fn slice4(s: &[Real], offset: usize) -> [Real; 4] {
    [s[offset], s[offset + 1], s[offset + 2], s[offset + 3]]
}

#[inline]
const fn slice6(s: &[Real], offset: usize) -> [Real; 6] {
    [
        s[offset],
        s[offset + 1],
        s[offset + 2],
        s[offset + 3],
        s[offset + 4],
        s[offset + 5],
    ]
}

#[inline]
const fn slice9(s: &[Real], offset: usize) -> [Real; 9] {
    [
        s[offset],
        s[offset + 1],
        s[offset + 2],
        s[offset + 3],
        s[offset + 4],
        s[offset + 5],
        s[offset + 6],
        s[offset + 7],
        s[offset + 8],
    ]
}

#[inline]
const fn slice10(s: &[Real], offset: usize) -> [Real; 10] {
    [
        s[offset],
        s[offset + 1],
        s[offset + 2],
        s[offset + 3],
        s[offset + 4],
        s[offset + 5],
        s[offset + 6],
        s[offset + 7],
        s[offset + 8],
        s[offset + 9],
    ]
}

// ------------------------------ Inertial M0 & frame classification ------------------------------

fn set_m0(model: &mut MjModel, data: &mut MjData) {
    let nbody = mjsize_usize(model.nbody);
    let nv = mjsize_usize(model.nv);

    copy(&mut data.crb[..10 * nbody], &data.cinert[..10 * nbody]);

    for i in (1..nbody).rev() {
        let pid = model.body_parentid[i];
        if pid > 0 {
            let pu = idx(pid);
            let child = slice10(&data.crb, 10 * i);
            add_to(&mut data.crb[10 * pu..10 * pu + 10], &child);
        }
    }

    for i in 0..nv {
        let body = idx(model.dof_bodyid[i]);
        let cdof_i = slice6(&data.cdof, 6 * i);
        let crb_b = slice10(&data.crb, 10 * body);
        let buf = mul_inert_vec(&crb_b, &cdof_i);
        let armature = model.dof_armature[i]
            + actuator_armature(model, ObjType::Joint, idx(model.dof_jntid[i]));
        model.dof_M0[i] = armature + dot(&cdof_i, &buf);
    }
}

#[inline]
fn wrap_body_tree_id(model: &MjModel, wrap_index: usize) -> i32 {
    wrap_body_id(model, wrap_index).map_or(-1, |bid| model.body_treeid[bid])
}

#[inline]
fn is_null_vec3(v: &[Real; 3]) -> bool {
    v[0].abs() < SAME_FRAME_EPS && v[1].abs() < SAME_FRAME_EPS && v[2].abs() < SAME_FRAME_EPS
}

#[inline]
fn is_null_quat(q: &[Real; 4]) -> bool {
    let plus = (q[0] - 1.0).abs() < SAME_FRAME_EPS
        && q[1].abs() < SAME_FRAME_EPS
        && q[2].abs() < SAME_FRAME_EPS
        && q[3].abs() < SAME_FRAME_EPS;
    let minus = (q[0] + 1.0).abs() < SAME_FRAME_EPS
        && q[1].abs() < SAME_FRAME_EPS
        && q[2].abs() < SAME_FRAME_EPS
        && q[3].abs() < SAME_FRAME_EPS;
    plus || minus
}

#[inline]
fn is_same_quat(q1: &[Real; 4], q2: &[Real; 4]) -> bool {
    let plus = (q1[0] - q2[0]).abs() < SAME_FRAME_EPS
        && (q1[1] - q2[1]).abs() < SAME_FRAME_EPS
        && (q1[2] - q2[2]).abs() < SAME_FRAME_EPS
        && (q1[3] - q2[3]).abs() < SAME_FRAME_EPS;
    let minus = (q1[0] + q2[0]).abs() < SAME_FRAME_EPS
        && (q1[1] + q2[1]).abs() < SAME_FRAME_EPS
        && (q1[2] + q2[2]).abs() < SAME_FRAME_EPS
        && (q1[3] + q2[3]).abs() < SAME_FRAME_EPS;
    plus || minus
}

#[inline]
fn is_same_vec3(v1: &[Real; 3], v2: &[Real; 3]) -> bool {
    (v1[0] - v2[0]).abs() < SAME_FRAME_EPS
        && (v1[1] - v2[1]).abs() < SAME_FRAME_EPS
        && (v1[2] - v2[2]).abs() < SAME_FRAME_EPS
}

fn child_sameframe(pos: &[Real; 3], quat: &[Real; 4], ipos: &[Real; 3], iquat: &[Real; 4]) -> u8 {
    if is_null_vec3(pos) && is_null_quat(quat) {
        sameframe_byte(SameFrame::Body)
    } else if is_null_quat(quat) {
        sameframe_byte(SameFrame::BodyRot)
    } else if is_same_vec3(pos, ipos) && is_same_quat(quat, iquat) {
        sameframe_byte(SameFrame::Inertia)
    } else if is_same_quat(quat, iquat) {
        sameframe_byte(SameFrame::InertiaRot)
    } else {
        sameframe_byte(SameFrame::None)
    }
}

fn set_sameframe(model: &mut MjModel) {
    let nbody = mjsize_usize(model.nbody);
    let ngeom = mjsize_usize(model.ngeom);
    let nsite = mjsize_usize(model.nsite);

    for i in 1..nbody {
        let ipos = slice3(&model.body_ipos, 3 * i);
        let iquat = slice4(&model.body_iquat, 4 * i);
        model.body_sameframe[i] = if is_null_vec3(&ipos) && is_null_quat(&iquat) {
            sameframe_byte(SameFrame::Body)
        } else if is_null_quat(&iquat) {
            sameframe_byte(SameFrame::BodyRot)
        } else {
            sameframe_byte(SameFrame::None)
        };
    }

    for i in 0..ngeom {
        let b = idx(model.geom_bodyid[i]);
        model.geom_sameframe[i] = child_sameframe(
            &slice3(&model.geom_pos, 3 * i),
            &slice4(&model.geom_quat, 4 * i),
            &slice3(&model.body_ipos, 3 * b),
            &slice4(&model.body_iquat, 4 * b),
        );
    }

    for i in 0..nsite {
        let b = idx(model.site_bodyid[i]);
        model.site_sameframe[i] = child_sameframe(
            &slice3(&model.site_pos, 3 * i),
            &slice4(&model.site_quat, 4 * i),
            &slice3(&model.body_ipos, 3 * b),
            &slice4(&model.body_iquat, 4 * b),
        );
    }
}

// ------------------------------ Geom & BVH bounds ------------------------------

fn geom_bound(model: &MjModel, g: usize) -> Option<([Real; 6], Real)> {
    let size = slice3(&model.geom_size, 3 * g);
    let mut aamm = [0.0 as Real; 6];

    let rbound: Real = match GeomType::try_from(model.geom_type[g]) {
        Ok(GeomType::Mesh) => return None,
        Ok(GeomType::Sdf) => {
            if model.geom_dataid[g] < 0
                && let Some(plugin) = model.geom_sdf_plugin(g)
            {
                let aabb = plugin.aabb();
                aamm[0] = aabb.min[0];
                aamm[1] = aabb.min[1];
                aamm[2] = aabb.min[2];
                aamm[3] = aabb.max[0];
                aamm[4] = aabb.max[1];
                aamm[5] = aabb.max[2];
                let mx = mju_max(aabb.min[0].abs(), aabb.max[0].abs());
                let my = mju_max(aabb.min[1].abs(), aabb.max[1].abs());
                let mz = mju_max(aabb.min[2].abs(), aabb.max[2].abs());
                return Some((aamm, (mx * mx + my * my + mz * mz).sqrt()));
            }
            return None;
        }
        Ok(GeomType::Hfield) => {
            let hid = idx(model.geom_dataid[g]);
            let hsize = slice4(&model.hfield_size, 4 * hid);
            aamm[0] = -hsize[0];
            aamm[1] = -hsize[1];
            aamm[2] = -hsize[3];
            aamm[3] = hsize[0];
            aamm[4] = hsize[1];
            aamm[5] = hsize[2];
            let rbound = (hsize[0] * hsize[0]
                + hsize[1] * hsize[1]
                + mju_max(hsize[2] * hsize[2], hsize[3] * hsize[3]))
            .sqrt();
            return Some((aamm, rbound));
        }
        Ok(GeomType::Plane) => {
            aamm[0] = -MJ_MAXVAL;
            aamm[1] = -MJ_MAXVAL;
            aamm[2] = -MJ_MAXVAL;
            aamm[3] = MJ_MAXVAL;
            aamm[4] = MJ_MAXVAL;
            aamm[5] = 0.0;
            return Some((aamm, 0.0));
        }
        Ok(GeomType::Sphere) => {
            aamm[3] = size[0];
            aamm[4] = size[0];
            aamm[5] = size[0];
            size[0]
        }
        Ok(GeomType::Capsule) => {
            aamm[3] = size[0];
            aamm[4] = size[0];
            aamm[5] = size[0] + size[1];
            size[0] + size[1]
        }
        Ok(GeomType::Cylinder) => {
            aamm[3] = size[0];
            aamm[4] = size[0];
            aamm[5] = size[1];
            (size[0] * size[0] + size[1] * size[1]).sqrt()
        }
        Ok(GeomType::Ellipsoid) => {
            aamm[3..6].copy_from_slice(&size);
            mju_max(mju_max(size[0], size[1]), size[2])
        }
        Ok(GeomType::Box) => {
            aamm[3..6].copy_from_slice(&size);
            (size[0] * size[0] + size[1] * size[1] + size[2] * size[2]).sqrt()
        }
        Ok(_) | Err(_) => {
            aamm[3..6].copy_from_slice(&size);
            0.0
        }
    };

    aamm[0] = -aamm[3];
    aamm[1] = -aamm[4];
    aamm[2] = -aamm[5];
    Some((aamm, rbound))
}

#[allow(clippy::too_many_lines)]
fn set_bound(model: &mut MjModel) {
    let ngeom = mjsize_usize(model.ngeom);
    let nbody = mjsize_usize(model.nbody);

    for i in 0..ngeom {
        if model.geom_type[i] == (GeomType::Hfield as i32) {
            let hid = idx(model.geom_dataid[i]);
            let hsize = slice4(&model.hfield_size, 4 * hid);
            model.geom_size[3 * i] = hsize[0];
            model.geom_size[3 * i + 1] = hsize[1];
            model.geom_size[3 * i + 2] = hsize[2] / 4.0 + hsize[3] / 2.0;
        }

        if let Some((aamm, rbound)) = geom_bound(model, i) {
            for k in 0..3 {
                model.geom_aabb[6 * i + k] = (aamm[k + 3] + aamm[k]) / 2.0;
                model.geom_aabb[6 * i + k + 3] = (aamm[k + 3] - aamm[k]) / 2.0;
            }
            model.geom_rbound[i] = rbound;
        }
    }

    for i in 0..nbody {
        let mut contype: i32 = 0;
        let mut conaffinity: i32 = 0;
        let mut margin: Real = 0.0;
        let g_num = idx(model.body_geomnum[i]);
        if g_num > 0 {
            let g_start = idx(model.body_geomadr[i]);
            for g in g_start..g_start + g_num {
                contype |= model.geom_contype[g];
                conaffinity |= model.geom_conaffinity[g];
                margin = mju_max(margin, model.geom_margin[g] + model.geom_gap[g]);
            }
        }
        model.body_contype[i] = contype;
        model.body_conaffinity[i] = conaffinity;
        model.body_margin[i] = margin;
    }

    let mut nbvhmax: usize = 0;
    for &bnum in &model.body_bvhnum[..nbody] {
        nbvhmax = nbvhmax.max(usize::try_from(bnum.max(0)).unwrap_or(0));
    }
    let mut node = vec![0.0 as Real; 6 * nbvhmax.max(1)];

    for i in 0..nbody {
        let Ok(adr) = usize::try_from(model.body_bvhadr[i]) else {
            continue;
        };
        let num = idx(model.body_bvhnum[i]);
        if num == 0 {
            continue;
        }
        let ipos = slice3(&model.body_ipos, 3 * i);
        let iquat = slice4(&model.body_iquat, 4 * i);
        let qinv = neg_quat(&iquat);

        for j in (0..num).rev() {
            let g_raw = model.bvh_nodeid[adr + j];
            if let Ok(g) = usize::try_from(g_raw) {
                let aabb = slice6(&model.geom_aabb, 6 * g);
                let gpos = slice3(&model.geom_pos, 3 * g);
                let gquat = slice4(&model.geom_quat, 4 * g);
                let mut aamm = [
                    MJ_MAXVAL, MJ_MAXVAL, MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL, -MJ_MAXVAL,
                ];
                for v in 0..8_u8 {
                    let local_vert = [
                        aabb[0] + if (v & 1) != 0 { aabb[3] } else { -aabb[3] },
                        aabb[1] + if (v & 2) != 0 { aabb[4] } else { -aabb[4] },
                        aabb[2] + if (v & 4) != 0 { aabb[5] } else { -aabb[5] },
                    ];
                    let mut box_pt = rot_vec_quat(&local_vert, &gquat);
                    box_pt[0] += gpos[0] - ipos[0];
                    box_pt[1] += gpos[1] - ipos[1];
                    box_pt[2] += gpos[2] - ipos[2];
                    let vert = rot_vec_quat(&box_pt, &qinv);
                    for k in 0..3 {
                        aamm[k] = mju_min(aamm[k], vert[k]);
                        aamm[k + 3] = mju_max(aamm[k + 3], vert[k]);
                    }
                }
                node[6 * j..6 * (j + 1)].copy_from_slice(&aamm);
            } else {
                let c1_idx = idx(model.bvh_child[2 * (adr + j)]);
                let c2_idx = idx(model.bvh_child[2 * (adr + j) + 1]);
                let child1 = slice6(&node, 6 * c1_idx);
                let child2 = slice6(&node, 6 * c2_idx);
                let mut aamm = [0.0 as Real; 6];
                for k in 0..3 {
                    aamm[k] = mju_min(child1[k], child2[k]);
                    aamm[k + 3] = mju_max(child1[k + 3], child2[k + 3]);
                }
                node[6 * j..6 * (j + 1)].copy_from_slice(&aamm);
            }
        }

        for j in 0..num {
            let aamm = slice6(&node, 6 * j);
            let dst = &mut model.bvh_aabb[6 * (adr + j)..6 * (adr + j + 1)];
            for k in 0..3 {
                let mut lo = aamm[k];
                let mut hi = aamm[k + 3];
                if real_to_f64((lo - hi).abs()) < BOUND_EPS {
                    lo = f64_to_real(real_to_f64(lo) - BOUND_EPS);
                    hi = f64_to_real(real_to_f64(hi) + BOUND_EPS);
                }
                let c = (hi + lo) / 2.0;
                let mut s = mju_max((hi - lo) / 2.0, mju_max(hi - c, c - lo));

                let mut iter = 0_usize;
                while iter < 4 && (c + s < hi || c - s > lo) {
                    let step = mju_max(hi - (c + s), (c - s) - lo);
                    let next = s + step;
                    s = if next > s { next } else { s.next_up() };
                    iter += 1;
                }
                dst[k] = c;
                dst[k + 3] = s;
            }
        }
    }
}

// ------------------------------ 15-point Gauss-Kronrod fluid added mass (f64) ------------------------------

/// 15-point Gauss-Kronrod quadrature of the added-mass coefficient `kappa` of an ellipsoid with
/// semi-axes `(dx, dy, dz)` along `dx` (`addedMassKappa`).
///
/// Always executes in `f64` regardless of `single-precision` to match upstream `double` promotion.
#[allow(clippy::excessive_precision)]
fn added_mass_kappa(dx: f64, dy: f64, dz: f64) -> f64 {
    const KRONROD_W: [f64; 15] = [
        0.011_467_66,
        0.031_546_05,
        0.052_395_01,
        0.070_326_63,
        0.084_502_36,
        0.095_175_29,
        0.102_216_47,
        0.104_741_07,
        0.102_216_47,
        0.095_175_29,
        0.084_502_36,
        0.070_326_63,
        0.052_395_01,
        0.031_546_05,
        0.011_467_66,
    ];
    const KRONROD_L: [f64; 15] = [
        7.865_151_709_349_917e-08,
        1.734_797_691_390_727_4e-05,
        0.000_354_800_814_450_619_3,
        0.002_846_636_252_924_549,
        0.014_094_260_903_596_077,
        0.053_063_261_727_396_636,
        0.170_419_787_413_177_73,
        0.5,
        1.403_630_154_868_699_1,
        3.935_348_482_702_264_2,
        11.644_841_677_041_734,
        39.531_878_074_109_03,
        177.571_136_222_080_1,
        1_429.477_291_293_739_7,
        54_087.416_549_217_705,
    ];
    const KRONROD_D: [f64; 15] = [
        5.538_677_720_489_877e-05,
        0.002_080_868_285_293_228,
        0.016_514_126_520_723_166,
        0.072_619_003_443_708_77,
        0.239_852_434_018_626_02,
        0.686_831_824_902_072_5,
        1.855_112_951_918_289_4,
        5.0,
        14.060_031_152_313_941,
        43.289_412_396_110_09,
        156.585_463_763_971_12,
        747.982_608_530_502_4,
        5_827.404_295_002_711_5,
        116_754.019_794_451_2,
        25_482_945.327_264_845,
    ];

    let invdx2 = 1.0 / (dx * dx);
    let invdy2 = 1.0 / (dy * dy);
    let invdz2 = 1.0 / (dz * dz);

    let scale = (dx * dx * dx * dy * dz).powf(0.4);
    let mut kappa: f64 = 0.0;
    for i in 0..15 {
        let lambda = scale * KRONROD_L[i];
        let denom = (1.0 + lambda * invdx2)
            * ((1.0 + lambda * invdx2) * (1.0 + lambda * invdy2) * (1.0 + lambda * invdz2)).sqrt();
        kappa += scale * KRONROD_D[i] / denom * KRONROD_W[i];
    }
    kappa * invdx2
}

fn set_fluid(model: &mut MjModel) {
    let ngeom = mjsize_usize(model.ngeom);
    for i in 0..ngeom {
        if model.geom_fluid[MJ_NFLUID * i] <= 0.0 {
            continue;
        }

        let gtype = GeomType::try_from(model.geom_type[i]).unwrap_or(GeomType::Box);
        let semiaxes = geom_semi_axes(&slice3(&model.geom_size, 3 * i), gtype);
        let dx = real_to_f64(semiaxes[0]);
        let dy = real_to_f64(semiaxes[1]);
        let dz = real_to_f64(semiaxes[2]);

        let volume = 4.0 / 3.0 * core::f64::consts::PI * dx * dy * dz;

        let kx = added_mass_kappa(dx, dy, dz);
        let ky = added_mass_kappa(dy, dz, dx);
        let kz = added_mass_kappa(dz, dx, dy);

        let yz = dy * dy - dz * dz;
        let zx = dz * dz - dx * dx;
        let xy = dx * dx - dy * dy;

        let ixfac = yz * yz * (kz - ky).abs()
            / f64::max(
                BOUND_EPS,
                (2.0 * yz + (dy * dy + dz * dz) * (ky - kz)).abs(),
            );
        let iyfac = zx * zx * (kx - kz).abs()
            / f64::max(
                BOUND_EPS,
                (2.0 * zx + (dz * dz + dx * dx) * (kz - kx)).abs(),
            );
        let izfac = xy * xy * (ky - kx).abs()
            / f64::max(
                BOUND_EPS,
                (2.0 * xy + (dx * dx + dy * dy) * (kx - ky)).abs(),
            );

        let fluid = &mut model.geom_fluid[MJ_NFLUID * i..MJ_NFLUID * (i + 1)];
        fluid[6] = f64_to_real(volume * kx / f64::max(BOUND_EPS, 2.0 - kx));
        fluid[7] = f64_to_real(volume * ky / f64::max(BOUND_EPS, 2.0 - ky));
        fluid[8] = f64_to_real(volume * kz / f64::max(BOUND_EPS, 2.0 - kz));
        fluid[9] = f64_to_real(volume * ixfac / 5.0);
        fluid[10] = f64_to_real(volume * iyfac / 5.0);
        fluid[11] = f64_to_real(volume * izfac / 5.0);
    }
}

// ------------------------------ Fixed topology & sleep policy resolution ------------------------------

#[inline]
fn record_actuator_id(dst: &mut i32, actid: i32) {
    *dst = if *dst == -1 { actid } else { -2 };
}

#[inline]
fn disable_auto_sleep(model: &mut MjModel, treeid: i32) {
    if let Ok(tid) = usize::try_from(treeid)
        && model.tree_sleep_policy[tid] == (SleepPolicy::Auto as i32)
    {
        model.tree_sleep_policy[tid] = SleepPolicy::AutoNever as i32;
    }
}

#[allow(clippy::too_many_lines)]
fn set_fixed(model: &mut MjModel) {
    let nbody = mjsize_usize(model.nbody);
    let ngeom = mjsize_usize(model.ngeom);
    let npair = mjsize_usize(model.npair);
    let njnt = mjsize_usize(model.njnt);
    let ntendon = mjsize_usize(model.ntendon);
    let nactuator = mjsize_usize(model.nactuator);
    let ntree = mjsize_usize(model.ntree);
    let nv = mjsize_usize(model.nv);
    let nflex = mjsize_usize(model.nflex);

    // Subtree masses.
    model.body_subtreemass[..nbody].copy_from_slice(&model.body_mass[..nbody]);
    for i in (1..nbody).rev() {
        let parent = idx(model.body_parentid[i]);
        model.body_subtreemass[parent] += model.body_subtreemass[i];
    }

    // Gravity compensation count and flag.
    let mut ngravcomp: MjSize = 0;
    for &gc in &model.body_gravcomp[..nbody] {
        if gc > 0.0 {
            ngravcomp += 1;
        }
    }
    model.ngravcomp = ngravcomp;
    model.flg_gravcomp = ngravcomp > 0;

    // Surface velocity flag.
    model.flg_surfacevel = (0..ngeom).any(|i| {
        let sv = &model.geom_surfacevel[6 * i..6 * (i + 1)];
        sv.iter().any(|&v| v != 0.0)
    });

    // Contact adhesion flag.
    model.flg_adhesion = (0..ngeom).any(|i| model.geom_adhesion[i] != 0.0)
        || (0..npair).any(|i| model.pair_adhesion[i] != 0.0);

    // Damping/armature actuator attachments on joints and tendons.
    model.jnt_actuatorid[..njnt].fill(-1);
    model.tendon_actuatorid[..ntendon].fill(-1);
    for i in 0..nactuator {
        if model.actuator_damping[i] == 0.0
            && is_zero(&model.actuator_dampingpoly[MJ_NPOLY * i..MJ_NPOLY * (i + 1)])
            && model.actuator_armature[i] == 0.0
        {
            continue;
        }
        let act_i32 = to_i32(i);
        match TrnType::try_from(model.actuator_trntype[i]) {
            Ok(TrnType::Joint | TrnType::JointInParent) => {
                let jid = idx(model.actuator_trnid[2 * i]);
                record_actuator_id(&mut model.jnt_actuatorid[jid], act_i32);
            }
            Ok(TrnType::Tendon) => {
                let tid = idx(model.actuator_trnid[2 * i]);
                record_actuator_id(&mut model.tendon_actuatorid[tid], act_i32);
            }
            _ => {}
        }
    }

    // body_treeid.
    for i in 0..nbody {
        let weldid = idx(model.body_weldid[i]);
        model.body_treeid[i] = if model.body_dofnum[weldid] == 0 {
            -1
        } else {
            model.dof_treeid[idx(model.body_dofadr[weldid])]
        };
    }

    // tree_bodyadr, tree_bodynum.
    model.tree_bodynum[..ntree].fill(0);
    let mut tree_current: i32 = -1;
    for (i, &treeid) in model.body_treeid.iter().enumerate().take(nbody).skip(1) {
        if treeid != -1 {
            if treeid > tree_current {
                tree_current += 1;
                model.tree_bodyadr[idx(tree_current)] = to_i32(i);
            }
            model.tree_bodynum[idx(tree_current)] += 1;
        }
    }

    // tree_dofadr, tree_dofnum.
    model.tree_dofnum[..ntree].fill(0);
    tree_current = -1;
    for (i, &dof_tree) in model.dof_treeid.iter().enumerate().take(nv) {
        if dof_tree > tree_current {
            tree_current += 1;
            model.tree_dofadr[idx(tree_current)] = to_i32(i);
        }
        model.tree_dofnum[idx(tree_current)] += 1;
    }

    // tendon_treeid, tendon_treenum.
    let mut tree_marker = vec![false; ntree];
    for i in 0..ntendon {
        tree_marker.fill(false);
        model.tendon_treenum[i] = 0;
        model.tendon_treeid[2 * i] = -1;
        model.tendon_treeid[2 * i + 1] = -1;

        let t_start = idx(model.tendon_adr[i]);
        let t_end = t_start + idx(model.tendon_num[i]);
        for j in t_start..t_end {
            let wrap_treeid = wrap_body_tree_id(model, j);
            if let Ok(wtu) = usize::try_from(wrap_treeid)
                && !tree_marker[wtu]
            {
                tree_marker[wtu] = true;
                if model.tendon_treenum[i] == 0 {
                    model.tendon_treeid[2 * i] = wrap_treeid;
                } else if model.tendon_treenum[i] == 1 {
                    model.tendon_treeid[2 * i + 1] = wrap_treeid;
                }
                model.tendon_treenum[i] += 1;
            }
        }
    }

    // Reset previously resolved AUTO_* policies back to AUTO.
    for policy in &mut model.tree_sleep_policy[..ntree] {
        if *policy == (SleepPolicy::AutoNever as i32)
            || *policy == (SleepPolicy::AutoAllowed as i32)
        {
            *policy = SleepPolicy::Auto as i32;
        }
    }

    // Actuators: disable auto-sleep on actuated trees.
    for i in 0..nactuator {
        let tid = model.actuator_trnid[2 * i];
        let tid2 = model.actuator_trnid[2 * i + 1];
        let (bodyid, bodyid2) = match TrnType::try_from(model.actuator_trntype[i]) {
            Ok(TrnType::Joint | TrnType::JointInParent) => (model.jnt_bodyid[idx(tid)], -1),
            Ok(TrnType::So3) => {
                let b1 = if tid2 >= 0 {
                    model.site_bodyid[idx(tid)]
                } else {
                    model.jnt_bodyid[idx(tid)]
                };
                let b2 = if tid2 >= 0 {
                    model.site_bodyid[idx(tid2)]
                } else {
                    -1
                };
                (b1, b2)
            }
            Ok(TrnType::Site | TrnType::SliderCrank) => {
                let b1 = model.site_bodyid[idx(tid)];
                let b2 = if tid2 >= 0 {
                    model.site_bodyid[idx(tid2)]
                } else {
                    -1
                };
                (b1, b2)
            }
            Ok(TrnType::Body) => (tid, -1),
            Ok(TrnType::Tendon) => {
                let tu = idx(tid);
                let t_start = idx(model.tendon_adr[tu]);
                let t_end = t_start + idx(model.tendon_num[tu]);
                for j in t_start..t_end {
                    let wtid = wrap_body_tree_id(model, j);
                    disable_auto_sleep(model, wtid);
                }
                continue;
            }
            Ok(TrnType::Undefined) | Err(_) => continue,
        };

        if let Ok(b1) = usize::try_from(bodyid) {
            let t1 = model.body_treeid[b1];
            disable_auto_sleep(model, t1);
        }
        if let Ok(b2) = usize::try_from(bodyid2) {
            let t2 = model.body_treeid[b2];
            disable_auto_sleep(model, t2);
        }
    }

    // Multi-tree tendons (>2 trees, or 2 trees with stiffness/damping) disable auto-sleep.
    for i in 0..ntendon {
        let treenum = model.tendon_treenum[i];
        if treenum < 2 {
            continue;
        }
        if treenum == 2 && !tendon_has_stiffness(model, i) && !tendon_has_damping(model, i) {
            continue;
        }

        tree_marker.fill(false);
        let t_start = idx(model.tendon_adr[i]);
        let t_end = t_start + idx(model.tendon_num[i]);
        for j in t_start..t_end {
            let treeid = wrap_body_tree_id(model, j);
            if let Ok(tu) = usize::try_from(treeid)
                && !tree_marker[tu]
            {
                tree_marker[tu] = true;
                if model.tree_sleep_policy[tu] == (SleepPolicy::Auto as i32) {
                    model.tree_sleep_policy[tu] = SleepPolicy::AutoNever as i32;
                }
            }
        }
    }

    // Flexes: constraint-free flexes disable auto-sleep unless metric-coupled.
    for i in 0..nflex {
        if model.flex_edgeequality[i] != 0 || eff_flex_possible(model, i) {
            continue;
        }

        if model.flex_interp[i] != 0 {
            let n_start = idx(model.flex_nodeadr[i]);
            let n_end = n_start + idx(model.flex_nodenum[i]);
            for j in n_start..n_end {
                let bid = idx(model.flex_nodebodyid[j]);
                let tid = model.body_treeid[bid];
                disable_auto_sleep(model, tid);
            }
        } else {
            let v_start = idx(model.flex_vertadr[i]);
            let v_end = v_start + idx(model.flex_vertnum[i]);
            for j in v_start..v_end {
                let bid = idx(model.flex_vertbodyid[j]);
                let tid = model.body_treeid[bid];
                disable_auto_sleep(model, tid);
            }
            if model.flex_dim[i] == 1
                && let Ok(badr) = usize::try_from(model.flex_bendingadr[i])
            {
                let nhinge = real_to_usize(model.flex_bending[badr]);
                for e in 0..=nhinge {
                    if let Some(jnt) = rod_chain_twist_jnt(model, i, e) {
                        let tid = model.dof_treeid[idx(model.jnt_dofadr[jnt])];
                        disable_auto_sleep(model, tid);
                    }
                }
            }
        }
    }

    // Resolve remaining AUTO trees to AUTO_ALLOWED.
    for policy in &mut model.tree_sleep_policy[..ntree] {
        if *policy == (SleepPolicy::Auto as i32) {
            *policy = SleepPolicy::AutoAllowed as i32;
        }
    }
}

// ------------------------------ Tendon & flex Jacobian sparsity ------------------------------

fn make_tendon_sparse(model: &mut MjModel) {
    let ntendon = mjsize_usize(model.ntendon);
    if ntendon == 0 {
        return;
    }

    model.ten_J_rownnz[..ntendon].fill(0);
    model.ten_J_rowadr[..ntendon].fill(0);

    for i in 0..ntendon {
        let r_adr = if i > 0 {
            idx(model.ten_J_rowadr[i - 1] + model.ten_J_rownnz[i - 1])
        } else {
            0
        };
        model.ten_J_rowadr[i] = to_i32(r_adr);
        let adr = idx(model.tendon_adr[i]);
        let num = idx(model.tendon_num[i]);

        let nnz = if model.tendon_type[i] == (TendonType::Fixed as i32) {
            for j in 0..num {
                let jnt = idx(model.wrap_objid[adr + j]);
                model.ten_J_colind[r_adr + j] = model.jnt_dofadr[jnt];
            }
            num
        } else {
            let mut lca: Option<usize> = None;
            for j in 0..num {
                if let Some(bodyid) = wrap_body_id(model, adr + j) {
                    lca = Some(lca.map_or(bodyid, |cur| body_lca(model, cur, bodyid)));
                }
            }
            let lca_body = lca.unwrap_or(0);

            let mut count = 0_usize;
            for j in 0..num {
                if let Some(mut bid) = wrap_body_id(model, adr + j) {
                    while bid > lca_body {
                        let bdofadr = model.body_dofadr[bid];
                        let bdofnum = idx(model.body_dofnum[bid]);
                        for k in 0..bdofnum {
                            let dof = bdofadr + to_i32(k);
                            if !model.ten_J_colind[r_adr..r_adr + count].contains(&dof) {
                                model.ten_J_colind[r_adr + count] = dof;
                                count += 1;
                            }
                        }
                        bid = idx(model.body_parentid[bid]);
                    }
                }
            }
            count
        };

        model.ten_J_rownnz[i] = to_i32(nnz);
        model.ten_J_colind[r_adr..r_adr + nnz].sort_unstable();
    }
}

fn make_flex_sparse(model: &mut MjModel, data: &MjData) {
    let nflex = mjsize_usize(model.nflex);
    if nflex == 0 {
        return;
    }

    let nv = mjsize_usize(model.nv);
    let nflexedge = mjsize_usize(model.nflexedge);
    let njfe = mjsize_usize(model.nJfe);

    model.flexedge_J_rowadr[..nflexedge].fill(0);
    model.flexedge_J_rownnz[..nflexedge].fill(0);
    model.flexedge_J_colind[..njfe].fill(0);

    let mut chain = vec![0_i32; nv];
    let dummy_pos = [0.0 as Real; 3];
    let mut total_nnz = 0_usize;

    for f in 0..nflex {
        let edgenum = idx(model.flex_edgenum[f]);
        if edgenum == 0 {
            continue;
        }
        let ebase = idx(model.flex_edgeadr[f]);

        if model.flex_rigid[f] || model.flex_interp[f] != 0 {
            model.flexedge_J_rowadr[ebase..ebase + edgenum].fill(to_i32(total_nnz));
            continue;
        }

        let skip_jacobian = model.flex_edgeequality[f] != 1
            && model.flex_edgedamping[f] == 0.0
            && model.flex_edgestiffness[f] == 0.0
            && model.flex_damping[f] == 0.0;

        let vbase = idx(model.flex_vertadr[f]);
        for e in 0..edgenum {
            model.flexedge_J_rowadr[ebase + e] = to_i32(total_nnz);
            if skip_jacobian {
                continue;
            }

            let v1 = idx(model.flex_edge[2 * (ebase + e)]);
            let v2 = idx(model.flex_edge[2 * (ebase + e) + 1]);
            let b1 = idx(model.flex_vertbodyid[vbase + v1]);
            let b2 = idx(model.flex_vertbodyid[vbase + v2]);

            let nv_edge = jac_dif_pair(
                model,
                data,
                Some(&mut chain),
                b1,
                b2,
                &dummy_pos,
                &dummy_pos,
                None,
                None,
                None,
                None,
                None,
                None,
                true,
                false,
            );

            model.flexedge_J_rownnz[ebase + e] = to_i32(nv_edge);
            model.flexedge_J_colind[total_nnz..total_nnz + nv_edge]
                .copy_from_slice(&chain[..nv_edge]);
            total_nnz += nv_edge;
        }
    }
}

// ------------------------------ Kinematics0, flex contact weights & spool0 ------------------------------

fn set_spool0(model: &mut MjModel, data: &MjData) {
    let nwrap = mjsize_usize(model.nwrap);
    for i in 0..nwrap {
        if model.wrap_type[i] != (WrapType::Spool as i32) {
            continue;
        }

        let geomid = idx(model.wrap_objid[i]);
        let xpos = slice3(&data.geom_xpos, 3 * geomid);
        let xmat = slice9(&data.geom_xmat, 9 * geomid);
        let mut p = [[0.0 as Real; 2]; 2];
        for (k, pk) in p.iter_mut().enumerate() {
            let nbr = if k == 0 { i - 1 } else { i + 1 };
            let id = idx(model.wrap_objid[nbr]);
            let is_site = model.wrap_type[nbr] == (WrapType::Site as i32);
            let x = if is_site {
                slice3(&data.site_xpos, 3 * id)
            } else {
                slice3(&data.geom_xpos, 3 * id)
            };
            let dif = [x[0] - xpos[0], x[1] - xpos[1], x[2] - xpos[2]];
            pk[0] = xmat[0] * dif[0] + xmat[3] * dif[1] + xmat[6] * dif[2];
            pk[1] = xmat[1] * dif[0] + xmat[4] * dif[1] + xmat[7] * dif[2];
        }

        let bodyid = idx(model.geom_bodyid[geomid]);
        let last_jnt = idx(model.body_jntadr[bodyid] + model.body_jntnum[bodyid] - 1);
        let axis = slice3(&data.xaxis, 3 * last_jnt);
        let sgn: Real = if axis[0] * xmat[2] + axis[1] * xmat[5] + axis[2] * xmat[8] < 0.0 {
            -1.0
        } else {
            1.0
        };

        let angle = -sgn
            * (p[0][0] * p[1][1] - p[0][1] * p[1][0]).atan2(p[0][0] * p[1][0] + p[0][1] * p[1][1]);
        let two_pi = 2.0 * MJ_PI;
        model.wrap_prm[i] =
            angle + two_pi * i32_to_real(mju_round((model.wrap_prm[i] - angle) / two_pi));
    }
}

fn kinematics0(model: &mut MjModel, data: &mut MjData, spool: bool) {
    let nq = mjsize_usize(model.nq);
    copy(&mut data.qpos[..nq], &model.qpos0[..nq]);
    kinematics(model, data);
    com_pos(model, data);
    if spool {
        set_spool0(model, data);
    }
    tendon(model, data);
    flex_skip(model, data, false);
    transmission(model, data);
}

#[inline]
fn sort3_int(a: i32, b: i32, c: i32) -> [i32; 3] {
    let mut v = [a, b, c];
    if v[0] > v[1] {
        v.swap(0, 1);
    }
    if v[1] > v[2] {
        v.swap(1, 2);
    }
    if v[0] > v[1] {
        v.swap(0, 1);
    }
    v
}

#[inline]
fn tri_area(p0: &[Real; 3], p1: &[Real; 3], p2: &[Real; 3]) -> Real {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let cr = cross(&e1, &e2);
    norm3(&cr) / 2.0
}

#[inline]
fn tet_volume(p0: &[Real; 3], p1: &[Real; 3], p2: &[Real; 3], p3: &[Real; 3]) -> Real {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let e3 = sub3(p3, p0);
    let cr = cross(&e1, &e2);
    dot3(&cr, &e3).abs() / 6.0
}

#[derive(Clone, Copy)]
struct ShellFace {
    v: [i32; 3],
    area: Real,
}

#[allow(clippy::too_many_lines)]
fn set_flex_contact_weights(model: &mut MjModel, data: &MjData) {
    let nflexvert = mjsize_usize(model.nflexvert);
    let nflexelem = mjsize_usize(model.nflexelem);
    let nflex = mjsize_usize(model.nflex);

    zero(&mut model.flexvert_weight0[..nflexvert]);
    zero(&mut model.flexelem_weight0[..nflexelem]);

    for f in 0..nflex {
        let dim = model.flex_dim[f];
        let nvert_i = model.flex_vertnum[f];
        let nelem_i = model.flex_elemnum[f];
        if nvert_i <= 0
            || nelem_i <= 0
            || model.flex_vertadr[f] < 0
            || model.flex_elemadr[f] < 0
            || model.flex_elemdataadr[f] < 0
        {
            continue;
        }

        let vadr = idx(model.flex_vertadr[f]);
        let nvert = idx(nvert_i);
        let eadr = idx(model.flex_elemadr[f]);
        let nelem = idx(nelem_i);
        let edataadr = idx(model.flex_elemdataadr[f]);

        let vx = &data.flexvert_xpos[3 * vadr..3 * (vadr + nvert)];
        let vw = &mut model.flexvert_weight0[vadr..vadr + nvert];
        let ew = &mut model.flexelem_weight0[eadr..eadr + nelem];

        if dim == 1 {
            let mut total: Real = 0.0;
            for (e, ew_e) in ew.iter_mut().enumerate() {
                let el0 = idx(model.flex_elem[edataadr + 2 * e]);
                let el1 = idx(model.flex_elem[edataadr + 2 * e + 1]);
                let len = dist3(&slice3(vx, 3 * el0), &slice3(vx, 3 * el1));
                *ew_e = len;
                vw[el0] += len / 2.0;
                vw[el1] += len / 2.0;
                total += len;
            }
            if total > MJ_MINVAL {
                scl_in_place(vw, 1.0 / total);
                scl_in_place(ew, 1.0 / total);
            } else {
                fill(vw, 1.0 / usize_to_real(nvert));
                fill(ew, 1.0 / usize_to_real(nelem));
            }
        } else if dim == 2 {
            let mut total: Real = 0.0;
            for (e, ew_e) in ew.iter_mut().enumerate() {
                let el0 = idx(model.flex_elem[edataadr + 3 * e]);
                let el1 = idx(model.flex_elem[edataadr + 3 * e + 1]);
                let el2 = idx(model.flex_elem[edataadr + 3 * e + 2]);
                let area = tri_area(
                    &slice3(vx, 3 * el0),
                    &slice3(vx, 3 * el1),
                    &slice3(vx, 3 * el2),
                );
                *ew_e = area;
                let third = area / 3.0;
                vw[el0] += third;
                vw[el1] += third;
                vw[el2] += third;
                total += area;
            }
            if total > MJ_MINVAL {
                scl_in_place(vw, 1.0 / total);
                scl_in_place(ew, 1.0 / total);
            } else {
                fill(vw, 1.0 / usize_to_real(nvert));
                fill(ew, 1.0 / usize_to_real(nelem));
            }
        } else if dim == 3 {
            const TET_FACE: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
            let mut total_area: Real = 0.0;
            let nshell_i = model.flex_shellnum[f];
            if nshell_i > 0
                && let Ok(shelldataadr) = usize::try_from(model.flex_shelldataadr[f])
            {
                let nshell = idx(nshell_i);
                let shell = &model.flex_shell[shelldataadr..shelldataadr + 3 * nshell];
                let mut faces = Vec::with_capacity(nshell);

                for s in 0..nshell {
                    let a = shell[3 * s];
                    let b = shell[3 * s + 1];
                    let c = shell[3 * s + 2];
                    let (au, bu, cu) = (idx(a), idx(b), idx(c));
                    let area = tri_area(
                        &slice3(vx, 3 * au),
                        &slice3(vx, 3 * bu),
                        &slice3(vx, 3 * cu),
                    );
                    let third = area / 3.0;
                    vw[au] += third;
                    vw[bu] += third;
                    vw[cu] += third;
                    total_area += area;
                    faces.push(ShellFace {
                        v: sort3_int(a, b, c),
                        area,
                    });
                }

                if total_area > MJ_MINVAL {
                    faces.sort_by_key(|face| face.v);
                    for (e, ew_e) in ew.iter_mut().enumerate() {
                        let el = &model.flex_elem[edataadr + 4 * e..edataadr + 4 * (e + 1)];
                        let mut earea: Real = 0.0;
                        for tk in &TET_FACE {
                            let key = sort3_int(el[tk[0]], el[tk[1]], el[tk[2]]);
                            if let Ok(found) = faces.binary_search_by_key(&key, |face| face.v) {
                                earea += faces[found].area;
                            }
                        }
                        *ew_e = earea;
                    }
                    scl_in_place(vw, 1.0 / total_area);
                    scl_in_place(ew, 1.0 / total_area);
                } else {
                    zero(vw);
                }
            }

            let need_vol = total_area <= MJ_MINVAL
                || vw.iter().any(|&w| w <= 0.0)
                || ew.iter().any(|&w| w <= 0.0);
            if need_vol {
                let mut vvol = vec![0.0 as Real; nvert];
                let mut total_vol: Real = 0.0;
                for e in 0..nelem {
                    let el = &model.flex_elem[edataadr + 4 * e..edataadr + 4 * (e + 1)];
                    let (v0, v1, v2, v3) = (idx(el[0]), idx(el[1]), idx(el[2]), idx(el[3]));
                    let vol = tet_volume(
                        &slice3(vx, 3 * v0),
                        &slice3(vx, 3 * v1),
                        &slice3(vx, 3 * v2),
                        &slice3(vx, 3 * v3),
                    );
                    let quarter = vol / 4.0;
                    vvol[v0] += quarter;
                    vvol[v1] += quarter;
                    vvol[v2] += quarter;
                    vvol[v3] += quarter;
                    total_vol += vol;
                }
                if total_vol > MJ_MINVAL {
                    for v in 0..nvert {
                        if vw[v] <= 0.0 {
                            vw[v] = vvol[v] / total_vol;
                        }
                    }
                    for (e, ew_e) in ew.iter_mut().enumerate() {
                        if *ew_e <= 0.0 {
                            let el = &model.flex_elem[edataadr + 4 * e..edataadr + 4 * (e + 1)];
                            *ew_e = tet_volume(
                                &slice3(vx, 3 * idx(el[0])),
                                &slice3(vx, 3 * idx(el[1])),
                                &slice3(vx, 3 * idx(el[2])),
                                &slice3(vx, 3 * idx(el[3])),
                            ) / total_vol;
                        }
                    }
                } else if total_area <= MJ_MINVAL {
                    fill(vw, 1.0 / usize_to_real(nvert));
                    fill(ew, 1.0 / usize_to_real(nelem));
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn set_kinematics0(model: &mut MjModel, data: &MjData) {
    let nflexedge = mjsize_usize(model.nflexedge);
    let nflex = mjsize_usize(model.nflex);
    let ntendon = mjsize_usize(model.ntendon);
    let nout = mjsize_usize(model.nout);
    let neq = mjsize_usize(model.neq);
    let ncam = mjsize_usize(model.ncam);
    let nlight = mjsize_usize(model.nlight);

    copy(
        &mut model.flexedge_length0[..nflexedge],
        &data.flexedge_length[..nflexedge],
    );
    for f in 0..nflex {
        if model.flex_interp[f] != 0 && model.flex_edgenum[f] > 0 {
            let e_start = idx(model.flex_edgeadr[f]);
            let e_end = e_start + idx(model.flex_edgenum[f]);
            zero(&mut model.flexedge_length0[e_start..e_end]);
        }
    }

    set_flex_contact_weights(model, data);
    copy(
        &mut model.tendon_length0[..ntendon],
        &data.ten_length[..ntendon],
    );
    copy(
        &mut model.actuator_length0[..nout],
        &data.actuator_length[..nout],
    );

    // Equality constraints between bodies: connect anchor in body2 and weld relpose when data[11] != 0.
    for i in 0..neq {
        if model.eq_objtype[i] != (ObjType::Body as i32) {
            continue;
        }
        let id1 = idx(model.eq_obj1id[i]);
        let id2 = idx(model.eq_obj2id[i]);
        let eq_base = MJ_NEQDATA * i;

        if model.eq_type[i] == (EqualityType::Connect as i32) {
            let anchor1 = slice3(&model.eq_data, eq_base);
            let mut pos = [0.0 as Real; 3];
            local_2_global(
                data,
                Some(&mut pos),
                None,
                Some(&anchor1),
                None,
                id1,
                SameFrame::None,
            );
            sub_from3(&mut pos, &slice3(&data.xpos, 3 * id2));
            let anchor2 = mul_mat_t_vec3(&slice9(&data.xmat, 9 * id2), &pos);
            model.eq_data[eq_base + 3..eq_base + 6].copy_from_slice(&anchor2);
        } else if model.eq_type[i] == (EqualityType::Weld as i32)
            && model.eq_data[eq_base + 11] != 0.0
        {
            let anchor2 = slice3(&model.eq_data, eq_base);
            let mut pos = [0.0 as Real; 3];
            local_2_global(
                data,
                Some(&mut pos),
                None,
                Some(&anchor2),
                None,
                id2,
                SameFrame::None,
            );
            sub_from3(&mut pos, &slice3(&data.xpos, 3 * id1));
            let anchor1 = mul_mat_t_vec3(&slice9(&data.xmat, 9 * id1), &pos);
            model.eq_data[eq_base + 3..eq_base + 6].copy_from_slice(&anchor1);

            let q1_inv = neg_quat(&slice4(&data.xquat, 4 * id1));
            let rel_quat = mul_quat(&q1_inv, &slice4(&data.xquat, 4 * id2));
            model.eq_data[eq_base + 6..eq_base + 10].copy_from_slice(&rel_quat);
        }
    }

    // Camera pos0, poscom0, mat0.
    for i in 0..ncam {
        let id = idx(model.cam_bodyid[i]);
        let id1_raw = model.cam_targetbodyid[i];
        let mut pos = [0.0 as Real; 3];
        let mut mat = [0.0 as Real; 9];
        let cpos = slice3(&model.cam_pos, 3 * i);
        let cquat = slice4(&model.cam_quat, 4 * i);
        local_2_global(
            data,
            Some(&mut pos),
            Some(&mut mat),
            Some(&cpos),
            Some(&cquat),
            id,
            SameFrame::None,
        );

        let pos0 = sub3(&pos, &slice3(&data.xpos, 3 * id));
        let com_target = usize::try_from(id1_raw).unwrap_or(id);
        let poscom0 = sub3(&pos, &slice3(&data.subtree_com, 3 * com_target));
        model.cam_pos0[3 * i..3 * i + 3].copy_from_slice(&pos0);
        model.cam_poscom0[3 * i..3 * i + 3].copy_from_slice(&poscom0);
        model.cam_mat0[9 * i..9 * (i + 1)].copy_from_slice(&mat);
    }

    // Light pos0, poscom0, dir0.
    for i in 0..nlight {
        let id = idx(model.light_bodyid[i]);
        let id1_raw = model.light_targetbodyid[i];
        let mut pos = [0.0 as Real; 3];
        let lpos = slice3(&model.light_pos, 3 * i);
        local_2_global(
            data,
            Some(&mut pos),
            None,
            Some(&lpos),
            None,
            id,
            SameFrame::None,
        );
        let mut dir = rot_vec_quat(
            &slice3(&model.light_dir, 3 * i),
            &slice4(&data.xquat, 4 * id),
        );
        let _ = normalize3(&mut dir);

        let pos0 = sub3(&pos, &slice3(&data.xpos, 3 * id));
        let com_target = usize::try_from(id1_raw).unwrap_or(id);
        let poscom0 = sub3(&pos, &slice3(&data.subtree_com, 3 * com_target));
        model.light_pos0[3 * i..3 * i + 3].copy_from_slice(&pos0);
        model.light_poscom0[3 * i..3 * i + 3].copy_from_slice(&poscom0);
        model.light_dir0[3 * i..3 * i + 3].copy_from_slice(&dir);
    }
}

// ------------------------------ Inertia0, body size & DOF lengths ------------------------------

#[allow(clippy::too_many_lines)]
fn set_inertia0(model: &mut MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let nbody = mjsize_usize(model.nbody);
    let njnt = mjsize_usize(model.njnt);
    let nflex = mjsize_usize(model.nflex);
    let nflexedge = mjsize_usize(model.nflexedge);
    let ntendon = mjsize_usize(model.ntendon);
    let nout = mjsize_usize(model.nout);

    let mut a_mat = [0.0 as Real; 36];
    let mut jac = vec![0.0 as Real; 6 * nv];
    let mut tmp = vec![0.0 as Real; 6 * nv];
    let mut moment = vec![0.0 as Real; nv];

    set_m0(model, data);
    make_m(model, data);
    factor_m(model, data);

    // body_invweight0.
    if nbody > 0 {
        model.body_invweight0[0] = 0.0;
        model.body_invweight0[1] = 0.0;
    }
    for i in 1..nbody {
        let weldid = idx(model.body_weldid[i]);
        if model.body_dofnum[weldid] == 0 {
            model.body_invweight0[2 * i] = 0.0;
            model.body_invweight0[2 * i + 1] = 0.0;
        } else if model.body_simple[i] == 2 {
            model.body_invweight0[2 * i] = 1.0 / mju_max(MJ_MINVAL, model.body_mass[i]);
            model.body_invweight0[2 * i + 1] = 0.0;
        } else {
            if nv > 0 {
                let (jacp, jacr) = jac.split_at_mut(3 * nv);
                jac_body_com(model, data, Some(jacp), Some(jacr), i);
                solve_m(model, data, &mut tmp, &jac, 6);
                mul_mat_mat_t(&mut a_mat, &jac, &tmp, 6, nv, 6);
            }
            model.body_invweight0[2 * i] = (a_mat[0] + a_mat[7] + a_mat[14]) / 3.0;
            model.body_invweight0[2 * i + 1] = (a_mat[21] + a_mat[28] + a_mat[35]) / 3.0;
        }
    }

    // dof_invweight0.
    for i in 0..njnt {
        let bi = idx(model.jnt_bodyid[i]);
        let id = idx(model.jnt_dofadr[i]);
        if model.body_simple[bi] == 2 {
            model.dof_invweight0[id] = 1.0 / mju_max(MJ_MINVAL, model.body_mass[bi]);
        } else {
            let dnum = match JointType::try_from(model.jnt_type[i]) {
                Ok(JointType::Free) => 6,
                Ok(JointType::Ball) => 3,
                _ => 1,
            };
            if nv > 0 {
                zero(&mut jac[..dnum * nv]);
                for j in 0..dnum {
                    jac[j * (nv + 1) + id] = 1.0;
                }
                solve_m(model, data, &mut tmp[..dnum * nv], &jac[..dnum * nv], dnum);
                mul_mat_mat_t(
                    &mut a_mat[..dnum * dnum],
                    &jac[..dnum * nv],
                    &tmp[..dnum * nv],
                    dnum,
                    nv,
                    dnum,
                );
            }
            if dnum == 6 {
                let lin = (a_mat[0] + a_mat[7] + a_mat[14]) / 3.0;
                let rot = (a_mat[21] + a_mat[28] + a_mat[35]) / 3.0;
                model.dof_invweight0[id] = lin;
                model.dof_invweight0[id + 1] = lin;
                model.dof_invweight0[id + 2] = lin;
                model.dof_invweight0[id + 3] = rot;
                model.dof_invweight0[id + 4] = rot;
                model.dof_invweight0[id + 5] = rot;
            } else if dnum == 3 {
                let rot = (a_mat[0] + a_mat[4] + a_mat[8]) / 3.0;
                model.dof_invweight0[id] = rot;
                model.dof_invweight0[id + 1] = rot;
                model.dof_invweight0[id + 2] = rot;
            } else {
                model.dof_invweight0[id] = a_mat[0];
            }
        }
    }

    // flexedge_invweight0, tendon_invweight0, actuator_acc0.
    zero(&mut model.flexedge_invweight0[..nflexedge]);
    if nv > 0 {
        for f in 0..nflex {
            if model.flex_interp[f] != 0 || model.flex_edgenum[f] == 0 {
                continue;
            }
            let e_start = idx(model.flex_edgeadr[f]);
            let e_end = e_start + idx(model.flex_edgenum[f]);
            let vadr = idx(model.flex_vertadr[f]);
            for i in e_start..e_end {
                let b1 = idx(model.flex_vertbodyid[vadr + idx(model.flex_edge[2 * i])]);
                let b2 = idx(model.flex_vertbodyid[vadr + idx(model.flex_edge[2 * i + 1])]);
                if model.flexedge_rigid[i] {
                    model.flexedge_invweight0[i] = 0.0;
                } else if model.body_simple[b1] == 2 && model.body_simple[b2] == 2 {
                    model.flexedge_invweight0[i] =
                        (1.0 / model.body_mass[b1] + 1.0 / model.body_mass[b2]) / 2.0;
                } else {
                    let (vec_in, vec_out) = tmp.split_at_mut(nv);
                    sparse2dense(
                        vec_in,
                        &data.flexedge_J,
                        1,
                        nv,
                        &model.flexedge_J_rownnz[i..=i],
                        &model.flexedge_J_rowadr[i..=i],
                        &model.flexedge_J_colind,
                    );
                    solve_m(model, data, &mut vec_out[..nv], vec_in, 1);
                    model.flexedge_invweight0[i] = dot(vec_in, &vec_out[..nv]);
                }
            }
        }

        for i in 0..ntendon {
            let (vec_in, vec_out) = tmp.split_at_mut(nv);
            sparse2dense(
                vec_in,
                &data.ten_J,
                1,
                nv,
                &model.ten_J_rownnz[i..=i],
                &model.ten_J_rowadr[i..=i],
                &model.ten_J_colind,
            );
            solve_m(model, data, &mut vec_out[..nv], vec_in, 1);
            model.tendon_invweight0[i] = dot(vec_in, &vec_out[..nv]);
        }

        for i in 0..nout {
            sparse2dense(
                &mut moment,
                &data.actuator_moment,
                1,
                nv,
                &data.moment_rownnz[i..=i],
                &data.moment_rowadr[i..=i],
                &data.moment_colind,
            );
            solve_m(model, data, &mut tmp[..nv], &moment, 1);
            model.actuator_acc0[i] = norm(&tmp[..nv]);
        }
    } else {
        zero(&mut model.tendon_invweight0[..ntendon]);
        zero(&mut model.actuator_acc0[..nout]);
    }
}

fn body_size(model: &MjModel, data: &MjData, body: &mut [Real]) {
    const MIN_BODY_SIZE: Real = f64_to_real(1e-5);
    let nbody = mjsize_usize(model.nbody);
    let njnt = mjsize_usize(model.njnt);
    let nflex = mjsize_usize(model.nflex);

    zero(&mut body[..nbody]);
    for i in 0..njnt {
        let id = idx(model.jnt_bodyid[i]);
        let anchor = slice3(&data.xanchor, 3 * i);
        body[id] = mju_max(body[id], dist3(&slice3(&data.xipos, 3 * id), &anchor));

        let pid = idx(model.body_parentid[id]);
        body[pid] = mju_max(body[pid], dist3(&slice3(&data.xipos, 3 * pid), &anchor));
    }
    if nbody > 0 {
        body[0] = 0.0;
    }

    for (i, body_i) in body.iter_mut().enumerate().take(nbody).skip(1) {
        let g_num = idx(model.body_geomnum[i]);
        if g_num == 0 {
            continue;
        }
        let g_start = idx(model.body_geomadr[i]);
        let g_end = g_start + g_num;
        let xipos = slice3(&data.xipos, 3 * i);
        for (id, &rbound) in model
            .geom_rbound
            .iter()
            .enumerate()
            .take(g_end)
            .skip(g_start)
        {
            if rbound > 0.0 {
                *body_i = mju_max(
                    *body_i,
                    rbound + dist3(&xipos, &slice3(&data.geom_xpos, 3 * id)),
                );
            }
        }
    }

    for f in 0..nflex {
        if model.flex_interp[f] != 0 {
            let n_start = idx(model.flex_nodeadr[f]);
            let n_end = n_start + idx(model.flex_nodenum[f]);
            for &nb1 in &model.flex_nodebodyid[n_start..n_end] {
                let b1 = idx(nb1);
                let p1 = slice3(&data.xpos, 3 * b1);
                for &nb2 in &model.flex_nodebodyid[n_start..n_end] {
                    let b2 = idx(nb2);
                    let edge = dist3(&p1, &slice3(&data.xpos, 3 * b2));
                    body[b1] = mju_max(body[b1], edge);
                }
            }
            continue;
        }
        if model.flex_edgenum[f] == 0 {
            continue;
        }
        let e_start = idx(model.flex_edgeadr[f]);
        let e_end = e_start + idx(model.flex_edgenum[f]);
        let vadr = idx(model.flex_vertadr[f]);
        for e in e_start..e_end {
            let b1 = idx(model.flex_vertbodyid[vadr + idx(model.flex_edge[2 * e])]);
            let b2 = idx(model.flex_vertbodyid[vadr + idx(model.flex_edge[2 * e + 1])]);
            let len0 = model.flexedge_length0[e];
            body[b1] = mju_max(body[b1], len0);
            body[b2] = mju_max(body[b2], len0);
        }
    }

    for slot in body.iter_mut().take(nbody).skip(1) {
        *slot = mju_max(*slot, MIN_BODY_SIZE);
    }
}

fn set_dof_length(model: &mut MjModel, data: &MjData) {
    let nbody = mjsize_usize(model.nbody);
    let nv = mjsize_usize(model.nv);
    let mut body = vec![0.0 as Real; nbody];
    body_size(model, data, &mut body);

    for i in 0..nv {
        model.dof_length[i] = 1.0;
        let jnt = idx(model.dof_jntid[i]);
        let jtype = JointType::try_from(model.jnt_type[jnt]);
        let offset = to_i32(i) - model.jnt_dofadr[jnt];
        if matches!(jtype, Ok(JointType::Ball | JointType::Hinge))
            || (jtype == Ok(JointType::Free) && offset >= 3)
        {
            model.dof_length[i] = body[idx(model.dof_bodyid[i])];
        }
    }
}

fn set_spring(model: &MjModel, data: &mut MjData) {
    let nq = mjsize_usize(model.nq);
    copy(&mut data.qpos[..nq], &model.qpos_spring[..nq]);
    kinematics(model, data);
    com_pos(model, data);
    tendon(model, data);
    transmission(model, data);
}

// ------------------------------ Compilation-only derived constants ------------------------------

#[inline]
fn update_box(xmin: &mut [Real; 3], xmax: &mut [Real; 3], pos: &[Real; 3], radius: Real) {
    for i in 0..3 {
        xmin[i] = mju_min(xmin[i], pos[i] - radius);
        xmax[i] = mju_max(xmax[i], pos[i] + radius);
    }
}

fn set_stat(model: &mut MjModel, data: &MjData) {
    const MIN_EXTENT: Real = f64_to_real(1e-5);
    const TENTH: Real = f64_to_real(0.1);
    const HUNDREDTH: Real = f64_to_real(0.01);

    let nbody = mjsize_usize(model.nbody);
    let njnt = mjsize_usize(model.njnt);
    let nsite = mjsize_usize(model.nsite);
    let ngeom = mjsize_usize(model.ngeom);
    let nv = mjsize_usize(model.nv);

    let mut xmin = [MJ_MAXVAL; 3];
    let mut xmax = [-MJ_MAXVAL; 3];

    for i in 1..nbody {
        update_box(&mut xmin, &mut xmax, &slice3(&data.xpos, 3 * i), 0.0);
        update_box(&mut xmin, &mut xmax, &slice3(&data.xipos, 3 * i), 0.0);
    }
    for i in 0..njnt {
        update_box(&mut xmin, &mut xmax, &slice3(&data.xanchor, 3 * i), 0.0);
    }
    for i in 0..nsite {
        update_box(&mut xmin, &mut xmax, &slice3(&data.site_xpos, 3 * i), 0.0);
    }
    for i in 0..ngeom {
        let rbound = if model.geom_rbound[i] > 0.0 {
            model.geom_rbound[i]
        } else if model.geom_type[i] == (GeomType::Plane as i32) {
            if model.geom_size[3 * i] != 0.0 || model.geom_size[3 * i + 1] != 0.0 {
                mju_max(model.geom_size[3 * i], model.geom_size[3 * i + 1]) * TENTH
            } else {
                HUNDREDTH
            }
        } else if model.geom_type[i] == (GeomType::Hfield as i32) {
            let j = idx(model.geom_dataid[i]);
            let hs = slice4(&model.hfield_size, 4 * j);
            mju_max(hs[0], mju_max(hs[1], mju_max(hs[2], hs[3]))) * TENTH
        } else {
            0.0
        };
        update_box(
            &mut xmin,
            &mut xmax,
            &slice3(&data.geom_xpos, 3 * i),
            rbound,
        );
    }

    let sum_box = add3(&xmin, &xmax);
    model.stat.center = scl3(&sum_box, 0.5);

    if xmax[0] > xmin[0] || xmax[1] > xmin[1] || xmax[2] > xmin[2] {
        model.stat.extent = mju_max(
            MIN_EXTENT,
            mju_max(
                xmax[0] - xmin[0],
                mju_max(xmax[1] - xmin[1], xmax[2] - xmin[2]),
            ),
        );
    }

    if nbody > 1 {
        let mut body = vec![0.0 as Real; nbody];
        body_size(model, data, &mut body);
        let denom = usize_to_real(nbody - 1);
        model.stat.meansize = 0.0;
        for &b_sz in &body[1..nbody] {
            model.stat.meansize += b_sz / denom;
        }
    }

    model.stat.extent = mju_max(model.stat.extent, 2.0 * model.stat.meansize);

    if nbody > 1 {
        model.stat.meanmass = 0.0;
        for &m in &model.body_mass[1..nbody] {
            model.stat.meanmass += m;
        }
        model.stat.meanmass /= usize_to_real(nbody - 1);
    }

    if nv > 0 {
        model.stat.meaninertia = 0.0;
        for i in 0..nv {
            let diag = idx(model.M_rowadr[i] + model.M_rownnz[i] - 1);
            model.stat.meaninertia += data.M[diag];
        }
        model.stat.meaninertia /= usize_to_real(nv);
    }
}

#[allow(clippy::float_cmp)]
fn set_damp_ratio(model: &mut MjModel, data: &MjData) {
    let nv = mjsize_usize(model.nv);
    let nactuator = mjsize_usize(model.nactuator);
    let mut tmp = vec![0.0 as Real; nv];
    let mut moment = vec![0.0 as Real; nv];

    for i in 0..nactuator {
        let is_pid = model.actuator_gaintype[i] == (GainType::Pid as i32);
        let gain0 = model.actuator_gainprm[i * MJ_NGAIN];
        let bias1 = model.actuator_biasprm[i * MJ_NBIAS + 1];
        let bias2 = model.actuator_biasprm[i * MJ_NBIAS + 2];

        if !is_pid && gain0 != -bias1 {
            continue;
        }
        if bias2 <= 0.0 {
            continue;
        }

        let mut mass: Real = 0.0;
        if nv > 0 {
            let outadr = idx(model.actuator_outadr[i]);
            let outnum = idx(model.actuator_outnum[i]);
            if outnum > 0 {
                let mut w: Real = 0.0;
                for k in 0..outnum {
                    let j = outadr + k;
                    sparse2dense(
                        &mut moment,
                        &data.actuator_moment,
                        1,
                        nv,
                        &data.moment_rownnz[j..=j],
                        &data.moment_rowadr[j..=j],
                        &data.moment_colind,
                    );
                    solve_m(model, data, &mut tmp, &moment, 1);
                    w += dot(&moment, &tmp);
                }
                w /= usize_to_real(outnum);
                if w > MJ_MINVAL {
                    mass = 1.0 / w;
                }
            }
        }

        let kp = if is_pid { -bias1 } else { gain0 };
        let damping = bias2 * 2.0 * (kp * mass).sqrt();
        model.actuator_biasprm[i * MJ_NBIAS + 2] = -damping;
    }
}

#[allow(clippy::float_cmp)]
fn set_spring_length(model: &mut MjModel, data: &MjData) {
    let ntendon = mjsize_usize(model.ntendon);
    for i in 0..ntendon {
        if model.tendon_lengthspring[2 * i] == -1.0 && model.tendon_lengthspring[2 * i + 1] == -1.0
        {
            let len = data.ten_length[i];
            model.tendon_lengthspring[2 * i] = len;
            model.tendon_lengthspring[2 * i + 1] = len;
        }
    }
}

// ------------------------------ Public entry points ------------------------------

/// Recompute the [`MjModel`] constant groups selected by `groups` (`SCGROUP_FIXED`,
/// `SCGROUP_KIN0`, `SCGROUP_INERT0`, `SCGROUP_SPRING`) in canonical order (`mj_setConstGroups`).
pub fn set_const_groups(model: &mut MjModel, data: &mut MjData, groups: u32) {
    const SLEEP_BIT: i32 = EnableFlags::SLEEP.bits().cast_signed();
    const KIN_INERT_SPRING: u32 = SCGROUP_KIN0 | SCGROUP_INERT0 | SCGROUP_SPRING;

    if (groups & SCGROUP_FIXED) != 0 {
        let nmeshpoly = mjsize_usize(model.nmeshpoly);
        let mut npolygonmax: MjSize = 0;
        for &n in &model.mesh_polyvertnum[..nmeshpoly] {
            npolygonmax = npolygonmax.max(MjSize::from(n));
        }
        model.npolygonmax = npolygonmax;

        let nmeshvert = mjsize_usize(model.nmeshvert);
        let mut nmeshdegmax: MjSize = 0;
        for &n in &model.mesh_polymapnum[..nmeshvert] {
            nmeshdegmax = nmeshdegmax.max(MjSize::from(n));
        }
        model.nmeshdegmax = nmeshdegmax;

        set_sameframe(model);
        set_bound(model);
        set_fluid(model);
        set_fixed(model);
        make_tendon_sparse(model);
        make_flex_sparse(model, data);
    }

    let enableflags = model.opt.enableflags;
    model.opt.enableflags &= !SLEEP_BIT;

    if (groups & KIN_INERT_SPRING) != 0 {
        data.ncon = 0;
        data.ne = 0;
        data.nf = 0;
        data.nl = 0;
        data.nefc = 0;
        data.nJ = 0;
        data.nY = 0;
        data.nA = 0;
        data.nisland = 0;
        data.nidof = 0;
        data.efm_active = 0;
        data.clear_arena();
    }

    let nmocap = mjsize_usize(model.nmocap);
    let save_mocap = nmocap > 0 && (groups & KIN_INERT_SPRING) != 0;
    let mut saved_mocap_pos = Vec::new();
    let mut saved_mocap_quat = Vec::new();
    if save_mocap {
        saved_mocap_pos.extend_from_slice(&data.mocap_pos[..3 * nmocap]);
        saved_mocap_quat.extend_from_slice(&data.mocap_quat[..4 * nmocap]);
        let nbody = mjsize_usize(model.nbody);
        for i in 0..nbody {
            if let Ok(id) = usize::try_from(model.body_mocapid[i]) {
                data.mocap_pos[3 * id..3 * id + 3]
                    .copy_from_slice(&model.body_pos[3 * i..3 * i + 3]);
                data.mocap_quat[4 * id..4 * id + 4]
                    .copy_from_slice(&model.body_quat[4 * i..4 * i + 4]);
            }
        }
    }

    if (groups & (SCGROUP_KIN0 | SCGROUP_INERT0)) != 0 {
        kinematics0(model, data, (groups & SCGROUP_KIN0) != 0);
        if (groups & SCGROUP_KIN0) != 0 {
            set_kinematics0(model, data);
            set_dof_length(model, data);
        }
        if (groups & SCGROUP_INERT0) != 0 {
            set_inertia0(model, data);
        }
    }

    if (groups & SCGROUP_SPRING) != 0 {
        set_spring(model, data);
    }

    if save_mocap {
        data.mocap_pos[..3 * nmocap].copy_from_slice(&saved_mocap_pos);
        data.mocap_quat[..4 * nmocap].copy_from_slice(&saved_mocap_quat);
    }

    if (groups & SCGROUP_SPRING) != 0 {
        crate::metric::eff_chol_set_const(model, data);
    }

    model.opt.enableflags = enableflags;

    if (groups & KIN_INERT_SPRING) != 0 {
        let ntree = mjsize_usize(model.ntree);
        data.tree_asleep[..ntree].fill(MJ_TREE_AWAKE);
        update_sleep(model, data);
    }
}

fn set_const_impl(model: &mut MjModel, data: &mut MjData, compiled: bool) {
    set_const_groups(model, data, SCGROUP_FIXED | SCGROUP_KIN0 | SCGROUP_INERT0);

    if compiled {
        set_damp_ratio(model, data);
        set_stat(model, data);
    }

    set_const_groups(model, data, SCGROUP_SPRING);

    if compiled {
        set_spring_length(model, data);
    }
}

/// Recompute all runtime [`MjModel`] constant fields corresponding to `qpos0` and `qpos_spring`
/// (`mj_setConst`).
pub fn set_const(model: &mut MjModel, data: &mut MjData) {
    set_const_impl(model, data, false);
}

/// Recompute all [`MjModel`] constant fields in `qpos0` and `qpos_spring` together with
/// compilation-only derived constants (`actuator_biasprm[2]` damping ratios, `model.stat`, and
/// default `tendon_lengthspring`; `mj_setCompiledConst`).
pub fn set_compiled_const(model: &mut MjModel, data: &mut MjData) {
    set_const_impl(model, data, true);
}

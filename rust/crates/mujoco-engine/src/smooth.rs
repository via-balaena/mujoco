// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Smooth forward and inverse dynamics pipeline: forward kinematics, center-of-mass and spatial
//! inertia mapping, camera/light tracking, flex vertices/bounding boxes/BVH/edges, fixed & spatial
//! tendons, actuator transmissions, composite rigid body inertia (`CRB`), `L^T * D * L` inertia
//! factorization and backsubstitution, spatial velocities/momenta, Recursive Newton-Euler (`RNE`),
//! post-constraint body wrenches (`cacc`, `cfrc_ext`, `cfrc_int`), and tendon armature bias forces
//! (`src/engine/engine_core_smooth.c` port).

#![allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::trivially_copy_pass_by_ref
)]

use mujoco_types::{
    CamLightMode, ConeType, ConstraintType, DisableFlags, EnableFlags, EqualityType, JointType,
    MJ_MINVAL, MJ_NEQDATA, MJ_PI, MjData, MjModel, ObjType, Real, SameFrame, SleepState,
    TendonType, TrnType, WrapType, i32_to_real,
};

use crate::core_util::{
    actuator_armature, contact_force, flex_gather_state, flex_interp_vert, is_sparse, is_zero, jac,
    jac_dif_pair, jac_dot, jac_dot_sparse, jac_point_axis, jac_site, jac_sparse, local_2_global,
    merge_chain, model_disabled, model_enabled, mul_jac_t_vec, object_velocity, rod_box_size,
    tendon_cable, tendon_spring_damper,
};
use crate::math::{
    add, add_to, add_to_scl, add_to_scl3, add_to3, add3, dist3, dot, dot3, mju_max, mju_round,
    mul_mat_mat, mul_mat_t_vec, mul_mat_t_vec3, mul_mat_vec3, norm, normalize3, normalize4, scl,
    scl_in_place, scl3, sub, sub_from, sub3, transpose,
};
use crate::scratch::{SLOT_SMOOTH, reuse_cap, reuse_fill, reuse_zero, with_slot};
use crate::sleep::{actuator_sleep_state, dof_sleep_state, tendon_sleep_state, update_sleep, wake};
use crate::sparse::{add_to_scl_sparse_inc, combine_sparse_inc, zero_sparse};
use crate::spatial::{
    axis_angle_2_quat, cross, cross_force, cross_motion, dof_com, inert_com, mul_dof_vec,
    mul_inert_vec, mul_quat, mul_quat_axis, neg_quat, quat_2_mat, quat_2_vel, rot_vec_quat,
    sub_quat, transform_spatial, try_make_frame,
};
use crate::wrap::{
    WrapChainScratch, wrap_chain_circle_with_scratch, wrap_chain_with_scratch, wrap_single,
};

#[derive(Default)]
struct TendonDotScratch {
    chain: Vec<i32>,
    jac1: Vec<Real>,
    jac2: Vec<Real>,
    jacdif: Vec<Real>,
    tmp: Vec<Real>,
}

#[derive(Default)]
struct TendonChainScratch {
    center: Vec<Real>,
    radius: Vec<Real>,
    side: Vec<Real>,
    pnt: Vec<Real>,
    angle: Vec<Real>,
    dir: Vec<Real>,
    active: Vec<bool>,
    wpnt: Vec<[Real; 3]>,
    wbody: Vec<usize>,
    wobj: Vec<i32>,
    wrap: WrapChainScratch,
}

#[derive(Default)]
struct SmoothScratch {
    bvh_stack: Vec<([Real; 3], [Real; 3])>,
    nodexpos: Vec<Real>,
    jac1: Vec<Real>,
    jac2: Vec<Real>,
    jacdif: Vec<Real>,
    chain: Vec<i32>,
    jacref: Vec<Real>,
    moment_row: Vec<Real>,
    efc_force_tmp: Vec<Real>,
    moment_exclude: Vec<Real>,
    body_jacdifp: Vec<Real>,
    body_jac1p: Vec<Real>,
    body_jac2p: Vec<Real>,
    tendon_chain: TendonChainScratch,
    tendon_dot: TendonDotScratch,
    body_vel: Vec<[Real; 6]>,
    loc_cacc: Vec<[Real; 6]>,
    loc_cfrc_body: Vec<[Real; 6]>,
    ten_frc: Vec<Real>,
    ten_nlimit: Vec<i32>,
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
const fn slice3(buf: &[Real], base: usize) -> [Real; 3] {
    [buf[base], buf[base + 1], buf[base + 2]]
}

#[inline]
const fn slice4(buf: &[Real], base: usize) -> [Real; 4] {
    [buf[base], buf[base + 1], buf[base + 2], buf[base + 3]]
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

#[inline]
const fn slice10(buf: &[Real], base: usize) -> [Real; 10] {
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
        buf[base + 9],
    ]
}

/// Return `true` iff all 3 elements have `+0.0` IEEE-754 bit pattern (excludes `-0.0`, `isZero3`).
#[inline]
fn is_zero3_bits(v: &[Real; 3]) -> bool {
    (v[0].to_bits() | v[1].to_bits() | v[2].to_bits()) == 0
}

/// Canonicalize `-0.0` to `+0.0` across a 3D vector via `+ 0.0`, matching `xpos[k] + 0` in C.
#[inline]
#[allow(clippy::identity_op)]
fn canonicalize_zero3(v: &[Real; 3]) -> [Real; 3] {
    [v[0] + 0.0, v[1] + 0.0, v[2] + 0.0]
}

// ------------------------------ Position stage: kinematics ------------------------------

/// Forward kinematics part 1: body frames, joint anchors, and joint axes (`mj_kinematics1`).
#[allow(clippy::too_many_lines)]
fn kinematics1(model: &MjModel, data: &mut MjData) {
    let nbody = mjsize_usize(model.nbody);
    if nbody == 0 {
        return;
    }

    // Initialize world body position and orientation.
    data.xpos[0..3].copy_from_slice(&[0.0, 0.0, 0.0]);
    data.xquat[0..4].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    data.xipos[0..3].copy_from_slice(&[0.0, 0.0, 0.0]);
    data.xiquat[0..4].copy_from_slice(&[1.0, 0.0, 0.0, 0.0]);
    data.xmat[0..9].copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    data.ximat[0..9].copy_from_slice(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    let sleep_filter = model_enabled(model, EnableFlags::SLEEP);

    for i in 1..nbody {
        if sleep_filter && data.body_awake[i] == (SleepState::Static as i32) {
            continue;
        }

        let jntnum = idx(model.body_jntnum[i]);
        let mut xpos: [Real; 3];
        let mut xquat: [Real; 4];

        if jntnum == 1 && model.jnt_type[idx(model.body_jntadr[i])] == (JointType::Free as i32) {
            let jntadr = idx(model.body_jntadr[i]);
            let qadr = idx(model.jnt_qposadr[jntadr]);
            xpos = slice3(&data.qpos, qadr);
            xquat = slice4(&data.qpos, qadr + 3);
            let _ = normalize4(&mut xquat);

            data.xanchor[3 * jntadr..3 * jntadr + 3].copy_from_slice(&xpos);
            let jaxis = slice3(&model.jnt_axis, 3 * jntadr);
            data.xaxis[3 * jntadr..3 * jntadr + 3].copy_from_slice(&jaxis);
        } else {
            let pid = idx(model.body_parentid[i]);
            let (bodypos, bodyquat) = if model.body_mocapid[i] >= 0 {
                let mid = idx(model.body_mocapid[i]);
                let mut q = slice4(&data.mocap_quat, 4 * mid);
                let _ = normalize4(&mut q);
                (slice3(&data.mocap_pos, 3 * mid), q)
            } else {
                (
                    slice3(&model.body_pos, 3 * i),
                    slice4(&model.body_quat, 4 * i),
                )
            };

            if pid != 0 {
                let pmat = slice9(&data.xmat, 9 * pid);
                let ppos = slice3(&data.xpos, 3 * pid);
                let pquat = slice4(&data.xquat, 4 * pid);
                xpos = mul_mat_vec3(&pmat, &bodypos);
                add_to3(&mut xpos, &ppos);
                xquat = mul_quat(&pquat, &bodyquat);
            } else {
                xpos = bodypos;
                xquat = bodyquat;
            }

            if jntnum > 0 {
                let jntadr = idx(model.body_jntadr[i]);
                for j in 0..jntnum {
                    let jid = jntadr + j;
                    let qadr = idx(model.jnt_qposadr[jid]);
                    let jpos = slice3(&model.jnt_pos, 3 * jid);
                    let jaxis = slice3(&model.jnt_axis, 3 * jid);
                    let zero_jpos = is_zero3_bits(&jpos);

                    let xaxis = rot_vec_quat(&jaxis, &xquat);
                    let xanchor = if zero_jpos {
                        canonicalize_zero3(&xpos)
                    } else {
                        let mut anc = rot_vec_quat(&jpos, &xquat);
                        add_to3(&mut anc, &xpos);
                        anc
                    };

                    match JointType::try_from(model.jnt_type[jid]) {
                        Ok(JointType::Slide) => {
                            add_to_scl3(&mut xpos, &xaxis, data.qpos[qadr] - model.qpos0[qadr]);
                        }
                        Ok(JointType::Ball | JointType::Hinge) => {
                            let qloc = if model.jnt_type[jid] == (JointType::Ball as i32) {
                                let mut q = slice4(&data.qpos, qadr);
                                let _ = normalize4(&mut q);
                                q
                            } else {
                                axis_angle_2_quat(&jaxis, data.qpos[qadr] - model.qpos0[qadr])
                            };
                            xquat = mul_quat(&xquat, &qloc);
                            if zero_jpos {
                                xpos = xanchor;
                            } else {
                                let vec = rot_vec_quat(&jpos, &xquat);
                                xpos = sub3(&xanchor, &vec);
                            }
                        }
                        _ => {}
                    }

                    data.xanchor[3 * jid..3 * jid + 3].copy_from_slice(&xanchor);
                    data.xaxis[3 * jid..3 * jid + 3].copy_from_slice(&xaxis);
                }
            }
        }

        let _ = normalize4(&mut xquat);

        if sleep_filter && jntnum > 0 && data.body_awake[i] == (SleepState::Asleep as i32) {
            let pos = slice3(&data.xpos, 3 * i);
            let xq = slice4(&data.xquat, 4 * i);
            #[allow(clippy::float_cmp)]
            let matched = xpos[0] == pos[0]
                && xpos[1] == pos[1]
                && xpos[2] == pos[2]
                && xquat[0] == xq[0]
                && xquat[1] == xq[1]
                && xquat[2] == xq[2]
                && xquat[3] == xq[3];
            if matched {
                continue;
            }
            data.tree_awake[idx(model.body_treeid[i])] = 1;
        }

        data.xquat[4 * i..4 * i + 4].copy_from_slice(&xquat);
        data.xpos[3 * i..3 * i + 3].copy_from_slice(&xpos);
        let xmat = quat_2_mat(&xquat);
        data.xmat[9 * i..9 * i + 9].copy_from_slice(&xmat);
    }
}

/// Map local `(pos, quat)` attached to `body` into global `(xpos, xquat, xmat)` (`local2GlobalQuat`).
#[inline]
fn local_2_global_quat(
    data: &MjData,
    pos: &[Real; 3],
    quat: &[Real; 4],
    body: usize,
    sameframe_raw: u8,
) -> ([Real; 3], [Real; 4], [Real; 9]) {
    let sf = SameFrame::try_from(i32::from(sameframe_raw)).unwrap_or(SameFrame::None);
    let xpos = match sf {
        SameFrame::Body => slice3(&data.xpos, 3 * body),
        SameFrame::Inertia => slice3(&data.xipos, 3 * body),
        SameFrame::None | SameFrame::BodyRot | SameFrame::InertiaRot => {
            let bmat = slice9(&data.xmat, 9 * body);
            let bpos = slice3(&data.xpos, 3 * body);
            let mut g = mul_mat_vec3(&bmat, pos);
            add_to3(&mut g, &bpos);
            g
        }
    };
    let (xquat, xmat) = match sf {
        SameFrame::BodyRot | SameFrame::Body => {
            (slice4(&data.xquat, 4 * body), slice9(&data.xmat, 9 * body))
        }
        SameFrame::None => {
            let bquat = slice4(&data.xquat, 4 * body);
            let gq = mul_quat(&bquat, quat);
            let gm = quat_2_mat(&gq);
            (gq, gm)
        }
        SameFrame::InertiaRot | SameFrame::Inertia => (
            slice4(&data.xiquat, 4 * body),
            slice9(&data.ximat, 9 * body),
        ),
    };
    (xpos, xquat, xmat)
}

/// Forward kinematics part 2: body inertial frames, geoms, and sites (`mj_kinematics2`).
fn kinematics2(model: &MjModel, data: &mut MjData) {
    let sleep_enabled = model_enabled(model, EnableFlags::SLEEP);
    let nbody_total = mjsize_usize(model.nbody);
    let nbody_awake = usize::try_from(data.nbody_awake.max(0)).unwrap_or(nbody_total);
    let sleep_filter = sleep_enabled && nbody_awake < nbody_total;
    let nbody = if sleep_filter {
        nbody_awake
    } else {
        nbody_total
    };

    // Body inertial frames.
    for b in 1..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        if sleep_enabled && data.body_awake[i] == (SleepState::Static as i32) {
            continue;
        }
        let ipos = slice3(&model.body_ipos, 3 * i);
        let iquat = slice4(&model.body_iquat, 4 * i);
        let (xipos, xiquat, ximat) =
            local_2_global_quat(data, &ipos, &iquat, i, model.body_sameframe[i]);
        data.xipos[3 * i..3 * i + 3].copy_from_slice(&xipos);
        data.xiquat[4 * i..4 * i + 4].copy_from_slice(&xiquat);
        data.ximat[9 * i..9 * i + 9].copy_from_slice(&ximat);
    }

    // Geoms.
    for b in 0..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        if sleep_enabled && data.body_awake[i] == (SleepState::Static as i32) {
            continue;
        }
        let gnum = idx(model.body_geomnum[i]);
        if gnum == 0 {
            continue;
        }
        let start = idx(model.body_geomadr[i]);
        for g in start..(start + gnum) {
            let gpos = slice3(&model.geom_pos, 3 * g);
            let gquat = slice4(&model.geom_quat, 4 * g);
            let (gxpos, gxquat, gxmat) =
                local_2_global_quat(data, &gpos, &gquat, i, model.geom_sameframe[g]);
            data.geom_xpos[3 * g..3 * g + 3].copy_from_slice(&gxpos);
            data.geom_xquat[4 * g..4 * g + 4].copy_from_slice(&gxquat);
            data.geom_xmat[9 * g..9 * g + 9].copy_from_slice(&gxmat);
        }
    }

    // Sites.
    let nsite = mjsize_usize(model.nsite);
    for i in 0..nsite {
        let bodyid = idx(model.site_bodyid[i]);
        if sleep_enabled && data.body_awake[bodyid] != (SleepState::Awake as i32) {
            continue;
        }
        let spos = slice3(&model.site_pos, 3 * i);
        let squat = slice4(&model.site_quat, 4 * i);
        let (sxpos, sxquat, sxmat) =
            local_2_global_quat(data, &spos, &squat, bodyid, model.site_sameframe[i]);
        data.site_xpos[3 * i..3 * i + 3].copy_from_slice(&sxpos);
        data.site_xquat[4 * i..4 * i + 4].copy_from_slice(&sxquat);
        data.site_xmat[9 * i..9 * i + 9].copy_from_slice(&sxmat);
    }
}

/// Compute global Cartesian positions and orientations of all bodies, inertial frames, joints,
/// geoms, and sites, waking sleeping trees whose configuration changed (`mj_kinematics`).
pub fn kinematics(model: &MjModel, data: &mut MjData) {
    kinematics1(model, data);
    if wake(model, data) > 0 {
        update_sleep(model, data);
    }
    kinematics2(model, data);
}

// ------------------------------ Position stage: CoM & camlight ------------------------------

/// Compute subtree centers of mass (`subtree_com`) and express body spatial inertias (`cinert`)
/// and `DoF` motion axes (`cdof`) in the root `subtree_com` frame (`mj_comPos`).
#[allow(clippy::too_many_lines)]
pub fn com_pos(model: &MjModel, data: &mut MjData) {
    let nbody_total = mjsize_usize(model.nbody);
    if nbody_total == 0 {
        return;
    }
    let nbody_awake = usize::try_from(data.nbody_awake.max(0)).unwrap_or(nbody_total);
    let nparent_awake = usize::try_from(data.nparent_awake.max(0)).unwrap_or(nbody_total);
    let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && nbody_awake < nbody_total;
    let nbody = if sleep_filter {
        nbody_awake
    } else {
        nbody_total
    };
    let nparent = if sleep_filter {
        nparent_awake
    } else {
        nbody_total
    };

    // Initialize subtree_com with body mass moments.
    for b in 0..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        let xipos = slice3(&data.xipos, 3 * i);
        let mom = scl3(&xipos, model.body_mass[i]);
        data.subtree_com[3 * i..3 * i + 3].copy_from_slice(&mom);
    }

    // Backward pass: accumulate mass moments to parent bodies.
    for b in (0..nparent).rev() {
        let i = if sleep_filter {
            idx(data.parent_awake_ind[b])
        } else {
            b
        };
        if i == 0 {
            continue;
        }
        let parent = idx(model.body_parentid[i]);
        let child_com = slice3(&data.subtree_com, 3 * i);
        let child_moment = if sleep_filter && data.body_awake[i] == (SleepState::Asleep as i32) {
            scl3(&child_com, model.body_subtreemass[i])
        } else {
            child_com
        };
        let mut pcom = slice3(&data.subtree_com, 3 * parent);
        add_to3(&mut pcom, &child_moment);
        data.subtree_com[3 * parent..3 * parent + 3].copy_from_slice(&pcom);
    }

    // Normalize subtree_com by body_subtreemass.
    for b in 0..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        let com = if model.body_subtreemass[i] < MJ_MINVAL {
            slice3(&data.xipos, 3 * i)
        } else {
            let cur = slice3(&data.subtree_com, 3 * i);
            scl3(&cur, 1.0 / model.body_subtreemass[i])
        };
        data.subtree_com[3 * i..3 * i + 3].copy_from_slice(&com);
    }

    // Zero world body spatial inertia.
    data.cinert[0..10].fill(0.0);

    // Map body inertias to frame centered at root subtree_com.
    for b in 1..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        let root = idx(model.body_rootid[i]);
        let offset = sub3(
            &slice3(&data.xipos, 3 * i),
            &slice3(&data.subtree_com, 3 * root),
        );
        let ci = inert_com(
            &slice3(&model.body_inertia, 3 * i),
            &slice9(&data.ximat, 9 * i),
            &offset,
            model.body_mass[i],
        );
        data.cinert[10 * i..10 * i + 10].copy_from_slice(&ci);
    }

    // Map joint motion DoFs to global frame centered at root subtree_com.
    for b in 1..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        let jntnum = idx(model.body_jntnum[i]);
        if jntnum == 0 {
            continue;
        }
        let root = idx(model.body_rootid[i]);
        let root_com = slice3(&data.subtree_com, 3 * root);
        let start = idx(model.body_jntadr[i]);
        for j in start..(start + jntnum) {
            let da = 6 * idx(model.jnt_dofadr[j]);
            let offset = sub3(&root_com, &slice3(&data.xanchor, 3 * j));

            match JointType::try_from(model.jnt_type[j]) {
                Ok(JointType::Free) => {
                    data.cdof[da..da + 18].fill(0.0);
                    data.cdof[da + 3] = 1.0;
                    data.cdof[da + 10] = 1.0;
                    data.cdof[da + 17] = 1.0;
                    for k in 0..3 {
                        let axis = [
                            data.xmat[9 * i + k],
                            data.xmat[9 * i + k + 3],
                            data.xmat[9 * i + k + 6],
                        ];
                        let dc = dof_com(&axis, Some(&offset));
                        data.cdof[da + 18 + 6 * k..da + 18 + 6 * (k + 1)].copy_from_slice(&dc);
                    }
                }
                Ok(JointType::Ball) => {
                    for k in 0..3 {
                        let axis = [
                            data.xmat[9 * i + k],
                            data.xmat[9 * i + k + 3],
                            data.xmat[9 * i + k + 6],
                        ];
                        let dc = dof_com(&axis, Some(&offset));
                        data.cdof[da + 6 * k..da + 6 * (k + 1)].copy_from_slice(&dc);
                    }
                }
                Ok(JointType::Slide) => {
                    let axis = slice3(&data.xaxis, 3 * j);
                    let dc = dof_com(&axis, None);
                    data.cdof[da..da + 6].copy_from_slice(&dc);
                }
                Ok(JointType::Hinge) => {
                    let axis = slice3(&data.xaxis, 3 * j);
                    let dc = dof_com(&axis, Some(&offset));
                    data.cdof[da..da + 6].copy_from_slice(&dc);
                }
                Err(_) => {}
            }
        }
    }
}

/// Compute global Cartesian positions and orientations/directions of all cameras and lights (`mj_camlight`).
#[allow(clippy::too_many_lines)]
pub fn camlight(model: &MjModel, data: &mut MjData) {
    let ncam = mjsize_usize(model.ncam);
    let nlight = mjsize_usize(model.nlight);
    let sleep_filter = model_enabled(model, EnableFlags::SLEEP);

    for i in 0..ncam {
        let id = idx(model.cam_bodyid[i]);
        let id1_raw = model.cam_targetbodyid[i];

        if sleep_filter
            && data.body_awake[id] != (SleepState::Awake as i32)
            && (id1_raw < 0 || data.body_awake[idx(id1_raw)] != (SleepState::Awake as i32))
        {
            continue;
        }

        let mut cam_xpos: [Real; 3] = [0.0; 3];
        let mut cam_xmat: [Real; 9] = [0.0; 9];
        let cpos = slice3(&model.cam_pos, 3 * i);
        let cquat = slice4(&model.cam_quat, 4 * i);
        local_2_global(
            data,
            Some(&mut cam_xpos),
            Some(&mut cam_xmat),
            Some(&cpos),
            Some(&cquat),
            id,
            SameFrame::None,
        );

        match CamLightMode::try_from(model.cam_mode[i]) {
            Ok(CamLightMode::Fixed) | Err(_) => {}
            Ok(CamLightMode::Track) => {
                cam_xmat = slice9(&model.cam_mat0, 9 * i);
                cam_xpos = add3(&slice3(&data.xpos, 3 * id), &slice3(&model.cam_pos0, 3 * i));
            }
            Ok(CamLightMode::TrackCom) => {
                cam_xmat = slice9(&model.cam_mat0, 9 * i);
                cam_xpos = add3(
                    &slice3(&data.subtree_com, 3 * id),
                    &slice3(&model.cam_poscom0, 3 * i),
                );
            }
            Ok(CamLightMode::TargetBody | CamLightMode::TargetBodyCom) => {
                if id1_raw >= 0 {
                    let id1 = idx(id1_raw);
                    let pos = if model.cam_mode[i] == (CamLightMode::TargetBody as i32) {
                        slice3(&data.xpos, 3 * id1)
                    } else {
                        slice3(&data.subtree_com, 3 * id1)
                    };
                    let mut zaxis = sub3(&cam_xpos, &pos);
                    let _ = normalize3(&mut zaxis);
                    let up: [Real; 3] = [0.0, 0.0, 1.0];
                    let mut xaxis = cross(&up, &zaxis);
                    let _ = normalize3(&mut xaxis);
                    let mut yaxis = cross(&zaxis, &xaxis);
                    let _ = normalize3(&mut yaxis);
                    let mat_t = [
                        xaxis[0], xaxis[1], xaxis[2], yaxis[0], yaxis[1], yaxis[2], zaxis[0],
                        zaxis[1], zaxis[2],
                    ];
                    transpose(&mut cam_xmat, &mat_t, 3, 3);
                }
            }
        }

        data.cam_xpos[3 * i..3 * i + 3].copy_from_slice(&cam_xpos);
        data.cam_xmat[9 * i..9 * i + 9].copy_from_slice(&cam_xmat);
    }

    for i in 0..nlight {
        let id = idx(model.light_bodyid[i]);
        let id1_raw = model.light_targetbodyid[i];

        if sleep_filter
            && data.body_awake[id] != (SleepState::Awake as i32)
            && (id1_raw < 0 || data.body_awake[idx(id1_raw)] != (SleepState::Awake as i32))
        {
            continue;
        }

        let mut light_xpos: [Real; 3] = [0.0; 3];
        let lpos = slice3(&model.light_pos, 3 * i);
        local_2_global(
            data,
            Some(&mut light_xpos),
            None,
            Some(&lpos),
            None,
            id,
            SameFrame::None,
        );
        let mut light_xdir = rot_vec_quat(
            &slice3(&model.light_dir, 3 * i),
            &slice4(&data.xquat, 4 * id),
        );

        match CamLightMode::try_from(model.light_mode[i]) {
            Ok(CamLightMode::Fixed) | Err(_) => {}
            Ok(CamLightMode::Track) => {
                light_xdir = slice3(&model.light_dir0, 3 * i);
                light_xpos = add3(
                    &slice3(&data.xpos, 3 * id),
                    &slice3(&model.light_pos0, 3 * i),
                );
            }
            Ok(CamLightMode::TrackCom) => {
                light_xdir = slice3(&model.light_dir0, 3 * i);
                light_xpos = add3(
                    &slice3(&data.subtree_com, 3 * id),
                    &slice3(&model.light_poscom0, 3 * i),
                );
            }
            Ok(CamLightMode::TargetBody | CamLightMode::TargetBodyCom) => {
                if id1_raw >= 0 {
                    let id1 = idx(id1_raw);
                    let lookat = if model.light_mode[i] == (CamLightMode::TargetBody as i32) {
                        slice3(&data.xpos, 3 * id1)
                    } else {
                        slice3(&data.subtree_com, 3 * id1)
                    };
                    light_xdir = sub3(&lookat, &light_xpos);
                }
            }
        }

        let _ = normalize3(&mut light_xdir);
        data.light_xpos[3 * i..3 * i + 3].copy_from_slice(&light_xpos);
        data.light_xdir[3 * i..3 * i + 3].copy_from_slice(&light_xdir);
    }
}

// ------------------------------ Position stage: flex ------------------------------

/// Lane-wise minimum matching `v4_min` (`a < b ? a : b`, returning `b` on tie or `NaN`).
#[inline]
fn simd_min(a: Real, b: Real) -> Real {
    if a < b { a } else { b }
}

/// Lane-wise maximum matching `v4_max` (`a > b ? a : b`, returning `b` on tie or `NaN`).
#[inline]
fn simd_max(a: Real, b: Real) -> Real {
    if a > b { a } else { b }
}

/// Compute padded `(center, half_size)` element AABBs for a flex with `n` vertices per element (`flexElemAABB`).
fn flex_elem_aabb(
    aabb: &mut [Real],
    vert: &[Real],
    edata: &[i32],
    elemnum: usize,
    n: usize,
    pad: Real,
) {
    for e in 0..elemnum {
        let ed = &edata[e * n..(e + 1) * n];
        let v0 = slice3(vert, 3 * idx(ed[0]));
        let mut lo = v0;
        let mut hi = v0;
        for &vi_raw in &ed[1..n] {
            let vj = slice3(vert, 3 * idx(vi_raw));
            for c in 0..3 {
                lo[c] = simd_min(lo[c], vj[c]);
                hi[c] = simd_max(hi[c], vj[c]);
            }
        }
        let out = &mut aabb[6 * e..6 * (e + 1)];
        for c in 0..3 {
            out[c] = 0.5 * (hi[c] + lo[c]);
            out[3 + c] = 0.5 * (hi[c] - lo[c]) + pad;
        }
    }
}

/// Bottom-up reverse-DFS-preorder update of a flex's dynamic BVH (`updateDynamicBVH`).
fn update_dynamic_bvh(
    model: &MjModel,
    bvh_aabb_dyn: &mut [Real],
    bvhadr: usize,
    bvhnum: usize,
    leaf_aabb: &[Real],
    stack: &mut Vec<([Real; 3], [Real; 3])>,
) {
    if bvhnum == 0 {
        return;
    }
    let nbvhstatic = mjsize_usize(model.nbvhstatic);
    let nodeid = &model.bvh_nodeid[bvhadr..bvhadr + bvhnum];
    let dyn_base = 6 * (bvhadr - nbvhstatic);
    let bvh = &mut bvh_aabb_dyn[dyn_base..dyn_base + 6 * bvhnum];

    if bvhnum == 1 {
        if nodeid[0] >= 0 {
            let nid = idx(nodeid[0]);
            bvh[0..6].copy_from_slice(&leaf_aabb[6 * nid..6 * (nid + 1)]);
        }
        return;
    }

    reuse_cap(stack, bvhnum / 2 + 1);
    for i in (0..bvhnum).rev() {
        let nid_raw = nodeid[i];
        if nid_raw >= 0 {
            let nid = idx(nid_raw);
            let src = &leaf_aabb[6 * nid..6 * (nid + 1)];
            bvh[6 * i..6 * (i + 1)].copy_from_slice(src);
            let lo = [src[0] - src[3], src[1] - src[4], src[2] - src[5]];
            let hi = [src[0] + src[3], src[1] + src[4], src[2] + src[5]];
            stack.push((lo, hi));
        } else if let (Some((lo_l, hi_l)), Some((lo_r, hi_r))) = (stack.pop(), stack.last_mut()) {
            let lo = [
                simd_min(lo_l[0], lo_r[0]),
                simd_min(lo_l[1], lo_r[1]),
                simd_min(lo_l[2], lo_r[2]),
            ];
            let hi = [
                simd_max(hi_l[0], hi_r[0]),
                simd_max(hi_l[1], hi_r[1]),
                simd_max(hi_l[2], hi_r[2]),
            ];
            *lo_r = lo;
            *hi_r = hi;
            let dst = &mut bvh[6 * i..6 * (i + 1)];
            for c in 0..3 {
                dst[c] = 0.5 * (hi[c] + lo[c]);
                dst[3 + c] = 0.5 * (hi[c] - lo[c]);
            }
        }
    }
}

/// Compute flex vertex positions, element AABBs, dynamic BVH nodes, edge lengths, and edge
/// Jacobians, optionally skipping rigid flex edge updates (`mj_flexSkip`).
#[allow(clippy::too_many_lines)]
pub fn flex_skip(model: &MjModel, data: &mut MjData, skiprigid: bool) {
    let nflex = mjsize_usize(model.nflex);
    if nflex == 0 {
        return;
    }

    with_slot::<SmoothScratch, _>(data, SLOT_SMOOTH, |data, sc| {
        data.flex_hessian_valid[..nflex].fill(false);

        // Compute world-frame Cartesian positions of flex vertices.
        for f in 0..nflex {
            let vnum = idx(model.flex_vertnum[f]);
            if model.flex_interp[f] == 0 {
                if vnum == 0 {
                    continue;
                }
                let vstart = idx(model.flex_vertadr[f]);
                for i in vstart..(vstart + vnum) {
                    let bid = idx(model.flex_vertbodyid[i]);
                    let fv = slice3(&model.flex_vert, 3 * i);
                    let pos = if model.flex_centered[f]
                        || (fv[0] == 0.0 && fv[1] == 0.0 && fv[2] == 0.0)
                    {
                        slice3(&data.xpos, 3 * bid)
                    } else {
                        let mut g = mul_mat_vec3(&slice9(&data.xmat, 9 * bid), &fv);
                        add_to3(&mut g, &slice3(&data.xpos, 3 * bid));
                        g
                    };
                    data.flexvert_xpos[3 * i..3 * i + 3].copy_from_slice(&pos);
                }
            } else {
                let nodenum = idx(model.flex_nodenum[f]);
                reuse_zero(&mut sc.nodexpos, 3 * nodenum);
                flex_gather_state(model, data, f, &mut sc.nodexpos, None);
                if vnum > 0 {
                    let vstart = idx(model.flex_vertadr[f]);
                    let _ = flex_interp_vert(
                        model,
                        f,
                        &sc.nodexpos,
                        &mut data.flexvert_xpos[3 * vstart..3 * (vstart + vnum)],
                    );
                }
            }
        }

        // Compute flex element AABBs and update dynamic BVH trees.
        let update_bvh = !model_disabled(model, DisableFlags::MIDPHASE);
        for f in 0..nflex {
            let dim = model.flex_dim[f];
            let pad = if let Some(box_sz) = rod_box_size(model, f) {
                mju_max(model.flex_radius[f], norm(&box_sz))
            } else {
                model.flex_radius[f]
            };
            let elemnum = idx(model.flex_elemnum[f]);
            if elemnum > 0 && (1..=3).contains(&dim) {
                let n = idx(dim) + 1;
                let vadr = idx(model.flex_vertadr[f]);
                let vnum = idx(model.flex_vertnum[f]);
                let eadr = idx(model.flex_elemadr[f]);
                let edata_adr = idx(model.flex_elemdataadr[f]);
                flex_elem_aabb(
                    &mut data.flexelem_aabb[6 * eadr..6 * (eadr + elemnum)],
                    &data.flexvert_xpos[3 * vadr..3 * (vadr + vnum)],
                    &model.flex_elem[edata_adr..edata_adr + elemnum * n],
                    elemnum,
                    n,
                    pad,
                );
            }

            if update_bvh && model.flex_bvhadr[f] >= 0 && elemnum > 0 {
                let bvhadr = idx(model.flex_bvhadr[f]);
                let bvhnum = idx(model.flex_bvhnum[f]);
                let eadr = idx(model.flex_elemadr[f]);
                update_dynamic_bvh(
                    model,
                    &mut data.bvh_aabb_dyn,
                    bvhadr,
                    bvhnum,
                    &data.flexelem_aabb[6 * eadr..6 * (eadr + elemnum)],
                    &mut sc.bvh_stack,
                );
            }
        }

        // Compute flex edge lengths and sparse Jacobians.
        let nv = mjsize_usize(model.nv);
        let njfe = mjsize_usize(model.nJfe);
        data.flexedge_J[..njfe].fill(0.0);

        reuse_zero(&mut sc.jac1, 3 * nv);
        reuse_zero(&mut sc.jac2, 3 * nv);
        reuse_zero(&mut sc.jacdif, 3 * nv);
        reuse_zero(&mut sc.chain, nv);

        for f in 0..nflex {
            if (skiprigid && model.flex_rigid[f]) || model.flex_interp[f] != 0 {
                continue;
            }
            let skipjacobian = model.flex_rigid[f]
                || (model.flex_edgeequality[f] != 1
                    && model.flex_edgedamping[f] == 0.0
                    && model.flex_edgestiffness[f] == 0.0
                    && model.flex_damping[f] == 0.0);

            let edgenum = idx(model.flex_edgenum[f]);
            if edgenum == 0 {
                continue;
            }
            let vbase = idx(model.flex_vertadr[f]);
            let ebase = idx(model.flex_edgeadr[f]);
            for e in 0..edgenum {
                let v1 = idx(model.flex_edge[2 * (ebase + e)]);
                let v2 = idx(model.flex_edge[2 * (ebase + e) + 1]);
                let b1 = idx(model.flex_vertbodyid[vbase + v1]);
                let b2 = idx(model.flex_vertbodyid[vbase + v2]);
                let pos1 = slice3(&data.flexvert_xpos, 3 * (vbase + v1));
                let pos2 = slice3(&data.flexvert_xpos, 3 * (vbase + v2));

                let mut vec = sub3(&pos2, &pos1);
                data.flexedge_length[ebase + e] = normalize3(&mut vec);

                if skipjacobian {
                    continue;
                }

                let nv_edge = jac_dif_pair(
                    model,
                    data,
                    Some(&mut sc.chain),
                    b1,
                    b2,
                    &pos1,
                    &pos2,
                    Some(&mut sc.jac1),
                    Some(&mut sc.jac2),
                    Some(&mut sc.jacdif),
                    None,
                    None,
                    None,
                    true,
                    false,
                );
                if nv_edge == 0 {
                    continue;
                }
                let radr = idx(model.flexedge_J_rowadr[ebase + e]);
                mul_mat_t_vec(
                    &mut data.flexedge_J[radr..radr + nv_edge],
                    &sc.jacdif[..3 * nv_edge],
                    &vec,
                    3,
                    nv_edge,
                );
            }
        }
    });
}

/// Compute flex vertices, element AABBs, dynamic BVHs, edge lengths, and edge Jacobians (`mj_flex`).
#[inline]
pub fn flex(model: &MjModel, data: &mut MjData) {
    flex_skip(model, data, true);
}

// ------------------------------ Position stage: spool & tendons ------------------------------

/// Predicted spool winding angle at wrap address `adr` (`mj_spoolWind`).
fn spool_wind(model: &MjModel, data: &MjData, adr: usize) -> Real {
    let geomid = idx(model.wrap_objid[adr]);
    let bodyid = idx(model.geom_bodyid[geomid]);
    let jntid = idx(model.body_jntadr[bodyid] + model.body_jntnum[bodyid] - 1);

    let axis = slice3(&data.xaxis, 3 * jntid);
    let mat = slice9(&data.geom_xmat, 9 * geomid);
    let sgn: Real = if axis[0] * mat[2] + axis[1] * mat[5] + axis[2] * mat[8] < 0.0 {
        -1.0
    } else {
        1.0
    };

    let qadr = idx(model.jnt_qposadr[jntid]);
    -sgn * (model.wrap_prm[adr] + (data.qpos[qadr] - model.qpos0[qadr]))
}

/// Signed angle in `(-pi, pi]` from 2D vector `p` to 2D vector `q` (`planarAngle`).
#[inline]
fn planar_angle(p: &[Real; 2], q: &[Real; 2]) -> Real {
    (p[0] * q[1] - p[1] * q[0]).atan2(p[0] * q[0] + p[1] * q[1])
}

/// Compute the branch of the winding angle from `anchor` to `ref_pt` (in cylinder-local 2D
/// coordinates) nearest to the hinge-predicted winding angle of the spool at `adr` (`mj_spoolChainWind`).
pub fn spool_chain_wind(
    model: &MjModel,
    data: &MjData,
    adr: usize,
    anchor: &[Real; 2],
    ref_pt: &[Real; 2],
) -> Real {
    let pi = MJ_PI;
    let angle = planar_angle(anchor, ref_pt);
    let turns = i32_to_real(mju_round(
        (spool_wind(model, data, adr) - angle) / (2.0 * pi),
    ));
    angle + 2.0 * pi * turns
}

/// Compute the signed spool drum arc angle from `entry` to `exit` given total winding angle `wind`
/// from `anchor` to `ref_pt` (`mj_spoolChainArc`).
pub fn spool_chain_arc(
    wind: Real,
    anchor: &[Real; 2],
    entry: &[Real; 2],
    exit: &[Real; 2],
    ref_pt: &[Real; 2],
) -> Real {
    wind - planar_angle(anchor, entry) - planar_angle(exit, ref_pt)
}

/// Dot product of a 3D point translational Jacobian column at `cdof` with `dir`, accumulating
/// sequentially from `+0.0` to match `mju_mulMatTVec` signed-zero semantics (`jacDotDir`).
#[inline]
fn jac_dot_dir(cdof: &[Real; 6], off: &[Real; 3], dir: &[Real; 3]) -> Real {
    let cr = cross(&[cdof[0], cdof[1], cdof[2]], off);
    let mut val: Real = 0.0;
    val += (cdof[3] + cr[0]) * dir[0];
    val += (cdof[4] + cr[1]) * dir[1];
    val += (cdof[5] + cr[2]) * dir[2];
    val
}

/// Walk `da` descending while `> limit`, projecting `cdof` onto `dir` into `data.ten_J` (`tendonWalkChain`).
#[inline]
#[allow(clippy::float_cmp, clippy::too_many_arguments)]
fn tendon_walk_chain(
    model: &MjModel,
    data: &mut MjData,
    adr: usize,
    da: &mut i32,
    limit: i32,
    mut ci: isize,
    off: &[Real; 3],
    dir: &[Real; 3],
    inv_div: Real,
) -> isize {
    let unit = inv_div == 1.0;
    let mut cur_da = *da;
    while cur_da > limit {
        let cur = idx(cur_da);
        cur_da = model.dof_parentid[cur];
        #[allow(clippy::cast_sign_loss)]
        while ci >= 0 && model.ten_J_colind[adr + (ci as usize)] > to_i32(cur) {
            ci -= 1;
        }
        if ci < 0 {
            return -1;
        }
        #[allow(clippy::cast_sign_loss)]
        let ci_u = ci as usize;
        if model.ten_J_colind[adr + ci_u] == to_i32(cur) {
            let cdof = slice6(&data.cdof, 6 * cur);
            let val = jac_dot_dir(&cdof, off, dir);
            data.ten_J[adr + ci_u] += if unit { val } else { inv_div * val };
            ci -= 1;
        }
    }
    *da = cur_da;
    ci
}

/// Accumulate the moment of a straight tendon segment `(b0, p0) -> (b1, p1)` along unit `dir` (`tendonSegment`).
#[allow(clippy::too_many_arguments)]
fn tendon_segment(
    model: &MjModel,
    data: &mut MjData,
    i: usize,
    b0: usize,
    b1: usize,
    p0: &[Real; 3],
    p1: &[Real; 3],
    dir: &[Real; 3],
    inv_div: Real,
) {
    let bw0 = idx(model.body_weldid[b0]);
    let bw1 = idx(model.body_weldid[b1]);
    let mut da0 = if model.body_dofnum[bw0] != 0 {
        model.body_dofadr[bw0] + model.body_dofnum[bw0] - 1
    } else {
        -1
    };
    let mut da1 = if model.body_dofnum[bw1] != 0 {
        model.body_dofadr[bw1] + model.body_dofnum[bw1] - 1
    } else {
        -1
    };
    let nnz = idx(model.ten_J_rownnz[i]);
    if da0 == da1 || nnz == 0 {
        return;
    }

    let off0 = if da0 >= 0 {
        sub3(
            p0,
            &slice3(&data.subtree_com, 3 * idx(model.body_rootid[b0])),
        )
    } else {
        [0.0, 0.0, 0.0]
    };
    let off1 = if da1 >= 0 {
        sub3(
            p1,
            &slice3(&data.subtree_com, 3 * idx(model.body_rootid[b1])),
        )
    } else {
        [0.0, 0.0, 0.0]
    };
    let dpos = *dir;
    let dneg = [-dir[0], -dir[1], -dir[2]];

    let adr = idx(model.ten_J_rowadr[i]);
    #[allow(clippy::cast_possible_wrap)]
    let mut ci = (nnz as isize) - 1;
    while da0 != da1 {
        ci = tendon_walk_chain(model, data, adr, &mut da1, da0, ci, &off1, &dpos, inv_div);
        if ci < 0 {
            return;
        }
        ci = tendon_walk_chain(model, data, adr, &mut da0, da1, ci, &off0, &dneg, inv_div);
        if ci < 0 {
            return;
        }
    }
}

/// Accumulate a straight spatial tendon segment and return its Euclidean length (`tendonSegmentAdd`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn tendon_segment_add(
    model: &MjModel,
    data: &mut MjData,
    i: usize,
    b0: usize,
    b1: usize,
    p0: &[Real; 3],
    p1: &[Real; 3],
    inv_div: Real,
) -> Real {
    if model.body_weldid[b0] == model.body_weldid[b1] {
        return dist3(p0, p1);
    }
    let mut dif = sub3(p1, p0);
    let len = normalize3(&mut dif);
    tendon_segment(model, data, i, b0, b1, p0, p1, &dif, inv_div);
    len
}

#[inline]
fn is_geom_wrap(wrap_type: i32) -> bool {
    wrap_type == (WrapType::Sphere as i32) || wrap_type == (WrapType::Cylinder as i32)
}

/// Build an `SO(3)` frame whose z-axis equals column 2 of `xmat` (`axisFrame`).
fn axis_frame(xmat: &[Real; 9]) -> [Real; 9] {
    let mut f: [Real; 9] = [xmat[2], xmat[5], xmat[8], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let _ = try_make_frame(&mut f);
    let mut mat: [Real; 9] = [0.0; 9];
    for r in 0..3 {
        mat[3 * r] = f[3 + r];
        mat[3 * r + 1] = f[6 + r];
        mat[3 * r + 2] = f[r];
    }
    mat
}

/// Route tendon `i` across a spool and/or consecutive cylinder chain starting after site `adr` (`tendonChain`).
#[allow(clippy::too_many_lines)]
fn tendon_chain(
    model: &MjModel,
    data: &mut MjData,
    i: usize,
    adr: usize,
    wrapcount: usize,
    divisor: Real,
    sc: &mut TendonChainScratch,
) -> (usize, usize) {
    let spool = usize::from(model.wrap_type[adr + 1] == (WrapType::Spool as i32));
    let mut n = 0_usize;
    while is_geom_wrap(model.wrap_type[adr + spool + n + 1]) {
        n += 1;
    }
    let ngeom = n + spool;
    let geom_start = adr + spool + 1;
    let site0_id = idx(model.wrap_objid[adr]);
    let site1_id = idx(model.wrap_objid[adr + spool + n + 1]);
    let site0 = slice3(&data.site_xpos, 3 * site0_id);
    let site1 = slice3(&data.site_xpos, 3 * site1_id);

    let nn = 2 * n + 2;
    reuse_zero(&mut sc.center, 2 * n);
    reuse_zero(&mut sc.radius, n);
    reuse_zero(&mut sc.side, 2 * n);
    reuse_zero(&mut sc.pnt, 4 * n);
    reuse_zero(&mut sc.angle, n);
    reuse_zero(&mut sc.dir, 2 * n + 2);
    reuse_fill(&mut sc.active, n, false);
    reuse_cap(&mut sc.wpnt, nn + 2);
    reuse_cap(&mut sc.wbody, nn + 2);
    reuse_cap(&mut sc.wobj, nn + 2);

    let frameid = if spool != 0 {
        idx(model.wrap_objid[adr + 1])
    } else {
        idx(model.wrap_objid[geom_start])
    };
    let xpos = slice3(&data.geom_xpos, 3 * frameid);
    let xmat = axis_frame(&slice9(&data.geom_xmat, 9 * frameid));
    let p0 = mul_mat_t_vec3(&xmat, &sub3(&site0, &xpos));
    let p1 = mul_mat_t_vec3(&xmat, &sub3(&site1, &xpos));
    let end = [p0[0], p0[1], p1[0], p1[1]];

    let nsite = mjsize_usize(model.nsite);
    for k in 0..n {
        let gk = idx(model.wrap_objid[geom_start + k]);
        let loc = mul_mat_t_vec3(&xmat, &sub3(&slice3(&data.geom_xpos, 3 * gk), &xpos));
        sc.center[2 * k] = loc[0];
        sc.center[2 * k + 1] = loc[1];
        sc.radius[k] = model.geom_size[3 * gk];

        let sideid_raw = mju_round(model.wrap_prm[adr + spool + k + 1]);
        if let Ok(sideid) = usize::try_from(sideid_raw)
            && sideid < nsite
        {
            let sloc = mul_mat_t_vec3(&xmat, &sub3(&slice3(&data.site_xpos, 3 * sideid), &xpos));
            sc.side[2 * k] = sloc[0];
            sc.side[2 * k + 1] = sloc[1];
        }
    }

    let mut wound = false;
    let mut o0 = 0_i32;
    let mut dentry: [Real; 2] = [0.0; 2];
    let mut dexit: [Real; 2] = [0.0; 2];
    let mut darc: Real = 0.0;
    let mut len0: Real = 0.0;
    let mut len2: Real = 0.0;

    if spool != 0 {
        let r0 = model.geom_size[3 * frameid];
        let sqrad = r0 * r0;
        let sqlen0 = p0[0] * p0[0] + p0[1] * p0[1];
        let sqlen1 = p1[0] * p1[0] + p1[1] * p1[1];
        if sqlen0 >= MJ_MINVAL && r0 >= MJ_MINVAL && (n > 0 || sqlen1 >= sqrad) {
            let ref_pt = if n > 0 {
                [sc.center[0], sc.center[1]]
            } else {
                [end[2], end[3]]
            };
            let p0_2d = [p0[0], p0[1]];
            let wind = spool_chain_wind(model, data, adr + 1, &p0_2d, &ref_pt);
            o0 = if wind > 0.0 { 1 } else { -1 };
            let cdrum_end: [Real; 4] = [0.0, 0.0, p1[0], p1[1]];
            let cdrum0: [Real; 2] = [0.0, 0.0];
            let lenc = wrap_chain_circle_with_scratch(
                &mut sc.pnt,
                &mut sc.angle,
                &mut sc.active,
                &mut sc.dir,
                Some(&mut dexit),
                &cdrum_end,
                &cdrum0,
                r0,
                o0,
                n,
                &sc.center,
                &sc.radius,
                &sc.side,
                &mut sc.wrap,
            );

            let valid =
                sqlen1 >= sqrad || sc.active[..n].iter().copied().any(core::convert::identity);
            if valid {
                if sqlen0 > sqrad {
                    let sqrt0 = (sqlen0 - sqrad).sqrt();
                    let inv = 1.0 / sqlen0;
                    let o0_r = i32_to_real(o0);
                    dentry[0] = (p0[0] * sqrad - o0_r * r0 * p0[1] * sqrt0) * inv;
                    dentry[1] = (p0[1] * sqrad + o0_r * r0 * p0[0] * sqrt0) * inv;
                } else {
                    let scale = r0 / sqlen0.sqrt();
                    dentry[0] = p0[0] * scale;
                    dentry[1] = p0[1] * scale;
                }
                darc = spool_chain_arc(wind, &p0_2d, &dentry, &dexit, &ref_pt);
                wound = i32_to_real(o0) * darc > 0.0;
                let dx = p0[0] - dentry[0];
                let dy = p0[1] - dentry[1];
                let l0 = (dx * dx + dy * dy).sqrt();
                len0 = l0 + r0 * darc.abs();
                len2 = len0 + lenc;
            }
        }
    }

    if !wound && spool != 0 {
        let cdrum0: [Real; 2] = [0.0, 0.0];
        len2 = wrap_chain_circle_with_scratch(
            &mut sc.pnt,
            &mut sc.angle,
            &mut sc.active,
            &mut sc.dir,
            None,
            &end,
            &cdrum0,
            0.0,
            o0,
            n,
            &sc.center,
            &sc.radius,
            &sc.side,
            &mut sc.wrap,
        );
    } else if !wound {
        len2 = wrap_chain_with_scratch(
            &mut sc.pnt,
            &mut sc.angle,
            &mut sc.active,
            &mut sc.dir,
            &end,
            n,
            &sc.center,
            &sc.radius,
            &sc.side,
            &mut sc.wrap,
        );
    }

    let slope = if len2 > MJ_MINVAL {
        (p1[2] - p0[2]) / len2
    } else {
        0.0
    };
    let mut len: Real = 0.0;
    let mut cum: Real = 0.0;
    let mut prev = [end[0], end[1]];

    sc.wpnt.push(site0);
    sc.wobj.push(-1);
    sc.wbody.push(idx(model.site_bodyid[site0_id]));

    if wound {
        let drum_i32 = model.wrap_objid[adr + 1];
        let drum = idx(drum_i32);
        let r_drum = model.geom_size[3 * frameid];
        let arc_drum = r_drum * darc.abs();
        let step = [len0 - arc_drum, arc_drum];
        let pts = [dentry, dexit];
        for (e, &step_e) in step.iter().enumerate() {
            cum += step_e;
            let loc = [pts[e][0], pts[e][1], p0[2] + slope * cum];
            let mut g = mul_mat_vec3(&xmat, &loc);
            add_to3(&mut g, &xpos);
            sc.wpnt.push(g);
            sc.wobj.push(drum_i32);
            sc.wbody.push(idx(model.geom_bodyid[drum]));
        }
        prev = dexit;
        len += step[1] * (1.0 + slope * slope).sqrt();
    }

    for k in 0..n {
        if !sc.active[k] {
            continue;
        }
        let gk_i32 = model.wrap_objid[geom_start + k];
        let gk = idx(gk_i32);
        let seg = [sc.pnt[4 * k] - prev[0], sc.pnt[4 * k + 1] - prev[1]];
        let arc = sc.radius[k] * sc.angle[k].abs();
        let step = [(seg[0] * seg[0] + seg[1] * seg[1]).sqrt(), arc];
        for (e, &step_e) in step.iter().enumerate() {
            cum += step_e;
            let loc = [
                sc.pnt[4 * k + 2 * e],
                sc.pnt[4 * k + 2 * e + 1],
                p0[2] + slope * cum,
            ];
            let mut g = mul_mat_vec3(&xmat, &loc);
            add_to3(&mut g, &xpos);
            sc.wpnt.push(g);
            sc.wobj.push(gk_i32);
            sc.wbody.push(idx(model.geom_bodyid[gk]));
        }
        prev = [sc.pnt[4 * k + 2], sc.pnt[4 * k + 3]];
        len += arc * (1.0 + slope * slope).sqrt();
    }

    sc.wpnt.push(site1);
    sc.wobj.push(-1);
    sc.wbody.push(idx(model.site_bodyid[site1_id]));

    let npnt = sc.wpnt.len();
    let inv_div = 1.0 / divisor;
    let mut k = 0_usize;
    while k + 1 < npnt {
        let mut seg = sub3(&sc.wpnt[k + 1], &sc.wpnt[k]);
        let seglen = normalize3(&mut seg);
        len += seglen;
        if sc.wbody[k] != sc.wbody[k + 1] {
            if seglen < MJ_MINVAL {
                if wound && k < 2 {
                    k += 2;
                    continue;
                }
                let q = if wound { k - 2 } else { k };
                let mut u = [sc.dir[q], sc.dir[q + 1], slope];
                let _ = normalize3(&mut u);
                seg = mul_mat_vec3(&xmat, &u);
            }
            tendon_segment(
                model,
                data,
                i,
                sc.wbody[k],
                sc.wbody[k + 1],
                &sc.wpnt[k],
                &sc.wpnt[k + 1],
                &seg,
                inv_div,
            );
        }
        k += 2;
    }
    data.ten_length[i] += len / divisor;

    let n_emit = npnt - 1;
    for (idx_k, pt) in sc.wpnt.iter().take(n_emit).enumerate() {
        let dst = 3 * (wrapcount + idx_k);
        data.wrap_xpos[dst..dst + 3].copy_from_slice(pt);
        data.wrap_obj[wrapcount + idx_k] = sc.wobj[idx_k];
    }

    (n_emit, ngeom)
}

/// Compute lengths (`ten_length`), path wrap points (`wrap_xpos`, `wrap_obj`), and sparse moment
/// Jacobians (`ten_J`) for all fixed and spatial tendons (`mj_tendon`).
#[allow(clippy::float_cmp, clippy::too_many_lines)]
pub fn tendon(model: &MjModel, data: &mut MjData) {
    let nten = mjsize_usize(model.ntendon);
    if nten == 0 {
        return;
    }

    with_slot::<SmoothScratch, _>(data, SLOT_SMOOTH, |data, sc| {
        data.ten_length[..nten].fill(0.0);
        let njten = mjsize_usize(model.nJten);
        data.ten_J[..njten].fill(0.0);

        let ntree = mjsize_usize(model.ntree);
        let ntree_awake = usize::try_from(data.ntree_awake.max(0)).unwrap_or(ntree);
        let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && ntree_awake < ntree;
        let nsite = mjsize_usize(model.nsite);

        let mut wrapcount = 0_usize;
        for i in 0..nten {
            if sleep_filter && tendon_sleep_state(model, data, i) == SleepState::Asleep {
                continue;
            }

            data.ten_wrapadr[i] = to_i32(wrapcount);
            data.ten_wrapnum[i] = 0;
            let tendon_num = idx(model.tendon_num[i]);
            if tendon_num == 0 {
                continue;
            }
            let adr = idx(model.tendon_adr[i]);

            if model.tendon_type[i] == (TendonType::Fixed as i32) {
                let nnz = idx(model.ten_J_rownnz[i]);
                for j in 0..tendon_num {
                    let k = idx(model.wrap_objid[adr + j]);
                    let prm = model.wrap_prm[adr + j];
                    data.ten_length[i] += prm * data.qpos[idx(model.jnt_qposadr[k])];

                    if nnz > 0 {
                        let radr = idx(model.ten_J_rowadr[i]);
                        let coef: [Real; 1] = [1.0];
                        let dofadr = [model.jnt_dofadr[k]];
                        combine_sparse_inc(
                            &mut data.ten_J[radr..radr + nnz],
                            &coef,
                            1.0,
                            prm,
                            nnz,
                            1,
                            &model.ten_J_colind[radr..radr + nnz],
                            &dofadr,
                        );
                    }
                }
                continue;
            }

            let mut divisor: Real = 1.0;
            let mut inv_div: Real = 1.0;
            let mut j = 0_usize;
            while j + 1 < tendon_num {
                let type0 = model.wrap_type[adr + j];
                let type1 = model.wrap_type[adr + j + 1];

                if type0 == (WrapType::Pulley as i32) || type1 == (WrapType::Pulley as i32) {
                    if type0 == (WrapType::Pulley as i32) {
                        divisor = model.wrap_prm[adr + j];
                        inv_div = 1.0 / divisor;
                        data.wrap_xpos[3 * wrapcount..3 * wrapcount + 3].fill(0.0);
                        data.wrap_obj[wrapcount] = -2;
                        data.ten_wrapnum[i] += 1;
                        wrapcount += 1;
                    }
                    j += 1;
                    continue;
                }

                if type1 == (WrapType::Spool as i32)
                    || (is_geom_wrap(type1)
                        && j + 2 < tendon_num
                        && is_geom_wrap(model.wrap_type[adr + j + 2]))
                {
                    let (nchain, ngeom) = tendon_chain(
                        model,
                        data,
                        i,
                        adr + j,
                        wrapcount,
                        divisor,
                        &mut sc.tendon_chain,
                    );
                    data.ten_wrapnum[i] += to_i32(nchain);
                    wrapcount += nchain;
                    j += ngeom + 1;
                    let end_id = idx(model.wrap_objid[adr + j]);

                    if j == tendon_num - 1
                        || model.wrap_type[adr + j + 1] == (WrapType::Pulley as i32)
                    {
                        let end_site = slice3(&data.site_xpos, 3 * end_id);
                        data.wrap_xpos[3 * wrapcount..3 * wrapcount + 3].copy_from_slice(&end_site);
                        data.wrap_obj[wrapcount] = -1;
                        data.ten_wrapnum[i] += 1;
                        wrapcount += 1;
                    }
                    continue;
                }

                let id0 = idx(model.wrap_objid[adr + j]);
                let site0 = slice3(&data.site_xpos, 3 * id0);
                let body0 = idx(model.site_bodyid[id0]);
                let mut wpnt: [Real; 6] = [0.0; 6];
                let mut wlen: Real = -1.0;
                let mut wrapid_raw = -1_i32;
                let mut has_wrap_geom = false;
                let id1: usize;

                if is_geom_wrap(type1) {
                    has_wrap_geom = true;
                    wrapid_raw = model.wrap_objid[adr + j + 1];
                    let wrapid = idx(wrapid_raw);
                    id1 = idx(model.wrap_objid[adr + j + 2]);
                    let site1_pos = slice3(&data.site_xpos, 3 * id1);
                    let gpos = slice3(&data.geom_xpos, 3 * wrapid);
                    let gmat = slice9(&data.geom_xmat, 9 * wrapid);
                    let grad = model.geom_size[3 * wrapid];
                    let sideid_raw = mju_round(model.wrap_prm[adr + j + 1]);
                    let side_pos = usize::try_from(sideid_raw)
                        .ok()
                        .filter(|&sid| sid < nsite)
                        .map(|sid| slice3(&data.site_xpos, 3 * sid));
                    if let Ok(wty) = WrapType::try_from(type1) {
                        wlen = wrap_single(
                            &mut wpnt,
                            &site0,
                            &site1_pos,
                            &gpos,
                            &gmat,
                            grad,
                            wty,
                            side_pos.as_ref(),
                        );
                    }
                } else {
                    id1 = idx(model.wrap_objid[adr + j + 1]);
                }

                let site1 = slice3(&data.site_xpos, 3 * id1);
                let body1 = idx(model.site_bodyid[id1]);
                data.wrap_xpos[3 * wrapcount..3 * wrapcount + 3].copy_from_slice(&site0);
                data.wrap_obj[wrapcount] = -1;

                if wlen < 0.0 {
                    let len =
                        tendon_segment_add(model, data, i, body0, body1, &site0, &site1, inv_div);
                    data.ten_length[i] += if divisor == 1.0 { len } else { len / divisor };
                    data.ten_wrapnum[i] += 1;
                    wrapcount += 1;
                } else {
                    let wrapid = idx(wrapid_raw);
                    let bg = idx(model.geom_bodyid[wrapid]);
                    let wp0 = [wpnt[0], wpnt[1], wpnt[2]];
                    let wp1 = [wpnt[3], wpnt[4], wpnt[5]];
                    let len0 = tendon_segment_add(model, data, i, body0, bg, &site0, &wp0, inv_div);
                    let len1 = tendon_segment_add(model, data, i, bg, body1, &wp1, &site1, inv_div);
                    let sum = len0 + wlen + len1;
                    data.ten_length[i] += if divisor == 1.0 { sum } else { sum / divisor };
                    data.wrap_xpos[3 * wrapcount + 3..3 * wrapcount + 9].copy_from_slice(&wpnt);
                    data.wrap_obj[wrapcount + 1] = wrapid_raw;
                    data.wrap_obj[wrapcount + 2] = wrapid_raw;
                    data.ten_wrapnum[i] += 3;
                    wrapcount += 3;
                }

                j += if has_wrap_geom { 2 } else { 1 };

                if j == tendon_num - 1 || model.wrap_type[adr + j + 1] == (WrapType::Pulley as i32)
                {
                    data.wrap_xpos[3 * wrapcount..3 * wrapcount + 3].copy_from_slice(&site1);
                    data.wrap_obj[wrapcount] = -1;
                    data.ten_wrapnum[i] += 1;
                    wrapcount += 1;
                }
            }
        }
    });
}

/// Lowest common ancestral `DoF` of `body0` and `body1`, or `-1` if none (`commonDofAncestor`).
fn common_dof_ancestor(model: &MjModel, body0: usize, body1: usize) -> i32 {
    let b0 = idx(model.body_weldid[body0]);
    let b1 = idx(model.body_weldid[body1]);
    let mut da0 = if model.body_dofnum[b0] != 0 {
        model.body_dofadr[b0] + model.body_dofnum[b0] - 1
    } else {
        -1
    };
    let mut da1 = if model.body_dofnum[b1] != 0 {
        model.body_dofadr[b1] + model.body_dofnum[b1] - 1
    } else {
        -1
    };
    while da0 != da1 {
        if da0 > da1 {
            da0 = model.dof_parentid[idx(da0)];
        } else {
            da1 = model.dof_parentid[idx(da1)];
        }
    }
    da0
}

#[allow(clippy::too_many_lines)]
fn tendon_dot_with_scratch(
    model: &MjModel,
    data: &MjData,
    id: usize,
    vec: &[Real],
    sc: &mut TendonDotScratch,
) -> Real {
    let nten = mjsize_usize(model.ntendon);
    if id >= nten || model.tendon_type[id] == (TendonType::Fixed as i32) {
        return 0.0;
    }
    let nv = mjsize_usize(model.nv);
    if nv == 0 {
        return 0.0;
    }

    let num = idx(model.tendon_num[id]);
    if num < 2 {
        return 0.0;
    }

    let issparse = is_sparse(model);
    if issparse {
        reuse_zero(&mut sc.chain, nv);
    } else {
        sc.chain.clear();
    }
    reuse_zero(&mut sc.jac1, 3 * nv);
    reuse_zero(&mut sc.jac2, 3 * nv);
    reuse_zero(&mut sc.jacdif, 3 * nv);
    reuse_zero(&mut sc.tmp, nv);

    let adr = idx(model.tendon_adr[id]);
    let mut divisor: Real = 1.0;
    let mut res: Real = 0.0;
    let mut j = 0_usize;

    while j + 1 < num {
        let type0 = model.wrap_type[adr + j];
        let type1 = model.wrap_type[adr + j + 1];

        if type0 == (WrapType::Pulley as i32) || type1 == (WrapType::Pulley as i32) {
            if type0 == (WrapType::Pulley as i32) {
                divisor = model.wrap_prm[adr + j];
            }
            j += 1;
            continue;
        }

        // Geom/spool wrapping time-derivatives are not supported by MuJoCo 4.1.1.
        if is_geom_wrap(type1) || type1 == (WrapType::Spool as i32) {
            return 0.0;
        }

        let id0 = idx(model.wrap_objid[adr + j]);
        let id1 = idx(model.wrap_objid[adr + j + 1]);
        let wpnt0 = slice3(&data.site_xpos, 3 * id0);
        let wpnt1 = slice3(&data.site_xpos, 3 * id1);
        let vel0 = object_velocity(model, data, ObjType::Site, id0, false).unwrap_or([0.0; 6]);
        let vel1 = object_velocity(model, data, ObjType::Site, id1, false).unwrap_or([0.0; 6]);
        let wvel0 = [vel0[3], vel0[4], vel0[5]];
        let wvel1 = [vel1[3], vel1[4], vel1[5]];
        let wbody0 = idx(model.site_bodyid[id0]);
        let wbody1 = idx(model.site_bodyid[id1]);

        if wbody0 != wbody1 {
            let mut dpnt = sub3(&wpnt1, &wpnt0);
            let norm_val = normalize3(&mut dpnt);

            let mut dvel = sub3(&wvel1, &wvel0);
            let d = dot3(&dpnt, &dvel);
            add_to_scl3(&mut dvel, &dpnt, -d);
            dvel = scl3(
                &dvel,
                if norm_val > MJ_MINVAL {
                    1.0 / norm_val
                } else {
                    0.0
                },
            );

            if issparse {
                let nv_c = merge_chain(model, Some(&mut sc.chain), wbody0, wbody1, true);
                if nv_c > 0 {
                    jac_dot_sparse(
                        model,
                        data,
                        Some(&mut sc.jac1),
                        None,
                        &wpnt0,
                        wbody0,
                        nv_c,
                        &sc.chain,
                        true,
                    );
                    jac_dot_sparse(
                        model,
                        data,
                        Some(&mut sc.jac2),
                        None,
                        &wpnt1,
                        wbody1,
                        nv_c,
                        &sc.chain,
                        true,
                    );
                    sub(
                        &mut sc.jacdif[..3 * nv_c],
                        &sc.jac2[..3 * nv_c],
                        &sc.jac1[..3 * nv_c],
                    );
                    mul_mat_t_vec(&mut sc.tmp[..nv_c], &sc.jacdif[..3 * nv_c], &dpnt, 3, nv_c);
                    for k in 0..nv_c {
                        res += (sc.tmp[k] / divisor) * vec[idx(sc.chain[k])];
                    }

                    jac_sparse(
                        model,
                        data,
                        Some(&mut sc.jac1),
                        None,
                        &wpnt0,
                        wbody0,
                        nv_c,
                        &sc.chain,
                        true,
                    );
                    jac_sparse(
                        model,
                        data,
                        Some(&mut sc.jac2),
                        None,
                        &wpnt1,
                        wbody1,
                        nv_c,
                        &sc.chain,
                        true,
                    );
                    sub(
                        &mut sc.jacdif[..3 * nv_c],
                        &sc.jac2[..3 * nv_c],
                        &sc.jac1[..3 * nv_c],
                    );
                    mul_mat_t_vec(&mut sc.tmp[..nv_c], &sc.jacdif[..3 * nv_c], &dvel, 3, nv_c);
                    for k in 0..nv_c {
                        res += (sc.tmp[k] / divisor) * vec[idx(sc.chain[k])];
                    }
                }
            } else {
                jac_dot(model, data, Some(&mut sc.jac1), None, &wpnt0, wbody0);
                jac_dot(model, data, Some(&mut sc.jac2), None, &wpnt1, wbody1);
                sub(
                    &mut sc.jacdif[..3 * nv],
                    &sc.jac2[..3 * nv],
                    &sc.jac1[..3 * nv],
                );
                mul_mat_t_vec(&mut sc.tmp[..nv], &sc.jacdif[..3 * nv], &dpnt, 3, nv);

                if norm_val <= MJ_MINVAL {
                    let mut da = common_dof_ancestor(model, wbody0, wbody1);
                    while da >= 0 {
                        let dau = idx(da);
                        sc.tmp[dau] = 0.0;
                        da = model.dof_parentid[dau];
                    }
                }
                res += dot(&sc.tmp[..nv], &vec[..nv]) / divisor;

                jac(model, data, Some(&mut sc.jac1), None, &wpnt0, wbody0);
                jac(model, data, Some(&mut sc.jac2), None, &wpnt1, wbody1);
                sub(
                    &mut sc.jacdif[..3 * nv],
                    &sc.jac2[..3 * nv],
                    &sc.jac1[..3 * nv],
                );
                mul_mat_t_vec(&mut sc.tmp[..nv], &sc.jacdif[..3 * nv], &dvel, 3, nv);
                res += dot(&sc.tmp[..nv], &vec[..nv]) / divisor;
            }
        }

        j += 1;
    }

    res
}

/// Return the inner product of tendon `id`'s Jacobian time derivative with `vec` (`mj_tendonDot`).
pub fn tendon_dot(model: &MjModel, data: &MjData, id: usize, vec: &[Real]) -> Real {
    let mut sc = TendonDotScratch::default();
    tendon_dot_with_scratch(model, data, id, vec, &mut sc)
}

// ------------------------------ Position stage: actuator transmissions ------------------------------

/// Zero columns along the ancestral `DoF` chain starting at `da` in a `3 x nv` Jacobian (`clearDofAncestorCols`).
fn clear_dof_ancestor_cols(model: &MjModel, jac_mat: &mut [Real], nv: usize, mut da: i32) {
    while da >= 0 {
        let dau = idx(da);
        jac_mat[dau] = 0.0;
        jac_mat[nv + dau] = 0.0;
        jac_mat[2 * nv + dau] = 0.0;
        da = model.dof_parentid[dau];
    }
}

/// Compress non-zero entries of `row[..nv]` into sparse `(moment, colind)`, scaling by `scale` (`compressMomentRow`).
fn compress_moment_row(
    moment: &mut [Real],
    colind: &mut [i32],
    row: &[Real],
    nv: usize,
    scale: Real,
) -> i32 {
    let mut nnz = 0_usize;
    for (j, &val) in row.iter().take(nv).enumerate() {
        if val != 0.0 {
            moment[nnz] = val * scale;
            colind[nnz] = to_i32(j);
            nnz += 1;
        }
    }
    to_i32(nnz)
}

/// Compute actuator transmission lengths (`actuator_length`) and sparse moment rows
/// (`actuator_moment`, `moment_rownnz`, `moment_rowadr`, `moment_colind`; `mj_transmission`).
#[allow(clippy::too_many_lines)]
pub fn transmission(model: &MjModel, data: &mut MjData) {
    let nactuator = mjsize_usize(model.nactuator);
    if nactuator == 0 {
        return;
    }

    with_slot::<SmoothScratch, _>(data, SLOT_SMOOTH, |data, sc| {
        let nv = mjsize_usize(model.nv);
        let nv_awake = usize::try_from(data.nv_awake.max(0)).unwrap_or(nv);
        let issparse = is_sparse(model);
        let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && nv_awake < nv;

        reuse_zero(&mut sc.jac1, 3 * nv);
        reuse_zero(&mut sc.jac2, 3 * nv);
        reuse_zero(&mut sc.jacdif, 3 * nv);

        for i in 0..nactuator {
            let out = idx(model.actuator_outadr[i]);
            let adr_i32 = if out == 0 {
                0
            } else {
                data.moment_rowadr[out - 1] + data.moment_rownnz[out - 1]
            };
            data.moment_rowadr[out] = adr_i32;
            let adr = idx(adr_i32);

            if sleep_filter && actuator_sleep_state(model, data, i) == SleepState::Asleep {
                data.moment_rownnz[out] = 0;
                let outnum = idx(model.actuator_outnum[i]);
                for k in 1..outnum {
                    data.moment_rowadr[out + k] = adr_i32;
                    data.moment_rownnz[out + k] = 0;
                }
                continue;
            }

            let id = idx(model.actuator_trnid[2 * i]);
            let gear = slice6(&model.actuator_gear, 6 * out);

            match TrnType::try_from(model.actuator_trntype[i]) {
                Ok(TrnType::Joint | TrnType::JointInParent) => {
                    let in_parent = model.actuator_trntype[i] == (TrnType::JointInParent as i32);
                    match JointType::try_from(model.jnt_type[id]) {
                        Ok(JointType::Slide | JointType::Hinge) => {
                            data.moment_rownnz[out] = 1;
                            data.moment_colind[adr] = model.jnt_dofadr[id];
                            data.actuator_length[out] =
                                data.qpos[idx(model.jnt_qposadr[id])] * gear[0];
                            data.actuator_moment[adr] = gear[0];
                        }
                        Ok(JointType::Ball) => {
                            let mut quat = slice4(&data.qpos, idx(model.jnt_qposadr[id]));
                            let _ = normalize4(&mut quat);
                            let axis = quat_2_vel(&quat, 1.0);
                            let gear3 = [gear[0], gear[1], gear[2]];
                            let gear_axis = if in_parent {
                                let qneg = neg_quat(&quat);
                                rot_vec_quat(&gear3, &qneg)
                            } else {
                                gear3
                            };
                            data.actuator_length[out] = dot3(&axis, &gear_axis);

                            let jnt_dofadr = model.jnt_dofadr[id];
                            for (j, col) in data.moment_colind[adr..adr + 3].iter_mut().enumerate()
                            {
                                *col = jnt_dofadr + to_i32(j);
                            }
                            data.moment_rownnz[out] = 3;
                            data.actuator_moment[adr..adr + 3].copy_from_slice(&gear_axis);
                        }
                        Ok(JointType::Free) | Err(_) => {
                            data.actuator_length[out] = 0.0;
                            let gear_rot = [gear[3], gear[4], gear[5]];
                            let gear_axis = if in_parent {
                                let mut quat = slice4(&data.qpos, idx(model.jnt_qposadr[id]) + 3);
                                let _ = normalize4(&mut quat);
                                let qneg = neg_quat(&quat);
                                rot_vec_quat(&gear_rot, &qneg)
                            } else {
                                gear_rot
                            };

                            let jnt_dofadr = model.jnt_dofadr[id];
                            for (j, col) in data.moment_colind[adr..adr + 6].iter_mut().enumerate()
                            {
                                *col = jnt_dofadr + to_i32(j);
                            }
                            data.moment_rownnz[out] = 6;
                            data.actuator_moment[adr..adr + 3].copy_from_slice(&gear[0..3]);
                            data.actuator_moment[adr + 3..adr + 6].copy_from_slice(&gear_axis);
                        }
                    }
                }

                Ok(TrnType::SliderCrank) => {
                    let idslider = idx(model.actuator_trnid[2 * i + 1]);
                    let rod = model.actuator_cranklength[i];
                    let axis = [
                        data.site_xmat[9 * idslider + 2],
                        data.site_xmat[9 * idslider + 5],
                        data.site_xmat[9 * idslider + 8],
                    ];
                    let slider_pos = slice3(&data.site_xpos, 3 * idslider);
                    let vec = sub3(&slice3(&data.site_xpos, 3 * id), &slider_pos);

                    let av = dot3(&vec, &axis);
                    let det = av * av + rod * rod - dot3(&vec, &vec);
                    let (dlda, dldv) = if det <= 0.0 {
                        data.actuator_length[out] = av;
                        (vec, axis)
                    } else {
                        let sdet = det.sqrt();
                        data.actuator_length[out] = av - sdet;
                        let mut dv = scl3(&axis, 1.0 - av / sdet);
                        let tmp = scl3(&vec, 1.0 / sdet);
                        add_to3(&mut dv, &tmp);
                        let da = scl3(&vec, 1.0 - av / sdet);
                        (da, dv)
                    };

                    jac_point_axis(
                        model,
                        data,
                        Some(&mut sc.jacdif),
                        Some(&mut sc.jac2),
                        &slider_pos,
                        &axis,
                        idx(model.site_bodyid[idslider]),
                    );
                    jac_site(model, data, Some(&mut sc.jac1), None, id);
                    sub_from(&mut sc.jac1[..3 * nv], &sc.jacdif[..3 * nv]);

                    reuse_zero(&mut sc.moment_row, nv);
                    for (j, slot) in sc.moment_row.iter_mut().take(nv).enumerate() {
                        for k in 0..3 {
                            *slot += dlda[k] * sc.jac2[k * nv + j] + dldv[k] * sc.jac1[k * nv + j];
                        }
                    }

                    data.actuator_length[out] *= gear[0];
                    data.moment_rownnz[out] = compress_moment_row(
                        &mut data.actuator_moment[adr..],
                        &mut data.moment_colind[adr..],
                        &sc.moment_row,
                        nv,
                        gear[0],
                    );
                }

                Ok(TrnType::Tendon) => {
                    data.actuator_length[out] = data.ten_length[id] * gear[0];
                    let ten_nnz = idx(model.ten_J_rownnz[id]);
                    data.moment_rownnz[out] = model.ten_J_rownnz[id];
                    if ten_nnz > 0 {
                        let ten_adr = idx(model.ten_J_rowadr[id]);
                        data.moment_colind[adr..adr + ten_nnz]
                            .copy_from_slice(&model.ten_J_colind[ten_adr..ten_adr + ten_nnz]);
                        scl(
                            &mut data.actuator_moment[adr..adr + ten_nnz],
                            &data.ten_J[ten_adr..ten_adr + ten_nnz],
                            gear[0],
                        );
                    }
                }

                Ok(TrnType::So3) => {
                    if model.actuator_trnid[2 * i + 1] == -1 {
                        let mut quat = slice4(&data.qpos, idx(model.jnt_qposadr[id]));
                        let _ = normalize4(&mut quat);
                        let axis = quat_2_vel(&quat, 1.0);
                        let jnt_dofadr = model.jnt_dofadr[id];
                        for (k, &ax_k) in axis.iter().enumerate() {
                            let outk = out + k;
                            let rk_adr_i32 = if k == 0 {
                                adr_i32
                            } else {
                                data.moment_rowadr[outk - 1] + data.moment_rownnz[outk - 1]
                            };
                            data.moment_rowadr[outk] = rk_adr_i32;
                            let rk_adr = idx(rk_adr_i32);
                            data.actuator_length[outk] = ax_k;
                            data.moment_rownnz[outk] = 1;
                            data.moment_colind[rk_adr] = jnt_dofadr + to_i32(k);
                            data.actuator_moment[rk_adr] = 1.0;
                        }
                    } else {
                        let refid = idx(model.actuator_trnid[2 * i + 1]);
                        reuse_zero(&mut sc.jacref, 3 * nv);
                        reuse_zero(&mut sc.moment_row, nv);

                        let vec = sub_quat(
                            &slice4(&data.site_xquat, 4 * id),
                            &slice4(&data.site_xquat, 4 * refid),
                        );
                        jac_site(model, data, None, Some(&mut sc.jacdif), id);
                        jac_site(model, data, None, Some(&mut sc.jacref), refid);
                        sub_from(&mut sc.jacdif[..3 * nv], &sc.jacref[..3 * nv]);

                        let dofadr_common = common_dof_ancestor(
                            model,
                            idx(model.site_bodyid[id]),
                            idx(model.site_bodyid[refid]),
                        );
                        clear_dof_ancestor_cols(model, &mut sc.jacdif, nv, dofadr_common);

                        for (k, &vk) in vec.iter().enumerate() {
                            let outk = out + k;
                            let rk_adr_i32 = if k == 0 {
                                adr_i32
                            } else {
                                data.moment_rowadr[outk - 1] + data.moment_rownnz[outk - 1]
                            };
                            data.moment_rowadr[outk] = rk_adr_i32;
                            let rk_adr = idx(rk_adr_i32);
                            data.actuator_length[outk] = vk;

                            let wrench = [
                                data.site_xmat[9 * id + k],
                                data.site_xmat[9 * id + k + 3],
                                data.site_xmat[9 * id + k + 6],
                            ];
                            mul_mat_t_vec(
                                &mut sc.moment_row[..nv],
                                &sc.jacdif[..3 * nv],
                                &wrench,
                                3,
                                nv,
                            );
                            data.moment_rownnz[outk] = compress_moment_row(
                                &mut data.actuator_moment[rk_adr..],
                                &mut data.moment_colind[rk_adr..],
                                &sc.moment_row,
                                nv,
                                1.0,
                            );
                        }
                    }
                }

                Ok(TrnType::Site) => {
                    jac_site(model, data, Some(&mut sc.jac1), Some(&mut sc.jacdif), id);
                    data.actuator_length[out] = 0.0;
                    reuse_zero(&mut sc.moment_row, nv);

                    if model.actuator_trnid[2 * i + 1] == -1 {
                        let smat = slice9(&data.site_xmat, 9 * id);
                        let wrench_t = mul_mat_vec3(&smat, &[gear[0], gear[1], gear[2]]);
                        let wrench_r = mul_mat_vec3(&smat, &[gear[3], gear[4], gear[5]]);
                        mul_mat_t_vec(
                            &mut sc.moment_row[..nv],
                            &sc.jac1[..3 * nv],
                            &wrench_t,
                            3,
                            nv,
                        );
                        mul_mat_t_vec(&mut sc.jac1[..nv], &sc.jacdif[..3 * nv], &wrench_r, 3, nv);
                        add_to(&mut sc.moment_row[..nv], &sc.jac1[..nv]);
                    } else {
                        let refid = idx(model.actuator_trnid[2 * i + 1]);
                        reuse_zero(&mut sc.jacref, 3 * nv);
                        let dofadr_common = common_dof_ancestor(
                            model,
                            idx(model.site_bodyid[id]),
                            idx(model.site_bodyid[refid]),
                        );
                        let ref_mat = slice9(&data.site_xmat, 9 * refid);

                        let gear_t = [gear[0], gear[1], gear[2]];
                        if !is_zero(&gear_t) {
                            let dif = sub3(
                                &slice3(&data.site_xpos, 3 * id),
                                &slice3(&data.site_xpos, 3 * refid),
                            );
                            let vec = mul_mat_t_vec3(&ref_mat, &dif);
                            data.actuator_length[out] += dot3(&vec, &gear_t);

                            jac_site(model, data, Some(&mut sc.jacref), None, refid);
                            sub_from(&mut sc.jac1[..3 * nv], &sc.jacref[..3 * nv]);
                            clear_dof_ancestor_cols(model, &mut sc.jac1, nv, dofadr_common);

                            let wrench = mul_mat_vec3(&ref_mat, &gear_t);
                            mul_mat_t_vec(
                                &mut sc.moment_row[..nv],
                                &sc.jac1[..3 * nv],
                                &wrench,
                                3,
                                nv,
                            );
                        }

                        let gear_r = [gear[3], gear[4], gear[5]];
                        if !is_zero(&gear_r) {
                            let vec = sub_quat(
                                &slice4(&data.site_xquat, 4 * id),
                                &slice4(&data.site_xquat, 4 * refid),
                            );
                            data.actuator_length[out] += dot3(&vec, &gear_r);

                            jac_site(model, data, None, Some(&mut sc.jacref), refid);
                            sub_from(&mut sc.jacdif[..3 * nv], &sc.jacref[..3 * nv]);
                            clear_dof_ancestor_cols(model, &mut sc.jacdif, nv, dofadr_common);

                            let wrench = mul_mat_vec3(&ref_mat, &gear_r);
                            mul_mat_t_vec(&mut sc.jac1[..nv], &sc.jacdif[..3 * nv], &wrench, 3, nv);
                            add_to(&mut sc.moment_row[..nv], &sc.jac1[..nv]);
                        }
                    }

                    data.moment_rownnz[out] = compress_moment_row(
                        &mut data.actuator_moment[adr..],
                        &mut data.moment_colind[adr..],
                        &sc.moment_row,
                        nv,
                        1.0,
                    );
                }

                Ok(TrnType::Body) => {
                    data.actuator_length[out] = 0.0;
                    reuse_zero(&mut sc.moment_row, nv);

                    let nefc = usize::try_from(data.nefc.max(0)).unwrap_or(0);
                    reuse_zero(&mut sc.efc_force_tmp, nefc);
                    reuse_zero(&mut sc.moment_exclude, nv);
                    reuse_zero(&mut sc.body_jacdifp, 3 * nv);
                    reuse_zero(&mut sc.body_jac1p, 3 * nv);
                    reuse_zero(&mut sc.body_jac2p, 3 * nv);
                    if issparse {
                        reuse_zero(&mut sc.chain, nv);
                    } else {
                        sc.chain.clear();
                    }

                    let mut counter = 0_i32;
                    let ncon = usize::try_from(data.ncon.max(0)).unwrap_or(0);
                    for &con in data.contact.iter().take(ncon) {
                        if con.geom[0] < 0 || con.geom[1] < 0 {
                            continue;
                        }
                        let b1 = idx(model.geom_bodyid[idx(con.geom[0])]);
                        let b2 = idx(model.geom_bodyid[idx(con.geom[1])]);
                        if b1 != id && b2 != id {
                            continue;
                        }

                        if con.exclude == 0 {
                            if con.efc_address < 0 {
                                continue;
                            }
                            counter += 1;
                            let efc_adr = idx(con.efc_address);
                            if con.dim == 1 || model.opt.cone == (ConeType::Elliptic as i32) {
                                sc.efc_force_tmp[efc_adr] = 1.0;
                            } else {
                                let npyramid = idx(con.dim - 1);
                                let w = 0.5 / i32_to_real(con.dim - 1);
                                sc.efc_force_tmp[efc_adr..efc_adr + 2 * npyramid].fill(w);
                            }
                        } else if con.exclude == 1 {
                            counter += 1;
                            let nv_c = jac_dif_pair(
                                model,
                                data,
                                if issparse { Some(&mut sc.chain) } else { None },
                                b1,
                                b2,
                                &con.pos,
                                &con.pos,
                                Some(&mut sc.body_jac1p),
                                Some(&mut sc.body_jac2p),
                                Some(&mut sc.body_jacdifp),
                                None,
                                None,
                                None,
                                issparse,
                                false,
                            );
                            mul_mat_mat(
                                &mut sc.jac1[..nv_c],
                                &con.frame[0..3],
                                &sc.body_jacdifp[..3 * nv_c],
                                1,
                                3,
                                nv_c,
                            );
                            if issparse {
                                for k in 0..nv_c {
                                    sc.moment_exclude[idx(sc.chain[k])] += sc.jac1[k];
                                }
                            } else {
                                add_to(&mut sc.moment_exclude[..nv], &sc.jac1[..nv]);
                            }
                        }
                    }

                    if counter > 0 {
                        mul_jac_t_vec(
                            model,
                            data,
                            &mut sc.moment_row[..nv],
                            &sc.efc_force_tmp[..nefc],
                        );
                        add_to(&mut sc.moment_row[..nv], &sc.moment_exclude[..nv]);
                        scl_in_place(&mut sc.moment_row[..nv], -1.0 / i32_to_real(counter));
                    }

                    data.moment_rownnz[out] = compress_moment_row(
                        &mut data.actuator_moment[adr..],
                        &mut data.moment_colind[adr..],
                        &sc.moment_row,
                        nv,
                        1.0,
                    );
                }

                Ok(TrnType::Undefined) | Err(_) => {
                    data.actuator_length[out] = 0.0;
                    data.moment_rownnz[out] = 0;
                }
            }
        }
    });
}

// ------------------------------ Inertia stage: CRB, makeM, factorM, solveM ------------------------------

/// Add reflected tendon armature `armature * ten_J^T * ten_J` into `data.M` (`mj_tendonArmature`).
fn tendon_armature(model: &MjModel, data: &mut MjData) {
    let nv = mjsize_usize(model.nv);
    let ntendon = mjsize_usize(model.ntendon);
    let nv_awake = usize::try_from(data.nv_awake.max(0)).unwrap_or(nv);
    let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && nv_awake < nv;

    for k in 0..ntendon {
        if sleep_filter && tendon_sleep_state(model, data, k) == SleepState::Asleep {
            continue;
        }
        let armature = model.tendon_armature[k] + actuator_armature(model, ObjType::Tendon, k);
        if armature == 0.0 {
            continue;
        }

        let j_rownnz = idx(model.ten_J_rownnz[k]);
        if j_rownnz == 0 {
            continue;
        }
        let j_rowadr = idx(model.ten_J_rowadr[k]);

        for j in 0..j_rownnz {
            let ten_j_i = data.ten_J[j_rowadr + j];
            if ten_j_i == 0.0 {
                continue;
            }
            let i = idx(model.ten_J_colind[j_rowadr + j]);
            if sleep_filter && dof_sleep_state(model, data, i) == SleepState::Asleep {
                continue;
            }
            let m_adr = idx(model.M_rowadr[i]);
            let m_nnz = idx(model.M_rownnz[i]);
            add_to_scl_sparse_inc(
                &mut data.M[m_adr..m_adr + m_nnz],
                &data.ten_J[j_rowadr..j_rowadr + j_rownnz],
                m_nnz,
                &model.M_colind[m_adr..m_adr + m_nnz],
                j_rownnz,
                &model.ten_J_colind[j_rowadr..j_rowadr + j_rownnz],
                armature * ten_j_i,
            );
        }
    }
}

/// Composite Rigid Body (`CRB`) algorithm computing composite body inertias `data.crb` and
/// tree-sparse joint-space inertia matrix `data.M` (including joint/actuator armature; `mj_crb`).
pub fn crb(model: &MjModel, data: &mut MjData) {
    let nv_total = mjsize_usize(model.nv);
    let nbody_total = mjsize_usize(model.nbody);
    let nv_awake = usize::try_from(data.nv_awake.max(0)).unwrap_or(nv_total);
    let nbody_awake = usize::try_from(data.nbody_awake.max(0)).unwrap_or(nbody_total);
    let nparent_awake = usize::try_from(data.nparent_awake.max(0)).unwrap_or(nbody_total);

    let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && nv_awake < nv_total;
    let nbody = if sleep_filter {
        nbody_awake
    } else {
        nbody_total
    };
    let nparent = if sleep_filter {
        nparent_awake
    } else {
        nbody_total
    };
    let nv = if sleep_filter { nv_awake } else { nv_total };

    if sleep_filter {
        for &body_id in &data.body_awake_ind[..nbody] {
            let r = idx(body_id);
            data.crb[10 * r..10 * (r + 1)].copy_from_slice(&data.cinert[10 * r..10 * (r + 1)]);
        }
    } else {
        data.crb[..10 * nbody].copy_from_slice(&data.cinert[..10 * nbody]);
    }

    // Backward pass over bodies: accumulate composite inertias.
    for b in (0..nparent).rev() {
        let i = if sleep_filter {
            idx(data.parent_awake_ind[b])
        } else {
            b
        };
        let pid_raw = model.body_parentid[i];
        if pid_raw > 0 {
            let pid = idx(pid_raw);
            let child = slice10(&data.crb, 10 * i);
            add_to(&mut data.crb[10 * pid..10 * (pid + 1)], &child);
        }
    }

    // Clear M.
    if sleep_filter {
        zero_sparse(
            &mut data.M,
            &model.M_rownnz,
            &model.M_rowadr,
            &data.dof_awake_ind[..nv],
        );
    } else {
        let n_c = mjsize_usize(model.nC);
        data.M[..n_c].fill(0.0);
    }

    // Forward pass over DoFs.
    for v in 0..nv {
        let i = if sleep_filter {
            idx(data.dof_awake_ind[v])
        } else {
            v
        };
        let adr = idx(model.M_rowadr[i]);
        if model.dof_simplenum[i] != 0 {
            data.M[adr] = model.dof_M0[i];
            continue;
        }

        let mut madr_ij = adr + idx(model.M_rownnz[i]) - 1;
        data.M[madr_ij] = model.dof_armature[i]
            + actuator_armature(model, ObjType::Joint, idx(model.dof_jntid[i]));

        let crb_i = slice10(&data.crb, 10 * idx(model.dof_bodyid[i]));
        let cdof_i = slice6(&data.cdof, 6 * i);
        let buf = mul_inert_vec(&crb_i, &cdof_i);

        let mut j_raw = to_i32(i);
        while j_raw >= 0 {
            let j = idx(j_raw);
            data.M[madr_ij] += dot(&data.cdof[6 * j..6 * j + 6], &buf);
            madr_ij = madr_ij.wrapping_sub(1);
            j_raw = model.dof_parentid[j];
        }
    }
}

/// Assemble the full sparse joint-space inertia matrix `data.M` (`CRB` + tendon armature; `mj_makeM`).
pub fn make_m(model: &MjModel, data: &mut MjData) {
    crb(model, data);
    tendon_armature(model, data);
}

/// Factorize `data.M` into `data.qLD` and `data.qLDiagInv` (`L^T * D * L`), honoring sleep
/// filtering and recording `WarningType::Inertia` if any pivot is clamped (`mj_factorM`).
#[inline]
pub fn factor_m(model: &MjModel, data: &mut MjData) {
    crate::solve::factor_m(model, data);
}

/// Solve `M * x = y` for `n` right-hand-side vectors using `data.qLD` and `data.qLDiagInv` (`mj_solveM`).
#[inline]
pub fn solve_m(model: &MjModel, data: &MjData, x: &mut [Real], y: &[Real], n: usize) {
    crate::solve::solve_m(model, data, x, y, n);
}

/// Half backsubstitution `x = D^(-1/2) * L^(-T) * y` for `n` vectors using `data.qLD` (`mj_solveM2`).
#[inline]
pub fn solve_m2(
    model: &MjModel,
    data: &MjData,
    x: &mut [Real],
    y: &[Real],
    sqrt_inv_d: &[Real],
    n: usize,
) {
    crate::solve::solve_m2(model, data, x, y, sqrt_inv_d, n);
}

// ------------------------------ Velocity stage: comVel & subtreeVel ------------------------------

/// Compute `CoM`-based 6D body spatial velocities `data.cvel` and motion-axis time derivatives
/// `data.cdof_dot` (`mj_comVel`).
#[allow(clippy::too_many_lines)]
pub fn com_vel(model: &MjModel, data: &mut MjData) {
    let nbody_total = mjsize_usize(model.nbody);
    if nbody_total == 0 {
        return;
    }
    let nbody_awake = usize::try_from(data.nbody_awake.max(0)).unwrap_or(nbody_total);
    let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && nbody_awake < nbody_total;
    let nbody = if sleep_filter {
        nbody_awake
    } else {
        nbody_total
    };

    data.cvel[0..6].fill(0.0);

    for b in 1..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        let mut cvel = slice6(&data.cvel, 6 * idx(model.body_parentid[i]));
        let dofnum = idx(model.body_dofnum[i]);
        if dofnum == 0 {
            data.cvel[6 * i..6 * i + 6].copy_from_slice(&cvel);
            continue;
        }

        let bda = idx(model.body_dofadr[i]);
        let mut j = 0_usize;
        while j < dofnum {
            let mut tmp: [Real; 6] = [0.0; 6];
            match JointType::try_from(model.jnt_type[idx(model.dof_jntid[bda + j])]) {
                Ok(JointType::Free) => {
                    data.cdof_dot[6 * (bda + j)..6 * (bda + j + 3)].fill(0.0);
                    mul_dof_vec(
                        &mut tmp,
                        &data.cdof[6 * (bda + j)..6 * (bda + j + 3)],
                        &data.qvel[bda + j..bda + j + 3],
                        3,
                    );
                    add_to(&mut cvel, &tmp);
                    j += 3;

                    for k in 0..3 {
                        let cd = slice6(&data.cdof, 6 * (bda + j + k));
                        let cm = cross_motion(&cvel, &cd);
                        data.cdof_dot[6 * (bda + j + k)..6 * (bda + j + k + 1)]
                            .copy_from_slice(&cm);
                    }
                    mul_dof_vec(
                        &mut tmp,
                        &data.cdof[6 * (bda + j)..6 * (bda + j + 3)],
                        &data.qvel[bda + j..bda + j + 3],
                        3,
                    );
                    add_to(&mut cvel, &tmp);
                    j += 3;
                }
                Ok(JointType::Ball) => {
                    for k in 0..3 {
                        let cd = slice6(&data.cdof, 6 * (bda + j + k));
                        let cm = cross_motion(&cvel, &cd);
                        data.cdof_dot[6 * (bda + j + k)..6 * (bda + j + k + 1)]
                            .copy_from_slice(&cm);
                    }
                    mul_dof_vec(
                        &mut tmp,
                        &data.cdof[6 * (bda + j)..6 * (bda + j + 3)],
                        &data.qvel[bda + j..bda + j + 3],
                        3,
                    );
                    add_to(&mut cvel, &tmp);
                    j += 3;
                }
                _ => {
                    let cd = slice6(&data.cdof, 6 * (bda + j));
                    let cm = cross_motion(&cvel, &cd);
                    data.cdof_dot[6 * (bda + j)..6 * (bda + j + 1)].copy_from_slice(&cm);
                    mul_dof_vec(
                        &mut tmp,
                        &data.cdof[6 * (bda + j)..6 * (bda + j + 1)],
                        &data.qvel[bda + j..=bda + j],
                        1,
                    );
                    add_to(&mut cvel, &tmp);
                    j += 1;
                }
            }
        }

        data.cvel[6 * i..6 * i + 6].copy_from_slice(&cvel);
    }
}

/// Compute subtree linear velocities (`subtree_linvel`) and angular momenta about `subtree_com`
/// (`subtree_angmom`), setting `data.flg_subtreevel = true` (`mj_subtreeVel`).
#[allow(clippy::too_many_lines)]
pub fn subtree_vel(model: &MjModel, data: &mut MjData) {
    let nbody_total = mjsize_usize(model.nbody);
    if nbody_total == 0 {
        return;
    }

    with_slot::<SmoothScratch, _>(data, SLOT_SMOOTH, |data, sc| {
        let nbody_awake = usize::try_from(data.nbody_awake.max(0)).unwrap_or(nbody_total);
        let nparent_awake = usize::try_from(data.nparent_awake.max(0)).unwrap_or(nbody_total);
        let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && nbody_awake < nbody_total;
        let nbody = if sleep_filter {
            nbody_awake
        } else {
            nbody_total
        };
        let nparent = if sleep_filter {
            nparent_awake
        } else {
            nbody_total
        };

        reuse_zero(&mut sc.body_vel, nbody_total);

        // Body-local linear and spin angular momenta.
        for b in 0..nbody {
            let i = if sleep_filter {
                idx(data.body_awake_ind[b])
            } else {
                b
            };
            let bv = object_velocity(model, data, ObjType::Body, i, false).unwrap_or([0.0; 6]);
            sc.body_vel[i] = bv;

            let linmom = scl3(&[bv[3], bv[4], bv[5]], model.body_mass[i]);
            data.subtree_linvel[3 * i..3 * i + 3].copy_from_slice(&linmom);

            let ximat = slice9(&data.ximat, 9 * i);
            let mut dv = mul_mat_t_vec3(&ximat, &[bv[0], bv[1], bv[2]]);
            dv[0] *= model.body_inertia[3 * i];
            dv[1] *= model.body_inertia[3 * i + 1];
            dv[2] *= model.body_inertia[3 * i + 2];
            let angmom = mul_mat_vec3(&ximat, &dv);
            data.subtree_angmom[3 * i..3 * i + 3].copy_from_slice(&angmom);
        }

        // Subtree linear velocity.
        for b in (0..nbody).rev() {
            let i = if sleep_filter {
                idx(data.body_awake_ind[b])
            } else {
                b
            };
            let cur_lin = slice3(&data.subtree_linvel, 3 * i);
            if i != 0 {
                let pid = idx(model.body_parentid[i]);
                let mut plin = slice3(&data.subtree_linvel, 3 * pid);
                add_to3(&mut plin, &cur_lin);
                data.subtree_linvel[3 * pid..3 * pid + 3].copy_from_slice(&plin);
            }
            let vel = scl3(
                &cur_lin,
                1.0 / mju_max(MJ_MINVAL, model.body_subtreemass[i]),
            );
            data.subtree_linvel[3 * i..3 * i + 3].copy_from_slice(&vel);
        }

        // Subtree angular momentum.
        for b in (0..nparent).rev() {
            let i = if sleep_filter {
                idx(data.parent_awake_ind[b])
            } else {
                b
            };
            if i == 0 {
                continue;
            }
            let parent = idx(model.body_parentid[i]);

            if sleep_filter && data.body_awake[i] == (SleepState::Asleep as i32) {
                data.subtree_linvel[3 * i..3 * i + 3].fill(0.0);
                data.subtree_angmom[3 * i..3 * i + 3].fill(0.0);
            } else {
                let dx = sub3(
                    &slice3(&data.xipos, 3 * i),
                    &slice3(&data.subtree_com, 3 * i),
                );
                let dv = sub3(
                    &[sc.body_vel[i][3], sc.body_vel[i][4], sc.body_vel[i][5]],
                    &slice3(&data.subtree_linvel, 3 * i),
                );
                let dp = scl3(&dv, model.body_mass[i]);
                let dl = cross(&dx, &dp);

                let mut ang_i = slice3(&data.subtree_angmom, 3 * i);
                add_to3(&mut ang_i, &dl);
                data.subtree_angmom[3 * i..3 * i + 3].copy_from_slice(&ang_i);

                let mut ang_p = slice3(&data.subtree_angmom, 3 * parent);
                add_to3(&mut ang_p, &ang_i);
                data.subtree_angmom[3 * parent..3 * parent + 3].copy_from_slice(&ang_p);
            }

            let dx = sub3(
                &slice3(&data.subtree_com, 3 * i),
                &slice3(&data.subtree_com, 3 * parent),
            );
            let dv_rel = sub3(
                &slice3(&data.subtree_linvel, 3 * i),
                &slice3(&data.subtree_linvel, 3 * parent),
            );
            let dv = scl3(&dv_rel, model.body_subtreemass[i]);
            let dl = cross(&dx, &dv);
            let mut ang_p = slice3(&data.subtree_angmom, 3 * parent);
            add_to3(&mut ang_p, &dl);
            data.subtree_angmom[3 * parent..3 * parent + 3].copy_from_slice(&ang_p);
        }

        data.flg_subtreevel = true;
    });
}

// ------------------------------ RNE & post-constraint body wrenches ------------------------------

/// Compute accumulated subtree spatial wrenches into `loc_cfrc_body` for `mj_rne`.
fn rne_body_forces(
    model: &MjModel,
    data: &MjData,
    flg_acc: bool,
    sleep_filter: bool,
    loc_cacc: &mut Vec<[Real; 6]>,
    loc_cfrc_body: &mut Vec<[Real; 6]>,
) {
    let nbody_total = mjsize_usize(model.nbody);
    let nbody_awake = usize::try_from(data.nbody_awake.max(0)).unwrap_or(nbody_total);
    let nbody = if sleep_filter {
        nbody_awake
    } else {
        nbody_total
    };

    reuse_zero(loc_cacc, nbody_total);
    reuse_zero(loc_cfrc_body, nbody_total);

    if nbody_total == 0 {
        return;
    }

    if !model_disabled(model, DisableFlags::GRAVITY) {
        let neg_g = scl3(&model.opt.gravity, -1.0);
        loc_cacc[0][3..6].copy_from_slice(&neg_g);
    }

    for b in 1..nbody {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        let parent = idx(model.body_parentid[i]);
        let dofnum = idx(model.body_dofnum[i]);
        let mut tmp: [Real; 6] = [0.0; 6];

        if dofnum > 0 {
            let bda = idx(model.body_dofadr[i]);
            mul_dof_vec(
                &mut tmp,
                &data.cdof_dot[6 * bda..6 * (bda + dofnum)],
                &data.qvel[bda..bda + dofnum],
                dofnum,
            );
        }
        let mut cacc_i: [Real; 6] = [0.0; 6];
        add(&mut cacc_i, &loc_cacc[parent], &tmp);

        if flg_acc {
            if dofnum > 0 {
                let bda = idx(model.body_dofadr[i]);
                mul_dof_vec(
                    &mut tmp,
                    &data.cdof[6 * bda..6 * (bda + dofnum)],
                    &data.qacc[bda..bda + dofnum],
                    dofnum,
                );
            } else {
                tmp = [0.0; 6];
            }
            add_to(&mut cacc_i, &tmp);
        }
        loc_cacc[i] = cacc_i;

        let cinert_i = slice10(&data.cinert, 10 * i);
        let cvel_i = slice6(&data.cvel, 6 * i);
        let mut cfrc_i = mul_inert_vec(&cinert_i, &cacc_i);
        let mom_i = mul_inert_vec(&cinert_i, &cvel_i);
        let coriolis = cross_force(&cvel_i, &mom_i);
        add_to(&mut cfrc_i, &coriolis);
        loc_cfrc_body[i] = cfrc_i;
    }

    loc_cfrc_body[0] = [0.0; 6];
    for b in (1..nbody).rev() {
        let i = if sleep_filter {
            idx(data.body_awake_ind[b])
        } else {
            b
        };
        let j = idx(model.body_parentid[i]);
        if j != 0 {
            let child = loc_cfrc_body[i];
            add_to(&mut loc_cfrc_body[j], &child);
        }
    }
}

/// Recursive Newton-Euler (`RNE`) algorithm computing `M(qpos) * qacc + C(qpos, qvel)` into
/// `result` (`flg_acc = false` omits the `M * qacc` inertial term; `mj_rne`).
pub fn rne(model: &MjModel, data: &mut MjData, flg_acc: bool, result: &mut [Real]) {
    let nv = mjsize_usize(model.nv);
    with_slot::<SmoothScratch, _>(data, SLOT_SMOOTH, |data, sc| {
        rne_body_forces(
            model,
            data,
            flg_acc,
            false,
            &mut sc.loc_cacc,
            &mut sc.loc_cfrc_body,
        );
        for (i, slot) in result.iter_mut().take(nv).enumerate() {
            let body = idx(model.dof_bodyid[i]);
            *slot = dot(&data.cdof[6 * i..6 * i + 6], &sc.loc_cfrc_body[body]);
        }
    });
}

/// Evaluate `C(qpos, qvel)` directly into `data.qfrc_bias` (`mj_rne(m, d, 0, d->qfrc_bias)`),
/// honoring awake-body sleep filtering without double-borrowing `data`.
pub fn rne_into_bias(model: &MjModel, data: &mut MjData) {
    let nbody_total = mjsize_usize(model.nbody);
    let nv_total = mjsize_usize(model.nv);
    let nbody_awake = usize::try_from(data.nbody_awake.max(0)).unwrap_or(nbody_total);
    let nv_awake = usize::try_from(data.nv_awake.max(0)).unwrap_or(nv_total);
    let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && nbody_awake < nbody_total;
    let nv = if sleep_filter { nv_awake } else { nv_total };

    with_slot::<SmoothScratch, _>(data, SLOT_SMOOTH, |data, sc| {
        rne_body_forces(
            model,
            data,
            false,
            sleep_filter,
            &mut sc.loc_cacc,
            &mut sc.loc_cfrc_body,
        );
        for v in 0..nv {
            let i = if sleep_filter {
                idx(data.dof_awake_ind[v])
            } else {
                v
            };
            let body = idx(model.dof_bodyid[i]);
            data.qfrc_bias[i] = dot(&data.cdof[6 * i..6 * i + 6], &sc.loc_cfrc_body[body]);
        }
    });
}

/// Transform world-oriented wrench `cfrc` (`[torque; force]`) at `point` to `body`'s root
/// `subtree_com` and accumulate `scale * cfrc_com` into `data.cfrc_ext[6*body..+6]` (`addExternal`).
fn add_external(
    model: &MjModel,
    data: &mut MjData,
    body: usize,
    point: &[Real; 3],
    cfrc: &[Real; 6],
    scale: Real,
) {
    if body == 0 {
        return;
    }
    let root = idx(model.body_rootid[body]);
    let root_com = slice3(&data.subtree_com, 3 * root);
    let cfrc_com = transform_spatial(cfrc, true, &root_com, point, None);
    add_to_scl(&mut data.cfrc_ext[6 * body..6 * body + 6], &cfrc_com, scale);
}

/// Apply scalar force `frc` along spatial tendon `t`'s path into `data.cfrc_ext` (`addTendon`).
fn add_tendon(model: &MjModel, data: &mut MjData, t: usize, frc: Real) {
    let num = idx(model.tendon_num[t]);
    if num == 0 {
        return;
    }
    let adr = idx(model.tendon_adr[t]);
    let wrapnum = idx(data.ten_wrapnum[t]);
    let mut p = if wrapnum > 0 {
        idx(data.ten_wrapadr[t])
    } else {
        0
    };
    let pend = p + wrapnum;
    let mut divisor: Real = 1.0;

    let mut prevbody: Option<usize> = None;
    let mut prevpnt: [Real; 3] = [0.0; 3];

    for j in adr..(adr + num) {
        let wtype = model.wrap_type[j];
        let objid_raw = model.wrap_objid[j];

        if wtype == (WrapType::Pulley as i32) {
            divisor = model.wrap_prm[j];
            prevbody = None;
            p += 1;
            continue;
        }

        let objid = idx(objid_raw);
        let (npnt, body) = if wtype == (WrapType::Site as i32) {
            (1_usize, idx(model.site_bodyid[objid]))
        } else {
            let count = if p < pend && data.wrap_obj[p] == objid_raw {
                2_usize
            } else {
                0_usize
            };
            (count, idx(model.geom_bodyid[objid]))
        };

        for _ in 0..npnt {
            let pnt = slice3(&data.wrap_xpos, 3 * p);
            if let Some(pb) = prevbody
                && body != pb
            {
                let mut dir = sub3(&pnt, &prevpnt);
                if normalize3(&mut dir) >= MJ_MINVAL {
                    let fvec = scl3(&dir, frc / divisor);
                    let cfrc = [0.0, 0.0, 0.0, fvec[0], fvec[1], fvec[2]];
                    add_external(model, data, body, &pnt, &cfrc, 1.0);
                    add_external(model, data, pb, &prevpnt, &cfrc, -1.0);
                }
            }
            prevbody = Some(body);
            prevpnt = pnt;
            p += 1;
        }
    }
}

/// Compute post-constraint `CoM`-based 6D body accelerations (`cacc`), external wrenches (`cfrc_ext`),
/// and parent-body interaction wrenches (`cfrc_int`), setting `data.flg_rnepost = true`
/// (`mj_rnePostConstraint`).
///
/// Includes the world-root reference-point shift fix (`D-WORLD-CFRC-INT`) when accumulating root
/// body interaction wrenches from `subtree_com[j]` into world `cfrc_int[0]` at `subtree_com[0]`.
#[allow(clippy::too_many_lines)]
pub fn rne_post_constraint(model: &MjModel, data: &mut MjData) {
    let nbody = mjsize_usize(model.nbody);
    if nbody == 0 {
        return;
    }

    with_slot::<SmoothScratch, _>(data, SLOT_SMOOTH, |data, sc| {
        let ntendon = mjsize_usize(model.ntendon);
        let nactuator = mjsize_usize(model.nactuator);

        // Initialize world cacc to -gravity.
        data.cacc[0..6].fill(0.0);
        if !model_disabled(model, DisableFlags::GRAVITY) {
            let neg_g = scl3(&model.opt.gravity, -1.0);
            data.cacc[3..6].copy_from_slice(&neg_g);
        }

        reuse_zero(&mut sc.ten_frc, ntendon);
        reuse_zero(&mut sc.ten_nlimit, ntendon);

        // cfrc_ext = xfrc_applied perturbations.
        data.cfrc_ext[..6 * nbody].fill(0.0);
        for i in 1..nbody {
            let xfrc = slice6(&data.xfrc_applied, 6 * i);
            if !is_zero(&xfrc) {
                let cfrc = [xfrc[3], xfrc[4], xfrc[5], xfrc[0], xfrc[1], xfrc[2]];
                let xipos = slice3(&data.xipos, 3 * i);
                add_external(model, data, i, &xipos, &cfrc, 1.0);
            }
        }

        // cfrc_ext += active rigid-geom contacts.
        let ncon = usize::try_from(data.ncon.max(0)).unwrap_or(0);
        for i in 0..ncon {
            let con = data.contact[i];
            if con.efc_address < 0 || con.geom[0] < 0 || con.geom[1] < 0 {
                continue;
            }
            let lfrc = contact_force(model, data, i);
            let torque = mul_mat_t_vec3(&con.frame, &[lfrc[3], lfrc[4], lfrc[5]]);
            let force = mul_mat_t_vec3(&con.frame, &[lfrc[0], lfrc[1], lfrc[2]]);
            let cfrc = [
                torque[0], torque[1], torque[2], force[0], force[1], force[2],
            ];
            add_external(
                model,
                data,
                idx(model.geom_bodyid[idx(con.geom[0])]),
                &con.pos,
                &cfrc,
                -1.0,
            );
            add_external(
                model,
                data,
                idx(model.geom_bodyid[idx(con.geom[1])]),
                &con.pos,
                &cfrc,
                1.0,
            );
        }

        // cfrc_ext += equality constraints (connect, weld, tendon, flex).
        let ne = usize::try_from(data.ne.max(0)).unwrap_or(0);
        let mut i = 0_usize;
        while i < ne {
            let id = idx(data.efc_id[i]);
            let eq_base = MJ_NEQDATA * id;

            match EqualityType::try_from(model.eq_type[id]) {
                Ok(EqualityType::Connect | EqualityType::Weld) => {
                    let is_weld = model.eq_type[id] == (EqualityType::Weld as i32);
                    let body_semantic = model.eq_objtype[id] == (ObjType::Body as i32);
                    let obj1 = idx(model.eq_obj1id[id]);
                    let obj2 = idx(model.eq_obj2id[id]);

                    let force = slice3(&data.efc_force, i);
                    let torque = if is_weld {
                        let (q0, q1) = if body_semantic {
                            (
                                mul_quat(
                                    &slice4(&data.xquat, 4 * obj1),
                                    &slice4(&model.eq_data, eq_base + 6),
                                ),
                                slice4(&data.xquat, 4 * obj2),
                            )
                        } else {
                            let b1 = idx(model.site_bodyid[obj1]);
                            let b2 = idx(model.site_bodyid[obj2]);
                            (
                                mul_quat(
                                    &slice4(&data.xquat, 4 * b1),
                                    &slice4(&model.site_quat, 4 * obj1),
                                ),
                                mul_quat(
                                    &slice4(&data.xquat, 4 * b2),
                                    &slice4(&model.site_quat, 4 * obj2),
                                ),
                            )
                        };
                        let q0_neg = neg_quat(&q0);
                        let q_tmp = mul_quat_axis(&q1, &slice3(&data.efc_force, i + 3));
                        let quat = mul_quat(&q_tmp, &q0_neg);
                        scl3(
                            &[quat[1], quat[2], quat[3]],
                            model.eq_data[eq_base + 10] / 2.0,
                        )
                    } else {
                        [0.0, 0.0, 0.0]
                    };
                    let cfrc = [
                        torque[0], torque[1], torque[2], force[0], force[1], force[2],
                    ];

                    let k1 = if body_semantic {
                        obj1
                    } else {
                        idx(model.site_bodyid[obj1])
                    };
                    if k1 != 0 {
                        let offset1 = if body_semantic {
                            slice3(&model.eq_data, eq_base + 3 * usize::from(is_weld))
                        } else {
                            slice3(&model.site_pos, 3 * obj1)
                        };
                        let mut pos1: [Real; 3] = [0.0; 3];
                        local_2_global(
                            data,
                            Some(&mut pos1),
                            None,
                            Some(&offset1),
                            None,
                            k1,
                            SameFrame::None,
                        );
                        add_external(model, data, k1, &pos1, &cfrc, 1.0);
                    }

                    let k2 = if body_semantic {
                        obj2
                    } else {
                        idx(model.site_bodyid[obj2])
                    };
                    if k2 != 0 {
                        let offset2 = if body_semantic {
                            slice3(&model.eq_data, eq_base + 3 * usize::from(!is_weld))
                        } else {
                            slice3(&model.site_pos, 3 * obj2)
                        };
                        let mut pos2: [Real; 3] = [0.0; 3];
                        local_2_global(
                            data,
                            Some(&mut pos2),
                            None,
                            Some(&offset2),
                            None,
                            k2,
                            SameFrame::None,
                        );
                        add_external(model, data, k2, &pos2, &cfrc, -1.0);
                    }

                    i += if is_weld { 6 } else { 3 };
                }

                Ok(EqualityType::Joint) => {
                    i += 1;
                }

                Ok(EqualityType::Tendon) => {
                    let obj1 = idx(model.eq_obj1id[id]);
                    let obj2_raw = model.eq_obj2id[id];
                    sc.ten_frc[obj1] += data.efc_force[i];
                    if obj2_raw >= 0 {
                        let obj2 = idx(obj2_raw);
                        let dif = data.ten_length[obj2] - model.tendon_length0[obj2];
                        let deriv = model.eq_data[eq_base + 1]
                            + 2.0 * model.eq_data[eq_base + 2] * dif
                            + 3.0 * model.eq_data[eq_base + 3] * dif * dif
                            + 4.0 * model.eq_data[eq_base + 4] * dif * dif * dif;
                        sc.ten_frc[obj2] -= deriv * data.efc_force[i];
                    }
                    i += 1;
                }

                Ok(EqualityType::Flex) => {
                    let k = idx(model.eq_obj1id[id]);
                    let edgenum = idx(model.flex_edgenum[k]);
                    if edgenum > 0 {
                        let edgeadr = idx(model.flex_edgeadr[k]);
                        for &rigid in &model.flexedge_rigid[edgeadr..edgeadr + edgenum] {
                            if !rigid {
                                i += 1;
                            }
                        }
                    }
                }

                Ok(EqualityType::FlexStrain | EqualityType::FlexVert | EqualityType::Distance)
                | Err(_) => {
                    let start_i = i;
                    while i < ne && idx(data.efc_id[i]) == id {
                        i += 1;
                    }
                    if i == start_i {
                        i += 1;
                    }
                }
            }
        }

        // Spatial tendon forces: constraint friction/limits, actuators, spring-damper, armature reaction.
        if ntendon > 0 {
            let nf = usize::try_from(data.nf.max(0)).unwrap_or(0);
            let nl = usize::try_from(data.nl.max(0)).unwrap_or(0);
            for r in ne..(ne + nf + nl) {
                let efc_ty = data.efc_type[r];
                if efc_ty == (ConstraintType::FrictionTendon as i32) {
                    let t = idx(data.efc_id[r]);
                    sc.ten_frc[t] += data.efc_force[r];
                } else if efc_ty == (ConstraintType::LimitTendon as i32) {
                    let t = idx(data.efc_id[r]);
                    let first = sc.ten_nlimit[t] == 0;
                    sc.ten_nlimit[t] += 1;
                    let lower = first
                        && -(model.tendon_range[2 * t] - data.ten_length[t])
                            < model.tendon_margin[t];
                    sc.ten_frc[t] += if lower {
                        data.efc_force[r]
                    } else {
                        -data.efc_force[r]
                    };
                }
            }

            for j in 0..nactuator {
                if model.actuator_trntype[j] == (TrnType::Tendon as i32) {
                    let out = idx(model.actuator_outadr[j]);
                    let t = idx(model.actuator_trnid[2 * j]);
                    sc.ten_frc[t] += data.actuator_force[out] * model.actuator_gear[6 * out];
                }
            }

            let ntree = mjsize_usize(model.ntree);
            let ntree_awake = usize::try_from(data.ntree_awake.max(0)).unwrap_or(ntree);
            let sleep_filter = model_enabled(model, EnableFlags::SLEEP) && ntree_awake < ntree;

            for t in 0..ntendon {
                if model.tendon_type[t] == (TendonType::Fixed as i32) {
                    continue;
                }
                if sleep_filter && tendon_sleep_state(model, data, t) == SleepState::Asleep {
                    continue;
                }

                let mut frc: Real = 0.0;
                if tendon_cable(model, data, t, Some(&mut frc), None, None, None, None) {
                    sc.ten_frc[t] += frc;
                } else {
                    let (frc_spring, frc_damper) = tendon_spring_damper(model, data, t);
                    sc.ten_frc[t] += frc_spring + frc_damper;
                }

                let armature =
                    model.tendon_armature[t] + actuator_armature(model, ObjType::Tendon, t);
                if armature != 0.0 {
                    let mut acc =
                        tendon_dot_with_scratch(model, data, t, &data.qvel, &mut sc.tendon_dot);
                    let nnz = idx(model.ten_J_rownnz[t]);
                    if nnz > 0 {
                        let start = idx(model.ten_J_rowadr[t]);
                        for j in start..(start + nnz) {
                            acc += data.ten_J[j] * data.qacc[idx(model.ten_J_colind[j])];
                        }
                    }
                    sc.ten_frc[t] -= armature * acc;
                }
            }

            for t in 0..ntendon {
                if model.tendon_type[t] == (TendonType::Fixed as i32) {
                    continue;
                }
                if sleep_filter && tendon_sleep_state(model, data, t) == SleepState::Asleep {
                    continue;
                }
                let frc_t = sc.ten_frc[t];
                if frc_t != 0.0 {
                    add_tendon(model, data, t, frc_t);
                }
            }
        }

        // Forward pass over bodies: compute cacc and cfrc_int = cfrc_body - cfrc_ext.
        data.cfrc_int[0..6].fill(0.0);
        for j in 1..nbody {
            let parent = idx(model.body_parentid[j]);
            let dofnum = idx(model.body_dofnum[j]);
            let mut cacc_step: [Real; 6] = [0.0; 6];

            if dofnum > 0 {
                let bda = idx(model.body_dofadr[j]);
                mul_dof_vec(
                    &mut cacc_step,
                    &data.cdof_dot[6 * bda..6 * (bda + dofnum)],
                    &data.qvel[bda..bda + dofnum],
                    dofnum,
                );
            }
            let parent_cacc = slice6(&data.cacc, 6 * parent);
            let mut cacc_j: [Real; 6] = [0.0; 6];
            add(&mut cacc_j, &parent_cacc, &cacc_step);

            if dofnum > 0 {
                let bda = idx(model.body_dofadr[j]);
                mul_dof_vec(
                    &mut cacc_step,
                    &data.cdof[6 * bda..6 * (bda + dofnum)],
                    &data.qacc[bda..bda + dofnum],
                    dofnum,
                );
            } else {
                cacc_step = [0.0; 6];
            }
            add_to(&mut cacc_j, &cacc_step);
            data.cacc[6 * j..6 * j + 6].copy_from_slice(&cacc_j);

            let cinert_j = slice10(&data.cinert, 10 * j);
            let cvel_j = slice6(&data.cvel, 6 * j);
            let mut cfrc_body = mul_inert_vec(&cinert_j, &cacc_j);
            let cfrc_corr = mul_inert_vec(&cinert_j, &cvel_j);
            let coriolis = cross_force(&cvel_j, &cfrc_corr);
            add_to(&mut cfrc_body, &coriolis);

            let cfrc_ext_j = slice6(&data.cfrc_ext, 6 * j);
            sub(
                &mut data.cfrc_int[6 * j..6 * j + 6],
                &cfrc_body,
                &cfrc_ext_j,
            );
        }

        // Backward pass over bodies: accumulate cfrc_int from children.
        let com0 = slice3(&data.subtree_com, 0);
        for j in (1..nbody).rev() {
            let cfrc_j = slice6(&data.cfrc_int, 6 * j);
            let parent = idx(model.body_parentid[j]);
            if parent == 0 {
                // Shift root body interaction wrench from subtree_com[j] to world subtree_com[0]
                // before accumulating into cfrc_int[0] (`D-WORLD-CFRC-INT`).
                let com_j = slice3(&data.subtree_com, 3 * j);
                let shifted = transform_spatial(&cfrc_j, true, &com0, &com_j, None);
                add_to(&mut data.cfrc_int[0..6], &shifted);
            } else {
                add_to(&mut data.cfrc_int[6 * parent..6 * parent + 6], &cfrc_j);
            }
        }

        data.flg_rnepost = true;
    });
}

// ------------------------------ Velocity stage: tendon armature bias ------------------------------

/// Accumulate tendon armature Coriolis/centrifugal bias force `ten_J^T * armature * (ten_Jdot * qvel)`
/// into generalized force vector `qfrc` (`mj_tendonBias`).
pub fn tendon_bias(model: &MjModel, data: &MjData, qfrc: &mut [Real]) {
    let ntree = mjsize_usize(model.ntree);
    let ntree_awake = usize::try_from(data.ntree_awake.max(0)).unwrap_or(ntree);
    let sleep = model_enabled(model, EnableFlags::SLEEP) && ntree_awake < ntree;
    let ntendon = mjsize_usize(model.ntendon);
    let mut td_sc = TendonDotScratch::default();

    for i in 0..ntendon {
        if sleep && tendon_sleep_state(model, data, i) == SleepState::Asleep {
            continue;
        }
        let armature = model.tendon_armature[i] + actuator_armature(model, ObjType::Tendon, i);
        if armature == 0.0 {
            continue;
        }

        let dot_val = tendon_dot_with_scratch(model, data, i, &data.qvel, &mut td_sc);
        let coef = armature * dot_val;
        if coef != 0.0 {
            let nnz = idx(model.ten_J_rownnz[i]);
            if nnz == 0 {
                continue;
            }
            let adr = idx(model.ten_J_rowadr[i]);
            for j in 0..nnz {
                let dof = idx(model.ten_J_colind[adr + j]);
                qfrc[dof] += coef * data.ten_J[adr + j];
            }
        }
    }
}

/// Accumulate tendon armature bias force directly into `data.qfrc_bias` (`mj_tendonBias(m, d, d->qfrc_bias)`),
/// honoring per-`DoF` sleep filtering without double-borrowing `data`.
pub fn tendon_bias_into_bias(model: &MjModel, data: &mut MjData) {
    let ntendon = mjsize_usize(model.ntendon);
    if ntendon == 0 {
        return;
    }

    with_slot::<SmoothScratch, _>(data, SLOT_SMOOTH, |data, sc| {
        let ntree = mjsize_usize(model.ntree);
        let ntree_awake = usize::try_from(data.ntree_awake.max(0)).unwrap_or(ntree);
        let sleep = model_enabled(model, EnableFlags::SLEEP) && ntree_awake < ntree;

        for i in 0..ntendon {
            if sleep && tendon_sleep_state(model, data, i) == SleepState::Asleep {
                continue;
            }
            let armature = model.tendon_armature[i] + actuator_armature(model, ObjType::Tendon, i);
            if armature == 0.0 {
                continue;
            }

            let dot_val = tendon_dot_with_scratch(model, data, i, &data.qvel, &mut sc.tendon_dot);
            let coef = armature * dot_val;
            if coef != 0.0 {
                let nnz = idx(model.ten_J_rownnz[i]);
                if nnz == 0 {
                    continue;
                }
                let adr = idx(model.ten_J_rowadr[i]);
                for j in 0..nnz {
                    let dof = idx(model.ten_J_colind[adr + j]);
                    if sleep && dof_sleep_state(model, data, dof) == SleepState::Asleep {
                        continue;
                    }
                    let ten_j = data.ten_J[adr + j];
                    data.qfrc_bias[dof] += coef * ten_j;
                }
            }
        }
    });
}
